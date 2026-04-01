from __future__ import annotations

import torch
import torch.nn as nn


class ObjectCondensationLoss(nn.Module):
    """
    Object Condensation loss for instance clustering without a predefined grid.

    For each true cluster t the hit with the highest β score is elected as the
    Condensation Point (CP).  All hits of cluster t are attracted toward it;
    all hits of other clusters are repelled from it.

    Inputs (per forward call):
        beta  : (B, N) ∈ [0,1]   condensation likelihood per nucleon
        coords: (B, N, D)         learnable clustering coordinates
        labels: (B, N) int        true cluster IDs  (noise_label ⟹ noise/free nucleon)
        mask  : (B, N) bool       True = real nucleon (False = padding)
        pT    : (B, N) float      transverse momentum used by the attraction gate

    Hyperparameters (with paper defaults for this architecture variant):
        s_beta      - weight of L_β in the total loss           (paper: 0)
        s_rep       - repulsion scale factor                     (paper: 0.74)
        s_B         - noise-β penalty scale inside L_β          (paper: 1.0)
        q_min       - minimum charge added to every hit          (paper: 0.01)
        pt_threshold- attraction gate: only attract hits with pT > threshold
                      (set 0 to attract all non-noise nucleons)
        noise_label - cluster ID value that denotes a noise hit  (default: 0)
    """

    def __init__(
        self,
        s_beta: float = 0.0,
        s_rep: float = 0.74,
        s_B: float = 1.0,
        q_min: float = 0.01,
        pt_threshold: float = 0.0,
        noise_label: int = 0,
    ) -> None:
        super().__init__()
        self.s_beta       = s_beta
        self.s_rep        = s_rep
        self.s_B          = s_B
        self.q_min        = q_min
        self.pt_threshold = pt_threshold
        self.noise_label  = noise_label

    def _event_loss(
        self,
        beta:   torch.Tensor,   # (N_real,)
        coords: torch.Tensor,   # (N_real, D)
        labels: torch.Tensor,   # (N_real,) int
        pT:     torch.Tensor,   # (N_real,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute L_V and L_β for a single (unpadded) event.
        Returns (L_V, L_β) as scalar tensors.
        """
        device = beta.device

        # Per-hit charge:  q_i = arctanh²(β_i) + q_min
        # arctanh is numerically unstable at β≈1; clamp input first.
        q = beta.clamp(max=1.0 - 1e-6).arctanh().pow(2) + self.q_min   # (N_real,)

        # Attraction gate: δ(pT_i > threshold)
        pt_gate = (pT > self.pt_threshold).float()   # (N_real,)

        cluster_ids = labels[labels != self.noise_label].unique()
        N_t = cluster_ids.numel()

        if N_t == 0:
            zero = beta.sum() * 0.0   # keeps graph connected for autograd
            return zero, zero

        L_V    = beta.sum() * 0.0
        L_beta = beta.sum() * 0.0

        for t in cluster_ids:
            is_t     = (labels == t)                      # (N_real,) bool
            beta_t   = beta[is_t]

            # Condensation point: argmax β within track t
            cp_local = beta_t.argmax()
            cp_idx   = is_t.nonzero(as_tuple=True)[0][cp_local]   # global index

            c_cp  = coords[cp_idx]     # (D,)
            q_cp  = q[cp_idx]          # scalar
            b_cp  = beta[cp_idx]       # scalar

            # Distance of every hit from the CP
            dist  = (coords - c_cp).norm(dim=-1)   # (N_real,)

            # Attractive potential (only for members of t, gated by pT)
            V_att = q_cp * dist.pow(2) * pt_gate   # (N_real,)

            # Repulsive potential (up to margin 1, for non-members)
            V_rep = q_cp * (1.0 - dist).clamp(min=0.0)   # (N_real,)

            is_t_f   = is_t.float()
            per_hit  = q * (
                is_t_f * V_att
                + self.s_rep * (1.0 - is_t_f) * V_rep
            )
            L_V = L_V + per_hit.sum()

            # CP should have β → 1
            L_beta = L_beta + (1.0 - b_cp)

        L_beta = L_beta / N_t

        # Noise suppression: penalise high β on noise hits
        is_noise = (labels == self.noise_label)
        n_noise  = is_noise.float().sum().clamp(min=1.0)
        noise_beta_mean = (beta * is_noise.float()).sum() / n_noise
        L_beta = L_beta + self.s_B * noise_beta_mean

        return L_V, L_beta

    def forward(
        self,
        beta:   torch.Tensor,   # (B, N)
        coords: torch.Tensor,   # (B, N, D)
        labels: torch.Tensor,   # (B, N) int
        mask:   torch.Tensor,   # (B, N) bool
        pT:     torch.Tensor,   # (B, N)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute total OC loss averaged over the batch.

        Returns:
            loss   – scalar, L_V + s_β * L_β
            L_V    – scalar, clustering potential term (for logging)
            L_beta – scalar, condensation + noise term (for logging)
        """
        B = beta.shape[0]
        total_V, total_beta, n_events = (
            beta.sum() * 0.0,
            beta.sum() * 0.0,
            0,
        )

        for b in range(B):
            m = mask[b]
            if m.sum() == 0:
                continue
            lv, lb = self._event_loss(
                beta[b][m],
                coords[b][m],
                labels[b][m],
                pT[b][m],
            )
            total_V    = total_V    + lv
            total_beta = total_beta + lb
            n_events  += 1

        denom  = max(n_events, 1)
        L_V    = total_V    / denom
        L_beta = total_beta / denom
        loss   = L_V + self.s_beta * L_beta
        return loss, L_V, L_beta


# ─────────────────────────────────────────────────────────────────────────────
# Hard clustering (inference)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def hard_cluster(
    beta:      torch.Tensor,   # (N,) ∈ [0, 1]
    coords:    torch.Tensor,   # (N, D)
    radius:    float,
    min_beta:  float = 0.1,
    noise_label: int = -1,
) -> torch.Tensor:             # (N,) int  cluster IDs
    """
    Greedy OC hard clustering for a single event (no padding expected).

    Algorithm:
        1. Sort unassigned nodes by β descending.
        2. Take the node with the highest β as the next Condensation Point.
        3. Assign all unassigned nodes within ``radius`` of its coords to the
           same cluster.
        4. Repeat until no unassigned node has β ≥ ``min_beta``.
        5. Remaining nodes (β < ``min_beta``) are labelled ``noise_label``.

    Args:
        beta        : per-nucleon condensation score, output of the model.
        coords      : per-nucleon clustering coordinates, output of the model.
        radius      : distance threshold in coordinate space for group membership.
        min_beta    : nodes with β below this value are not elected as CPs and
                      become noise if still unassigned at the end.
        noise_label : label assigned to unassigned nodes (default -1).

    Returns:
        cluster_ids : (N,) int tensor; noise nodes carry ``noise_label``.
    """
    N = beta.shape[0]
    cluster_ids = torch.full((N,), noise_label, dtype=torch.long, device=beta.device)
    unassigned  = torch.ones(N, dtype=torch.bool, device=beta.device)

    next_cluster_id = 0

    while unassigned.any():
        # Among unassigned nodes, find the one with the highest β.
        # masked_fill keeps assigned nodes out of contention.
        candidate_beta = beta.masked_fill(~unassigned, -1.0)
        cp_idx = candidate_beta.argmax()

        if beta[cp_idx] < min_beta:
            break   # remaining unassigned nodes are all below threshold → noise

        # Gather all unassigned nodes within `radius` of this CP
        dist = (coords - coords[cp_idx]).norm(dim=-1)   # (N,)
        in_cluster = unassigned & (dist <= radius)

        cluster_ids[in_cluster] = next_cluster_id
        unassigned[in_cluster] = False
        next_cluster_id += 1

    return cluster_ids


@torch.no_grad()
def hard_cluster_batch(
    beta:      torch.Tensor,   # (B, N) ∈ [0, 1]
    coords:    torch.Tensor,   # (B, N, D)
    mask:      torch.Tensor,   # (B, N) bool  True = real nucleon
    radius:    float,
    min_beta:  float = 0.1,
    noise_label: int = -1,
) -> list[torch.Tensor]:
    """
    Apply ``hard_cluster`` to every event in a padded batch.

    Returns a list of length B, where each element is a (N_real,) int tensor
    of cluster IDs for the real (non-padded) nucleons of that event.
    """
    results = []
    for b in range(beta.shape[0]):
        m = mask[b]
        ids = hard_cluster(
            beta[b][m],
            coords[b][m],
            radius=radius,
            min_beta=min_beta,
            noise_label=noise_label,
        )
        results.append(ids)
    return results
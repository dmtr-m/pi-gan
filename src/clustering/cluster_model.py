from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


# ─────────────────────────────────────────────────────────────────────────────
# Physics helper – pairwise Lorentz boost to CM frame
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def pairwise_cm_features(
    p: torch.Tensor,   # (B, N, 3)  momenta  [MeV/c]
    E: torch.Tensor,   # (B, N)     energies [MeV]
    r: torch.Tensor,   # (B, N, 3)  coords   [fm]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For every ordered pair (i, j) boost both nucleons to their pairwise
    centre-of-mass frame and return the spatial and momentum separation vectors.

    Boost formula (same as LorentzDBSCAN._metric):
        β⃗ = (p_i + p_j) / (E_i + E_j)
        γ = 1 / √(1 − β²)   [f64 on CPU to avoid cancellation near β≈1]
        p'∥ = γ(p∥ − β E),  p'⊥ = p⊥
        r'∥ = γ r∥,         r'⊥ = r⊥   (t = 0 snapshot)

    Returns:
        dr : (B, N, N, 3)   r_i' − r_j'  in pairwise CM frame
        dp : (B, N, N, 3)   p_i' − p_j'  in pairwise CM frame
    """
    B, N, _ = p.shape

    p_i = p.unsqueeze(2).expand(B, N, N, 3)
    p_j = p.unsqueeze(1).expand(B, N, N, 3)
    E_i = E.unsqueeze(2).expand(B, N, N)
    E_j = E.unsqueeze(1).expand(B, N, N)
    r_i = r.unsqueeze(2).expand(B, N, N, 3)
    r_j = r.unsqueeze(1).expand(B, N, N, 3)

    beta_vec = (p_i + p_j) / (E_i + E_j).clamp(min=1e-8).unsqueeze(-1)

    beta_sq_f64 = (beta_vec.detach().cpu().double() ** 2).sum(-1).clamp(max=1.0 - 1e-8)
    gamma    = (1.0 - beta_sq_f64).rsqrt().float().to(p.device)
    beta     = beta_sq_f64.float().to(p.device).sqrt()
    beta_hat = beta_vec / beta.unsqueeze(-1).clamp(min=1e-10)

    g = gamma.unsqueeze(-1)
    b = beta.unsqueeze(-1)

    def _boost_p(pv: torch.Tensor, Ev: torch.Tensor) -> torch.Tensor:
        p_par = (pv * beta_hat).sum(-1, keepdim=True)
        return (pv - p_par * beta_hat) + g * (p_par - b * Ev.unsqueeze(-1)) * beta_hat

    def _boost_r(rv: torch.Tensor) -> torch.Tensor:
        r_par = (rv * beta_hat).sum(-1, keepdim=True)
        return (rv - r_par * beta_hat) + g * r_par * beta_hat

    dr = _boost_r(r_i) - _boost_r(r_j)
    dp = _boost_p(p_i, E_i) - _boost_p(p_j, E_j)

    return dr, dp


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class NucleonGATClusterer(nn.Module):
    """
    GAT-based clustering model for nucleons produced in heavy-ion collisions.

    Input layout: (Px, Py, Pz, E, X, Y, Z, type) — same as the rest of the codebase.

    Pipeline:
        1. Input encoder  — small MLP on raw kinematics (Px,Py,Pz,E,X,Y,Z) that
                            can learn representations resembling Lorentz transforms.
        2. Graph builder  — directed k-NN graph using pairwise Lorentz-boosted
                            distances (same metric as LorentzDBSCAN).
        3. Edge encoder   — project CM-boosted edge features to hidden_dim.
        4. GATv2Conv layers — message passing with edge features.
        5. Output heads   — beta ∈ [0,1] and clustering coordinates per nucleon.

    Edge features (pairwise CM frame):
        dr_x, dr_y, dr_z, dp_x, dp_y, dp_z, |dr|, |dp|   (8-dim)
    """

    INPUT_DIM:    int = 7   # Px, Py, Pz, E, X, Y, Z  (type excluded — not kinematic)
    EDGE_FEAT_DIM: int = 8  # dr(3) + dp(3) + |dr|(1) + |dp|(1)

    def __init__(
        self,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        k_neighbors: int = 8,
        embed_dim: int = 16,
        dropout: float = 0.1,
        w_r: float = 1.0,
        w_p: float = 1.0,
    ) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        self.k_neighbors = k_neighbors
        self.embed_dim   = embed_dim
        self.w_r = w_r
        self.w_p = w_p

        # 1. Input encoder: raw kinematics → node embeddings.
        #    Two-layer MLP; the first linear can learn linear combinations that
        #    approximate Lorentz boosts / invariant projections.
        self.input_encoder = nn.Sequential(
            nn.LayerNorm(self.INPUT_DIM),
            nn.Linear(self.INPUT_DIM, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 3. Edge encoder: projected once, reused across all GAT layers.
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(self.EDGE_FEAT_DIM),
            nn.Linear(self.EDGE_FEAT_DIM, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 4. GATv2Conv layers with residual + LayerNorm.
        head_dim = hidden_dim // n_heads
        self.gat_layers = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=head_dim,
                heads=n_heads,
                concat=True,
                edge_dim=hidden_dim,
                dropout=dropout,
                add_self_loops=False,
            )
            for _ in range(n_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])

        # 5. Output heads.
        self.coord_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.beta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    # ── Graph construction ────────────────────────────────────────────────────

    @torch.no_grad()
    def _build_graph(
        self,
        x: torch.Tensor,           # (B, N, 8)
        mask: torch.Tensor | None, # (B, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build directed k-NN graph from CM-boosted pairwise distances.

        Returns:
            adj_mask   : (B, N, N) bool
            edge_feats : (B, N, N, EDGE_FEAT_DIM)
        """
        B, N, _ = x.shape
        p, E, r = x[..., 0:3], x[..., 3], x[..., 4:7]

        dr, dp  = pairwise_cm_features(p, E, r)
        dr_norm = dr.norm(dim=-1)
        dp_norm = dp.norm(dim=-1)
        dist    = ((self.w_r * dr_norm) ** 2 + (self.w_p * dp_norm) ** 2).sqrt()

        if mask is not None:
            pad = ~mask
            dist = dist.masked_fill(pad.unsqueeze(2), float('inf'))
            dist = dist.masked_fill(pad.unsqueeze(1), float('inf'))

        eye  = torch.eye(N, dtype=torch.bool, device=x.device).unsqueeze(0)
        dist = dist.masked_fill(eye, float('inf'))

        k       = min(self.k_neighbors, N - 1)
        knn_idx = dist.topk(k, dim=2, largest=False).indices   # (B, N, k)

        adj_mask = torch.zeros(B, N, N, dtype=torch.bool, device=x.device)
        adj_mask.scatter_(2, knn_idx, True)
        if mask is not None:
            adj_mask &= mask.unsqueeze(2)

        edge_feats = torch.cat(
            [dr, dp, dr_norm.unsqueeze(-1), dp_norm.unsqueeze(-1)], dim=-1
        )  # (B, N, N, 8)

        return adj_mask, edge_feats

    @staticmethod
    def _to_pyg_sparse(
        edge_feats: torch.Tensor,  # (B, N, N, edge_dim)
        adj_mask:   torch.Tensor,  # (B, N, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert dense edge tensors to PyG sparse (edge_index, edge_attr)."""
        B, N   = adj_mask.shape[:2]
        offsets = torch.arange(B, device=adj_mask.device) * N

        b_idx, src_idx, dst_idx = adj_mask.nonzero(as_tuple=True)
        edge_index = torch.stack([src_idx + offsets[b_idx],
                                  dst_idx + offsets[b_idx]], dim=0)
        edge_attr  = edge_feats[b_idx, src_idx, dst_idx]

        return edge_index, edge_attr

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,                   # (B, N, 8) or (N, 8)
        mask: torch.Tensor | None = None,  # (B, N) or (N,)  True = real nucleon
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            beta  : (B, N) or (N,)          ∈ [0, 1]
            coords: (B, N, embed_dim) or (N, embed_dim)

        Padding positions are zeroed out in both outputs.
        """
        unbatched = x.dim() == 2
        if unbatched:
            x    = x.unsqueeze(0)
            mask = mask.unsqueeze(0) if mask is not None else None

        B, N, _ = x.shape

        # 1. Encode raw kinematics → node embeddings
        h = self.input_encoder(x[..., :self.INPUT_DIM])  # (B, N, hidden_dim)

        # 2+3. Build graph and encode edge features
        adj_mask, edge_feats_raw = self._build_graph(x, mask)
        edge_feats = self.edge_encoder(edge_feats_raw)       # (B, N, N, hidden_dim)

        # Convert to PyG sparse format
        edge_index, edge_attr = self._to_pyg_sparse(edge_feats, adj_mask)
        h_flat = h.reshape(B * N, -1)

        # 4. GATv2Conv message passing
        for gat, norm in zip(self.gat_layers, self.layer_norms):
            h_flat = norm(h_flat + gat(h_flat, edge_index, edge_attr))

        h = h_flat.view(B, N, -1)

        if mask is not None:
            h = h * mask.float().unsqueeze(-1)

        # 5. Output heads
        coords = self.coord_head(h)           # (B, N, embed_dim)
        beta   = self.beta_head(h).squeeze(-1) # (B, N)

        if unbatched:
            coords = coords.squeeze(0)
            beta   = beta.squeeze(0)
        return beta, coords
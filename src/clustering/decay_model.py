from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecayModel(nn.Module):
    """
    Model receives set of nucleons bounded to a smaller cluster.

    Data:
        Nucleons: torch.Tensor (B, |C|, 8) or (|C|, 8),
        each nucleon described by (Px, Py, Pz, E, X, Y, Z, type).

    Model returns per-nucleon class logits for two classes:
        0 — nucleus member
        1 — noise

    Architecture:
        1. Input projection — LayerNorm + Linear → hidden_dim
        2. Transformer encoder — nucleons attend to each other, building global context
        3. Per-nucleon classifier — Linear → 2 logits
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        temp: float = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.temp = temp

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # pre-norm: more stable training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 2)
        )

    @torch.no_grad()
    def _center_cluster(
        self,
        x: torch.Tensor,                   # (B, N, 8)
        mask: torch.Tensor | None = None,  # (B, N)  True = real nucleon
    ) -> torch.Tensor:
        """
        Lorentz-boost all nucleons to the cluster CM frame, then subtract the
        spatial centroid from positions.  The ``type`` column (index 7) is left
        unchanged.  Padding tokens (mask=False) are excluded from both the CM
        and centroid computations.  γ = 1/√(1−β²) is computed in float64 on
        CPU to avoid cancellation when β ≈ 1; the transformation itself runs
        in float32 (MPS-safe).

        The boost is computed as:
          β⃗ = Σp / ΣE  (summed over real nucleons only)
          for each nucleon:
            p∥ = p · β̂,  p⊥ = p − p∥ β̂
            p' = p⊥ + γ(p∥ − β E) β̂
            E' = γ(E − β p∥)
            r∥ = r · β̂,  r⊥ = r − r∥ β̂
            r' = r⊥ + γ r∥ β̂        (evaluated at t = 0)
        When β ≈ 0 the formula reduces to the identity via β̂ → 0⃗, γ → 1.
        """
        p = x[..., 0:3]   # (B, N, 3)
        E = x[..., 3]     # (B, N)
        r = x[..., 4:7]   # (B, N, 3)

        # ── CM frame velocity ─────────────────────────────────────────────────
        if mask is not None:
            mf    = mask.float()                                          # (B, N)
            E_tot = (E * mf).sum(dim=-1).clamp(min=1e-8)                 # (B,)
            p_tot = (p * mf.unsqueeze(-1)).sum(dim=-2)                   # (B, 3)
        else:
            E_tot = E.sum(dim=-1).clamp(min=1e-8)                        # (B,)
            p_tot = p.sum(dim=-2)                                         # (B, 3)

        beta_vec = p_tot / E_tot.unsqueeze(-1)                           # (B, 3) f32

        # TODO: Consider rewriting math with logarithms to avoid copying data redundantly

        # γ = 1/√(1−β²) suffers catastrophic cancellation when β≈1 in f32.
        # Move the scalar computation to CPU in f64, then cast back to f32.
        beta_sq_f64 = (beta_vec.cpu().double() ** 2).sum(dim=-1).clamp(max=1.0 - 1e-8)
        gamma = (1.0 - beta_sq_f64).rsqrt().float().to(x.device)         # (B,)
        beta_sq = beta_sq_f64.float().to(x.device)                       # (B,)

        beta    = beta_sq.sqrt()                                         # (B,)
        # When beta≈0, beta_hat→0⃗ so p_par=r_par=0 and the boost is identity
        beta_hat = beta_vec / beta.unsqueeze(-1).clamp(min=1e-10)        # (B, 3)

        # ── Lorentz boost ─────────────────────────────────────────────────────
        g  = gamma.unsqueeze(-1)        # (B, 1)   for broadcasting over N
        b  = beta.unsqueeze(-1)         # (B, 1)
        bh = beta_hat.unsqueeze(-2)     # (B, 1, 3)

        p_par = (p * bh).sum(dim=-1)    # (B, N)  parallel component of p
        r_par = (r * bh).sum(dim=-1)    # (B, N)  parallel component of r

        p_new = (p - p_par.unsqueeze(-1) * bh) + (g * (p_par - b * E)).unsqueeze(-1) * bh  # (B, N, 3)
        E_new = g * (E - b * p_par)                                                          # (B, N)
        r_new = (r - r_par.unsqueeze(-1) * bh) + (g * r_par).unsqueeze(-1) * bh            # (B, N, 3)

        # ── Spatial centroid ──────────────────────────────────────────────────
        if mask is not None:
            mf3    = mask.float().unsqueeze(-1)                              # (B, N, 1)
            n_real = mf3.sum(dim=-2).clamp(min=1.0)                         # (B, 1)
            r_mean = (r_new * mf3).sum(dim=-2) / n_real                     # (B, 3)
        else:
            r_mean = r_new.mean(dim=-2)                                      # (B, 3)
        r_new = r_new - r_mean.unsqueeze(-2)

        # ── Reassemble ────────────────────────────────────────────────────────
        out = x.clone()
        out[..., 0:3] = p_new
        out[..., 3]   = E_new
        out[..., 4:7] = r_new
        # out[..., 7] (type) left unchanged

        return out

    def forward(
        self,
        x: torch.Tensor,                    # (B, N, 8) or (N, 8)
        mask: torch.Tensor | None = None,   # (B, N) or (N,)  True = real nucleon
    ) -> torch.Tensor:
        """
        :return: logits (B, N, 2) or (N, 2)
        """
        unbatched = x.dim() == 2
        if unbatched:
            x = x.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        x = self._center_cluster(x, mask)

        h = self.input_proj(x)   # (B, N, D)

        # TransformerEncoderLayer expects src_key_padding_mask where True = IGNORE
        padding_mask = ~mask if mask is not None else None
        h = self.transformer(h, src_key_padding_mask=padding_mask)  # (B, N, D)

        logits = self.classifier(h)   # (B, N, 2)

        if unbatched:
            logits = logits.squeeze(0)
        return logits / self.temp

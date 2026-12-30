"""
Gate B Failure Monitors (`src/monitors.py`):
  1. OutputImageStatsMonitor: Strong lightweight MLP baseline over detector output
     confidence/entropy/energy + image statistics (Auditing Latent-Space Monitors style).
  2. AnchorSetRowRoPEMonitor: Candidate <1M-parameter set-attention monitor with
     1D geometric Row-RoPE across longitudinal rows + cross-lane slot attention
     (explicitly a lightweight set-attention monitor, NOT an LLM; gated by Gate B:
     retained ONLY if Delta AUPR >= 0.05 with paired video-bootstrap 95% CI > 0).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OutputImageStatsMonitor(nn.Module):
    """Strong simple MLP baseline over detector output uncertainty + image statistics."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns failure risk logit of shape [B]."""
        return self.net(x).squeeze(-1)


def apply_1d_rope(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply 1D Rotary Position Embedding along longitudinal row coordinate `positions`.
    q, k: [B, H, L, D] (D even)
    positions: [L] float row indices (e.g. normalized y-anchor positions in [0, 1] scaled)
    """
    d = q.shape[-1]
    assert d % 2 == 0, "RoPE head dim must be even"
    half = d // 2
    inv_freq = 1.0 / (1000.0 ** (torch.arange(0, half, device=q.device, dtype=q.dtype) / half))
    angles = positions[:, None].to(device=q.device, dtype=q.dtype) * inv_freq[None, :]  # [L, D/2]
    cos = torch.cos(angles)[None, None, :, :]  # [1, 1, L, D/2]
    sin = torch.sin(angles)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class RowRoPEAttentionBlock(nn.Module):
    """Pre-norm Multi-Head Self-Attention with 1D longitudinal Row-RoPE."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, row_pos: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        b, l, d = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).view(b, l, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_1d_rope(q, k, row_pos)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        attn = attn.transpose(1, 2).contiguous().view(b, l, d)
        x = x + self.drop(self.proj(attn))
        x = x + self.ffn(self.norm2(x))
        return x


class AnchorSetRowRoPEMonitor(nn.Module):
    """
    Lightweight (<1M params) Anchor-Set Transformer with 1D Row-RoPE.

    Input adapters:
      - `row_tokens`: [B, R, S, F_row] per-row, per-lane-slot summary features
        (e.g. for UFLDv2: R=18 downsampled longitudinal row bins, S=4 lane slots,
        containing existence prob, loc entropy, loc peak prob, loc expected x,
        loc variance, logit energy).
      - `global_feats`: [B, F_global] (image stats + global frame summary).
    Captures longitudinal continuity breaks (Row-RoPE across R rows) and
    inter-lane geometric conflict / zero-lane absence (attention across S lane slots).
    """

    def __init__(
        self,
        row_feat_dim: int,
        global_feat_dim: int,
        num_rows: int = 18,
        num_slots: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_rows = num_rows
        self.num_slots = num_slots
        self.row_proj = nn.Linear(row_feat_dim, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, 1, num_slots, d_model) * 0.02)
        self.global_proj = nn.Sequential(
            nn.LayerNorm(global_feat_dim),
            nn.Linear(global_feat_dim, d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [RowRoPEAttentionBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        # Pre-register longitudinal row position coordinates (CLS/global token at pos 0)
        row_coords = torch.linspace(1.0, float(num_rows), num_rows).repeat_interleave(num_slots)
        self.register_buffer("token_row_pos", torch.cat([torch.zeros(1), row_coords], dim=0))

    def forward(self, row_tokens: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        # row_tokens: [B, R, S, F_row]
        b, r, s, _ = row_tokens.shape
        tok = self.row_proj(row_tokens) + self.slot_emb  # [B, R, S, D]
        tok = tok.view(b, r * s, -1)
        g_tok = self.global_proj(global_feats).unsqueeze(1)  # [B, 1, D]
        x = torch.cat([g_tok, tok], dim=1)  # [B, 1 + R*S, D]

        for blk in self.blocks:
            x = blk(x, self.token_row_pos)

        cls_out = x[:, 0, :]
        pool_out = x[:, 1:, :].mean(dim=1)
        return self.head(torch.cat([cls_out, pool_out], dim=-1)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class DeepSetsLaneMonitor(nn.Module):
    """
    LanePerf-style permutation-invariant DeepSets monitor over the 4 lane slots
    combined with global image degradation statistics (baseline for Gate B/Phase B).
    Takes `row_tokens`: [B, R, S, F_row] (summarizes each slot across R rows -> [B, S, 2*F_row]),
    applies shared phi MLP -> mean+max pool across S slots -> concatenates global_feats -> rho MLP.
    """

    def __init__(
        self,
        row_feat_dim: int,
        global_feat_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        slot_in = row_feat_dim * 2  # mean + std across longitudinal rows per lane slot
        self.phi = nn.Sequential(
            nn.LayerNorm(slot_in),
            nn.Linear(slot_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + global_feat_dim),
            nn.Linear(hidden_dim * 2 + global_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, row_tokens: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        # row_tokens: [B, R, S, F]
        slot_mean = row_tokens.mean(dim=1)  # [B, S, F]
        slot_std = row_tokens.std(dim=1, unbiased=False)  # [B, S, F]
        slot_feat = torch.cat([slot_mean, slot_std], dim=-1)  # [B, S, 2F]
        h = self.phi(slot_feat)  # [B, S, H]
        h_pool = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)  # [B, 2H]
        return self.rho(torch.cat([h_pool, global_feats], dim=-1)).squeeze(-1)


class TemperatureScaler(nn.Module):
    """Post-hoc global 1-parameter Temperature + Bias calibration fit strictly on select_fit."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, raw_risk: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        p = raw_risk.clamp(eps, 1.0 - eps)
        logit = torch.log(p / (1.0 - p))
        return logit / self.log_temp.exp() + self.bias

    def fit_np(self, raw_risk: np.ndarray, y: np.ndarray, steps: int = 200) -> "TemperatureScaler":
        x = torch.from_numpy(raw_risk).float()
        t = torch.from_numpy(y).float()
        opt = torch.optim.LBFGS(self.parameters(), lr=0.1, max_iter=steps)
        bce = nn.BCEWithLogitsLoss()

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = bce(self.forward(x), t)
            loss.backward()
            return loss

        opt.step(closure)
        return self

    @torch.no_grad()
    def predict_proba_np(self, raw_risk: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(raw_risk).float()
        return torch.sigmoid(self.forward(x)).numpy()

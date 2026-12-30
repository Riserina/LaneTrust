"""
Fast Image-Statistics Feature Extractor & Measurable Partitioner `g(x)` (`src/image_stats.py`).

Used for:
  1. Baseline Output + Image-Stats Failure Monitor (Gate B).
  2. Label-free measurable degradation partitioner `g(x) in {0, ..., G-1}`
     fit strictly on `select_fit` (frozen thresholds before `D_cal` / `D_test_in`).
  3. 64-bit perceptual dHash for near-duplicate filtering within recordings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_STAT_KEYS: Tuple[str, ...] = (
    "lum_mean",
    "lum_std",
    "dark_ratio",
    "glare_ratio",
    "contrast_p90_p10",
    "edge_h_mean",
    "edge_v_mean",
    "strong_edge_ratio",
    "near_edge_mean",
)


def compute_image_stats_np(img_rgb_u8: np.ndarray) -> Dict[str, float]:
    """
    Compute lightweight, label-free road-scene degradation statistics from an RGB uint8 image.
    Focuses on the lower road region (bottom 60% of frame, matching UFLDv2 crop_ratio=0.6).
    Pure NumPy (zero heavy CV dependencies required; <0.5 ms per resized frame).
    """
    h, w, _ = img_rgb_u8.shape
    road = img_rgb_u8[int(h * 0.40) :, :, :].astype(np.float32) / 255.0
    # Rec.709 luminance
    lum = 0.2126 * road[:, :, 0] + 0.7152 * road[:, :, 1] + 0.0722 * road[:, :, 2]

    lum_mean = float(np.mean(lum))
    lum_std = float(np.std(lum))
    dark_ratio = float(np.mean(lum < 0.12))
    glare_ratio = float(np.mean(lum > 0.92))
    p10, p90 = np.percentile(lum, [10.0, 90.0])
    contrast_p90_p10 = float(p90 - p10)

    # Lightweight Sobel-like horizontal & vertical gradient magnitude (lane edges are mostly horizontal grad)
    gx = np.abs(lum[:, 2:] - lum[:, :-2])
    gy = np.abs(lum[2:, :] - lum[:-2, :])
    edge_h_mean = float(np.mean(gx))
    edge_v_mean = float(np.mean(gy))
    strong_edge_ratio = float(np.mean(gx > 0.12))

    # Near-field bottom strip (bottom 30% of full frame)
    near_lum = lum[lum.shape[0] // 2 :, :]
    near_gx = np.abs(near_lum[:, 2:] - near_lum[:, :-2])
    near_edge_mean = float(np.mean(near_gx))

    return {
        "lum_mean": lum_mean,
        "lum_std": lum_std,
        "dark_ratio": dark_ratio,
        "glare_ratio": glare_ratio,
        "contrast_p90_p10": contrast_p90_p10,
        "edge_h_mean": edge_h_mean,
        "edge_v_mean": edge_v_mean,
        "strong_edge_ratio": strong_edge_ratio,
        "near_edge_mean": near_edge_mean,
    }


@torch.no_grad()
def compute_image_stats_tensor(
    img_rgb_bchw: torch.Tensor,
    target_hw: Tuple[int, int] | None = (148, 410),
) -> torch.Tensor:
    """
    Single-source-of-truth GPU/PyTorch implementation matching `compute_image_stats_np`
    verbatim (Rec.709 luminance, bottom-60% ROI `int(h*0.40):`, linear percentiles,
    horizontal/vertical central diffs `|x[:,2:]-x[:,:-2]|`, `gx > 0.12`, bottom-half near edge).

    Args:
        img_rgb_bchw: Float tensor in [0, 1] (or uint8 in [0, 255]) of shape [B, 3, H, W], RGB order.
        target_hw: If not None and spatial size != target_hw, area-downsamples to (148, 410)
            matching `cv2.resize(..., (410, 148), cv2.INTER_AREA)`.
    Returns:
        Tensor of shape [B, 9] in exact `IMAGE_STAT_KEYS` order.
    """
    x = img_rgb_bchw.float()
    if img_rgb_bchw.dtype == torch.uint8:
        x = x / 255.0
    if target_hw is not None and (x.shape[2] != target_hw[0] or x.shape[3] != target_hw[1]):
        x = F.interpolate(x, size=target_hw, mode="area")

    h = x.shape[2]
    road = x[:, :, int(h * 0.40) :, :]
    lum = 0.2126 * road[:, 0] + 0.7152 * road[:, 1] + 0.0722 * road[:, 2]  # [B, H_roi, W]
    flat = lum.reshape(lum.shape[0], -1)

    lum_mean = flat.mean(dim=1)
    lum_std = flat.std(dim=1, unbiased=False)
    dark_ratio = (flat < 0.12).float().mean(dim=1)
    glare_ratio = (flat > 0.92).float().mean(dim=1)
    q = torch.quantile(
        flat,
        torch.tensor([0.10, 0.90], device=flat.device, dtype=flat.dtype),
        dim=1,
        interpolation="linear",
    )
    contrast_p90_p10 = q[1] - q[0]

    gx = (lum[:, :, 2:] - lum[:, :, :-2]).abs()
    gy = (lum[:, 2:, :] - lum[:, :-2, :]).abs()
    edge_h_mean = gx.mean(dim=(1, 2))
    edge_v_mean = gy.mean(dim=(1, 2))
    strong_edge_ratio = (gx > 0.12).float().mean(dim=(1, 2))

    near_lum = lum[:, lum.shape[1] // 2 :, :]
    near_gx = (near_lum[:, :, 2:] - near_lum[:, :, :-2]).abs()
    near_edge_mean = near_gx.mean(dim=(1, 2))

    return torch.stack(
        [
            lum_mean,
            lum_std,
            dark_ratio,
            glare_ratio,
            contrast_p90_p10,
            edge_h_mean,
            edge_v_mean,
            strong_edge_ratio,
            near_edge_mean,
        ],
        dim=1,
    )


def compute_dhash64(img_rgb_u8: np.ndarray) -> int:
    """Compute 64-bit difference hash (dHash) using fast block averaging (pure NumPy)."""
    gray = (
        0.2126 * img_rgb_u8[:, :, 0]
        + 0.7152 * img_rgb_u8[:, :, 1]
        + 0.0722 * img_rgb_u8[:, :, 2]
    )
    h, w = gray.shape
    ys = np.linspace(0, h, 9, dtype=int)
    xs = np.linspace(0, w, 10, dtype=int)
    small = np.zeros((8, 9), dtype=np.float32)
    for r in range(8):
        for c in range(9):
            small[r, c] = np.mean(gray[ys[r] : ys[r + 1], xs[c] : xs[c + 1]])
    diff = (small[:, 1:] > small[:, :-1]).flatten()
    val = 0
    for bit in diff:
        val = (val << 1) | int(bit)
    return val


def hamming_distance_64(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


@dataclass
class ImageStatsPartitioner:
    """
    Frozen measurable partitioner g(X_v) in {0, 1, 2} (G = 3) fit strictly on `select_fit`:
      - Group 0 (`low_light`): video mean luminance <= lum_q33 (night / dark tunnel)
      - Group 1 (`degraded_day`): daytime video with low near-field lane edge OR high glare/shadow contrast
      - Group 2 (`clear_day`): daytime video with clean contrast and strong near-field lane edges
    Operates on pre-registered video-level aggregated image statistics so group
    membership is strictly measurable at the video/clip unit level.
    """

    lum_thresh: float = 0.25
    edge_thresh: float = 0.03
    glare_thresh: float = 0.05

    def fit(self, video_stats: Sequence[Dict[str, float]]) -> "ImageStatsPartitioner":
        lums = np.array([s["lum_mean"] for s in video_stats], dtype=np.float64)
        # Split bottom ~1/3 luminance as low_light (approx night/dusk share in CULane)
        self.lum_thresh = float(np.quantile(lums, 0.33))
        day_stats = [s for s in video_stats if s["lum_mean"] > self.lum_thresh]
        if day_stats:
            day_edges = np.array([s["near_edge_mean"] for s in day_stats], dtype=np.float64)
            day_glare = np.array([s["glare_ratio"] for s in day_stats], dtype=np.float64)
            # Split remaining daytime clips ~50/50 into degraded_day vs clear_day
            self.edge_thresh = float(np.quantile(day_edges, 0.40))
            self.glare_thresh = float(np.quantile(day_glare, 0.80))
        return self

    def predict_one(self, vid_stat: Dict[str, float]) -> int:
        if vid_stat["lum_mean"] <= self.lum_thresh:
            return 0  # low_light
        if vid_stat["near_edge_mean"] <= self.edge_thresh or vid_stat["glare_ratio"] >= self.glare_thresh:
            return 1  # degraded_day (worn/no-line, glare, heavy shadow)
        return 2  # clear_day

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "G": 3,
                    "group_names": ["low_light", "degraded_day", "clear_day"],
                    "lum_thresh": self.lum_thresh,
                    "edge_thresh": self.edge_thresh,
                    "glare_thresh": self.glare_thresh,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "ImageStatsPartitioner":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            lum_thresh=float(d["lum_thresh"]),
            edge_thresh=float(d["edge_thresh"]),
            glare_thresh=float(d["glare_thresh"]),
        )

"""
Heterogeneous 2D Lane Detector #2: Pure-PyTorch Dense FPN Segmentation + Existence Head
(`SegLane-R34`, SCNN/RESA paradigm) (`src/seglane_detector.py`).

Architecturally distinct from row-anchor ordinal classification (`UFLDv2-R18`):
  - Backbone: ResNet-34 (vs ResNet-18)
  - Formulation: 5-class dense pixel-wise FPN semantic segmentation (`bg + 4 lane slots`)
    at 1/4 resolution (`72 x 200` from `288 x 800` input) + 4-slot existence classification head
  - Decoding: SCNN/RESA-style row-wise probability peak & local centroid extraction
  - Zero fragile C++/mmcv/mmdet dependencies (100% pure PyTorch + torchvision; runs identically
    on Colab L4/A100 Linux and local Windows RTX 4060).
  - Observable Feature Adapter: maps segmentation + existence logits cleanly to the EXACT
    same 14 `DETECTOR_STAT_KEYS` interface used by LaneTrust monitors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.ufldv2_extractor import CULANE_H, CULANE_W, DETECTOR_STAT_KEYS, IMAGENET_MEAN, IMAGENET_STD

SEG_IN_H = 288
SEG_IN_W = 800
SEG_OUT_H = 72   # SEG_IN_H // 4
SEG_OUT_W = 200  # SEG_IN_W // 4
SEG_CROP_Y_TOP = 240  # Standard SCNN/RESA CULane crop: keep y in [240, 590) -> 350 rows -> resize to 288x800
NUM_SLOTS = 4


class SegLaneRes34FPN(nn.Module):
    """ResNet-34 + FPN dense 5-class lane segmentation + 4-slot existence head."""

    def __init__(self, pretrained_backbone: bool = False, fpn_dim: int = 128) -> None:
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        bb = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1 = bb.layer1  # 64,  1/4 (72x200)
        self.layer2 = bb.layer2  # 128, 1/8 (36x100)
        self.layer3 = bb.layer3  # 256, 1/16 (18x50)
        self.layer4 = bb.layer4  # 512, 1/32 (9x25)

        self.lat4 = nn.Conv2d(512, fpn_dim, 1)
        self.lat3 = nn.Conv2d(256, fpn_dim, 1)
        self.lat2 = nn.Conv2d(128, fpn_dim, 1)
        self.lat1 = nn.Conv2d(64, fpn_dim, 1)

        self.smooth = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.ReLU(inplace=True),
        )
        self.seg_head = nn.Conv2d(fpn_dim, NUM_SLOTS + 1, 1)  # 5 classes: bg + 4 slots

        # Existence head from semantic probability map + high-level C5 context (SCNN-style)
        self.exist_head = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, NUM_SLOTS),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s = self.stem(x)
        c1 = self.layer1(s)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)

        seg_logits = self.seg_head(self.smooth(p1))  # [B, 5, 72, 200]
        exist_logits = self.exist_head(c4)           # [B, 4]
        return {"seg_logits": seg_logits, "exist_logits": exist_logits}


def build_seglane_res34(weights_path: Path | None = None, device: str = "cuda") -> SegLaneRes34FPN:
    net = SegLaneRes34FPN(pretrained_backbone=(weights_path is None))
    if weights_path is not None:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        cleaned = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        net.load_state_dict(cleaned, strict=True)
    net.to(device).eval()
    return net


def preprocess_seglane_rgb_np(img_rgb_u8: np.ndarray) -> torch.Tensor:
    """Crop y in [240, 590) -> resize to (800, 288) -> float [3, 288, 800] in [0, 1]."""
    crop = img_rgb_u8[SEG_CROP_Y_TOP:, :, :]
    res = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(res).permute(2, 0, 1).float().div_(255.0)


def decode_seglane_single(
    seg_logits: torch.Tensor,
    exist_logits: torch.Tensor,
    exist_thresh: float = 0.5,
    prob_thresh: float = 0.30,
    img_w: int = CULANE_W,
    img_h: int = CULANE_H,
) -> List[np.ndarray]:
    """
    Decode [5, 72, 200] segmentation logits + [4] existence logits into CULane polylines.
    Samples 36 rows across the cropped road region [240, 590) using peak + local-3 centroid.
    """
    probs = F.softmax(seg_logits.float(), dim=0)  # [5, 72, 200]
    ex_p = torch.sigmoid(exist_logits.float())    # [4]

    h_out, w_out = probs.shape[1], probs.shape[2]
    crop_h = img_h - SEG_CROP_Y_TOP  # 350
    lanes: List[np.ndarray] = []

    for slot in range(NUM_SLOTS):
        if float(ex_p[slot].item()) < exist_thresh:
            continue
        pmap = probs[slot + 1]  # [72, 200]
        pts = []
        for r in range(0, h_out, 2):
            row_p = pmap[r]
            max_p, max_idx = row_p.max(dim=0)
            if float(max_p.item()) >= prob_thresh:
                c = int(max_idx.item())
                lo = max(0, c - 2)
                hi = min(w_out - 1, c + 2)
                w_slice = row_p[lo : hi + 1]
                idx = torch.arange(lo, hi + 1, dtype=torch.float32)
                x_norm = float((w_slice * idx).sum().item() / max(1e-8, w_slice.sum().item()))
                x_px = (x_norm + 0.5) / float(w_out) * img_w
                y_px = SEG_CROP_Y_TOP + (r + 0.5) / float(h_out) * crop_h
                pts.append((x_px, y_px))
        if len(pts) >= 2:
            lanes.append(np.asarray(pts, dtype=np.float64))
    return lanes


@torch.no_grad()
def extract_seglane_uncertainty_tensor(
    pred: Dict[str, torch.Tensor],
    exist_thresh: float = 0.5,
    prob_thresh: float = 0.30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Cross-architecture observable feature adapter mapping SegLane-R34 dense segmentation outputs
    onto the EXACT 14 `DETECTOR_STAT_KEYS` + [B, 18, 4, 8] longitudinal token interface!
    """
    seg_logits = pred["seg_logits"].float()      # [B, 5, 72, 200]
    exist_logits = pred["exist_logits"].float()  # [B, 4]
    b, _, h_out, w_out = seg_logits.shape
    eps = 1e-8

    seg_probs = F.softmax(seg_logits, dim=1)     # [B, 5, 72, 200]
    lane_probs = seg_probs[:, 1:, :, :]          # [B, 4, 72, 200]
    # Per-row conditional horizontal localization distribution for each lane slot
    row_sum = lane_probs.sum(dim=-1, keepdim=True).clamp_min(eps)  # [B, 4, 72, 1]
    p_x_given_row = lane_probs / row_sum                           # [B, 4, 72, 200]

    # Row-wise peak prob, horizontal localization entropy, and spatial variance
    p_row_peak = lane_probs.max(dim=-1).values                     # [B, 4, 72]
    h_loc = -(p_x_given_row * (p_x_given_row + eps).log()).sum(dim=-1)  # [B, 4, 72]
    grid_x = torch.linspace(0.0, 1.0, w_out, device=seg_logits.device).view(1, 1, 1, w_out)
    exp_x = (p_x_given_row * grid_x).sum(dim=-1)                   # [B, 4, 72]
    var_x = (p_x_given_row * (grid_x - exp_x.unsqueeze(-1)) ** 2).sum(dim=-1)  # [B, 4, 72]

    # Logit energy along horizontal axis per slot/row
    lane_logits = seg_logits[:, 1:, :, :]
    energy_loc = -torch.logsumexp(lane_logits, dim=-1)             # [B, 4, 72]

    # Global existence probabilities & binary entropy broadcast to [B, 4, 72]
    # Use eps_ex=1e-6 (in float32, 1.0 - 1e-8 == 1.0 -> 0*log(0)=NaN; true entropy at p=1 is 0.0)
    p_ex = torch.sigmoid(exist_logits).clamp(1e-6, 1.0 - 1e-6)     # [B, 4]
    h_ex = -(p_ex * p_ex.log() + (1.0 - p_ex) * (1.0 - p_ex).log())  # [B, 4]
    energy_ex = -torch.logaddexp(torch.zeros_like(exist_logits), exist_logits)  # [B, 4]

    # Transpose to [B, 72, 4] matching UFLDv2 tensor layout
    p_peak_r = p_row_peak.permute(0, 2, 1)    # [B, 72, 4]
    h_loc_r = h_loc.permute(0, 2, 1)          # [B, 72, 4]
    exp_x_r = exp_x.permute(0, 2, 1)
    var_x_r = var_x.permute(0, 2, 1)
    energy_r = energy_loc.permute(0, 2, 1)
    p_yes_r = p_ex.unsqueeze(1).expand(b, h_out, NUM_SLOTS)
    h_ex_r = h_ex.unsqueeze(1).expand(b, h_out, NUM_SLOTS)
    en_ex_r = energy_ex.unsqueeze(1).expand(b, h_out, NUM_SLOTS)

    # Ego slots [1, 2], near-field bottom half rows [36..71]
    ego_yes = p_yes_r[:, :, 1:3]
    ego_h_ex = h_ex_r[:, :, 1:3]
    ego_h_loc = h_loc_r[:, :, 1:3]
    ego_peak = p_peak_r[:, :, 1:3]
    ego_energy = energy_r[:, :, 1:3]
    near_ego_h_loc = ego_h_loc[:, 36:, :]
    near_ego_peak = ego_peak[:, 36:, :]  # near-field existence/detection support

    # Active lane counts matching decode_seglane_single
    has_pts = ((p_row_peak[:, :, ::2] >= prob_thresh).sum(dim=-1) >= 2).float()  # [B, 4]
    active_slot = ((p_ex >= exist_thresh).float() * has_pts)                     # [B, 4]
    n_active_ego = active_slot[:, 1:3].sum(dim=1)
    n_active_total = active_slot.sum(dim=1)

    vanilla_conf = (ego_peak * ego_yes).mean(dim=(1, 2))
    vanilla_max_conf = ego_peak.amax(dim=(1, 2))

    stats_t = torch.stack(
        [
            vanilla_conf,
            vanilla_max_conf,
            1.0 - vanilla_conf,
            ego_yes.mean(dim=(1, 2)),
            p_ex[:, 1:3].amin(dim=1),
            ego_h_ex.mean(dim=(1, 2)),
            ego_h_loc.mean(dim=(1, 2)),
            ego_energy.mean(dim=(1, 2)),
            near_ego_h_loc.mean(dim=(1, 2)),
            near_ego_peak.mean(dim=(1, 2)),
            var_x_r[:, :, 1:3].mean(dim=(1, 2)),
            n_active_ego,
            n_active_total,
            (n_active_total == 0).float(),
        ],
        dim=1,
    )

    raw_tok = torch.stack(
        [
            p_yes_r,
            h_ex_r,
            p_peak_r,
            h_loc_r / float(np.log(w_out)),
            exp_x_r,
            var_x_r.sqrt(),
            energy_r,
            en_ex_r,
        ],
        dim=-1,
    )  # [B, 72, 4, 8]
    tok_18 = raw_tok.view(b, 18, 4, 4, 8).mean(dim=2)  # [B, 18, 4, 8]
    return stats_t, tok_18


@torch.no_grad()
def extract_seglane_uncertainty_and_tokens(pred: Dict[str, torch.Tensor]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    stats_t, tok_18 = extract_seglane_uncertainty_tensor(pred)
    stats_np = stats_t.cpu().numpy()
    scalars = {k: stats_np[:, i] for i, k in enumerate(DETECTOR_STAT_KEYS)}
    return scalars, tok_18.cpu().numpy()

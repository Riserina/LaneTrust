"""
Standalone Windows & Linux UFLDv2-R18 Inference, Decoding & Uncertainty Extractor
(`src/ufldv2_extractor.py`).

Avoids NVIDIA DALI dependency (`data/dali_data.py`) so it runs cleanly on both
Windows RTX 4060 (8 GB) and Google Colab Linux GPUs, while matching official
`UFLDv2` `configs/culane_res18.py` preprocessing and `pred2coords` decoding verbatim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CULANE_W = 1640
CULANE_H = 590
TRAIN_W = 1600
TRAIN_H = 320
CROP_RATIO = 0.6
NUM_ROW = 72
NUM_COL = 81
NUM_CELL_ROW = 200
NUM_CELL_COL = 100
NUM_LANES = 4

ROW_ANCHOR = np.linspace(0.42, 1.0, NUM_ROW, dtype=np.float64)
COL_ANCHOR = np.linspace(0.0, 1.0, NUM_COL, dtype=np.float64)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class _ResNetBackbone(nn.Module):
    """Exact key-compatible match to UFLDv2 `model.backbone.resnet('18')`."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        self.conv1 = m.conv1
        self.bn1 = m.bn1
        self.relu = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x2 = self.layer2(x)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x2, x3, x4


class UFLDv2CulaneRes18(nn.Module):
    """Exact state-dict-compatible match to UFLDv2 `parsingNet` for CULane ResNet-18."""

    def __init__(self, pretrained_backbone: bool = False, fc_norm: bool = True) -> None:
        super().__init__()
        self.num_grid_row = NUM_CELL_ROW
        self.num_cls_row = NUM_ROW
        self.num_grid_col = NUM_CELL_COL
        self.num_cls_col = NUM_COL
        self.num_lane_on_row = NUM_LANES
        self.num_lane_on_col = NUM_LANES

        self.dim1 = self.num_grid_row * self.num_cls_row * self.num_lane_on_row
        self.dim2 = self.num_grid_col * self.num_cls_col * self.num_lane_on_col
        self.dim3 = 2 * self.num_cls_row * self.num_lane_on_row
        self.dim4 = 2 * self.num_cls_col * self.num_lane_on_col
        self.total_dim = self.dim1 + self.dim2 + self.dim3 + self.dim4
        self.input_dim = (TRAIN_H // 32) * (TRAIN_W // 32) * 8

        self.model = _ResNetBackbone(pretrained=pretrained_backbone)
        self.cls = nn.Sequential(
            nn.LayerNorm(self.input_dim) if fc_norm else nn.Identity(),
            nn.Linear(self.input_dim, 2048),
            nn.ReLU(),
            nn.Linear(2048, self.total_dim),
        )
        self.pool = nn.Conv2d(512, 8, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, _, fea = self.model(x)
        fea = self.pool(fea).view(-1, self.input_dim)
        out = self.cls(fea)
        return {
            "loc_row": out[:, : self.dim1].view(-1, self.num_grid_row, self.num_cls_row, self.num_lane_on_row),
            "loc_col": out[:, self.dim1 : self.dim1 + self.dim2].view(
                -1, self.num_grid_col, self.num_cls_col, self.num_lane_on_col
            ),
            "exist_row": out[:, self.dim1 + self.dim2 : self.dim1 + self.dim2 + self.dim3].view(
                -1, 2, self.num_cls_row, self.num_lane_on_row
            ),
            "exist_col": out[:, -self.dim4 :].view(-1, 2, self.num_cls_col, self.num_lane_on_col),
        }


def build_ufldv2_res18(weights_path: Path | None = None, device: str = "cuda") -> UFLDv2CulaneRes18:
    net = UFLDv2CulaneRes18(pretrained_backbone=(weights_path is None), fc_norm=True)
    if weights_path is not None:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        cleaned = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        net.load_state_dict(cleaned, strict=True)
    net.to(device).eval()
    return net


def preprocess_culane_rgb_batch(imgs_rgb_u8: List[np.ndarray], device: str = "cuda") -> torch.Tensor:
    """
    Matches official UFLDv2 CULane test preprocessing:
      Resize to (int(320 / 0.6) = 533, 1600), crop bottom 320 rows, normalize with ImageNet stats.
    """
    full_h = int(TRAIN_H / CROP_RATIO)  # 533
    batch = []
    for img in imgs_rgb_u8:
        t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        t = F.interpolate(t, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)
        t = t[:, :, -TRAIN_H:, :]  # bottom crop matching LaneTestDataset
        batch.append(t)
    x = torch.cat(batch, dim=0).to(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (x - mean) / std


def decode_ufldv2_single(
    loc_row: torch.Tensor,
    exist_row: torch.Tensor,
    loc_col: torch.Tensor,
    exist_col: torch.Tensor,
    local_width: int = 1,
    img_w: int = CULANE_W,
    img_h: int = CULANE_H,
) -> List[np.ndarray]:
    """
    Exact match to UFLDv2 `pred2coords` / `generate_lines_local` + `generate_lines_col_local`.
    Inputs are single-sample tensors on CPU:
      loc_row: [200, 72, 4], exist_row: [2, 72, 4],
      loc_col: [100, 81, 4], exist_col: [2, 81, 4].
    """
    num_grid_row, num_cls_row, _ = loc_row.shape
    num_grid_col, num_cls_col, _ = loc_col.shape

    max_idx_row = loc_row.argmax(0)
    valid_row = exist_row.argmax(0)
    max_idx_col = loc_col.argmax(0)
    valid_col = exist_col.argmax(0)

    lanes: List[np.ndarray] = []

    # Ego lanes: row-anchor slots [1, 2]
    for lane_i in (1, 2):
        if int(valid_row[:, lane_i].sum().item()) > num_cls_row / 2:
            pts = []
            for k in range(num_cls_row):
                if valid_row[k, lane_i]:
                    c = int(max_idx_row[k, lane_i].item())
                    lo = max(0, c - local_width)
                    hi = min(num_grid_row - 1, c + local_width)
                    idx = torch.arange(lo, hi + 1, dtype=torch.float32)
                    x_val = (loc_row[lo : hi + 1, k, lane_i].softmax(0) * idx).sum().item() + 0.5
                    x_px = x_val / (num_grid_row - 1) * img_w
                    y_px = float(ROW_ANCHOR[k] * img_h)
                    pts.append((x_px, y_px))
            if len(pts) >= 2:
                lanes.append(np.asarray(pts, dtype=np.float64))

    # Outer lanes: col-anchor slots [0, 3]
    for lane_i in (0, 3):
        if int(valid_col[:, lane_i].sum().item()) > num_cls_col / 4:
            pts = []
            for k in range(num_cls_col):
                if valid_col[k, lane_i]:
                    c = int(max_idx_col[k, lane_i].item())
                    lo = max(0, c - local_width)
                    hi = min(num_grid_col - 1, c + local_width)
                    idx = torch.arange(lo, hi + 1, dtype=torch.float32)
                    y_val = (loc_col[lo : hi + 1, k, lane_i].softmax(0) * idx).sum().item() + 0.5
                    x_px = float(COL_ANCHOR[k] * img_w)
                    y_px = y_val / (num_grid_col - 1) * img_h
                    pts.append((x_px, y_px))
            if len(pts) >= 2:
                lanes.append(np.asarray(pts, dtype=np.float64))

    return lanes


DETECTOR_STAT_KEYS: Tuple[str, ...] = (
    "vanilla_conf",
    "vanilla_max_conf",
    "vanilla_risk",
    "ego_yes_mean",
    "ego_yes_min_lane",
    "ego_h_ex_mean",
    "ego_h_loc_mean",
    "ego_energy_mean",
    "near_ego_h_loc_mean",
    "near_ego_yes_mean",
    "ego_var_x_mean",
    "n_active_ego",
    "n_active_total",
    "zero_lane_flag",
)


@torch.no_grad()
def extract_detector_stats_and_tokens_tensor(
    pred: Dict[str, torch.Tensor],
    return_tokens: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """
    Single-source-of-truth pure-GPU extractor for the 14 detector uncertainty features
    (in exact `DETECTOR_STAT_KEYS` order) and optional [B, 18, 4, 8] Row-RoPE tokens.
    Zero host-device synchronization; shared verbatim by training, offline eval, and online inference.
    """
    loc_row = pred["loc_row"].float()      # [B, 200, 72, 4]
    exist_row = pred["exist_row"].float()  # [B, 2, 72, 4]
    exist_col = pred["exist_col"].float()  # [B, 2, 81, 4]

    b = loc_row.shape[0]
    eps = 1e-8

    p_ex_row = exist_row.softmax(dim=1)  # [B, 2, 72, 4]
    p_yes_row = p_ex_row[:, 1]           # [B, 72, 4]
    h_ex_row = -(p_ex_row * (p_ex_row + eps).log()).sum(dim=1)  # [B, 72, 4]

    p_loc_row = loc_row.softmax(dim=1)   # [B, 200, 72, 4]
    p_loc_peak = p_loc_row.max(dim=1).values  # [B, 72, 4]
    h_loc_row = -(p_loc_row * (p_loc_row + eps).log()).sum(dim=1)  # [B, 72, 4]
    energy_loc_row = -torch.logsumexp(loc_row, dim=1)  # [B, 72, 4]

    grid = torch.linspace(0.0, 1.0, loc_row.shape[1], device=loc_row.device).view(1, -1, 1, 1)
    exp_x = (p_loc_row * grid).sum(dim=1)  # [B, 72, 4]
    var_x = (p_loc_row * (grid - exp_x.unsqueeze(1)) ** 2).sum(dim=1)  # [B, 72, 4]

    ego_yes = p_yes_row[:, :, 1:3]            # [B, 72, 2]
    ego_h_ex = h_ex_row[:, :, 1:3]
    ego_h_loc = h_loc_row[:, :, 1:3]
    ego_peak = p_loc_peak[:, :, 1:3]
    ego_energy = energy_loc_row[:, :, 1:3]
    near_ego_h_loc = ego_h_loc[:, 36:, :]
    near_ego_yes = ego_yes[:, 36:, :]

    active_row = ((exist_row.argmax(dim=1)[:, :, 1:3].sum(dim=1)) > (NUM_ROW / 2)).float()
    active_col = ((exist_col.argmax(dim=1)[:, :, [0, 3]].sum(dim=1)) > (NUM_COL / 4)).float()
    n_active_ego = active_row.sum(dim=1)
    n_active_total = n_active_ego + active_col.sum(dim=1)

    vanilla_conf = (ego_peak * ego_yes).mean(dim=(1, 2))
    vanilla_max_conf = ego_peak.amax(dim=(1, 2))

    stats_t = torch.stack(
        [
            vanilla_conf,
            vanilla_max_conf,
            1.0 - vanilla_conf,
            ego_yes.mean(dim=(1, 2)),
            ego_yes.mean(dim=1).amin(dim=1),
            ego_h_ex.mean(dim=(1, 2)),
            ego_h_loc.mean(dim=(1, 2)),
            ego_energy.mean(dim=(1, 2)),
            near_ego_h_loc.mean(dim=(1, 2)),
            near_ego_yes.mean(dim=(1, 2)),
            var_x[:, :, 1:3].mean(dim=(1, 2)),
            n_active_ego,
            n_active_total,
            (n_active_total == 0).float(),
        ],
        dim=1,
    )

    if not return_tokens:
        return stats_t, None

    energy_ex_row = -torch.logsumexp(exist_row, dim=1)
    raw_tok = torch.stack(
        [
            p_yes_row,
            h_ex_row,
            p_loc_peak,
            h_loc_row / float(np.log(NUM_CELL_ROW)),
            exp_x,
            var_x.sqrt(),
            energy_loc_row,
            energy_ex_row,
        ],
        dim=-1,
    )  # [B, 72, 4, 8]
    tok_18 = raw_tok.view(b, 18, 4, 4, 8).mean(dim=2)  # [B, 18, 4, 8]
    return stats_t, tok_18


@torch.no_grad()
def extract_uncertainty_and_tokens(pred: Dict[str, torch.Tensor]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Extract Gate B uncertainty scalar features AND [B, R=18, S=4, F=8] Anchor-Set tokens
    from raw UFLDv2 logits (`loc_row`, `exist_row`, `loc_col`, `exist_col`).
    Delegates directly to `extract_detector_stats_and_tokens_tensor` (single source of truth).
    """
    stats_t, tok_18 = extract_detector_stats_and_tokens_tensor(pred, return_tokens=True)
    stats_np = stats_t.cpu().numpy()
    scalars = {k: stats_np[:, idx] for idx, k in enumerate(DETECTOR_STAT_KEYS)}
    return scalars, tok_18.cpu().numpy()

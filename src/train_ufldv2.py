"""
DALI-Free Native PyTorch Trainer for UFLDv2-R18 (`src/train_ufldv2.py`).

Trains `UFLDv2CulaneRes18` strictly on session-disjoint subsets of `D_train`
(supports K-fold OOF training on `D_train` AND full `D_train` training with 3 seeds).
Uses exact UFLDv2 losses (`SoftmaxFocalLoss(gamma=2, soft_loss=True)`, `CrossEntropyLoss`,
`MeanLoss(w=0.05)`) with FP16 AMP + gradient accumulation (fits easily in RTX 4060 8 GB).
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ufldv2_extractor import (
    COL_ANCHOR,
    CROP_RATIO,
    CULANE_H,
    CULANE_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CELL_COL,
    NUM_CELL_ROW,
    NUM_COL,
    NUM_LANES,
    NUM_ROW,
    ROW_ANCHOR,
    TRAIN_H,
    TRAIN_W,
    UFLDv2CulaneRes18,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _soft_nll(log_prob: torch.Tensor, target: torch.Tensor, ignore_index: int = -1) -> torch.Tensor:
    c = log_prob.shape[1]
    invalid = target == ignore_index
    valid_count = (~invalid).sum().clamp(min=1)

    t = target.clone()
    t[invalid] = c
    t_l = target - 1
    t_r = target + 1
    t_l[invalid | (t_l == -1)] = c
    t_r[invalid | (t_r == c)] = c

    s_l = target.clone()
    s_r = target.clone()
    s_l[target != 0] = c
    s_r[target != c - 1] = c

    def _oh(idx: torch.Tensor) -> torch.Tensor:
        return F.one_hot(idx, num_classes=c + 1)[..., :-1].permute(0, 3, 1, 2).float()

    fusion = 0.9 * _oh(t) + 0.05 * _oh(t_l) + 0.05 * _oh(t_r) + 0.05 * _oh(s_l) + 0.05 * _oh(s_r)
    return -(fusion * log_prob).sum() / valid_count


class SoftmaxFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, ignore_lb: int = -1) -> None:
        super().__init__()
        self.gamma = gamma
        self.ignore_lb = ignore_lb

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        focal_log_probs = torch.pow(1.0 - probs, self.gamma) * log_probs
        return _soft_nll(focal_log_probs, labels, ignore_index=self.ignore_lb)


class MeanLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.SmoothL1Loss(reduction="none")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = logits.shape[1]
        grid = torch.arange(c, device=logits.device, dtype=logits.dtype).view(1, c, 1, 1)
        exp_pos = (logits.softmax(dim=1) * grid).sum(dim=1)
        valid = labels != -1
        if not torch.any(valid):
            return logits.sum() * 0.0
        return self.l1(exp_pos, labels.float())[valid].mean()


def _extend_lane_row_x(xs: np.ndarray, ys_anchor: np.ndarray) -> np.ndarray:
    """Linearly extend valid lane x-coordinates down to bottom of image (matches UFLDv2 `_extend`)."""
    out = xs.copy()
    valid = np.where(out >= 0)[0]
    if len(valid) >= 2:
        # Extend downward past last valid row if lane ends above image bottom
        last = valid[-1]
        prev = valid[-2]
        if last < len(out) - 1:
            slope = (out[last] - out[prev]) / max(1e-6, ys_anchor[last] - ys_anchor[prev])
            for k in range(last + 1, len(out)):
                ext_x = out[last] + slope * (ys_anchor[k] - ys_anchor[last])
                if 0.0 <= ext_x <= CULANE_W:
                    out[k] = ext_x
                else:
                    break
    return out


def encode_lanes_to_ufldv2_targets(
    lanes_4slots: List[Optional[np.ndarray]],
    row_y_px: np.ndarray,
    col_x_px: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert 4-slot lane polylines in native (1640, 590) coordinates into
    UFLDv2 `labels_row` [72, 4] and `labels_col` [81, 4] (int64, -1 = absent).
    """
    labels_row = np.full((NUM_ROW, NUM_LANES), -1, dtype=np.int64)
    labels_col = np.full((NUM_COL, NUM_LANES), -1, dtype=np.int64)

    for slot in range(NUM_LANES):
        pts = lanes_4slots[slot]
        if pts is None or len(pts) < 2:
            continue
        # Sort by y ascending for row-anchor interpolation
        order_y = np.argsort(pts[:, 1])
        py = pts[order_y]
        yu, inv_y = np.unique(py[:, 1], return_inverse=True)
        if len(yu) >= 2:
            xu = np.bincount(inv_y, weights=py[:, 0]) / np.bincount(inv_y)
            xs_row = np.full(NUM_ROW, -1.0, dtype=np.float64)
            in_y = (row_y_px >= yu[0]) & (row_y_px <= yu[-1])
            xs_row[in_y] = np.interp(row_y_px[in_y], yu, xu)
            xs_row = _extend_lane_row_x(xs_row, row_y_px)
            ok = (xs_row >= 0.0) & (xs_row <= CULANE_W)
            q_row = np.floor(xs_row[ok] / CULANE_W * (NUM_CELL_ROW - 1)).astype(np.int64)
            q_row = np.clip(q_row, 0, NUM_CELL_ROW - 1)
            labels_row[ok, slot] = q_row

        # Sort by x ascending for col-anchor interpolation
        order_x = np.argsort(pts[:, 0])
        px = pts[order_x]
        xu2, inv_x = np.unique(px[:, 0], return_inverse=True)
        if len(xu2) >= 2:
            yu2 = np.bincount(inv_x, weights=px[:, 1]) / np.bincount(inv_x)
            ys_col = np.full(NUM_COL, -1.0, dtype=np.float64)
            in_x = (col_x_px >= xu2[0]) & (col_x_px <= xu2[-1])
            ys_col[in_x] = np.interp(col_x_px[in_x], xu2, yu2)
            ok_c = (ys_col >= 0.0) & (ys_col <= CULANE_H)
            q_col = np.floor(ys_col[ok_c] / CULANE_H * (NUM_CELL_COL - 1)).astype(np.int64)
            q_col = np.clip(q_col, 0, NUM_CELL_COL - 1)
            labels_col[ok_c, slot] = q_col

    return labels_row, labels_col


def build_or_load_lane_cache(
    culane_root: Path,
    rel_paths: List[str],
    flag_map: Dict[str, List[int]],
    cache_path: Path,
) -> Dict[str, List[Optional[np.ndarray]]]:
    if cache_path.exists():
        with cache_path.open("rb") as f:
            cached = pickle.load(f)
        if all(r in cached for r in rel_paths[:20]) and len(cached) >= len(rel_paths):
            return cached
    cache: Dict[str, List[Optional[np.ndarray]]] = {}
    for rel in tqdm(rel_paths, desc="Caching GT polylines"):
        lpath = culane_root / (rel[:-4] + ".lines.txt")
        raw_lanes: List[np.ndarray] = []
        if lpath.exists():
            for ln in lpath.read_text(encoding="utf-8").splitlines():
                vals = [float(v) for v in ln.strip().split()]
                if len(vals) >= 4:
                    raw_lanes.append(np.asarray(vals, dtype=np.float32).reshape(-1, 2))
        flags = flag_map.get(rel)
        slots: List[Optional[np.ndarray]] = [None, None, None, None]
        if flags is not None and sum(flags) == len(raw_lanes):
            idx = 0
            for s, fl in enumerate(flags):
                if fl == 1:
                    slots[s] = raw_lanes[idx]
                    idx += 1
        cache[rel] = slots
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    return cache


class CULaneTrainDataset(Dataset):
    def __init__(
        self,
        culane_root: Path,
        rel_paths: List[str],
        flag_map: Dict[str, List[int]],
        lane_cache: Optional[Dict[str, List[Optional[np.ndarray]]]] = None,
        augment: bool = True,
    ) -> None:
        self.culane_root = culane_root
        self.rel_paths = rel_paths
        self.flag_map = flag_map
        self.lane_cache = lane_cache
        self.augment = augment
        self.full_h = int(TRAIN_H / CROP_RATIO)  # 533
        self.row_y_px = ROW_ANCHOR * CULANE_H
        self.col_x_px = COL_ANCHOR * CULANE_W

    def __len__(self) -> int:
        return len(self.rel_paths)

    def _load_4slot_lanes(self, rel: str) -> List[Optional[np.ndarray]]:
        if self.lane_cache is not None and rel in self.lane_cache:
            return self.lane_cache[rel]
        lpath = self.culane_root / (rel[:-4] + ".lines.txt")
        raw_lanes: List[np.ndarray] = []
        if lpath.exists():
            for ln in lpath.read_text(encoding="utf-8").splitlines():
                vals = [float(v) for v in ln.strip().split()]
                if len(vals) >= 4:
                    raw_lanes.append(np.asarray(vals, dtype=np.float64).reshape(-1, 2))
        flags = self.flag_map.get(rel)
        slots: List[Optional[np.ndarray]] = [None, None, None, None]
        if flags is not None and sum(flags) == len(raw_lanes):
            idx = 0
            for s, f in enumerate(flags):
                if f == 1:
                    slots[s] = raw_lanes[idx]
                    idx += 1
        return slots

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rel = self.rel_paths[idx]
        img_bgr = cv2.imread(str(self.culane_root / rel))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing image: {self.culane_root / rel}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        slots = self._load_4slot_lanes(rel)

        # Lane-preserving geometric affine augmentation (rotation +-6 deg, shift +-5% x / +-4% y)
        if self.augment:
            angle = random.uniform(-6.0, 6.0)
            dx = random.uniform(-0.05 * CULANE_W, 0.05 * CULANE_W)
            dy = random.uniform(-0.04 * CULANE_H, 0.04 * CULANE_H)
            m = cv2.getRotationMatrix2D((CULANE_W * 0.5, CULANE_H * 0.5), angle, 1.0)
            m[0, 2] += dx
            m[1, 2] += dy
            img_rgb = cv2.warpAffine(img_rgb, m, (CULANE_W, CULANE_H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            new_slots: List[Optional[np.ndarray]] = []
            for pts in slots:
                if pts is None:
                    new_slots.append(None)
                else:
                    ones = np.ones((len(pts), 1), dtype=np.float64)
                    pts_h = np.hstack([pts, ones])
                    t_pts = pts_h @ m.T
                    new_slots.append(t_pts)
            slots = new_slots

            # Mild photometric jitter (brightness/contrast)
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15.0, 15.0)
                img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        labels_row, labels_col = encode_lanes_to_ufldv2_targets(slots, self.row_y_px, self.col_x_px)
        resized = cv2.resize(img_rgb, (TRAIN_W, self.full_h), interpolation=cv2.INTER_LINEAR)
        cropped = resized[-TRAIN_H:, :, :]
        img_t = torch.from_numpy(cropped).permute(2, 0, 1).float().div_(255.0)
        return img_t, torch.from_numpy(labels_row), torch.from_numpy(labels_col)


def make_driver_stratified_kfold_splits(
    meta_jsonl: Path,
    k_folds: int,
    fold_idx: int,
) -> Tuple[List[str], List[str]]:
    """
    Driver-stratified, block/session-disjoint K-fold partition of D_train_dedup.
    Every fold receives balanced frames from ALL 3 drivers (driver_23, driver_161, driver_182)
    so no OOF fold is starved of nighttime or daytime data.
    Oversized single sessions (> 60 clips, specifically drv23_0516_s000 with 151 clips)
    are split into `k_folds` contiguous chronological blocks so each fold sees 2/3 of the
    long drive while remaining clip-disjoint with minimal boundary adjacency.
    """
    rows = [json.loads(ln) for ln in meta_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Build atomic temporal units per driver
    by_sess_clips: Dict[str, List[str]] = {}
    sess_driver: Dict[str, str] = {}
    clip_counts: Dict[str, int] = {}
    for r in rows:
        s = r["session_id"]
        c = r["clip_id"]
        sess_driver[s] = r["driver"]
        clip_counts[c] = clip_counts.get(c, 0) + 1
        by_sess_clips.setdefault(s, [])

    sess_clip_sets: Dict[str, set] = {}
    for r in rows:
        sess_clip_sets.setdefault(r["session_id"], set()).add(r["clip_id"])

    # Assign each clip to a block unit (session itself, or K chronological thirds if > 60 clips)
    clip_to_unit: Dict[str, Tuple[str, str]] = {}  # clip_id -> (driver, unit_id)
    for sess, cset in sorted(sess_clip_sets.items()):
        drv = sess_driver[sess]
        sorted_clips = sorted(cset)
        if len(sorted_clips) > 60 and k_folds > 1:
            chunks = np.array_split(sorted_clips, k_folds)
            for b_i, chunk in enumerate(chunks):
                uid = f"{sess}_blk{b_i}"
                for c in chunk:
                    clip_to_unit[str(c)] = (drv, uid)
        else:
            for c in sorted_clips:
                clip_to_unit[str(c)] = (drv, sess)

    # Count frames per (driver, unit) and greedily balance within each driver across K folds
    drv_unit_counts: Dict[str, Dict[str, int]] = {}
    for c, cnt in clip_counts.items():
        drv, uid = clip_to_unit[c]
        drv_unit_counts.setdefault(drv, {})
        drv_unit_counts[drv][uid] = drv_unit_counts[drv].get(uid, 0) + cnt

    unit_to_fold: Dict[str, int] = {}
    for drv, ucounts in sorted(drv_unit_counts.items()):
        fold_sizes = [0] * k_folds
        for uid, cnt in sorted(ucounts.items(), key=lambda x: (-x[1], x[0])):
            best_f = int(np.argmin(fold_sizes))
            unit_to_fold[uid] = best_f
            fold_sizes[best_f] += cnt

    tr_paths = [r["rel_path"] for r in rows if unit_to_fold[clip_to_unit[r["clip_id"]][1]] != fold_idx]
    va_paths = [r["rel_path"] for r in rows if unit_to_fold[clip_to_unit[r["clip_id"]][1]] == fold_idx]
    return tr_paths, va_paths


def make_strict_session_kfold_splits(
    meta_jsonl: Path,
    k_folds: int,
    fold_idx: int,
) -> Tuple[List[str], List[str]]:
    """
    STRICTLY session-disjoint K-fold partition of D_train_dedup (closes R0-1).
    Every continuous driving session (gap >= 5 min) is treated as an indivisible atomic unit:
    ZERO sessions are ever split across folds, guaranteeing zero temporal boundary adjacency
    and zero cross-fold near-duplicate leakage.
    Sessions are greedily balanced across K folds within each driver so all 3 drivers
    appear in both train and held-out sets of every fold.
    """
    rows = [json.loads(ln) for ln in meta_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    drv_sess_counts: Dict[str, Dict[str, int]] = {}
    for r in rows:
        drv = r["driver"]
        sess = r["session_id"]
        drv_sess_counts.setdefault(drv, {})
        drv_sess_counts[drv][sess] = drv_sess_counts[drv].get(sess, 0) + 1

    # Assign entire sessions (never split!) greedily across K folds within each driver
    # Stagger starting fold across drivers so the 3 largest sessions land in different folds
    sess_to_fold: Dict[str, int] = {}
    drv_order = sorted(drv_sess_counts.keys())
    global_fold_frames = [0] * k_folds
    for drv_idx, drv in enumerate(drv_order):
        scounts = drv_sess_counts[drv]
        drv_fold_frames = [0] * k_folds
        # Sort sessions largest-first; break ties by smallest global fold size
        for sess, cnt in sorted(scounts.items(), key=lambda x: (-x[1], x[0])):
            best_f = min(
                range(k_folds),
                key=lambda f: (drv_fold_frames[f], global_fold_frames[f], (f - drv_idx) % k_folds),
            )
            sess_to_fold[sess] = best_f
            drv_fold_frames[best_f] += cnt
            global_fold_frames[best_f] += cnt

    tr_paths = [r["rel_path"] for r in rows if sess_to_fold[r["session_id"]] != fold_idx]
    va_paths = [r["rel_path"] for r in rows if sess_to_fold[r["session_id"]] == fold_idx]

    # Hard invariant: zero session overlap between train and val
    tr_sess = {r["session_id"] for r in rows if sess_to_fold[r["session_id"]] != fold_idx}
    va_sess = {r["session_id"] for r in rows if sess_to_fold[r["session_id"]] == fold_idx}
    assert len(tr_sess & va_sess) == 0, f"Session leakage detected: {tr_sess & va_sess}"
    return tr_paths, va_paths


def make_session_kfold_splits(
    meta_jsonl: Path,
    k_folds: int,
    fold_idx: int,
    strict_session: bool = True,
) -> Tuple[List[str], List[str]]:
    """Route to strict session-disjoint K-fold by default (legacy block split only if strict_session=False)."""
    if strict_session:
        return make_strict_session_kfold_splits(meta_jsonl, k_folds, fold_idx)
    return make_driver_stratified_kfold_splits(meta_jsonl, k_folds, fold_idx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UFLDv2-R18 on D_train or K-fold OOF")
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets" / "CULane")
    parser.add_argument("--train-meta", type=Path, default=PROJECT_ROOT / "eval" / "splits" / "culane_train_dedup_meta.jsonl")
    parser.add_argument("--k-folds", type=int, default=0, help="0 = full D_train; >1 = strict session-disjoint K-fold OOF")
    parser.add_argument("--fold", type=int, default=0, help="Held-out fold index (0 .. k-folds-1)")
    parser.add_argument("--legacy-block-split", action="store_true", help="Legacy Phase-B block split (NOT recommended; use strict session OOF)")
    parser.add_argument("--list-file", type=Path, default=None, help="Optional raw list file (e.g. full non-dedup culane_train.txt for dedup-off ablation)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None, help="Optional custom polyline cache .pkl path")
    parser.add_argument("--skip-if-done", action="store_true", help="Skip cleanly if out-dir/model_final.pth exists")
    args = parser.parse_args()

    if args.skip_if_done and (args.out_dir / "model_final.pth").exists():
        print(f"[SKIP] {args.out_dir / 'model_final.pth'} already exists.")
        return

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load exact 4-slot exist_flags for train+val
    flag_map: Dict[str, List[int]] = {}
    for fn in ("train_gt.txt", "val_gt.txt"):
        p = args.culane_root / "list" / fn
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 6:
                    flag_map[parts[0].lstrip("/")] = [int(x) for x in parts[2:6]]

    if args.list_file is not None:
        all_train_paths = [ln.strip().split()[0].lstrip("/") for ln in args.list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cache_path = args.cache_path if args.cache_path is not None else (args.culane_root / f"{args.list_file.stem}_lanes_cache.pkl")
    else:
        all_train_rows = [json.loads(ln) for ln in args.train_meta.read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_train_paths = [r["rel_path"] for r in all_train_rows]
        cache_path = args.cache_path if args.cache_path is not None else (args.culane_root / "d_train_dedup_lanes_cache.pkl")
    lane_cache = build_or_load_lane_cache(args.culane_root, all_train_paths, flag_map, cache_path)

    if args.k_folds > 1:
        strict = not args.legacy_block_split
        tr_paths, val_oof_paths = make_session_kfold_splits(args.train_meta, args.k_folds, args.fold, strict_session=strict)
        (args.out_dir / "oof_val_list.txt").write_text("\n".join("/" + p for p in val_oof_paths) + "\n", encoding="utf-8")
    else:
        tr_paths = all_train_paths
        val_oof_paths = []

    print(f"[Train UFLDv2-R18] train_frames={len(tr_paths)}, oof_val_frames={len(val_oof_paths)}, epochs={args.epochs}, bs={args.batch_size}x{args.grad_accum}", flush=True)

    def _worker_init(_wid: int) -> None:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)

    ds = CULaneTrainDataset(args.culane_root, tr_paths, flag_map, lane_cache=lane_cache, augment=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=_worker_init if args.num_workers > 0 else None,
    )

    net = UFLDv2CulaneRes18(pretrained_backbone=True, fc_norm=True).cuda()
    optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    total_steps = args.epochs * max(1, len(loader) // args.grad_accum)
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    focal_loss = SoftmaxFocalLoss(gamma=2.0, ignore_lb=-1)
    ce_loss = nn.CrossEntropyLoss()
    mean_loss = MeanLoss()
    scaler = torch.amp.GradScaler("cuda")

    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    history = []
    opt_step = 0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        net.train()
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"Epoch {ep}/{args.epochs}", disable=True)
        for b_idx, (imgs, lbl_row, lbl_col) in enumerate(pbar, start=1):
            x = (imgs.cuda(non_blocking=True) - mean) / std
            lr_t = lbl_row.cuda(non_blocking=True)
            lc_t = lbl_col.cuda(non_blocking=True)
            ex_r_t = (lr_t != -1).long()
            ex_c_t = (lc_t != -1).long()

            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x)
                loss = (
                    focal_loss(pred["loc_row"], lr_t)
                    + focal_loss(pred["loc_col"], lc_t)
                    + ce_loss(pred["exist_row"], ex_r_t)
                    + ce_loss(pred["exist_col"], ex_c_t)
                    + 0.05 * mean_loss(pred["loc_row"], lr_t)
                    + 0.05 * mean_loss(pred["loc_col"], lc_t)
                ) / args.grad_accum

            scaler.scale(loss).backward()
            if b_idx % args.grad_accum == 0 or b_idx == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1

            ep_loss += float(loss.item() * args.grad_accum)
            n_batches += 1
            if b_idx % 100 == 0 or b_idx == len(loader):
                print(f"  [Ep {ep:02d}/{args.epochs:02d}] step {b_idx:03d}/{len(loader)} | loss={ep_loss/n_batches:.4f} | elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)

        avg_loss = ep_loss / max(1, n_batches)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "lr": round(optimizer.param_groups[0]["lr"], 6)})
        print(f"  Epoch {ep:02d}/{args.epochs:02d} DONE | loss={avg_loss:.4f} | elapsed={(time.perf_counter()-t0)/60:.1f} min", flush=True)

        # Save checkpoint every 5 epochs + final
        if ep % 5 == 0 or ep == args.epochs:
            torch.save({"model": net.state_dict(), "epoch": ep, "seed": args.seed}, args.out_dir / f"model_ep{ep:02d}.pth")

    torch.save({"model": net.state_dict(), "epoch": args.epochs, "seed": args.seed}, args.out_dir / "model_final.pth")
    meta = {
        "seed": args.seed,
        "k_folds": args.k_folds,
        "fold": args.fold,
        "epochs": args.epochs,
        "train_frames": len(tr_paths),
        "oof_val_frames": len(val_oof_paths),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "history": history,
    }
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Training complete in {meta['elapsed_min']} min -> {args.out_dir / 'model_final.pth'}")


if __name__ == "__main__":
    main()

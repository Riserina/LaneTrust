"""
From-Scratch Trainer for Heterogeneous Detector #2 (`SegLane-R34`, Dense FPN Segmentation + Existence)
(`src/train_seglane.py`).

Trains strictly on `D_train_dedup` (34,019 frames) — either full or strictly session-disjoint K-fold OOF
(reusing `make_strict_session_kfold_splits` from `src/train_ufldv2.py` so ZERO sessions are ever split).
100% pure PyTorch + torchvision + OpenCV (zero mmcv/mmdet dependencies; fast on Colab L4/A100 & RTX 4060).
"""

from __future__ import annotations

import argparse
import json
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

from src.seglane_detector import (
    NUM_SLOTS,
    SEG_CROP_Y_TOP,
    SEG_IN_H,
    SEG_IN_W,
    SEG_OUT_H,
    SEG_OUT_W,
    SegLaneRes34FPN,
)
from src.train_ufldv2 import (
    build_or_load_lane_cache,
    make_strict_session_kfold_splits,
)
from src.ufldv2_extractor import CULANE_H, CULANE_W, IMAGENET_MEAN, IMAGENET_STD


def render_4slot_seg_mask(slots: List[Optional[np.ndarray]], stroke_w: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Render 4-slot CULane polylines into [72, 200] int64 class mask (0=bg, 1..4=slots) + [4] exist target."""
    # OpenCV cv2.polylines requires uint8/int32 (NOT int64)
    mask = np.zeros((SEG_OUT_H, SEG_OUT_W), dtype=np.uint8)
    exist = np.zeros(NUM_SLOTS, dtype=np.float32)
    sx = SEG_OUT_W / float(CULANE_W)
    sy = SEG_OUT_H / float(CULANE_H - SEG_CROP_Y_TOP)

    for s_idx, pts in enumerate(slots):
        if pts is None or len(pts) < 2:
            continue
        # Clip points into cropped road region [SEG_CROP_Y_TOP, CULANE_H)
        xs = pts[:, 0] * sx
        ys = (pts[:, 1] - SEG_CROP_Y_TOP) * sy
        valid = ys >= -2.0
        if np.sum(valid) < 2:
            continue
        poly = np.ascontiguousarray(np.stack([np.round(xs[valid]), np.round(ys[valid])], axis=1).astype(np.int32))
        cv2.polylines(mask, [poly], isClosed=False, color=int(s_idx + 1), thickness=stroke_w)
        exist[s_idx] = 1.0
    return mask.astype(np.int64), exist


class CULaneSegLaneDataset(Dataset):
    def __init__(
        self,
        culane_root: Path,
        rel_paths: List[str],
        lane_cache: Dict[str, List[Optional[np.ndarray]]],
        augment: bool = True,
    ) -> None:
        self.culane_root = culane_root
        self.rel_paths = rel_paths
        self.lane_cache = lane_cache
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rel_paths)

    def _load_4slot_lanes(self, rel: str) -> List[Optional[np.ndarray]]:
        return self.lane_cache.get(rel, [None, None, None, None])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rel = self.rel_paths[idx]
        bgr = cv2.imread(str(self.culane_root / rel))
        if bgr is None:
            raise FileNotFoundError(f"Missing image: {self.culane_root / rel}")
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        slots = self._load_4slot_lanes(rel)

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
                    new_slots.append(np.hstack([pts, ones]) @ m.T)
            slots = new_slots

            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15.0, 15.0)
                img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        mask, exist = render_4slot_seg_mask(slots, stroke_w=3)
        crop = img_rgb[SEG_CROP_Y_TOP:, :, :]
        resized = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        img_t = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)
        return img_t, torch.from_numpy(mask), torch.from_numpy(exist)


class SegLaneLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("ce_weights", torch.tensor([0.4, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target_mask: torch.Tensor,
        target_exist: torch.Tensor,
    ) -> torch.Tensor:
        seg_logits = pred["seg_logits"].float()
        exist_logits = pred["exist_logits"].float()

        loss_ce = F.cross_entropy(seg_logits, target_mask, weight=self.ce_weights)

        # Multi-class soft Dice over the 4 foreground lane channels (stabilizes thin lanes!)
        probs = F.softmax(seg_logits, dim=1)[:, 1:, :, :]  # [B, 4, H, W]
        onehot = F.one_hot(target_mask, num_classes=5).permute(0, 3, 1, 2).float()[:, 1:, :, :]
        inter = (probs * onehot).sum(dim=(0, 2, 3))
        denom = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3)) + 1.0
        loss_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()

        loss_ex = F.binary_cross_entropy_with_logits(exist_logits, target_exist)
        return loss_ce + 0.5 * loss_dice + 0.2 * loss_ex


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SegLane-R34 (Dense FPN Segmentation) on D_train_dedup")
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets" / "CULane")
    parser.add_argument("--train-meta", type=Path, default=PROJECT_ROOT / "eval" / "splits" / "culane_train_dedup_meta.jsonl")
    parser.add_argument("--k-folds", type=int, default=0, help="0 = full D_train_dedup; >1 = strict session-disjoint K-fold OOF")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--skip-if-done", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (args.out_dir / "model_final.pth").exists():
        print(f"[SKIP] {args.out_dir / 'model_final.pth'} already exists.")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    flag_map: Dict[str, List[int]] = {}
    for fn in ("train_gt.txt", "val_gt.txt"):
        p = args.culane_root / "list" / fn
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 6:
                    flag_map[parts[0].lstrip("/")] = [int(x) for x in parts[2:6]]

    all_rows = [json.loads(ln) for ln in args.train_meta.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_paths = [r["rel_path"] for r in all_rows]
    cache_path = args.cache_path if args.cache_path is not None else (args.culane_root / "d_train_dedup_lanes_cache.pkl")
    lane_cache = build_or_load_lane_cache(args.culane_root, all_paths, flag_map, cache_path)

    if args.k_folds > 1:
        tr_paths, va_paths = make_strict_session_kfold_splits(args.train_meta, args.k_folds, args.fold)
        (args.out_dir / "oof_val_list.txt").write_text("\n".join("/" + p for p in va_paths) + "\n", encoding="utf-8")
        print(f"[SegLane Strict Session OOF] Fold {args.fold}/{args.k_folds}: train={len(tr_paths)} | held-out={len(va_paths)}")
    else:
        tr_paths = all_paths
        va_paths = []
        print(f"[SegLane Full D_train_dedup] train={len(tr_paths)} frames")

    def _worker_init(_wid: int) -> None:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)

    ds = CULaneSegLaneDataset(args.culane_root, tr_paths, lane_cache, augment=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=_worker_init if args.num_workers > 0 else None,
    )

    net = SegLaneRes34FPN(pretrained_backbone=True).cuda()
    criterion = SegLaneLoss().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    t0 = time.perf_counter()
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        running = 0.0
        pbar = tqdm(loader, desc=f"SegLane Ep {epoch:02d}/{args.epochs:02d}", disable=True)
        for step_i, (imgs, masks, exists) in enumerate(pbar, start=1):
            x = (imgs.cuda(non_blocking=True) - mean) / std
            m_t = masks.cuda(non_blocking=True)
            e_t = exists.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x)
                loss = criterion(pred, m_t, e_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            if step_i % 200 == 0 or step_i == len(loader):
                print(f"  [SegLane Ep {epoch:02d}/{args.epochs:02d}] step {step_i:03d}/{len(loader)} | loss={running/step_i:.4f} | elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)

        scheduler.step()
        ep_loss = running / max(1, len(loader))
        history.append({"epoch": epoch, "train_loss": round(ep_loss, 4)})
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | loss={ep_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.5f} | elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)

    torch.save({"model": net.state_dict(), "arch": "seglane_res34_fpn", "seed": args.seed, "epochs": args.epochs}, args.out_dir / "model_final.pth")
    meta = {
        "arch": "seglane_res34_fpn",
        "k_folds": args.k_folds,
        "fold": args.fold,
        "strict_session_oof": bool(args.k_folds > 1),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "n_train_frames": len(tr_paths),
        "n_oof_val_frames": len(va_paths),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "history": history,
    }
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {args.out_dir / 'model_final.pth'} ({meta['elapsed_min']} min)")


if __name__ == "__main__":
    main()

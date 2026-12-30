"""
Gate A Evaluation & Feature/Uncertainty Extraction Runner for UFLDv2-R18
(`experiments/gate_a_eval_ufldv2.py`).

Runs UFLDv2-R18 on a specified CULane split (`test`, `select`, `select_fit`, `select_cal`, `select_val`, etc.),
computes locked `eval/metrics.py` metrics (LineIoU F1, 3-mode operational failure, AUROC/AUPR, AURC/E-AURC,
Selective F1@80/90%, Video-Level Cluster Bootstrap 95% CIs), and optionally caches per-frame scalar features,
image statistics, and [18, 4, 8] Row-RoPE tokens for downstream Gate B/C experiments.

Usage:
  python experiments/gate_a_eval_ufldv2.py --split test --weights weights/ufldv2_culane_res18.pth --run-id gate_a_ufldv2_official_test
  python experiments/gate_a_eval_ufldv2.py --split select --weights weights/ufldv2_culane_res18.pth --run-id gate_a_ufldv2_select --save-tokens
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.audit_culane import parse_culane_path
from eval.metrics import (
    DEFAULT_NEAR_Y_SAMPLES,
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_selective_metrics,
    evaluate_frame_failure,
    video_cluster_bootstrap_ci,
)
from src.image_stats import compute_dhash64, compute_image_stats_np
from src.ufldv2_extractor import (
    CROP_RATIO,
    CULANE_H,
    CULANE_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRAIN_H,
    TRAIN_W,
    build_ufldv2_res18,
    decode_ufldv2_single,
    extract_uncertainty_and_tokens,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_culane_gt_lanes(lines_path: Path) -> List[np.ndarray]:
    if not lines_path.exists():
        return []
    lanes: List[np.ndarray] = []
    for ln in lines_path.read_text(encoding="utf-8").splitlines():
        vals = [float(v) for v in ln.strip().split()]
        if len(vals) >= 4:
            lanes.append(np.asarray(vals, dtype=np.float64).reshape(-1, 2))
    return lanes


def load_exist_flag_map(culane_root: Path) -> Dict[str, List[int]]:
    flag_map: Dict[str, List[int]] = {}
    for fn in ("train_gt.txt", "val_gt.txt"):
        p = culane_root / "list" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 6:
                flag_map[parts[0].lstrip("/")] = [int(x) for x in parts[2:6]]
    return flag_map


def load_test_category_map(culane_root: Path) -> Dict[str, str]:
    cat_map: Dict[str, str] = {}
    split_dir = culane_root / "list" / "test_split"
    if not split_dir.exists():
        return cat_map
    for p in sorted(split_dir.glob("test*.txt")):
        cat = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
        for ln in p.read_text(encoding="utf-8").splitlines():
            rel = ln.strip().split()[0].lstrip("/") if ln.strip() else ""
            if rel:
                cat_map[rel] = cat
    return cat_map


class CULaneEvalDataset(Dataset):
    def __init__(self, culane_root: Path, rel_paths: List[str], compute_stats: bool = True) -> None:
        self.culane_root = culane_root
        self.rel_paths = rel_paths
        self.compute_stats = compute_stats
        self.full_h = int(TRAIN_H / CROP_RATIO)  # 533

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, np.ndarray, int]:
        rel = self.rel_paths[idx]
        img_bgr = cv2.imread(str(self.culane_root / rel))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing image: {self.culane_root / rel}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.compute_stats:
            small_rgb = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
            st_dict = compute_image_stats_np(small_rgb)
            st_vec = np.array(
                [
                    st_dict["lum_mean"],
                    st_dict["lum_std"],
                    st_dict["dark_ratio"],
                    st_dict["glare_ratio"],
                    st_dict["contrast_p90_p10"],
                    st_dict["edge_h_mean"],
                    st_dict["edge_v_mean"],
                    st_dict["strong_edge_ratio"],
                    st_dict["near_edge_mean"],
                ],
                dtype=np.float32,
            )
            dhash_hex = f"{compute_dhash64(small_rgb):016x}"
        else:
            st_vec = np.zeros(9, dtype=np.float32)
            dhash_hex = "0000000000000000"

        resized = cv2.resize(img_rgb, (TRAIN_W, self.full_h), interpolation=cv2.INTER_LINEAR)
        cropped = resized[-TRAIN_H:, :, :]
        t = torch.from_numpy(cropped).permute(2, 0, 1).float().div_(255.0)
        return t, rel, st_vec, dhash_hex


IMAGE_STAT_COLS = [
    "lum_mean",
    "lum_std",
    "dark_ratio",
    "glare_ratio",
    "contrast_p90_p10",
    "edge_h_mean",
    "edge_v_mean",
    "strong_edge_ratio",
    "near_edge_mean",
]


def resolve_split_list(culane_root: Path, split: str) -> Tuple[List[str], str]:
    if split == "test":
        p = culane_root / "list" / "test.txt"
    elif split == "official_val":
        p = culane_root / "list" / "val.txt"
    else:
        p = PROJECT_ROOT / "eval" / "splits" / f"culane_{split}.txt"
    text = p.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    rels = [ln.strip().split()[0].lstrip("/") for ln in text.splitlines() if ln.strip()]
    return rels, sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets" / "CULane")
    parser.add_argument("--split", type=str, required=True, help="test | official_val | train | select | select_fit | select_cal | select_val | cal | test_in | custom")
    parser.add_argument("--list-file", type=Path, default=None, help="Optional custom list file when --split custom")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "weights" / "ufldv2_culane_res18.pth")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = all frames; >0 = uniform subsample for fast smoke check")
    parser.add_argument("--save-tokens", action="store_true", help="Save [N, 18, 4, 8] float16 Row-RoPE tokens")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "experiments" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.list_file is not None:
        text = args.list_file.read_text(encoding="utf-8")
        split_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        rel_paths = [ln.strip().split()[0].lstrip("/") for ln in text.splitlines() if ln.strip()]
    else:
        rel_paths, split_sha = resolve_split_list(args.culane_root, args.split)
    if args.max_frames > 0 and len(rel_paths) > args.max_frames:
        idx = np.linspace(0, len(rel_paths) - 1, args.max_frames, dtype=int)
        rel_paths = [rel_paths[i] for i in idx]

    width_stats = json.loads((PROJECT_ROOT / "eval" / "splits" / "d_train_lane_width_stats.json").read_text(encoding="utf-8"))
    med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)

    flag_map = load_exist_flag_map(args.culane_root)
    cat_map = load_test_category_map(args.culane_root) if args.split == "test" else {}

    net = build_ufldv2_res18(args.weights, device="cuda")
    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    ds = CULaneEvalDataset(args.culane_root, rel_paths, compute_stats=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    rows: List[Dict[str, object]] = []
    tokens_list: List[np.ndarray] = []

    t_start = time.perf_counter()
    with torch.no_grad():
        for batch_imgs, batch_rels, batch_stats, batch_dhashes in tqdm(loader, desc=f"UFLDv2 [{args.split}]"):
            x = (batch_imgs.cuda(non_blocking=True) - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            scalars, tok18 = extract_uncertainty_and_tokens(pred)
            if args.save_tokens:
                tokens_list.append(tok18.astype(np.float16))

            loc_r_cpu = pred["loc_row"].float().cpu()
            ex_r_cpu = pred["exist_row"].float().cpu()
            loc_c_cpu = pred["loc_col"].float().cpu()
            ex_c_cpu = pred["exist_col"].float().cpu()

            bsz = len(batch_rels)
            stats_np = batch_stats.numpy()

            for i in range(bsz):
                rel = batch_rels[i]
                parsed = parse_culane_path(rel)
                clip_id = str(parsed["clip_id"]) if parsed else "unknown"
                gt_lanes = load_culane_gt_lanes(args.culane_root / (rel[:-4] + ".lines.txt"))
                pred_lanes = decode_ufldv2_single(
                    loc_r_cpu[i], ex_r_cpu[i], loc_c_cpu[i], ex_c_cpu[i], img_w=CULANE_W, img_h=CULANE_H
                )
                fr = evaluate_frame_failure(
                    pred_lanes,
                    gt_lanes,
                    exist_flags=flag_map.get(rel),
                    median_lane_width_by_row=med_w,
                    near_y_samples=DEFAULT_NEAR_Y_SAMPLES,
                )
                row: Dict[str, object] = {
                    "frame_id": rel,
                    "video_id": clip_id,
                    "split": args.split,
                    "category": cat_map.get(rel, "dev"),
                    "dhash64": str(batch_dhashes[i]),
                    "has_gt_ego": int(fr.has_gt_ego),
                    "y_miss": fr.y_miss,
                    "y_lat": fr.y_lat,
                    "y_fp": fr.y_fp,
                    "y_fail": fr.y_fail,
                    "crossroad_fp": fr.crossroad_fp,
                    "matched_ego_max_norm_err": fr.matched_ego_max_norm_err,
                    "tp": fr.tp,
                    "fp": fr.fp,
                    "fn": fr.fn,
                }
                for k, v in scalars.items():
                    row[k] = float(v[i])
                for c_idx, cname in enumerate(IMAGE_STAT_COLS):
                    row[cname] = float(stats_np[i, c_idx])
                rows.append(row)

    elapsed = time.perf_counter() - t_start
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "frame_predictions.parquet", index=False)
    if args.save_tokens and tokens_list:
        np.save(out_dir / "row_rope_tokens_fp16.npy", np.concatenate(tokens_list, axis=0))

    # Aggregate detection F1 (overall & per-category)
    tp_sum, fp_sum, fn_sum = float(df["tp"].sum()), float(df["fp"].sum()), float(df["fn"].sum())
    overall_f1 = 2.0 * tp_sum / max(1.0, 2.0 * tp_sum + fp_sum + fn_sum)

    per_cat_f1: Dict[str, Dict[str, float]] = {}
    if args.split == "test":
        for cat, grp in df.groupby("category"):
            c_tp, c_fp, c_fn = float(grp["tp"].sum()), float(grp["fp"].sum()), float(grp["fn"].sum())
            if cat == "cross":
                per_cat_f1[str(cat)] = {"n": int(len(grp)), "fp_count": int(c_fp)}
            else:
                f1_c = 2.0 * c_tp / max(1.0, 2.0 * c_tp + c_fp + c_fn)
                per_cat_f1[str(cat)] = {"n": int(len(grp)), "f1": round(100.0 * f1_c, 2)}

    # Failure detection metrics strictly on frames with GT ego lane (`has_gt_ego == 1`)
    ego_df = df[df["has_gt_ego"] == 1]
    y_fail = ego_df["y_fail"].to_numpy(dtype=np.int64)
    v_ids = ego_df["video_id"].to_numpy()

    baselines = {
        "vanilla_risk": ego_df["vanilla_risk"].to_numpy(dtype=np.float64),
        "ego_h_loc_mean": ego_df["ego_h_loc_mean"].to_numpy(dtype=np.float64),
        "ego_h_ex_mean": ego_df["ego_h_ex_mean"].to_numpy(dtype=np.float64),
        "ego_energy_mean": ego_df["ego_energy_mean"].to_numpy(dtype=np.float64),
        "neg_ego_yes_min": -ego_df["ego_yes_min_lane"].to_numpy(dtype=np.float64),
    }

    baseline_summary: Dict[str, object] = {}
    for bname, scores in baselines.items():
        auroc, aupr = compute_auroc_aupr(y_fail, scores)
        aurc, eaurc = compute_aurc_eaurc(y_fail, scores)
        sel = compute_selective_metrics(
            y_fail,
            scores,
            ego_df["tp"].to_numpy(),
            ego_df["fp"].to_numpy(),
            ego_df["fn"].to_numpy(),
        )
        aupr_ci = video_cluster_bootstrap_ci(v_ids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_fail, scores, n_boot=500, seed=42)
        baseline_summary[bname] = {
            "auroc": round(auroc, 4),
            "aupr": round(aupr, 4),
            "aupr_ci95": [round(aupr_ci["ci_low"], 4), round(aupr_ci["ci_high"], 4)],
            "aurc": round(aurc, 4),
            "e_aurc": round(eaurc, 4),
            "sel_f1@80": round(100.0 * sel["sel_f1@80"], 2),
            "sel_f1@90": round(100.0 * sel["sel_f1@90"], 2),
            "sel_risk@80": round(sel["sel_risk@80"], 4),
            "sel_risk@90": round(sel["sel_risk@90"], 4),
        }

    summary = {
        "run_id": args.run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "split": args.split,
        "split_sha256": split_sha,
        "weights": str(args.weights),
        "n_frames": int(len(df)),
        "n_videos": int(df["video_id"].nunique()),
        "elapsed_sec": round(elapsed, 2),
        "throughput_fps": round(len(df) / max(1e-6, elapsed), 1),
        "overall_line_iou_f1_pct": round(100.0 * overall_f1, 2),
        "per_category_f1": per_cat_f1,
        "has_gt_ego_frames": int(len(ego_df)),
        "no_gt_ego_frames": int(len(df) - len(ego_df)),
        "no_gt_ego_fp_rate": round(float(df[df["has_gt_ego"] == 0]["crossroad_fp"].mean()), 4)
        if int(len(df) - len(ego_df)) > 0
        else None,
        "failure_prevalence": {
            "y_fail": round(float(ego_df["y_fail"].mean()), 4),
            "y_miss": round(float(ego_df["y_miss"].mean()), 4),
            "y_lat": round(float(ego_df["y_lat"].mean()), 4),
            "y_fp": round(float(ego_df["y_fp"].mean()), 4),
            "zero_lane": round(float(ego_df["zero_lane_flag"].mean()), 4),
        },
        "zero_shot_uncertainty_baselines": baseline_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

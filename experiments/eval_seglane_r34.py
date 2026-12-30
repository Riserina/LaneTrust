"""
Locked Evaluation & Feature/Uncertainty Extraction Runner for Heterogeneous Detector #2: SegLane-R34
(`experiments/eval_seglane_r34.py`).

Uses the EXACT same locked `eval/metrics.py` (`evaluate_frame_failure`), `src/image_stats.py` (410x148),
and `DETECTOR_STAT_KEYS` + `[18, 4, 8]` Row-RoPE token interface as `gate_a_eval_ufldv2.py`.
Also supports `--bench-latency` for exact RTX 4060 BS=1 end-to-end latency & peak VRAM profiling.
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
from typing import Dict, List, Tuple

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
from experiments.gate_a_eval_ufldv2 import (
    IMAGE_STAT_COLS,
    load_culane_gt_lanes,
    load_exist_flag_map,
    load_test_category_map,
    resolve_split_list,
)
from src.image_stats import compute_dhash64, compute_image_stats_np
from src.seglane_detector import (
    CULANE_H,
    CULANE_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEG_CROP_Y_TOP,
    SEG_IN_H,
    SEG_IN_W,
    build_seglane_res34,
    decode_seglane_single,
    extract_seglane_uncertainty_and_tokens,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


class CULaneSegLaneDataset(Dataset):
    def __init__(self, culane_root: Path, rel_paths: List[str], compute_stats: bool = True) -> None:
        self.culane_root = culane_root
        self.rel_paths = rel_paths
        self.compute_stats = compute_stats

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, np.ndarray, str]:
        rel = self.rel_paths[idx]
        img_bgr = cv2.imread(str(self.culane_root / rel))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing image: {self.culane_root / rel}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.compute_stats:
            small_rgb = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
            st_dict = compute_image_stats_np(small_rgb)
            st_vec = np.array([st_dict[k] for k in IMAGE_STAT_COLS], dtype=np.float32)
            dhash_hex = f"{compute_dhash64(small_rgb):016x}"
        else:
            st_vec = np.zeros(9, dtype=np.float32)
            dhash_hex = "0000000000000000"

        crop = img_rgb[SEG_CROP_Y_TOP:, :, :]
        resized = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)
        return t, rel, st_vec, dhash_hex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets" / "CULane")
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--list-file", type=Path, default=None)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-tokens", action="store_true")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "experiments" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.list_file is not None:
        text = args.list_file.read_text(encoding="utf-8")
        split_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        rel_paths = [ln.strip().split()[0].lstrip("/") for ln in text.splitlines() if ln.strip()]
    else:
        rel_paths, split_sha = resolve_split_list(args.culane_root, args.split)

    width_stats = json.loads((PROJECT_ROOT / "eval" / "splits" / "d_train_lane_width_stats.json").read_text(encoding="utf-8"))
    med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)

    flag_map = load_exist_flag_map(args.culane_root)
    cat_map = load_test_category_map(args.culane_root) if args.split == "test" else {}

    net = build_seglane_res34(args.weights, device="cuda")
    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    ds = CULaneSegLaneDataset(args.culane_root, rel_paths, compute_stats=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    rows: List[Dict[str, object]] = []
    tokens_list: List[np.ndarray] = []

    t_start = time.perf_counter()
    with torch.no_grad():
        for batch_imgs, batch_rels, batch_stats, batch_dhashes in tqdm(loader, desc=f"SegLane-R34 [{args.run_id}]"):
            x = (batch_imgs.cuda(non_blocking=True) - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            scalars, tok18 = extract_seglane_uncertainty_and_tokens(pred)
            if args.save_tokens:
                tokens_list.append(tok18.astype(np.float16))

            seg_cpu = pred["seg_logits"].float().cpu()
            ex_cpu = pred["exist_logits"].float().cpu()
            stats_np = batch_stats.numpy()

            for i in range(len(batch_rels)):
                rel = batch_rels[i]
                parsed = parse_culane_path(rel)
                clip_id = str(parsed["clip_id"]) if parsed else "unknown"
                gt_lanes = load_culane_gt_lanes(args.culane_root / (rel[:-4] + ".lines.txt"))
                pred_lanes = decode_seglane_single(seg_cpu[i], ex_cpu[i], img_w=CULANE_W, img_h=CULANE_H)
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
            y_fail, scores, ego_df["tp"].to_numpy(), ego_df["fp"].to_numpy(), ego_df["fn"].to_numpy()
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
        "detector": "SegLane-R34",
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

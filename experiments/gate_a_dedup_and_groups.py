"""
Gate A Dedup Rate, Partitioner Fit & D_cal Per-Group Count Audit
(`experiments/gate_a_dedup_and_groups.py`).

Uses cached per-frame parquet files from `gate_a_eval_ufldv2.py` (or directly computes
dHash & image stats) to resolve the remaining Gate A open questions:
  1. Exact 64-bit dHash near-duplicate rate on `D_train` (Hamming <= 4 within each clip)
     and writes immutable `eval/splits/culane_train_dedup.txt` + `culane_train_dedup_meta.jsonl`.
  2. Fits frozen `ImageStatsPartitioner` (G=3: low_light / degraded_day / clear_day)
     strictly on `select_fit` video-level mean image statistics.
  3. Verifies exact independent 3-min clip counts per group on `D_cal` (confirming >= 19/group
     minimum at alpha=0.05; target 40-80).
  4. Tests Gate A criterion: clean (`clear_day`) vs. degraded (`low_light` / `degraded_day`)
     detector failure gap on `D_select` has video-level cluster bootstrap 95% CI excluding 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import video_cluster_bootstrap_ci
from src.image_stats import (
    ImageStatsPartitioner,
    compute_dhash64,
    compute_image_stats_np,
    hamming_distance_64,
)

STAT_KEYS = [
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


def compute_split_image_meta(culane_root: Path, meta_jsonl: Path, stride: int = 1) -> pd.DataFrame:
    records = [json.loads(ln) for ln in meta_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if stride > 1:
        records = records[::stride]
    rows = []
    for r in tqdm(records, desc=f"Stats [{meta_jsonl.stem}]"):
        img_bgr = cv2.imread(str(culane_root / r["rel_path"]))
        if img_bgr is None:
            continue
        # Fast 4x downsample for image stats & dHash (negligible difference, ~6x faster I/O/CPU)
        img_small = cv2.resize(img_bgr, (410, 148), interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        st = compute_image_stats_np(img_rgb)
        dh = compute_dhash64(img_rgb)
        row = dict(r)
        row["dhash64"] = int(dh)
        row.update(st)
        rows.append(row)
    return pd.DataFrame(rows)


def filter_near_duplicates(df_train: pd.DataFrame, max_hamming: int = 4) -> pd.DataFrame:
    """Drop consecutive frames within each clip whose 64-bit dHash Hamming distance <= max_hamming."""
    keep_mask = np.zeros(len(df_train), dtype=bool)
    for _, grp in df_train.groupby("clip_id", sort=False):
        idxs = grp.index.to_numpy()
        hashes = grp["dhash64"].to_numpy()
        last_kept = None
        for pos, h in zip(idxs, hashes):
            if last_kept is None or hamming_distance_64(int(h), int(last_kept)) > max_hamming:
                keep_mask[pos] = True
                last_kept = int(h)
    return df_train[keep_mask].copy()


def aggregate_video_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for vid, grp in df.groupby("clip_id"):
        out[str(vid)] = {k: float(grp[k].mean()) for k in STAT_KEYS}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets" / "CULane")
    parser.add_argument("--select-parquet", type=Path, default=PROJECT_ROOT / "experiments" / "gate_a_ufldv2_select" / "frame_predictions.parquet")
    parser.add_argument("--dedup-hamming", type=int, default=4)
    args = parser.parse_args()

    splits_dir = PROJECT_ROOT / "eval" / "splits"

    # 1. Compute dHash & dedup strictly on D_train
    df_train = compute_split_image_meta(args.culane_root, splits_dir / "culane_train_meta.jsonl", stride=1)
    df_train_dedup = filter_near_duplicates(df_train, max_hamming=args.dedup_hamming)
    dedup_rate = 1.0 - len(df_train_dedup) / max(1, len(df_train))

    dedup_txt = "\n".join("/" + r for r in df_train_dedup["rel_path"].tolist()) + "\n"
    (splits_dir / "culane_train_dedup.txt").write_text(dedup_txt, encoding="utf-8")
    dedup_meta_lines = [
        json.dumps(
            {
                "rel_path": row["rel_path"],
                "clip_id": row["clip_id"],
                "session_id": row["session_id"],
                "driver": row["driver"],
            }
        )
        for _, row in df_train_dedup.iterrows()
    ]
    (splits_dir / "culane_train_dedup_meta.jsonl").write_text("\n".join(dedup_meta_lines) + "\n", encoding="utf-8")
    dedup_sha = hashlib.sha256(dedup_txt.encode("utf-8")).hexdigest()[:16]

    # 2. Fit G=3 ImageStatsPartitioner strictly on select_fit (video-level mean stats)
    df_sfit = compute_split_image_meta(args.culane_root, splits_dir / "culane_select_fit_meta.jsonl", stride=5)
    sfit_vstats = aggregate_video_stats(df_sfit)
    part = ImageStatsPartitioner().fit(list(sfit_vstats.values()))
    part_path = splits_dir / "partitioner_g3_stats.json"
    part.save(part_path)

    # 3. Verify exact independent 3-min clip counts per group on D_cal (sample every 5th frame/clip for fast video mean)
    df_cal = compute_split_image_meta(args.culane_root, splits_dir / "culane_cal_meta.jsonl", stride=5)
    cal_vstats = aggregate_video_stats(df_cal)
    cal_groups = {vid: part.predict_one(st) for vid, st in cal_vstats.items()}
    cal_group_counts = dict(sorted(Counter(cal_groups.values()).items()))
    min_cal_group = min(cal_group_counts.values()) if cal_group_counts else 0

    # Save D_cal video group assignments (frozen before calibration!)
    (splits_dir / "culane_cal_video_groups_g3.json").write_text(json.dumps(cal_groups, indent=2), encoding="utf-8")

    # 4. Gate A clean vs. degraded failure gap check inside D_select (using select parquet if available)
    select_gap_report: Dict[str, object] = {}
    if args.select_parquet.exists():
        df_sel = pd.read_parquet(args.select_parquet)
        sel_vstats = {str(vid): {k: float(grp[k].mean()) for k in STAT_KEYS} for vid, grp in df_sel.groupby("video_id")}
        sel_vgrp = {vid: part.predict_one(st) for vid, st in sel_vstats.items()}
        df_sel["pred_group"] = df_sel["video_id"].map(sel_vgrp)
        ego_sel = df_sel[df_sel["has_gt_ego"] == 1].copy()

        grp_names = {0: "low_light", 1: "degraded_day", 2: "clear_day"}
        for g_id, g_name in grp_names.items():
            sub = ego_sel[ego_sel["pred_group"] == g_id]
            if len(sub) > 0:
                ci = video_cluster_bootstrap_ci(
                    sub["video_id"].to_numpy(),
                    lambda yy: float(np.mean(yy)),
                    sub["y_fail"].to_numpy(dtype=np.float64),
                    n_boot=1000,
                    seed=42,
                )
                select_gap_report[g_name] = {
                    "n_videos": int(sub["video_id"].nunique()),
                    "n_frames": int(len(sub)),
                    "failure_rate": round(ci["point"], 4),
                    "ci95": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
                    "miss_rate": round(float(sub["y_miss"].mean()), 4),
                }

        # Degraded (g in {0, 1}) minus Clean (g == 2) difference CI via independent video bootstrap
        deg = ego_sel[ego_sel["pred_group"].isin([0, 1])]
        cln = ego_sel[ego_sel["pred_group"] == 2]
        if len(deg) > 0 and len(cln) > 0:
            rng = np.random.default_rng(42)
            dv = [grp["y_fail"].to_numpy(dtype=np.float64) for _, grp in deg.groupby("video_id")]
            cv = [grp["y_fail"].to_numpy(dtype=np.float64) for _, grp in cln.groupby("video_id")]
            diffs = []
            for _ in range(2000):
                di = rng.integers(0, len(dv), size=len(dv))
                ci_idx = rng.integers(0, len(cv), size=len(cv))
                r_d = float(np.mean(np.concatenate([dv[i] for i in di])))
                r_c = float(np.mean(np.concatenate([cv[i] for i in ci_idx])))
                diffs.append(r_d - r_c)
            point_diff = float(deg["y_fail"].mean() - cln["y_fail"].mean())
            lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
            select_gap_report["degraded_minus_clean_diff"] = {
                "point": round(point_diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }

    report = {
        "d_train_frames_raw": int(len(df_train)),
        "d_train_frames_dedup": int(len(df_train_dedup)),
        "d_train_dedup_removed_pct": round(100.0 * dedup_rate, 2),
        "d_train_dedup_hamming": args.dedup_hamming,
        "d_train_dedup_sha256": dedup_sha,
        "partitioner_g3_thresholds": {
            "lum_thresh": round(part.lum_thresh, 4),
            "edge_thresh": round(part.edge_thresh, 4),
            "glare_thresh": round(part.glare_thresh, 4),
        },
        "d_cal_video_counts_by_group_g3": {
            "0_low_light": cal_group_counts.get(0, 0),
            "1_degraded_day": cal_group_counts.get(1, 0),
            "2_clear_day": cal_group_counts.get(2, 0),
        },
        "d_cal_total_videos": int(len(cal_groups)),
        "d_cal_meets_min19_all_groups": bool(min_cal_group >= 19),
        "select_clean_vs_degraded_gap": select_gap_report,
    }
    out_path = PROJECT_ROOT / "data" / "gate_a_dedup_and_groups.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

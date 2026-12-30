"""Compute Stage 2 Strict OOF per-category CULane test CIs + 3-state 812 no-GT audit
and dump exact single-source-of-truth values for paper/main.tex synchronization.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import fit_one_sided_crc
from src.monitors import OutputImageStatsMonitor

FEAT23 = [
    "vanilla_conf", "vanilla_max_conf", "vanilla_risk",
    "ego_yes_mean", "ego_yes_min_lane", "ego_h_ex_mean",
    "ego_h_loc_mean", "ego_energy_mean", "near_ego_h_loc_mean",
    "near_ego_yes_mean", "ego_var_x_mean", "n_active_ego",
    "n_active_total", "zero_lane_flag",
    "lum_mean", "lum_std", "dark_ratio", "glare_ratio",
    "contrast_p90_p10", "edge_h_mean", "edge_v_mean",
    "strong_edge_ratio", "near_edge_mean",
]


def load_stage2_mlp_scores(ckpt_path: Path, df: pd.DataFrame) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    std = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    X = df[FEAT23].fillna(0.0).to_numpy(dtype=np.float32)
    Xn = np.nan_to_num((X - mean) / np.where(std < 1e-8, 1.0, std), nan=0.0)
    model = OutputImageStatsMonitor(in_dim=len(FEAT23))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xn)).squeeze(-1).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return probs.astype(np.float64)


def load_culane_test_categories() -> dict[str, list[str]]:
    cat_dir = ROOT / "datasets" / "CULane" / "list" / "test_split"
    mapping = {
        "normal": "test0_normal.txt",
        "crowd": "test1_crowd.txt",
        "hlight": "test2_hlight.txt",
        "shadow": "test3_shadow.txt",
        "noline": "test4_noline.txt",
        "arrow": "test5_arrow.txt",
        "curve": "test6_curve.txt",
        "cross": "test7_cross.txt",
        "night": "test8_night.txt",
    }
    frame_to_cats: dict[str, list[str]] = {}
    for cat, fname in mapping.items():
        p = cat_dir / fname
        for line in p.read_text(encoding="utf-8").splitlines():
            rel = line.strip().split()[0].lstrip("/")
            if rel:
                frame_to_cats.setdefault(rel, []).append(cat)
    return frame_to_cats


def clip_bootstrap_category(
    df_cat: pd.DataFrame, lam_hat: float, n_boot: int = 1000, seed: int = 42
) -> dict:
    rng = np.random.default_rng(seed)
    vids = df_cat["video_id"].unique()
    # Pre-group arrays by video_id for speed
    groups = []
    for v, g in df_cat.groupby("video_id", sort=False):
        y = g["y_fail"].to_numpy(dtype=np.int32)
        s = g["risk"].to_numpy(dtype=np.float64)
        c = -s
        acc = (c > lam_hat).astype(np.float64)
        clip_mass = float(np.mean(y * acc))
        clip_acc = float(np.mean(acc))
        groups.append((y, s, clip_mass, clip_acc))
    n_clips = len(groups)
    y_all = df_cat["y_fail"].to_numpy(dtype=np.int32)
    s_all = df_cat["risk"].to_numpy(dtype=np.float64)
    c_all = -s_all
    acc_all = (c_all > lam_hat).astype(np.float64)

    auroc_pt = float(roc_auc_score(y_all, s_all))
    aupr_pt = float(average_precision_score(y_all, s_all))
    cmass_pt = float(np.mean([g[2] for g in groups]))
    fmass_pt = float(np.mean(y_all * acc_all))
    facc_pt = float(np.mean(acc_all))

    aurocs, auprs, cmasses = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_clips, size=n_clips)
        yb = np.concatenate([groups[i][0] for i in idx])
        sb = np.concatenate([groups[i][1] for i in idx])
        cmasses.append(float(np.mean([groups[i][2] for i in idx])))
        if yb.min() < yb.max():
            aurocs.append(float(roc_auc_score(yb, sb)))
            auprs.append(float(average_precision_score(yb, sb)))

    return {
        "n_gt_ego_frames": int(len(df_cat)),
        "n_active_clips": int(n_clips),
        "y_fail_rate": round(float(y_all.mean()), 4),
        "auroc": round(auroc_pt, 4),
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)],
        "aupr": round(aupr_pt, 4),
        "aupr_ci95": [round(float(np.percentile(auprs, 2.5)), 4), round(float(np.percentile(auprs, 97.5)), 4)],
        "clip_mass": round(cmass_pt, 4),
        "clip_mass_ci95": [round(float(np.percentile(cmasses, 2.5)), 4), round(float(np.percentile(cmasses, 97.5)), 4)],
        "frame_mass": round(fmass_pt, 4),
        "frame_accept": round(facc_pt, 4),
    }


def main():
    ckpt = ROOT / "experiments" / "stage2_artifacts" / "ufldv2_strict_oof_mlp_s42.pt"
    df_cal = pd.read_parquet(ROOT / "experiments" / "phase_b_eval_s42_cal" / "frame_predictions.parquet")
    df_test = pd.read_parquet(ROOT / "experiments" / "phase_b_eval_s42_test" / "frame_predictions.parquet")

    df_cal = df_cal.copy()
    df_test = df_test.copy()
    df_cal["risk"] = load_stage2_mlp_scores(ckpt, df_cal)
    df_test["risk"] = load_stage2_mlp_scores(ckpt, df_test)

    ckpt_raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    df_cal_ego = df_cal[df_cal["has_gt_ego"] == 1].copy()
    crc_fit = fit_one_sided_crc(
        risk_scores=df_cal_ego["risk"].to_numpy(),
        y_fail=df_cal_ego["y_fail"].to_numpy(dtype=np.int32),
        video_ids=df_cal_ego["video_id"].to_numpy(),
        alpha=0.05,
    )
    lam_hat = float(crc_fit["lam_hat"])
    print(f"Stage 2 UFLDv2 Strict OOF MLP s42 CRC@0.05 lam_hat = {lam_hat:.6f} (ckpt={ckpt_raw['crc_lam_alpha05_strict_gt']:.6f})")

    # Map CULane test categories
    frame_to_cats = load_culane_test_categories()
    # Check image path column name
    rels = df_test["frame_id"].astype(str).str.lstrip("/").tolist()
    df_test["cats"] = [frame_to_cats.get(r, []) for r in rels]

    cats_order = ["normal", "arrow", "crowd", "night", "curve", "shadow", "hlight", "noline"]
    per_cat = {}
    for cat in cats_order:
        mask = df_test["cats"].apply(lambda cs: cat in cs) & (df_test["has_gt_ego"] == 1)
        per_cat[cat] = clip_bootstrap_category(df_test[mask], lam_hat, n_boot=1000, seed=42)

    # Non-crossroad no-GT 812 frames audit
    is_cross = df_test["cats"].apply(lambda cs: "cross" in cs)
    no_gt_non_cross = df_test[(df_test["has_gt_ego"] == 0) & (~is_cross)]
    c_nogt = -no_gt_non_cross["risk"].to_numpy()
    acc_nogt = (c_nogt > lam_hat)
    nogt_audit = {
        "n_frames": int(len(no_gt_non_cross)),
        "n_accepted": int(acc_nogt.sum()),
        "accept_rate": round(float(acc_nogt.mean()), 4),
        "abstain_rate": round(float(1.0 - acc_nogt.mean()), 4),
    }

    # Crossroad check
    cross_df = df_test[is_cross]
    c_cr = -cross_df["risk"].to_numpy()
    acc_cr = (c_cr > lam_hat)
    raw_fp_fr = (cross_df["n_active_total"].to_numpy() > 0)
    cross_check = {
        "n_frames": int(len(cross_df)),
        "abstain_rate": round(float(1.0 - acc_cr.mean()), 4),
        "raw_fp_frame_rate": round(float(raw_fp_fr.mean()), 4),
        "accepted_fp_frame_rate": round(float((acc_cr & raw_fp_fr).mean()), 4),
        "cond_fp_among_accepted": round(float((acc_cr & raw_fp_fr).sum() / max(1, acc_cr.sum())), 4),
    }

    out = {
        "model": "ufldv2_strict_oof_mlp_s42",
        "lam_hat_alpha05": lam_hat,
        "per_category_culane_test_s42": per_cat,
        "non_crossroad_no_gt_audit_s42": nogt_audit,
        "crossroad_check_s42": cross_check,
    }
    out_path = ROOT / "data" / "stage2_strict_oof_per_category_cis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print("\n=== STAGE 2 PER-CATEGORY CULANE TEST (s42, 1000-boot clip CI) ===")
    for cat, d in per_cat.items():
        print(
            f"{cat:8s} ({d['n_gt_ego_frames']:5d} / {d['n_active_clips']:3d}) | "
            f"y={d['y_fail_rate']*100:5.1f}% | AUROC={d['auroc']:.3f} [{d['auroc_ci95'][0]:.2f},{d['auroc_ci95'][1]:.2f}] | "
            f"AUPR={d['aupr']:.3f} [{d['aupr_ci95'][0]:.2f},{d['aupr_ci95'][1]:.2f}] | "
            f"ClipM={d['clip_mass']:.3f} [{d['clip_mass_ci95'][0]:.2f},{d['clip_mass_ci95'][1]:.2f}]"
        )
    print("Non-crossroad no-GT:", nogt_audit)
    print("Crossroad check:", cross_check)


if __name__ == "__main__":
    main()

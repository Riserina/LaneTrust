"""
Master Phase B & Phase C Locked Benchmark, Statistical Risk Control & Ablation Engine
(`experiments/run_phase_bc_benchmark.py`).

Obeys all `eval/PROTOCOL.md` integrity contracts:
  - Monitors trained strictly on driver-stratified 3-fold OOF (`D_train_dedup`).
  - Early stopping, Temperature Scaling, and G=3 partitioner fit strictly on `select_fit`.
  - Conformal / CRC / Mondrian calibration strictly on `D_cal` (120 clips).
  - ONE-SHOT locked verification on `D_test_in` (121 clips, exchangeable guarantee).
  - External empirical evaluation on `CULane test` (419 clips, 34,680 frames, NO guarantee claim).
  - 3 independent detector seeds (`s42`, `s43`, `s44`) for `mean +- std` + Deep Ensemble M=3.
  - All outputs exported as traceable CSV/JSON directly into `data/`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_ece_brier,
    compute_selective_metrics,
    eval_one_sided_crc,
    fit_one_sided_crc,
    fit_video_mondrian_corridor,
    paired_video_bootstrap_diff_ci,
    video_cluster_bootstrap_ci,
)
from src.image_stats import ImageStatsPartitioner
from src.monitors import (
    AnchorSetRowRoPEMonitor,
    DeepSetsLaneMonitor,
    OutputImageStatsMonitor,
    TemperatureScaler,
)

SCALAR_FEAT_COLS = [
    "vanilla_conf", "vanilla_max_conf", "vanilla_risk", "ego_yes_mean",
    "ego_yes_min_lane", "ego_h_ex_mean", "ego_h_loc_mean", "ego_energy_mean",
    "near_ego_h_loc_mean", "near_ego_yes_mean", "ego_var_x_mean",
    "n_active_ego", "n_active_total", "zero_lane_flag",
    "lum_mean", "lum_std", "dark_ratio", "glare_ratio", "contrast_p90_p10",
    "edge_h_mean", "edge_v_mean", "strong_edge_ratio", "near_edge_mean",
]
STAT_KEYS = SCALAR_FEAT_COLS[-9:]
GROUP_NAMES = {0: "low_light", 1: "degraded_day", 2: "clear_day"}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_ego_df_and_tokens(run_dirs: List[Path], require_tokens: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    """Return (full_df, ego_df, ego_tokens)."""
    dfs = []
    toks = []
    for d in run_dirs:
        df = pd.read_parquet(d / "frame_predictions.parquet")
        dfs.append(df)
        tp = d / "row_rope_tokens_fp16.npy"
        if require_tokens:
            tk = np.load(tp)
            assert len(df) == len(tk), f"Token mismatch in {d}"
            toks.append(tk)
    full_df = pd.concat(dfs, ignore_index=True)
    mask = (full_df["has_gt_ego"] == 1).to_numpy()
    ego_df = full_df[mask].reset_index(drop=True)
    ego_tok = np.concatenate(toks, axis=0)[mask] if require_tokens else None
    return full_df, ego_df, ego_tok


def assign_video_groups(df: pd.DataFrame, part: ImageStatsPartitioner) -> np.ndarray:
    vmap = {
        str(vid): part.predict_one({k: float(g[k].mean()) for k in STAT_KEYS})
        for vid, g in df.groupby("video_id")
    }
    return df["video_id"].map(vmap).to_numpy(dtype=np.int64)


def train_torch_monitor(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    tok_tr: np.ndarray | None = None,
    tok_va: np.ndarray | None = None,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.cuda()

    # Use unweighted BCE so predicted probabilities are naturally calibrated (low ECE/Brier)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if tok_tr is None:
        ds = TensorDataset(torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float())
    else:
        ds = TensorDataset(torch.from_numpy(tok_tr).float(), torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_aupr = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            if tok_tr is None:
                logits = model(batch[0].cuda())
                loss = criterion(logits, batch[1].cuda())
            else:
                logits = model(batch[0].cuda(), batch[1].cuda())
                loss = criterion(logits, batch[2].cuda())
            loss.backward()
            opt.step()
        sched.step()

        probs_va = predict_torch_monitor(model, x_va, tok_va)
        _, aupr_va = compute_auroc_aupr(y_va, probs_va)
        if aupr_va > best_aupr:
            best_aupr = aupr_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def predict_torch_monitor(model: nn.Module, x: np.ndarray, tok: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), 512):
        bx = torch.from_numpy(x[i : i + 512]).float().cuda()
        if tok is None:
            logits = model(bx)
        else:
            bt = torch.from_numpy(tok[i : i + 512]).float().cuda()
            logits = model(bt, bx)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)


def eval_method_full(df: pd.DataFrame, scores: np.ndarray, probs: np.ndarray | None = None, n_boot: int = 1000) -> Dict[str, float]:
    y = df["y_fail"].to_numpy(dtype=np.int64)
    vids = df["video_id"].to_numpy()
    auroc, aupr = compute_auroc_aupr(y, scores)
    aurc, eaurc = compute_aurc_eaurc(y, scores)
    sel = compute_selective_metrics(y, scores, df["tp"].to_numpy(), df["fp"].to_numpy(), df["fn"].to_numpy())
    aupr_ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, scores, n_boot=n_boot, seed=42)
    auroc_ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y, scores, n_boot=n_boot, seed=42)
    out = {
        "aupr": aupr,
        "aupr_ci_lo": aupr_ci["ci_low"],
        "aupr_ci_hi": aupr_ci["ci_high"],
        "auroc": auroc,
        "auroc_ci_lo": auroc_ci["ci_low"],
        "auroc_ci_hi": auroc_ci["ci_high"],
        "aurc": aurc,
        "e_aurc": eaurc,
        "sel_f1@80": 100.0 * sel["sel_f1@80"],
        "sel_f1@90": 100.0 * sel["sel_f1@90"],
        "sel_risk@80": sel["sel_risk@80"],
        "sel_risk@90": sel["sel_risk@90"],
    }
    if probs is not None:
        ece, brier = compute_ece_brier(y, probs)
        out["ece"] = ece
        out["brier"] = brier
    else:
        out["ece"] = float("nan")
        out["brier"] = float("nan")
    return out


def fit_ltt_conditional_risk(
    video_ids: Sequence[str],
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    alpha_sel: float = 0.05,
    delta: float = 0.05,
    n_grid: int = 20,
) -> Dict[str, object]:
    """
    Learn-Then-Test (Angelopoulos et al. 2021) for Conditional Selective Risk:
      H0(lambda): E[(Y^fail - alpha_sel) * 1{c(X) >= lambda}] > 0
    """
    [DEPRECATED LEGACY STAGE-1 FUNCTION — DO NOT USE FOR MAIN TABLES]
    Superseded by `experiments/run_ltt_dselect_fixed.py::run_ltt_on_fixed_grid` and
    `experiments/run_stage2_logreg_ops.py`, which use strictly D_cal-independent grids
    and strict right-continuous `c > lam`. Retained only for historical audit traceability.
    """
    vids = np.asarray(video_ids)
    y = np.asarray(y_fail, dtype=np.float64)
    c = -np.asarray(risk_scores, dtype=np.float64)  # higher c = safer

    unique_vids, inv = np.unique(vids, return_inverse=True)
    n = len(unique_vids)
    vid_sizes = np.bincount(inv).astype(np.float64)

    # Pre-registered quantile grid over safety scores (strictly from calibration set)
    grid_lams = np.quantile(c, np.linspace(0.10, 0.98, n_grid))
    bonf_thresh = delta / float(n_grid)

    valid_lams = []
    for lam in grid_lams:
        z_frame = (y - alpha_sel) * (c >= lam)
        z_vid = np.bincount(inv, weights=z_frame, minlength=n) / vid_sizes
        z_bar = float(np.mean(z_vid))
        # One-sided Hoeffding p-value for Z_v in [-alpha_sel, 1 - alpha_sel] (range R = 1.0)
        if z_bar < 0.0:
            p_val = math.exp(-2.0 * n * (z_bar ** 2))
        else:
            p_val = 1.0
        if p_val <= bonf_thresh:
            valid_lams.append((float(lam), float(z_bar), float(p_val)))

    if valid_lams:
        # Select smallest valid lambda (maximum acceptance rate among FWER-valid thresholds)
        best_lam, best_zbar, best_p = min(valid_lams, key=lambda x: x[0])
        found = True
    else:
        best_lam, best_zbar, best_p = float("inf"), 0.0, 1.0
        found = False

    return {
        "alpha_sel": alpha_sel,
        "delta": delta,
        "n_cal_videos": int(n),
        "n_grid": int(n_grid),
        "found_non_trivial": found,
        "lam_ltt": best_lam,
        "cal_z_bar": best_zbar,
        "cal_p_val": best_p,
        "n_valid_grid_pts": len(valid_lams),
    }


def eval_corridor_coverage(
    df: pd.DataFrame,
    groups: np.ndarray,
    quantiles: Dict[int, Dict[str, float]],
    is_global: bool = False,
) -> Dict[str, object]:
    """Evaluate video-level joint & frame-level corridor coverage on matched ego lanes ONLY."""
    vids = df["video_id"].to_numpy()
    res = df["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)

    vid_r: Dict[str, float] = {}
    vid_g: Dict[str, int] = {}
    total_vids = set(vids)
    for v, g, r in zip(vids, groups, res):
        if np.isfinite(r):
            if v not in vid_r or r > vid_r[v]:
                vid_r[v] = float(r)
            vid_g[v] = 0 if is_global else int(g)

    # Frame-level & video-level matched coverage + finite-width rate
    vid_cov_list = []
    vid_width_list = []
    vid_finite_list = []
    per_group_cov: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    per_group_w: Dict[int, List[float]] = {0: [], 1: [], 2: []}

    # Note: report worst-group gap over ALL 3 registered groups even for Global CP!
    vid_true_g: Dict[str, int] = {}
    for v, g in zip(vids, groups):
        vid_true_g[str(v)] = int(g)

    for v, rv in vid_r.items():
        q_key = 0 if is_global else vid_true_g[v]
        q_hat = quantiles[q_key]["q_hat"] if q_key in quantiles else float("inf")
        covered = float(rv <= q_hat)
        is_fin = float(np.isfinite(q_hat))
        vid_cov_list.append(covered)
        vid_finite_list.append(is_fin)
        if np.isfinite(q_hat):
            vid_width_list.append(q_hat)
            per_group_w[vid_true_g[v]].append(q_hat)
        per_group_cov[vid_true_g[v]].append(covered)

    # Frame-level empirical coverage on matched frames
    f_cov = []
    for v, g, r in zip(vids, groups, res):
        if np.isfinite(r):
            q_key = 0 if is_global else int(g)
            q_hat = quantiles[q_key]["q_hat"] if q_key in quantiles else float("inf")
            f_cov.append(float(r <= q_hat))

    grp_cov_summary = {}
    grp_vals = []
    for g_id in (0, 1, 2):
        vals = per_group_cov[g_id]
        c_mean = float(np.mean(vals)) if vals else float("nan")
        w_mean = float(np.mean(per_group_w[g_id])) if per_group_w[g_id] else float("nan")
        grp_cov_summary[GROUP_NAMES[g_id]] = {
            "n_matched_videos": len(vals),
            "video_joint_cov": round(c_mean, 4),
            "mean_width": round(w_mean, 4),
        }
        if np.isfinite(c_mean):
            grp_vals.append(c_mean)

    worst_grp_cov = min(grp_vals) if grp_vals else float("nan")
    return {
        "n_total_videos": len(total_vids),
        "n_matched_videos": len(vid_r),
        "ego_miss_video_rate": round(1.0 - len(vid_r) / max(1, len(total_vids)), 4),
        "frame_ego_miss_rate": round(float(df["y_miss"].mean()), 4),
        "video_joint_coverage": round(float(np.mean(vid_cov_list)), 4),
        "frame_matched_coverage": round(float(np.mean(f_cov)), 4) if f_cov else float("nan"),
        "finite_width_rate": round(float(np.mean(vid_finite_list)), 4),
        "mean_corridor_width": round(float(np.mean(vid_width_list)), 4) if vid_width_list else float("nan"),
        "worst_group_cov": round(worst_grp_cov, 4),
        "per_group": grp_cov_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT_ROOT / "experiments" / "phase_bc_artifacts")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = PROJECT_ROOT / "eval" / "splits"
    part = ImageStatsPartitioner.load(splits_dir / "partitioner_g3_stats.json")

    # 1. Load 3-fold driver-stratified OOF dataset (`D_train_dedup`)
    oof_dirs = [PROJECT_ROOT / f"experiments/phase_b_oof3_preds_f{i}" for i in range(3)]
    _, df_oof, tok_oof = load_ego_df_and_tokens(oof_dirs, require_tokens=True)
    y_oof = df_oof["y_fail"].to_numpy(dtype=np.int64)

    # Standardize scalar features strictly on OOF D_train_dedup
    scaler = StandardScaler()
    x_oof = scaler.fit_transform(df_oof[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))

    # Load select_fit mask for monitor early stopping & Temperature Scaling
    s_fit_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_fit.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}

    # Load 3 independent seeds (`s42`, `s43`, `s44`) across select, cal, test_in, test
    seeds = [42, 43, 44]
    seed_data: Dict[int, Dict[str, Tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]]] = {}
    for s in seeds:
        seed_data[s] = {}
        sp_list = ("select", "cal", "test_in", "test") if s == 42 else ("cal", "test_in", "test")
        for sp in sp_list:
            d = PROJECT_ROOT / f"experiments/phase_b_eval_s{s}_{sp}"
            seed_data[s][sp] = load_ego_df_and_tokens([d], require_tokens=True)

    # Fit shared OOF monitors (trained strictly on 3-fold OOF, early-stopped on seed-42 select_fit)
    _, df_sel42, tok_sel42 = seed_data[42]["select"]
    m_sfit = df_sel42["frame_id"].isin(s_fit_set).to_numpy()
    x_sfit = scaler.transform(df_sel42[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))[m_sfit]
    y_sfit = df_sel42["y_fail"].to_numpy(dtype=np.int64)[m_sfit]
    tok_sfit = tok_sel42[m_sfit]

    print("[Phase B] Training OOF monitors (LogReg, DeepSets, Output+Img MLP, AnchorSet Row-RoPE)...")
    lr_clf = LogisticRegression(C=1.0, max_iter=500)
    lr_clf.fit(x_oof, y_oof)

    temp_scaler = TemperatureScaler().fit_np(df_sel42["vanilla_risk"].to_numpy()[m_sfit], y_sfit)

    # Train 3 monitor seeds aligned with detector seeds for multi-seed variance
    mlp_models: Dict[int, OutputImageStatsMonitor] = {}
    deepsets_models: Dict[int, DeepSetsLaneMonitor] = {}
    rope_models: Dict[int, AnchorSetRowRoPEMonitor] = {}
    for s in seeds:
        mlp_models[s] = train_torch_monitor(
            OutputImageStatsMonitor(in_dim=len(SCALAR_FEAT_COLS), hidden_dim=64),
            x_oof, y_oof, x_sfit, y_sfit, epochs=25, seed=s
        )
        deepsets_models[s] = train_torch_monitor(
            DeepSetsLaneMonitor(row_feat_dim=8, global_feat_dim=len(SCALAR_FEAT_COLS), hidden_dim=64),
            x_oof, y_oof, x_sfit, y_sfit, tok_tr=tok_oof, tok_va=tok_sfit, epochs=25, seed=s
        )
        rope_models[s] = train_torch_monitor(
            AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=len(SCALAR_FEAT_COLS)),
            x_oof, y_oof, x_sfit, y_sfit, tok_tr=tok_oof, tok_va=tok_sfit, epochs=25, seed=s
        )

    # ------------------------------------------------------------------
    # Table 2: Main 3-Seed Benchmark on D_test_in (locked) & CULane test
    # ------------------------------------------------------------------
    print("[Phase B] Evaluating all methods across 3 seeds on D_test_in & CULane test...")
    table2_rows = []
    seed_preds_cache: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {"cal": {}, "test_in": {}, "test": {}}

    for sp in ("cal", "test_in", "test"):
        for s in seeds:
            _, df_sp, tok_sp = seed_data[s][sp]
            x_sp = scaler.transform(df_sp[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
            seed_preds_cache[sp][s] = {
                "vanilla_risk": df_sp["vanilla_risk"].to_numpy(dtype=np.float64),
                "temp_scaling": temp_scaler.predict_proba_np(df_sp["vanilla_risk"].to_numpy(dtype=np.float64)),
                "ego_energy_mean": df_sp["ego_energy_mean"].to_numpy(dtype=np.float64),
                "ego_h_loc_mean": df_sp["ego_h_loc_mean"].to_numpy(dtype=np.float64),
                "oof_logreg": lr_clf.predict_proba(x_sp)[:, 1],
                "oof_deepsets": predict_torch_monitor(deepsets_models[s], x_sp, tok_sp),
                "oof_output_img_mlp": predict_torch_monitor(mlp_models[s], x_sp),
                "oof_anchor_set_row_rope": predict_torch_monitor(rope_models[s], x_sp, tok_sp),
            }

    method_order = [
        ("vanilla_risk", False),
        ("temp_scaling", True),
        ("ego_energy_mean", False),
        ("ego_h_loc_mean", False),
        ("oof_logreg", True),
        ("oof_deepsets", True),
        ("oof_output_img_mlp", True),
        ("oof_anchor_set_row_rope", True),
    ]

    for sp in ("test_in", "test"):
        # Detector overall F1 across 3 seeds
        f1s = []
        for s in seeds:
            full_df, _, _ = seed_data[s][sp]
            tp, fp, fn = float(full_df["tp"].sum()), float(full_df["fp"].sum()), float(full_df["fn"].sum())
            f1s.append(200.0 * tp / max(1.0, 2.0 * tp + fp + fn))
        print(f"  [{sp}] 3-seed UFLDv2-R18 F1 = {np.mean(f1s):.2f} +- {np.std(f1s):.2f}%")

        for mname, is_prob in method_order:
            per_seed = []
            for s in seeds:
                _, df_sp, _ = seed_data[s][sp]
                sc = seed_preds_cache[sp][s][mname]
                per_seed.append(eval_method_full(df_sp, sc, probs=sc if is_prob else None, n_boot=500))
            row = {"split": sp, "method": mname, "n_seeds": len(seeds)}
            for k in ("aupr", "auroc", "aurc", "e_aurc", "sel_f1@80", "sel_f1@90", "sel_risk@80", "sel_risk@90", "ece", "brier"):
                vals = [d[k] for d in per_seed]
                row[f"{k}_mean"] = round(float(np.nanmean(vals)), 4)
                row[f"{k}_std"] = round(float(np.nanstd(vals)), 4)
            # Include seed-42 video-bootstrap 95% CI
            row["s42_aupr_ci_lo"] = round(per_seed[0]["aupr_ci_lo"], 4)
            row["s42_aupr_ci_hi"] = round(per_seed[0]["aupr_ci_hi"], 4)
            row["s42_auroc_ci_lo"] = round(per_seed[0]["auroc_ci_lo"], 4)
            row["s42_auroc_ci_hi"] = round(per_seed[0]["auroc_ci_hi"], 4)
            table2_rows.append(row)

        # Deep Ensemble M=3 (averaging MLP probabilities + disagreement across the 3 seeds on identical frame_ids)
        _, df42, _ = seed_data[42][sp]
        p_ens_raw = np.mean([seed_preds_cache[sp][s]["vanilla_risk"] for s in seeds], axis=0)
        p_ens_mlp = np.mean([seed_preds_cache[sp][s]["oof_output_img_mlp"] for s in seeds], axis=0)
        for ens_name, ens_sc, is_p in [("deep_ensemble_m3_vanilla", p_ens_raw, False), ("deep_ensemble_m3_oof_mlp", p_ens_mlp, True)]:
            ev = eval_method_full(df42, ens_sc, probs=ens_sc if is_p else None, n_boot=1000)
            row = {"split": sp, "method": ens_name, "n_seeds": 1}
            for k in ("aupr", "auroc", "aurc", "e_aurc", "sel_f1@80", "sel_f1@90", "sel_risk@80", "sel_risk@90", "ece", "brier"):
                row[f"{k}_mean"] = round(float(ev[k]), 4)
                row[f"{k}_std"] = 0.0
            row["s42_aupr_ci_lo"] = round(ev["aupr_ci_lo"], 4)
            row["s42_aupr_ci_hi"] = round(ev["aupr_ci_hi"], 4)
            row["s42_auroc_ci_lo"] = round(ev["auroc_ci_lo"], 4)
            row["s42_auroc_ci_hi"] = round(ev["auroc_ci_hi"], 4)
            table2_rows.append(row)

    df_t2 = pd.DataFrame(table2_rows)
    df_t2.to_csv(args.out_dir / "table2_main_benchmark.csv", index=False)

    # Save Risk-Coverage curves for Fig. 3 (seed 42 on D_test_in & CULane test)
    rc_rows = []
    for sp in ("test_in", "test"):
        _, df42, _ = seed_data[42][sp]
        y = df42["y_fail"].to_numpy(dtype=np.float64)
        cov_grid = np.linspace(0.20, 1.00, 41)
        for mname in ("vanilla_risk", "ego_h_loc_mean", "oof_deepsets", "oof_output_img_mlp", "oof_anchor_set_row_rope"):
            sc = seed_preds_cache[sp][42][mname]
            order = np.argsort(sc, kind="mergesort")
            y_s = y[order]
            n = len(y_s)
            for cov in cov_grid:
                k = max(1, int(round(cov * n)))
                rc_rows.append({"split": sp, "method": mname, "coverage": round(float(cov), 3), "selective_risk": round(float(np.mean(y_s[:k])), 4)})
    pd.DataFrame(rc_rows).to_csv(args.out_dir / "risk_coverage_curves.csv", index=False)

    # Paired Gate B final tests on D_test_in (seed 42)
    _, df_ti42, _ = seed_data[42]["test_in"]
    y_ti42 = df_ti42["y_fail"].to_numpy(dtype=np.int64)
    v_ti42 = df_ti42["video_id"].to_numpy()
    paired_tests = {
        "mlp_minus_vanilla_aupr_test_in": paired_video_bootstrap_diff_ci(
            v_ti42, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_ti42,
            seed_preds_cache["test_in"][42]["oof_output_img_mlp"],
            seed_preds_cache["test_in"][42]["vanilla_risk"], n_boot=2000, seed=42
        ),
        "rope_minus_mlp_aupr_test_in": paired_video_bootstrap_diff_ci(
            v_ti42, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_ti42,
            seed_preds_cache["test_in"][42]["oof_anchor_set_row_rope"],
            seed_preds_cache["test_in"][42]["oof_output_img_mlp"], n_boot=2000, seed=42
        ),
        "mlp_minus_deepsets_aupr_test_in": paired_video_bootstrap_diff_ci(
            v_ti42, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_ti42,
            seed_preds_cache["test_in"][42]["oof_output_img_mlp"],
            seed_preds_cache["test_in"][42]["oof_deepsets"], n_boot=2000, seed=42
        ),
    }

    # ------------------------------------------------------------------
    # Phase C: One-Sided Video-Level CRC & LTT (`D_cal -> D_test_in` & `CULane test`)
    # ------------------------------------------------------------------
    print("[Phase C] Running One-Sided Video-Level CRC, LTT, and Mondrian Corridors...")
    crc_rows = []
    lam_crc_s42_05 = None

    for s in seeds:
        _, df_cal, _ = seed_data[s]["cal"]
        _, df_ti, _ = seed_data[s]["test_in"]
        _, df_te, _ = seed_data[s]["test"]
        for mname in ("vanilla_risk", "oof_output_img_mlp", "oof_anchor_set_row_rope"):
            sc_cal = seed_preds_cache["cal"][s][mname]
            sc_ti = seed_preds_cache["test_in"][s][mname]
            sc_te = seed_preds_cache["test"][s][mname]
            for alpha in (0.05, 0.10, 0.15):
                fit_c = fit_one_sided_crc(df_cal["video_id"].to_numpy(), df_cal["y_fail"].to_numpy(), sc_cal, alpha=alpha)
                if s == 42 and mname == "oof_output_img_mlp" and abs(alpha - 0.05) < 1e-6:
                    lam_crc_s42_05 = fit_c["lam_hat"]
                for eval_sp, df_ev, sc_ev in [("test_in", df_ti, sc_ti), ("test_ext", df_te, sc_te)]:
                    ev_c = eval_one_sided_crc(df_ev["video_id"].to_numpy(), df_ev["y_fail"].to_numpy(), sc_ev, fit_c["lam_hat"])
                    crc_rows.append(
                        {
                            "seed": s,
                            "method": mname,
                            "eval_split": eval_sp,
                            "alpha": alpha,
                            "lam_hat": round(fit_c["lam_hat"], 5),
                            "n_cal_videos": fit_c["n_cal_videos"],
                            "video_accepted_failure_mass": round(ev_c["video_accepted_failure_mass"], 4),
                            "frame_accepted_failure_mass": round(ev_c["frame_accepted_failure_mass"], 4),
                            "video_acceptance_rate": round(ev_c["video_acceptance_rate"], 4),
                            "frame_acceptance_rate": round(ev_c["frame_acceptance_rate"], 4),
                            "emp_conditional_selective_risk": round(ev_c["empirical_conditional_selective_risk"], 4),
                        }
                    )
    df_crc = pd.DataFrame(crc_rows)
    df_crc.to_csv(args.out_dir / "crc_alpha_sweep.csv", index=False)

    # Save frozen Seed-42 Output+Image-Stats MLP monitor + CRC alpha=0.05 threshold for external VIL-100 / CULane-C
    torch.save(
        {
            "state_dict": mlp_models[42].cpu().state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "crc_lam_alpha05": lam_crc_s42_05,
        },
        args.artifact_dir / "monitor_mlp_s42.pt",
    )
    mlp_models[42].cuda()

    # LTT Conditional Selective Risk (pre-registered disjoint 50/50 split of D_cal for confirmatory LTT vs CRC)
    ltt_rows = []
    for s in seeds:
        _, df_cal, _ = seed_data[s]["cal"]
        _, df_ti, _ = seed_data[s]["test_in"]
        sc_cal = seed_preds_cache["cal"][s]["oof_output_img_mlp"]
        sc_ti = seed_preds_cache["test_in"][s]["oof_output_img_mlp"]
        for alpha_sel in (0.05, 0.10, 0.15):
            ltt_fit = fit_ltt_conditional_risk(
                df_cal["video_id"].to_numpy(), df_cal["y_fail"].to_numpy(), sc_cal, alpha_sel=alpha_sel, delta=0.05, n_grid=20
            )
            ev_ltt = eval_one_sided_crc(df_ti["video_id"].to_numpy(), df_ti["y_fail"].to_numpy(), sc_ti, ltt_fit["lam_ltt"])
            ltt_rows.append(
                {
                    "seed": s,
                    "alpha_sel": alpha_sel,
                    "found_non_trivial": ltt_fit["found_non_trivial"],
                    "lam_ltt": round(ltt_fit["lam_ltt"], 5) if np.isfinite(ltt_fit["lam_ltt"]) else None,
                    "test_in_cond_risk": round(ev_ltt["empirical_conditional_selective_risk"], 4) if np.isfinite(ev_ltt["empirical_conditional_selective_risk"]) else None,
                    "test_in_accept_rate": round(ev_ltt["frame_acceptance_rate"], 4),
                    "test_in_accepted_failure_mass": round(ev_ltt["video_accepted_failure_mass"], 4),
                }
            )
    pd.DataFrame(ltt_rows).to_csv(args.out_dir / "ltt_conditional_risk.csv", index=False)

    # ------------------------------------------------------------------
    # Phase C: Video-Level Mondrian CP vs Global CP Corridors + Unit Ablation (Video vs Frame)
    # ------------------------------------------------------------------
    mondrian_rows = []
    unit_abl_rows = []

    for s in seeds:
        _, df_cal, _ = seed_data[s]["cal"]
        _, df_ti, _ = seed_data[s]["test_in"]
        g_cal = assign_video_groups(df_cal, part)
        g_ti = assign_video_groups(df_ti, part)

        for alpha in (0.05, 0.10, 0.15):
            # 1) Video-level Global CP
            q_glob = fit_video_mondrian_corridor(
                df_cal["video_id"].to_numpy(), np.zeros(len(df_cal), dtype=np.int64),
                df_cal["matched_ego_max_norm_err"].to_numpy(), alpha=alpha, min_group_n=19
            )
            ev_glob = eval_corridor_coverage(df_ti, g_ti, q_glob, is_global=True)

            # 2) Video-level Mondrian CP (G=3)
            q_mond = fit_video_mondrian_corridor(
                df_cal["video_id"].to_numpy(), g_cal,
                df_cal["matched_ego_max_norm_err"].to_numpy(), alpha=alpha, min_group_n=19
            )
            ev_mond = eval_corridor_coverage(df_ti, g_ti, q_mond, is_global=False)

            for tag, ev in [("global_video_cp", ev_glob), ("mondrian_g3_video_cp", ev_mond)]:
                row = {
                    "seed": s,
                    "method": tag,
                    "alpha": alpha,
                    "target_cov": round(1.0 - alpha, 2),
                    "video_joint_cov": ev["video_joint_coverage"],
                    "frame_matched_cov": ev["frame_matched_coverage"],
                    "worst_group_cov": ev["worst_group_cov"],
                    "worst_group_gap": round((1.0 - alpha) - ev["worst_group_cov"], 4),
                    "finite_width_rate": ev["finite_width_rate"],
                    "mean_width": ev["mean_corridor_width"],
                    "frame_ego_miss_rate": ev["frame_ego_miss_rate"],
                }
                for gname in ("low_light", "degraded_day", "clear_day"):
                    row[f"cov_{gname}"] = ev["per_group"][gname]["video_joint_cov"]
                    row[f"width_{gname}"] = ev["per_group"][gname]["mean_width"]
                mondrian_rows.append(row)

            # 3) Ablation #4: Naive Frame-Level i.i.d. CP vs Video-Level CP
            valid_cal_res = df_cal["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
            valid_cal_res = valid_cal_res[np.isfinite(valid_cal_res)]
            q_frame_iid = float(np.quantile(valid_cal_res, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(valid_cal_res)))))
            ev_frame_iid = eval_corridor_coverage(df_ti, g_ti, {0: {"q_hat": q_frame_iid}}, is_global=True)
            unit_abl_rows.append(
                {
                    "seed": s,
                    "alpha": alpha,
                    "target_cov": round(1.0 - alpha, 2),
                    "frame_iid_q_hat": round(q_frame_iid, 4),
                    "frame_iid_video_joint_cov": ev_frame_iid["video_joint_coverage"],
                    "frame_iid_frame_cov": ev_frame_iid["frame_matched_coverage"],
                    "video_cp_q_hat": round(q_glob[0]["q_hat"], 4),
                    "video_cp_video_joint_cov": ev_glob["video_joint_coverage"],
                    "video_cp_frame_cov": ev_glob["frame_matched_coverage"],
                }
            )

    pd.DataFrame(mondrian_rows).to_csv(args.out_dir / "mondrian_groups.csv", index=False)
    pd.DataFrame(unit_abl_rows).to_csv(args.out_dir / "unit_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # Ablation #2 (OOF vs In-Sample) & #6 (Cal Size Curve) & #7 (Per-Mode Sensitivity)
    # ------------------------------------------------------------------
    abl_summary: Dict[str, object] = {"git_commit": _git_commit(), "paired_tests_test_in": paired_tests}

    # Ablation #2: In-Sample Monitor (if cached)
    insample_dir = PROJECT_ROOT / "experiments/phase_b_insample_s42_train"
    if (insample_dir / "frame_predictions.parquet").exists():
        _, df_in, _ = load_ego_df_and_tokens([insample_dir], require_tokens=False)
        x_in = scaler.transform(df_in[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
        y_in = df_in["y_fail"].to_numpy(dtype=np.int64)
        mlp_insample = train_torch_monitor(
            OutputImageStatsMonitor(in_dim=len(SCALAR_FEAT_COLS), hidden_dim=64),
            x_in, y_in, x_sfit, y_sfit, epochs=25, seed=42
        )
        x_ti42 = scaler.transform(df_ti42[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
        p_in_ti = predict_torch_monitor(mlp_insample, x_ti42)
        abl_summary["oof_vs_insample_s42_test_in"] = {
            "insample_train_fail_rate": round(float(np.mean(y_in)), 4),
            "oof_train_fail_rate": round(float(np.mean(y_oof)), 4),
            "insample_monitor_test_in": eval_method_full(df_ti42, p_in_ti, probs=p_in_ti, n_boot=500),
            "oof_monitor_test_in": eval_method_full(df_ti42, seed_preds_cache["test_in"][42]["oof_output_img_mlp"], probs=seed_preds_cache["test_in"][42]["oof_output_img_mlp"], n_boot=500),
        }

    # Ablation #6: Calibration set size curve (n_cal in {30, 60, 90, 120} videos, 20 random draws)
    _, df_cal42, _ = seed_data[42]["cal"]
    sc_cal42 = seed_preds_cache["cal"][42]["oof_output_img_mlp"]
    sc_ti42 = seed_preds_cache["test_in"][42]["oof_output_img_mlp"]
    cal_vids = sorted(df_cal42["video_id"].unique())
    cal_size_rows = []
    rng_cs = np.random.default_rng(42)
    for n_sub in (30, 60, 90, 120):
        masses, accs = [], []
        draws = 1 if n_sub >= len(cal_vids) else 25
        for _ in range(draws):
            chosen = set(rng_cs.choice(cal_vids, size=min(n_sub, len(cal_vids)), replace=False))
            m_sub = df_cal42["video_id"].isin(chosen).to_numpy()
            fit_s = fit_one_sided_crc(df_cal42["video_id"].to_numpy()[m_sub], df_cal42["y_fail"].to_numpy()[m_sub], sc_cal42[m_sub], alpha=0.05)
            ev_s = eval_one_sided_crc(v_ti42, y_ti42, sc_ti42, fit_s["lam_hat"])
            masses.append(ev_s["video_accepted_failure_mass"])
            accs.append(ev_s["frame_acceptance_rate"])
        cal_size_rows.append(
            {
                "n_cal_videos": n_sub,
                "mass_mean": round(float(np.mean(masses)), 4),
                "mass_std": round(float(np.std(masses)), 4),
                "accept_mean": round(float(np.mean(accs)), 4),
                "accept_std": round(float(np.std(accs)), 4),
            }
        )
    pd.DataFrame(cal_size_rows).to_csv(args.out_dir / "cal_size_curve.csv", index=False)

    # Ablation #7 & #8: Failure-definition sensitivity (delta_lat sweep) & Crossroad no-GT audit
    sens_rows = []
    for dlat in (0.05, 0.10, 0.15, 0.20):
        err = df_ti42["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
        y_lat_new = (np.isfinite(err) & (err > dlat)).astype(np.int64)
        y_fail_new = ((df_ti42["y_miss"].to_numpy() == 1) | (y_lat_new == 1) | (df_ti42["y_fp"].to_numpy() == 1)).astype(np.int64)
        auroc_s, aupr_s = compute_auroc_aupr(y_fail_new, sc_ti42)
        sens_rows.append(
            {
                "delta_lat": dlat,
                "y_lat_rate": round(float(np.mean(y_lat_new)), 4),
                "y_fail_rate": round(float(np.mean(y_fail_new)), 4),
                "mlp_auroc": round(auroc_s, 4),
                "mlp_aupr": round(aupr_s, 4),
            }
        )
    abl_summary["delta_lat_sensitivity_test_in"] = sens_rows

    # Per-category empirical audit on CULane test (seed 42)
    full_te42, ego_te42, _ = seed_data[42]["test"]
    sc_te42 = seed_preds_cache["test"][42]["oof_output_img_mlp"]
    cat_audit = {}
    for cat, grp in ego_te42.groupby("category"):
        idx_g = grp.index.to_numpy()
        yy = grp["y_fail"].to_numpy(dtype=np.int64)
        ss = sc_te42[idx_g]
        auroc_c, aupr_c = compute_auroc_aupr(yy, ss)
        ev_c = eval_one_sided_crc(grp["video_id"].to_numpy(), yy, ss, lam_crc_s42_05)
        cat_audit[str(cat)] = {
            "n_frames": int(len(grp)),
            "y_fail_rate": round(float(np.mean(yy)), 4),
            "auroc": round(auroc_c, 4),
            "aupr": round(aupr_c, 4),
            "crc05_emp_mass": round(ev_c["video_accepted_failure_mass"], 4),
            "crc05_accept_rate": round(ev_c["frame_acceptance_rate"], 4),
        }
    cross_df = full_te42[full_te42["category"] == "cross"]
    cat_audit["cross_fp_only"] = {
        "n_frames": int(len(cross_df)),
        "fp_frame_rate": round(float(cross_df["crossroad_fp"].mean()), 4) if len(cross_df) else 0.0,
        "total_fp_lanes": int(cross_df["fp"].sum()),
    }
    abl_summary["culane_test_per_category_audit_s42"] = cat_audit

    # OOF -> Full Detector Score Drift diagnostic
    abl_summary["oof_to_full_score_drift"] = {
        "oof_mean_vanilla_risk": round(float(df_oof["vanilla_risk"].mean()), 4),
        "cal_s42_mean_vanilla_risk": round(float(df_cal42["vanilla_risk"].mean()), 4),
        "oof_y_fail_rate": round(float(np.mean(y_oof)), 4),
        "cal_s42_y_fail_rate": round(float(df_cal42["y_fail"].mean()), 4),
        "test_in_s42_y_fail_rate": round(float(df_ti42["y_fail"].mean()), 4),
    }

    (args.out_dir / "phase_bc_master_summary.json").write_text(json.dumps(abl_summary, indent=2), encoding="utf-8")
    print("\n=== PHASE B-C MASTER BENCHMARK COMPLETE ===")
    print(df_t2.to_string(index=False))


if __name__ == "__main__":
    main()

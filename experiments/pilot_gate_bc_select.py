"""
Pilot Gate B & Gate C Diagnostics strictly inside `D_select`
(`experiments/pilot_gate_bc_select.py`).

Anti-Leakage Protocol:
  - Monitors are trained STRICTLY on K-fold OOF predictions/features on `D_train_dedup`.
  - Hyperparameter / checkpoint early stopping uses `select_fit`.
  - Gate B paired monitor comparisons run on `select_val` (video-level cluster bootstrap 95% CIs).
  - Gate C pilot CP / Mondrian CP / One-Sided CRC diagnostics run on `select_cal -> select_val`.
  - `D_cal` and `D_test_in` are NEVER touched in this script!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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
from src.monitors import AnchorSetRowRoPEMonitor, OutputImageStatsMonitor

SCALAR_FEAT_COLS = [
    # Detector output & uncertainty features (14)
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
    # Image degradation statistics (9)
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

STAT_KEYS = SCALAR_FEAT_COLS[-9:]


def load_run_arrays(run_dirs: List[Path]) -> Tuple[pd.DataFrame, np.ndarray]:
    dfs = []
    toks = []
    for d in run_dirs:
        df = pd.read_parquet(d / "frame_predictions.parquet")
        tk = np.load(d / "row_rope_tokens_fp16.npy")
        assert len(df) == len(tk), f"Length mismatch in {d}"
        dfs.append(df)
        toks.append(tk)
    full_df = pd.concat(dfs, ignore_index=True)
    full_tok = np.concatenate(toks, axis=0)
    # Keep strictly frames with GT ego lane for failure-monitor training & evaluation
    mask = (full_df["has_gt_ego"] == 1).to_numpy()
    return full_df[mask].reset_index(drop=True), full_tok[mask]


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
) -> Tuple[nn.Module, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.cuda()

    pos_rate = float(np.mean(y_tr))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(1e-4, pos_rate)], device="cuda", dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if tok_tr is None:
        ds_tr = TensorDataset(torch.from_numpy(x_tr).float(), torch.from_numpy(y_tr).float())
    else:
        ds_tr = TensorDataset(
            torch.from_numpy(tok_tr).float(),
            torch.from_numpy(x_tr).float(),
            torch.from_numpy(y_tr).float(),
        )
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    best_aupr = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            if tok_tr is None:
                bx, by = batch[0].cuda(), batch[1].cuda()
                logits = model(bx)
            else:
                bt, bx, by = batch[0].cuda(), batch[1].cuda(), batch[2].cuda()
                logits = model(bt, bx)
            loss = criterion(logits, by)
            loss.backward()
            opt.step()
        sched.step()

        # Validate on select_fit
        model.eval()
        with torch.no_grad():
            if tok_va is None:
                val_logits = model(torch.from_numpy(x_va).float().cuda()).cpu().numpy()
            else:
                preds_va = []
                for i in range(0, len(x_va), 512):
                    bt = torch.from_numpy(tok_va[i : i + 512]).float().cuda()
                    bx = torch.from_numpy(x_va[i : i + 512]).float().cuda()
                    preds_va.append(model(bt, bx).cpu().numpy())
                val_logits = np.concatenate(preds_va, axis=0)
        _, aupr_va = compute_auroc_aupr(y_va, val_logits)
        if aupr_va > best_aupr:
            best_aupr = aupr_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, np.array([best_aupr])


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


def eval_monitor_scores(df: pd.DataFrame, scores: np.ndarray, probs: np.ndarray | None = None) -> Dict[str, object]:
    y = df["y_fail"].to_numpy(dtype=np.int64)
    vids = df["video_id"].to_numpy()
    auroc, aupr = compute_auroc_aupr(y, scores)
    aurc, eaurc = compute_aurc_eaurc(y, scores)
    sel = compute_selective_metrics(y, scores, df["tp"].to_numpy(), df["fp"].to_numpy(), df["fn"].to_numpy())
    aupr_ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, scores, n_boot=1000, seed=42)
    auroc_ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y, scores, n_boot=1000, seed=42)
    res: Dict[str, object] = {
        "aupr": round(aupr, 4),
        "aupr_ci95": [round(aupr_ci["ci_low"], 4), round(aupr_ci["ci_high"], 4)],
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(auroc_ci["ci_low"], 4), round(auroc_ci["ci_high"], 4)],
        "aurc": round(aurc, 4),
        "e_aurc": round(eaurc, 4),
        "sel_f1@80": round(100.0 * sel["sel_f1@80"], 2),
        "sel_f1@90": round(100.0 * sel["sel_f1@90"], 2),
        "sel_risk@80": round(sel["sel_risk@80"], 4),
        "sel_risk@90": round(sel["sel_risk@90"], 4),
    }
    if probs is not None:
        ece, brier = compute_ece_brier(y, probs)
        res["ece"] = round(ece, 4)
        res["brier"] = round(brier, 4)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--select-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "pilot_gate_bc_report.json")
    args = parser.parse_args()

    df_oof, tok_oof = load_run_arrays(args.oof_dirs)
    df_sel, tok_sel = load_run_arrays([args.select_dir])

    # Split D_select strictly into pre-registered select_fit / select_cal / select_val
    splits_dir = PROJECT_ROOT / "eval" / "splits"
    def _load_set(fn: str) -> set:
        return {ln.strip().lstrip("/") for ln in (splits_dir / fn).read_text(encoding="utf-8").splitlines() if ln.strip()}

    s_fit_set = _load_set("culane_select_fit.txt")
    s_cal_set = _load_set("culane_select_cal.txt")
    s_val_set = _load_set("culane_select_val.txt")

    m_fit = df_sel["frame_id"].isin(s_fit_set).to_numpy()
    m_cal = df_sel["frame_id"].isin(s_cal_set).to_numpy()
    m_val = df_sel["frame_id"].isin(s_val_set).to_numpy()

    df_fit, tok_fit = df_sel[m_fit].reset_index(drop=True), tok_sel[m_fit]
    df_cal, tok_cal = df_sel[m_cal].reset_index(drop=True), tok_sel[m_cal]
    df_val, tok_val = df_sel[m_val].reset_index(drop=True), tok_sel[m_val]

    # Standardize scalar features strictly on OOF D_train_dedup
    scaler = StandardScaler()
    x_oof = scaler.fit_transform(df_oof[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
    x_fit = scaler.transform(df_fit[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
    x_cal = scaler.transform(df_cal[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))
    x_val = scaler.transform(df_val[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32))

    y_oof = df_oof["y_fail"].to_numpy(dtype=np.int64)
    y_fit = df_fit["y_fail"].to_numpy(dtype=np.int64)
    y_val = df_val["y_fail"].to_numpy(dtype=np.int64)

    # 1. Train Logistic Regression baseline on OOF
    lr_clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    lr_clf.fit(x_oof, y_oof)
    p_lr_cal = lr_clf.predict_proba(x_cal)[:, 1]
    p_lr_val = lr_clf.predict_proba(x_val)[:, 1]

    # 2. Train OutputImageStatsMonitor MLP on OOF (early-stopped on select_fit)
    mlp_model, _ = train_torch_monitor(
        OutputImageStatsMonitor(in_dim=len(SCALAR_FEAT_COLS), hidden_dim=64),
        x_oof, y_oof, x_fit, y_fit, epochs=25, seed=42
    )
    p_mlp_cal = predict_torch_monitor(mlp_model, x_cal)
    p_mlp_val = predict_torch_monitor(mlp_model, x_val)

    # 3. Train AnchorSetRowRoPEMonitor on OOF (early-stopped on select_fit)
    rope_model, _ = train_torch_monitor(
        AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=len(SCALAR_FEAT_COLS)),
        x_oof, y_oof, x_fit, y_fit, tok_tr=tok_oof, tok_va=tok_fit, epochs=25, seed=42
    )
    p_rope_cal = predict_torch_monitor(rope_model, x_cal, tok_cal)
    p_rope_val = predict_torch_monitor(rope_model, x_val, tok_val)

    # Gate B evaluation on select_val
    monitors_val = {
        "vanilla_risk": (df_val["vanilla_risk"].to_numpy(dtype=np.float64), None),
        "ego_h_loc_mean": (df_val["ego_h_loc_mean"].to_numpy(dtype=np.float64), None),
        "ego_energy_mean": (df_val["ego_energy_mean"].to_numpy(dtype=np.float64), None),
        "oof_logreg": (p_lr_val, p_lr_val),
        "oof_output_img_mlp": (p_mlp_val, p_mlp_val),
        "oof_anchor_set_row_rope": (p_rope_val, p_rope_val),
    }

    gate_b_metrics = {name: eval_monitor_scores(df_val, sc, pr) for name, (sc, pr) in monitors_val.items()}

    vids_val = df_val["video_id"].to_numpy()
    diff_rope_vs_mlp_aupr = paired_video_bootstrap_diff_ci(
        vids_val, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_val, p_rope_val, p_mlp_val, n_boot=2000, seed=42
    )
    diff_rope_vs_mlp_auroc = paired_video_bootstrap_diff_ci(
        vids_val, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y_val, p_rope_val, p_mlp_val, n_boot=2000, seed=42
    )
    diff_mlp_vs_vanilla_aupr = paired_video_bootstrap_diff_ci(
        vids_val, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_val, p_mlp_val, df_val["vanilla_risk"].to_numpy(), n_boot=2000, seed=42
    )

    gate_b_passed_rope = bool(
        diff_rope_vs_mlp_aupr["point"] >= 0.05
        and diff_rope_vs_mlp_aupr["ci_low"] > 0.0
        and diff_rope_vs_mlp_auroc["point"] >= 0.0
    )

    # Pick winning monitor for Gate C pilot diagnostics
    best_cal_scores = p_rope_cal if gate_b_passed_rope else p_mlp_cal
    best_val_scores = p_rope_val if gate_b_passed_rope else p_mlp_val
    best_name = "oof_anchor_set_row_rope" if gate_b_passed_rope else "oof_output_img_mlp"

    # Gate C pilot diagnostics: One-Sided Video-Level CRC (select_cal -> select_val)
    crc_results = {}
    for alpha in (0.05, 0.10, 0.15):
        fit_c = fit_one_sided_crc(df_cal["video_id"].to_numpy(), df_cal["y_fail"].to_numpy(), best_cal_scores, alpha=alpha)
        ev_c = eval_one_sided_crc(df_val["video_id"].to_numpy(), y_val, best_val_scores, fit_c["lam_hat"])
        crc_results[f"alpha_{alpha:.2f}"] = {"fit": fit_c, "eval_select_val": ev_c}

    # Gate C pilot diagnostics: Global vs Mondrian Corridor on matched ego-lane near-field residuals
    part = ImageStatsPartitioner.load(splits_dir / "partitioner_g3_stats.json")
    def _assign_groups(d: pd.DataFrame) -> np.ndarray:
        vmap = {
            str(vid): part.predict_one({k: float(g[k].mean()) for k in STAT_KEYS})
            for vid, g in d.groupby("video_id")
        }
        return d["video_id"].map(vmap).to_numpy(dtype=np.int64)

    g_cal = _assign_groups(df_cal)
    g_val = _assign_groups(df_val)

    q_global = fit_video_mondrian_corridor(
        df_cal["video_id"].to_numpy(), np.zeros(len(df_cal), dtype=np.int64), df_cal["matched_ego_max_norm_err"].to_numpy(), alpha=0.10, min_group_n=9
    )
    q_mond = fit_video_mondrian_corridor(
        df_cal["video_id"].to_numpy(), g_cal, df_cal["matched_ego_max_norm_err"].to_numpy(), alpha=0.10, min_group_n=9
    )

    report = {
        "n_oof_frames": int(len(df_oof)),
        "oof_failure_rate": round(float(np.mean(y_oof)), 4),
        "select_val_frames": int(len(df_val)),
        "select_val_videos": int(df_val["video_id"].nunique()),
        "select_val_failure_rate": round(float(np.mean(y_val)), 4),
        "gate_b_monitors_select_val": gate_b_metrics,
        "gate_b_paired_tests": {
            "rope_minus_mlp_aupr": diff_rope_vs_mlp_aupr,
            "rope_minus_mlp_auroc": diff_rope_vs_mlp_auroc,
            "mlp_minus_vanilla_aupr": diff_mlp_vs_vanilla_aupr,
            "gate_b_retain_row_rope": gate_b_passed_rope,
            "selected_monitor_for_gate_c": best_name,
        },
        "gate_c_pilot_crc_select_cal_to_val": crc_results,
        "gate_c_pilot_corridor_alpha10": {
            "global": q_global,
            "mondrian_g3": q_mond,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""
Standalone Reproducible Learn-Then-Test (LTT) Audit with Strictly Data-Independent / D_select-Fixed Grids
(`experiments/run_ltt_dselect_fixed.py`).

NOTE (P2-26): The reusable helper `run_ltt_on_fixed_grid(...)` is the active Stage-2 LTT engine
imported by `experiments/run_stage2_logreg_ops.py` (which runs on strict session-disjoint OOF with
24-param LogReg & seeded MLP). The standalone `main()` below ran on legacy Stage-1 `phase_b_oof3_preds`
and is SUPERSEDED; use `experiments/run_stage2_logreg_ops.py` to regenerate current Stage-2 LTT outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import binom
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_stats import IMAGE_STAT_KEYS
from src.monitors import OutputImageStatsMonitor
from src.ufldv2_extractor import DETECTOR_STAT_KEYS

ALL_COLS = list(DETECTOR_STAT_KEYS) + list(IMAGE_STAT_KEYS)


def _kl_bernoulli(a: float, b: float) -> float:
    a = min(max(a, 1e-12), 1.0 - 1e-12)
    b = min(max(b, 1e-12), 1.0 - 1e-12)
    return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))


def hoeffding_p_value(z_bar: float, n: int) -> float:
    """One-sided Hoeffding p-value for H0: E[Z_v] > 0 where Z_v has range 1.0."""
    if z_bar >= 0.0:
        return 1.0
    return float(math.exp(-2.0 * n * (z_bar ** 2)))


def hoeffding_bentkus_p_value(u_bar: float, alpha_sel: float, n: int) -> float:
    """
    One-sided Hoeffding-Bentkus p-value for H0: E[U_v] > alpha_sel where U_v in [0, 1].
    Here U_v(lam) = Z_v(lam) + alpha_sel = mean_t[(Y_t - alpha_sel) 1{c_t > lam}] + alpha_sel in [0, 1].
    """
    if u_bar >= alpha_sel:
        return 1.0
    p_hoeff_kl = math.exp(-n * _kl_bernoulli(u_bar, alpha_sel))
    k = int(math.ceil(n * u_bar))
    p_bentkus = math.e * float(binom.cdf(k, n, alpha_sel))
    return float(min(1.0, p_hoeff_kl, p_bentkus))


def run_ltt_on_fixed_grid(
    video_ids: np.ndarray,
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    grid_lams: np.ndarray,
    alpha_sel: float,
    delta: float = 0.05,
) -> Dict[str, object]:
    vids = np.asarray(video_ids)
    y = np.asarray(y_fail, dtype=np.float64)
    c = -np.asarray(risk_scores, dtype=np.float64)

    unique_vids, inv = np.unique(vids, return_inverse=True)
    n = len(unique_vids)
    vid_sizes = np.bincount(inv).astype(np.float64)
    n_grid = len(grid_lams)
    bonf_thresh = delta / float(n_grid)

    grid_trace: List[Dict[str, float]] = []
    valid_hoeff = []
    valid_hb = []

    for lam in grid_lams:
        lam_f = float(lam)
        acc = (c > lam_f).astype(np.float64)
        z_frame = (y - alpha_sel) * acc
        z_vid = np.bincount(inv, weights=z_frame, minlength=n) / vid_sizes
        z_bar = float(np.mean(z_vid))
        u_bar = float(np.clip(z_bar + alpha_sel, 0.0, 1.0))

        p_h = hoeffding_p_value(z_bar, n)
        p_hb = hoeffding_bentkus_p_value(u_bar, alpha_sel, n)
        acc_rate = float(np.mean(acc))
        cond_risk = float(np.mean(y[acc > 0.5])) if np.any(acc > 0.5) else float("nan")

        # Require non-trivial acceptance (acc_rate > 0) for a usable threshold
        if p_h <= bonf_thresh and acc_rate > 0.0:
            valid_hoeff.append((lam_f, z_bar, p_h, acc_rate))
        if p_hb <= bonf_thresh and acc_rate > 0.0:
            valid_hb.append((lam_f, z_bar, p_hb, acc_rate))

        grid_trace.append(
            {
                "lam": round(lam_f, 6),
                "cal_accept_rate": round(acc_rate, 4),
                "cal_cond_risk": round(cond_risk, 4) if np.isfinite(cond_risk) else None,
                "z_bar": round(z_bar, 6),
                "p_hoeffding": round(p_h, 6),
                "p_hoeffding_bentkus": round(p_hb, 6),
            }
        )

    grid_hash = hashlib.sha256(np.round(grid_lams, 8).tobytes()).hexdigest()[:16]
    return {
        "alpha_sel": alpha_sel,
        "delta": delta,
        "n_cal_videos": int(n),
        "n_grid": int(n_grid),
        "bonferroni_alpha": bonf_thresh,
        "grid_sha256": grid_hash,
        "hoeffding_found_non_trivial": len(valid_hoeff) > 0,
        "hoeffding_n_valid": len(valid_hoeff),
        "hoeffding_min_p": round(min(g["p_hoeffding"] for g in grid_trace), 6),
        "hb_found_non_trivial": len(valid_hb) > 0,
        "hb_n_valid": len(valid_hb),
        "hb_min_p": round(min(g["p_hoeffding_bentkus"] for g in grid_trace), 6),
        "best_hoeffding_lam": min(valid_hoeff, key=lambda x: x[0])[0] if valid_hoeff else None,
        "best_hb_lam": min(valid_hb, key=lambda x: x[0])[0] if valid_hb else None,
        "grid_trace": grid_trace,
    }


def _train_or_load_mlp_for_seed(
    df_oof_ego: pd.DataFrame,
    df_sel_ego: pd.DataFrame,
    s_fit_set: set[str],
    seed: int,
) -> tuple[OutputImageStatsMonitor, StandardScaler]:
    x_oof = df_oof_ego[ALL_COLS].to_numpy(dtype=np.float32)
    y_oof = df_oof_ego["y_fail"].to_numpy(dtype=np.int64)
    scaler = StandardScaler().fit(x_oof)
    x_oof_s = scaler.transform(x_oof)

    m_sfit = df_sel_ego["frame_id"].isin(s_fit_set).to_numpy()
    x_va = scaler.transform(df_sel_ego[ALL_COLS].to_numpy(dtype=np.float32))[m_sfit]
    y_va = df_sel_ego["y_fail"].to_numpy(dtype=np.int64)[m_sfit]

    # Use saved s42 artifact verbatim when seed == 42, else train identically on seed's own select_fit
    ckpt_42 = PROJECT_ROOT / "experiments/phase_bc_artifacts/monitor_mlp_s42.pt"
    if seed == 42 and ckpt_42.exists():
        bundle = torch.load(ckpt_42, map_location="cpu", weights_only=False)
        model = OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64).eval()
        model.load_state_dict(bundle["state_dict"])
        scaler.mean_ = np.asarray(bundle["scaler_mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(bundle["scaler_scale"], dtype=np.float64)
        return model, scaler

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = torch.nn.BCEWithLogitsLoss()

    xtr_t = torch.from_numpy(x_oof_s.astype(np.float32))
    ytr_t = torch.from_numpy(y_oof.astype(np.float32))
    xva_t = torch.from_numpy(x_va.astype(np.float32)).to(dev)

    from sklearn.metrics import average_precision_score

    best_ap = -1.0
    best_sd = None
    for _ in range(25):
        model.train()
        perm = torch.randperm(len(xtr_t))
        for i in range(0, len(xtr_t), 256):
            idx = perm[i : i + 256]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xtr_t[idx].to(dev)), ytr_t[idx].to(dev))
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xva_t)).cpu().numpy()
        ap = float(average_precision_score(y_va, pv))
        if ap > best_ap:
            best_ap = ap
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    return model.cpu().eval(), scaler


@torch.no_grad()
def _predict(model: OutputImageStatsMonitor, scaler: StandardScaler, df: pd.DataFrame) -> np.ndarray:
    x = scaler.transform(df[ALL_COLS].to_numpy(dtype=np.float32))
    return torch.sigmoid(model(torch.from_numpy(x.astype(np.float32)))).numpy()


def main() -> None:
    exp_dir = PROJECT_ROOT / "experiments"
    splits_dir = PROJECT_ROOT / "eval/splits"
    s_fit_set = {
        ln.strip().lstrip("/")
        for ln in (splits_dir / "culane_select_fit.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    df_oof = pd.concat(
        [pd.read_parquet(exp_dir / f"phase_b_oof3_preds_f{k}/frame_predictions.parquet") for k in range(3)],
        ignore_index=True,
    )
    df_oof_ego = df_oof[df_oof["has_gt_ego"] == 1].reset_index(drop=True)

    results: Dict[str, object] = {
        "protocol": "Strictly D_cal-independent candidate grids (|Lambda|=20, delta=0.05, right-continuous c > lam)",
        "seeds": {},
    }

    uniform_grid = np.linspace(-0.95, 0.0, 20)

    for seed in (42, 43, 44):
        sel_path = exp_dir / f"phase_b_eval_s{seed}_select/frame_predictions.parquet"
        if not sel_path.exists():
            sel_path = exp_dir / "phase_b_eval_s42_select/frame_predictions.parquet"
        df_sel = pd.read_parquet(sel_path)
        df_sel_ego = df_sel[df_sel["has_gt_ego"] == 1].reset_index(drop=True)

        df_cal = pd.read_parquet(exp_dir / f"phase_b_eval_s{seed}_cal/frame_predictions.parquet")
        df_cal_ego = df_cal[df_cal["has_gt_ego"] == 1].reset_index(drop=True)

        model, scaler = _train_or_load_mlp_for_seed(df_oof_ego, df_sel_ego, s_fit_set, seed)
        r_sel = _predict(model, scaler, df_sel_ego)
        r_cal = _predict(model, scaler, df_cal_ego)

        # Grid A: strictly fit on D_select (NEVER D_cal)
        dselect_grid = np.quantile(-r_sel, np.linspace(0.10, 0.98, 20))

        seed_res = {
            "select_source": sel_path.parent.name,
            "n_cal_active_clips": int(df_cal_ego["video_id"].nunique()),
            "d_select_quantiles_grid": {},
            "fixed_uniform_grid": {},
        }
        for alpha_sel in (0.05, 0.10, 0.15):
            k = f"alpha_{alpha_sel:.2f}"
            seed_res["d_select_quantiles_grid"][k] = run_ltt_on_fixed_grid(
                df_cal_ego["video_id"].to_numpy(),
                df_cal_ego["y_fail"].to_numpy(dtype=np.int64),
                r_cal,
                dselect_grid,
                alpha_sel=alpha_sel,
                delta=0.05,
            )
            seed_res["fixed_uniform_grid"][k] = run_ltt_on_fixed_grid(
                df_cal_ego["video_id"].to_numpy(),
                df_cal_ego["y_fail"].to_numpy(dtype=np.int64),
                r_cal,
                uniform_grid,
                alpha_sel=alpha_sel,
                delta=0.05,
            )
        results["seeds"][f"s{seed}"] = seed_res

    # Compact summary across 3 seeds
    summary = {}
    for gtype in ("d_select_quantiles_grid", "fixed_uniform_grid"):
        summary[gtype] = {}
        for alpha_sel in (0.05, 0.10, 0.15):
            k = f"alpha_{alpha_sel:.2f}"
            h_cnt = sum(1 for s in ("s42", "s43", "s44") if results["seeds"][s][gtype][k]["hoeffding_found_non_trivial"])
            hb_cnt = sum(1 for s in ("s42", "s43", "s44") if results["seeds"][s][gtype][k]["hb_found_non_trivial"])
            summary[gtype][k] = {
                "hoeffding_seeds_passed": f"{h_cnt}/3",
                "hb_seeds_passed": f"{hb_cnt}/3",
                "min_p_hoeffding_across_seeds": min(results["seeds"][s][gtype][k]["hoeffding_min_p"] for s in ("s42", "s43", "s44")),
                "min_p_hb_across_seeds": min(results["seeds"][s][gtype][k]["hb_min_p"] for s in ("s42", "s43", "s44")),
            }
    results["summary"] = summary

    out_path = PROJECT_ROOT / "data/stage1_ltt_dselect_fixed.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

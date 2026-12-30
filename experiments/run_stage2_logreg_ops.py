"""
Stage 2 Operational LogReg + Seeded Neural Retrain Full Statistical Benchmark Pipeline
(`experiments/run_stage2_logreg_ops.py`).

Closes B2, B4, B6, P2-4, P2-14, P2-16, P2-17, P2-21, P2-22, P2-23, P2-24, P2-31, P2-33, P2-34:
  - B2: Promotes 24-param Strict OOF LogReg to primary operational head across ALL downstream
        analyses (corridors, conditional/LOSO CRC, full-frame causal EMA, LTT, 3-state matrix,
        per-category CIs, matched-size OOF control, feature-group ablation), while retaining
        seeded MLP/DeepSets/Row-RoPE as sensitivity comparisons.
  - P2-22: Fixes RNG seeding BEFORE neural module instantiation (`train_torch_monitor_seeded`)
        and retrains MLP / DeepSets / Row-RoPE x 3 seeds x 2 architectures + matched-size &
        feature-group MLPs.
  - P2-23: Saves ALL head artifacts (LogReg, seeded MLP, seeded DeepSets, seeded Row-RoPE)
        with scalers and strict CRC@0.05 thresholds to `experiments/stage2_artifacts/`.
  - P2-21: Evaluates D_select head selection strictly on `select_cal_val` (untouched by
        early stopping) and `select_val`, in addition to `select_all`.
  - P2-31: Adds two stronger baselines evaluated on identical splits:
        (1) Mahalanobis OOD distance (fit on OOF usable y_fail=0 frames in 23-d feature space)
        (2) 3-Seed Detector Deep Ensemble (3x inference compute, mean vanilla risk across s42..44).
  - P2-16 & P2-14: Recomputes Naive Frame i.i.d. CP and apples-to-apples unfiltered Global vs.
        Mondrian G=3 Video CP (Gate C audit) natively in Stage 2 for both architectures.
  - B6: Computes complete full-frame 3-state confusion matrices over ALL 15,166 D_test_in frames
        (including 1,318 no-GT frames) and ALL 34,680 CULane test frames (including 3,122
        Crossroad and 812 non-crossroad no-GT frames) for both architectures.

Outputs:
  - `data/stage2_logreg_ufldv2_benchmark.json`
  - `data/stage2_logreg_ufldv2_table2.csv`
  - `data/stage2_logreg_ufldv2_ltt_dselect.json`
  - `data/stage2_logreg_seglane_benchmark.json`
  - `data/stage2_logreg_seglane_table2.csv`
  - `data/stage2_logreg_seglane_ltt_dselect.json`
  - `data/stage2_logreg_per_category_cis.json`
  - `data/stage2_logreg_risk_coverage_curves.csv`
  - `data/stage2_logreg_cal_size_curve.csv`
  - `data/stage2_strict_oof_audit.json` (updated P2-24 clarity)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.audit_culane import parse_culane_path
from eval.metrics import (
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_ece_brier,
    compute_selective_metrics,
    eval_one_sided_crc,
    fit_one_sided_crc,
)
from experiments.run_ltt_dselect_fixed import run_ltt_on_fixed_grid
from experiments.run_stage1_comprehensive_audits import (
    ALL_COLS,
    GROUP_NAMES,
    _assign_unfiltered_groups,
    _build_clip_to_session_map,
    _driver_and_exposure_weight,
    _load_split,
    _session_ids_from_frame_ids,
    apply_full_frame_causal_ema,
    eval_crc_with_exposure,
    fit_platt,
    measure_full_frame_chattering,
    paired_delta_ci,
    predict_torch,
)
from experiments.run_stage2_per_category_and_sync_dump import load_culane_test_categories
from src.image_stats import IMAGE_STAT_KEYS, ImageStatsPartitioner
from src.monitors import (
    AnchorSetRowRoPEMonitor,
    DeepSetsLaneMonitor,
    OutputImageStatsMonitor,
    TemperatureScaler,
)
from src.ufldv2_extractor import DETECTOR_STAT_KEYS


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_torch_monitor_seeded(
    model_fn: Callable[[], nn.Module],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    tok_tr: np.ndarray | None = None,
    tok_va: np.ndarray | None = None,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    """Fix P2-22: set all RNG seeds BEFORE instantiating the neural network module."""
    set_all_seeds(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    xtr_t = torch.from_numpy(x_tr.astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.float32))
    xva_t = torch.from_numpy(x_va.astype(np.float32)).to(dev)
    ttr_t = torch.from_numpy(tok_tr.astype(np.float32)) if tok_tr is not None else None
    tva_t = torch.from_numpy(tok_va.astype(np.float32)).to(dev) if tok_va is not None else None

    best_ap = -1.0
    best_sd = None
    n = len(xtr_t)
    gen = torch.Generator()
    gen.manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            xb = xtr_t[idx].to(dev)
            yb = ytr_t[idx].to(dev)
            if ttr_t is None:
                logits = model(xb)
            else:
                logits = model(ttr_t[idx].to(dev), xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            if tva_t is None:
                pv = torch.sigmoid(model(xva_t)).cpu().numpy()
            else:
                pv_list = []
                for j in range(0, len(xva_t), 512):
                    pv_list.append(torch.sigmoid(model(tva_t[j : j + 512], xva_t[j : j + 512])).cpu().numpy())
                pv = np.concatenate(pv_list, axis=0)
        ap = float(average_precision_score(y_va, pv))
        if ap > best_ap:
            best_ap = ap
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model.cpu().eval()


def fit_mahalanobis_ood(x_oof_usable: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Ledoit-Wolf regularized Gaussian on OOF usable (y_fail=0) frames (unsupervised OOD baseline)."""
    lw = LedoitWolf().fit(x_oof_usable.astype(np.float64))
    return lw.location_.astype(np.float64), lw.precision_.astype(np.float64)


def score_mahalanobis_ood(x: np.ndarray, mu: np.ndarray, prec: np.ndarray) -> np.ndarray:
    diff = x.astype(np.float64) - mu[None, :]
    d2 = np.einsum("ij,jk,ik->i", diff, prec, diff)
    return np.sqrt(np.maximum(d2, 0.0))


def _q_conformal(vals: List[float], alpha: float) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(arr[min(k - 1, n - 1)]) if k <= n else float("inf")


def _compute_naive_and_mondrian_cp(
    seed_data: Dict[int, Dict[str, tuple]],
    part: ImageStatsPartitioner,
    seeds: List[int],
) -> Dict[str, object]:
    """
    Recompute natively in Stage 2:
      1. Naive Frame i.i.d. CP (P2-16)
      2. Unfiltered Global Video CP vs. Mondrian G=3 Video CP (P2-14 apples-to-apples Gate C audit)
    """
    naive_by_a = {a: [] for a in (0.05, 0.10, 0.15)}
    global_by_a = {a: [] for a in (0.05, 0.10, 0.15)}
    mond_by_a = {a: [] for a in (0.05, 0.10, 0.15)}

    for s in seeds:
        df_cf, df_ce, _, _ = seed_data[s]["cal"]
        df_tf, df_te, _, _ = seed_data[s]["test_in"]
        vg_cal = _assign_unfiltered_groups(df_cf, part)
        vg_te = _assign_unfiltered_groups(df_tf, part)

        cal_fr = df_ce["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
        cal_fr = cal_fr[np.isfinite(cal_fr)]
        te_fr = df_te["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
        te_fr = te_fr[np.isfinite(te_fr)]

        def _vid_max(df_e: pd.DataFrame) -> Dict[str, float]:
            res = {}
            for v, g in df_e.groupby("video_id"):
                r = g["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
                r = r[np.isfinite(r)]
                if len(r) > 0:
                    res[str(v)] = float(np.max(r))
            return res

        cal_vm = _vid_max(df_ce)
        te_vm = _vid_max(df_te)

        for a in (0.05, 0.10, 0.15):
            # 1) Naive Frame i.i.d. CP
            q_fr = _q_conformal(cal_fr.tolist(), a)
            fr_cov = float(np.mean(te_fr <= q_fr))
            vj_cov_naive = float(np.mean([rv <= q_fr for rv in te_vm.values()]))
            naive_by_a[a].append({"seed": s, "q_hat": q_fr, "frame_cov": fr_cov, "video_joint_cov": vj_cov_naive})

            # 2) Global Video CP (unfiltered G=3 evaluation)
            q_glob = _q_conformal(list(cal_vm.values()), a)
            jcov_g = float(np.mean([rv <= q_glob for rv in te_vm.values()]))
            gcovs_g = {
                GROUP_NAMES[g]: float(np.mean([rv <= q_glob for v, rv in te_vm.items() if vg_te[v] == g]))
                for g in (0, 1, 2)
                if any(vg_te[v] == g for v in te_vm)
            }
            global_by_a[a].append({
                "seed": s, "q_hat": q_glob, "video_joint_cov": jcov_g,
                "worst_group_cov": min(gcovs_g.values()), "group_covs": gcovs_g,
            })

            # 3) Mondrian G=3 Video CP (same unfiltered clip partitioner g(X_v))
            q_by_g = {}
            for g in (0, 1, 2):
                vals_g = [rv for v, rv in cal_vm.items() if vg_cal[v] == g]
                q_by_g[g] = _q_conformal(vals_g, a)
            hits_m = [rv <= q_by_g[vg_te[v]] for v, rv in te_vm.items()]
            jcov_m = float(np.mean(hits_m))
            mw_m = float(np.mean([q_by_g[vg_te[v]] for v in te_vm]))
            gcovs_m = {
                GROUP_NAMES[g]: float(np.mean([rv <= q_by_g[g] for v, rv in te_vm.items() if vg_te[v] == g]))
                for g in (0, 1, 2)
                if any(vg_te[v] == g for v in te_vm)
            }
            mond_by_a[a].append({
                "seed": s, "mean_width": mw_m, "video_joint_cov": jcov_m,
                "worst_group_cov": min(gcovs_m.values()), "group_covs": gcovs_m,
                "q_by_group": {GROUP_NAMES[g]: round(q_by_g[g], 4) for g in (0, 1, 2)},
            })

    out = {"naive_frame_iid_cp_3seed": {}, "gate_c_unfiltered_global_vs_mondrian_3seed": {}}
    for a in (0.05, 0.10, 0.15):
        ak = f"cp_alpha_{a:.2f}"
        out["naive_frame_iid_cp_3seed"][ak] = {
            "q_hat_mean": round(float(np.mean([d["q_hat"] for d in naive_by_a[a]])), 4),
            "q_hat_std": round(float(np.std([d["q_hat"] for d in naive_by_a[a]], ddof=1)), 4),
            "video_joint_cov_mean": round(float(np.mean([d["video_joint_cov"] for d in naive_by_a[a]])), 4),
            "frame_cov_mean": round(float(np.mean([d["frame_cov"] for d in naive_by_a[a]])), 4),
            "per_seed": naive_by_a[a],
        }
        gw = float(np.mean([d["worst_group_cov"] for d in global_by_a[a]]))
        mw = float(np.mean([d["worst_group_cov"] for d in mond_by_a[a]]))
        out["gate_c_unfiltered_global_vs_mondrian_3seed"][ak] = {
            "global_video_joint_cov_mean": round(float(np.mean([d["video_joint_cov"] for d in global_by_a[a]])), 4),
            "global_worst_group_cov_mean": round(gw, 4),
            "global_q_hat_mean": round(float(np.mean([d["q_hat"] for d in global_by_a[a]])), 4),
            "mondrian_video_joint_cov_mean": round(float(np.mean([d["video_joint_cov"] for d in mond_by_a[a]])), 4),
            "mondrian_worst_group_cov_mean": round(mw, 4),
            "mondrian_mean_width": round(float(np.mean([d["mean_width"] for d in mond_by_a[a]])), 4),
            "worst_group_delta_mondrian_minus_global_pp": round(100.0 * (mw - gw), 2),
            "meets_gate_c_ge_3pp": bool(100.0 * (mw - gw) >= 3.0),
        }
    return out


def _compute_same_clip_corridors(
    seed_data: Dict[int, Dict[str, tuple]],
    preds_ego: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    head_key: str,
    part: ImageStatsPartitioner,
    seeds: List[int],
) -> Dict[str, object]:
    """Apples-to-apples same-clip CRC@0.05-accepted corridors (P2-17 clean keys)."""
    res = {"head": head_key, "crc_lambda_alpha": 0.05, "cp_levels": {}}
    for a_cp in (0.05, 0.10, 0.15):
        per_s = []
        for s in seeds:
            _, df_ce, _, _ = seed_data[s]["cal"]
            df_tf, df_te, _, _ = seed_data[s]["test_in"]
            vg_te = _assign_unfiltered_groups(df_tf, part)
            sc_c = preds_ego["cal"][s][head_key]
            sc_t = preds_ego["test_in"][s][head_key]
            uniq_c = np.sort(df_ce["video_id"].unique())
            c1_set = set(np.random.default_rng(100 + s).choice(uniq_c, size=len(uniq_c) // 2, replace=False))
            m_c1 = df_ce["video_id"].isin(c1_set).to_numpy()
            m_c2 = ~m_c1
            lam_c1 = fit_one_sided_crc(
                df_ce["video_id"].to_numpy()[m_c1],
                df_ce["y_fail"].to_numpy(dtype=np.int64)[m_c1],
                sc_c[m_c1],
                alpha=0.05,
            )["lam_hat"]

            df_c2 = df_ce[m_c2].copy()
            df_c2["acc"] = (-sc_c[m_c2] > lam_c1)
            df_te2 = df_te.copy()
            df_te2["acc"] = (-sc_t > lam_c1)

            def _vmax(sub_df: pd.DataFrame, only_acc: bool) -> Dict[str, float]:
                d = sub_df[sub_df["acc"]] if only_acc else sub_df
                out_m = {}
                for v, g in d.groupby("video_id"):
                    r = g["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
                    r = r[np.isfinite(r)]
                    if len(r) > 0:
                        out_m[str(v)] = float(np.max(r))
                return out_m

            c2_acc = _vmax(df_c2, True)
            te_acc = _vmax(df_te2, True)
            c2_uncond = {v: _vmax(df_c2[df_c2["video_id"] == v], False)[v] for v in c2_acc}

            q_acc = _q_conformal(list(c2_acc.values()), a_cp)
            q_unc = _q_conformal(list(c2_uncond.values()), a_cp)
            cov_acc = float(np.mean([rv <= q_acc for rv in te_acc.values()]))
            grp_covs = {
                GROUP_NAMES[g]: float(np.mean([rv <= q_acc for v, rv in te_acc.items() if vg_te[v] == g]))
                for g in (0, 1, 2)
                if any(vg_te[v] == g for v in te_acc)
            }
            per_s.append({
                "seed": s,
                "q_crc_accepted": round(q_acc, 4),
                "q_same_clips_uncond": round(q_unc, 4),
                "shrink_pct": round(100.0 * (1.0 - q_acc / max(1e-8, q_unc)), 2),
                "cov_crc_accepted": round(cov_acc, 4),
                "worst_group_cov": round(min(grp_covs.values()), 4) if grp_covs else float("nan"),
                "group_covs": {k: round(v, 4) for k, v in grp_covs.items()},
                "n_cal2_acc_clips": len(c2_acc),
                "n_te_acc_clips": len(te_acc),
            })
        q_acc_m = float(np.mean([d["q_crc_accepted"] for d in per_s]))
        q_unc_m = float(np.mean([d["q_same_clips_uncond"] for d in per_s]))
        res["cp_levels"][f"cp_alpha_{a_cp:.2f}"] = {
            "crc_lambda_alpha": 0.05,
            "cp_target_coverage": round(1.0 - a_cp, 2),
            "q_crc_accepted_mean": round(q_acc_m, 4),
            "q_crc_accepted_std": round(float(np.std([d["q_crc_accepted"] for d in per_s], ddof=1)), 4),
            "q_same_clips_uncond_mean": round(q_unc_m, 4),
            "shrink_pct_from_means": round(100.0 * (1.0 - q_acc_m / max(1e-8, q_unc_m)), 1),
            "full_band_meters_3p5m_lane": round(2.0 * q_acc_m * 3.5, 2),
            "ratio_to_delta_lat_0p15": round(q_acc_m / 0.15, 2),
            "cov_crc_accepted_mean": round(float(np.mean([d["cov_crc_accepted"] for d in per_s])), 4),
            "worst_group_cov_mean": round(float(np.mean([d["worst_group_cov"] for d in per_s])), 4),
            "n_te_acc_clips_mean": round(float(np.mean([d["n_te_acc_clips"] for d in per_s])), 2),
            "n_te_acc_clips_pct": round(100.0 * float(np.mean([d["n_te_acc_clips"] for d in per_s])) / 118.0, 1),
            "per_seed": per_s,
        }
    return res


def _compute_full_3state(
    df_f: pd.DataFrame,
    risk_full: np.ndarray,
    lam_hat: float,
    split_name: str,
    frame_to_cats: Dict[str, List[str]] | None = None,
) -> Dict[str, object]:
    """Complete B6 full-frame 3-state confusion matrix including ALL no-GT frames."""
    acc_f = (-risk_full > lam_hat)
    has_gt = (df_f["has_gt_ego"].to_numpy() == 1)
    y_f = df_f["y_fail"].to_numpy(dtype=np.int64)
    fp_cnt = df_f["fp"].to_numpy(dtype=np.int64)

    m_usable = has_gt & (y_f == 0)
    m_hazard = has_gt & (y_f == 1)
    m_nogt = ~has_gt

    entry: Dict[str, object] = {
        "total_frames": int(len(df_f)),
        "gt_ego_frames": int(np.sum(has_gt)),
        "no_gt_ego_frames": int(np.sum(m_nogt)),
        "usable_total": int(np.sum(m_usable)),
        "usable_accepted": int(np.sum(m_usable & acc_f)),
        "usable_false_disengage": int(np.sum(m_usable & ~acc_f)),
        "usable_accept_rate": round(float(np.sum(m_usable & acc_f)) / max(1, int(np.sum(m_usable))), 4),
        "hazard_total": int(np.sum(m_hazard)),
        "hazard_accepted": int(np.sum(m_hazard & acc_f)),
        "hazard_caught": int(np.sum(m_hazard & ~acc_f)),
        "hazard_catch_rate": round(float(np.sum(m_hazard & ~acc_f)) / max(1, int(np.sum(m_hazard))), 4),
        "benign_nogt_all": {
            "n_frames": int(np.sum(m_nogt)),
            "accepted": int(np.sum(m_nogt & acc_f)),
            "abstained": int(np.sum(m_nogt & ~acc_f)),
            "abstain_rate": round(float(np.sum(m_nogt & ~acc_f)) / max(1, int(np.sum(m_nogt))), 4),
            "raw_fp_frames": int(np.sum(m_nogt & (fp_cnt > 0))),
            "accepted_fp_frames": int(np.sum(m_nogt & acc_f & (fp_cnt > 0))),
            "raw_fp_lanes": int(np.sum(fp_cnt[m_nogt])),
            "accepted_fp_lanes": int(np.sum(fp_cnt[m_nogt & acc_f])),
            "cond_fp_among_accepted": round(
                float(np.sum(m_nogt & acc_f & (fp_cnt > 0))) / max(1, int(np.sum(m_nogt & acc_f))), 4
            ) if int(np.sum(m_nogt & acc_f)) > 0 else None,
        },
        "overall_all_frames_accepted": int(np.sum(acc_f)),
        "overall_all_frames_abstained": int(np.sum(~acc_f)),
        "overall_all_frames_accept_rate": round(float(np.mean(acc_f)), 4),
    }

    if split_name == "test" and frame_to_cats is not None:
        rels = df_f["frame_id"].astype(str).str.lstrip("/").tolist()
        is_cross = np.array(["cross" in frame_to_cats.get(r, []) for r in rels], dtype=bool)
        m_nc_nogt = m_nogt & (~is_cross)

        def _nogt_block(mask: np.ndarray) -> Dict[str, object]:
            n_tot = int(np.sum(mask))
            acc_n = int(np.sum(mask & acc_f))
            raw_fp_fr = int(np.sum(mask & (fp_cnt > 0)))
            acc_fp_fr = int(np.sum(mask & acc_f & (fp_cnt > 0)))
            raw_lanes = int(np.sum(fp_cnt[mask]))
            acc_lanes = int(np.sum(fp_cnt[mask & acc_f]))
            return {
                "n_frames": n_tot,
                "accepted": acc_n,
                "abstained": n_tot - acc_n,
                "abstain_rate": round((n_tot - acc_n) / max(1, n_tot), 4),
                "raw_fp_frames": raw_fp_fr,
                "raw_fp_frame_rate": round(raw_fp_fr / max(1, n_tot), 4),
                "accepted_fp_frames": acc_fp_fr,
                "accepted_fp_frame_rate": round(acc_fp_fr / max(1, n_tot), 4),
                "raw_fp_lanes": raw_lanes,
                "accepted_fp_lanes": acc_lanes,
                "frame_fp_reduction_pct": round(100.0 * (1.0 - acc_fp_fr / max(1, raw_fp_fr)), 2),
                "lane_fp_reduction_pct": round(100.0 * (1.0 - acc_lanes / max(1, raw_lanes)), 2),
                "cond_fp_among_accepted": round(acc_fp_fr / max(1, acc_n), 4) if acc_n > 0 else None,
            }

        entry["crossroad_3122"] = _nogt_block(is_cross)
        entry["non_crossroad_nogt_812"] = _nogt_block(m_nc_nogt)
    return entry


def _clip_bootstrap_category(df_cat: pd.DataFrame, lam_hat: float, n_boot: int = 1000, seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    groups = []
    for _, g in df_cat.groupby("video_id", sort=False):
        y = g["y_fail"].to_numpy(dtype=np.int32)
        s = g["risk"].to_numpy(dtype=np.float64)
        acc = (-s > lam_hat).astype(np.float64)
        groups.append((y, s, float(np.mean(y * acc)), float(np.mean(acc))))
    n_clips = len(groups)
    y_all = df_cat["y_fail"].to_numpy(dtype=np.int32)
    s_all = df_cat["risk"].to_numpy(dtype=np.float64)
    acc_all = (-s_all > lam_hat).astype(np.float64)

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


def _compute_rc_curve(y: np.ndarray, risk: np.ndarray, covs: np.ndarray) -> np.ndarray:
    order = np.argsort(risk)
    y_sorted = y[order]
    n = len(y_sorted)
    return np.asarray([float(np.mean(y_sorted[: max(1, int(round(c * n)))])) for c in covs])


def run_detector_logreg_ops(
    tag: str,
    short_name: str,
    oof_pred_prefix: str,
    eval_prefix: str,
    insample_full_dir: str,
    out_json: Path,
    out_table2_csv: Path,
    out_ltt_json: Path,
    ckpt_prefix: str,
    clip_to_sess: Dict[str, str],
    frame_to_cats: Dict[str, List[str]],
) -> Tuple[Dict[str, object], List[dict], List[dict], Dict[str, object]]:
    exp_dir = PROJECT_ROOT / "experiments"
    splits_dir = PROJECT_ROOT / "eval/splits"
    art_dir = exp_dir / "stage2_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    part = ImageStatsPartitioner.load(splits_dir / "partitioner_g3_stats.json")
    s_fit_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_fit.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    s_cal_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_cal.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    s_val_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    s_calval_set = s_cal_set | s_val_set

    print(f"\n==================== LOGREG-PRIMARY + SEEDED BENCHMARK: {tag} ====================", flush=True)
    oof_dfs_full = [pd.read_parquet(exp_dir / f"{oof_pred_prefix}_f{k}/frame_predictions.parquet") for k in range(3)]
    oof_toks_full = [np.nan_to_num(np.load(exp_dir / f"{oof_pred_prefix}_f{k}/row_rope_tokens_fp16.npy"), nan=0.0, posinf=0.0, neginf=0.0) for k in range(3)]
    df_oof_full = pd.concat(oof_dfs_full, ignore_index=True)
    for col_fix in ALL_COLS:
        if df_oof_full[col_fix].isna().any():
            df_oof_full[col_fix] = df_oof_full[col_fix].fillna(0.0)
    tok_oof_full = np.concatenate(oof_toks_full, axis=0)
    m_oof_ego = (df_oof_full["has_gt_ego"] == 1).to_numpy()
    df_oof_ego = df_oof_full[m_oof_ego].reset_index(drop=True)
    tok_oof_ego = tok_oof_full[m_oof_ego]
    y_oof = df_oof_ego["y_fail"].to_numpy(dtype=np.int64)

    scaler = StandardScaler().fit(df_oof_ego[ALL_COLS].to_numpy(dtype=np.float32))
    x_oof = scaler.transform(df_oof_ego[ALL_COLS].to_numpy(dtype=np.float32))

    # Fit Mahalanobis OOD on OOF usable (y_fail=0) standardized 23-d features
    mahal_mu, mahal_prec = fit_mahalanobis_ood(x_oof[y_oof == 0])

    seeds = [42, 43, 44]
    seed_data = {}
    det_f1 = {}
    for s in seeds:
        seed_data[s] = {}
        for sp in ("select", "cal", "test_in", "test"):
            df_f, df_e, tok_f, tok_e = _load_split(exp_dir, f"{eval_prefix}_s{s}_{sp}", require_tokens=True)
            for col_fix in ALL_COLS:
                if df_f[col_fix].isna().any():
                    df_f[col_fix] = df_f[col_fix].fillna(0.0)
                if df_e[col_fix].isna().any():
                    df_e[col_fix] = df_e[col_fix].fillna(0.0)
            if tok_f is not None:
                tok_f = np.nan_to_num(tok_f, nan=0.0, posinf=0.0, neginf=0.0)
            if tok_e is not None:
                tok_e = np.nan_to_num(tok_e, nan=0.0, posinf=0.0, neginf=0.0)
            seed_data[s][sp] = (df_f, df_e, tok_f, tok_e)
            summ = json.loads((exp_dir / f"{eval_prefix}_s{s}_{sp}/summary.json").read_text(encoding="utf-8"))
            det_f1.setdefault(sp, []).append(float(summ["overall_line_iou_f1_pct"]))

    # Fit deterministic 24-param LogReg & P2-22 seeded neural heads
    lr_clf = LogisticRegression(C=1.0, max_iter=500).fit(x_oof, y_oof)
    temp_scalers, mlp_models, deepsets_models, rope_models = {}, {}, {}, {}
    for s in seeds:
        _, df_sel_e, _, tok_sel_e = seed_data[s]["select"]
        m_sf = df_sel_e["frame_id"].isin(s_fit_set).to_numpy()
        x_sf = scaler.transform(df_sel_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sf]
        y_sf = df_sel_e["y_fail"].to_numpy(dtype=np.int64)[m_sf]
        tok_sf = tok_sel_e[m_sf]

        set_all_seeds(s)
        temp_scalers[s] = TemperatureScaler().fit_np(df_sel_e["vanilla_risk"].to_numpy()[m_sf], y_sf)
        mlp_models[s] = train_torch_monitor_seeded(
            lambda: OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15),
            x_oof, y_oof, x_sf, y_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )
        deepsets_models[s] = train_torch_monitor_seeded(
            lambda: DeepSetsLaneMonitor(row_feat_dim=8, global_feat_dim=len(ALL_COLS), hidden_dim=64),
            x_oof, y_oof, x_sf, y_sf, tok_tr=tok_oof_ego, tok_va=tok_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )
        rope_models[s] = train_torch_monitor_seeded(
            lambda: AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=len(ALL_COLS)),
            x_oof, y_oof, x_sf, y_sf, tok_tr=tok_oof_ego, tok_va=tok_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )

    preds_ego: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {sp: {} for sp in ("select", "cal", "test_in", "test")}
    preds_full_lr: Dict[str, Dict[int, np.ndarray]] = {sp: {} for sp in ("select", "cal", "test_in", "test")}
    preds_full_mlp: Dict[str, Dict[int, np.ndarray]] = {sp: {} for sp in ("select", "cal", "test_in", "test")}
    for sp in ("select", "cal", "test_in", "test"):
        for s in seeds:
            df_f, df_e, _, tok_e = seed_data[s][sp]
            x_e = scaler.transform(df_e[ALL_COLS].to_numpy(dtype=np.float32))
            x_f = scaler.transform(df_f[ALL_COLS].to_numpy(dtype=np.float32))
            preds_ego[sp][s] = {
                "vanilla_risk": df_e["vanilla_risk"].to_numpy(dtype=np.float64),
                "temp_scaling": temp_scalers[s].predict_proba_np(df_e["vanilla_risk"].to_numpy(dtype=np.float64)),
                "ego_energy_mean": df_e["ego_energy_mean"].to_numpy(dtype=np.float64),
                "ego_h_loc_mean": df_e["ego_h_loc_mean"].to_numpy(dtype=np.float64),
                "mahalanobis_ood": score_mahalanobis_ood(x_e, mahal_mu, mahal_prec),
                "oof_logreg": lr_clf.predict_proba(x_e)[:, 1],
                "oof_deepsets": predict_torch(deepsets_models[s], x_e, tok_e),
                "oof_output_img_mlp": predict_torch(mlp_models[s], x_e),
                "oof_anchor_set_row_rope": predict_torch(rope_models[s], x_e, tok_e),
            }
            preds_full_lr[sp][s] = lr_clf.predict_proba(x_f)[:, 1]
            preds_full_mlp[sp][s] = predict_torch(mlp_models[s], x_f)

    # P2-31: 3-Seed Detector Deep Ensemble (3x compute) baseline — average vanilla_risk across s42/43/44
    deep_ensemble_res = {}
    for sp in ("test_in", "test"):
        _, df_e42, _, _ = seed_data[42][sp]
        _, df_e43, _, _ = seed_data[43][sp]
        _, df_e44, _, _ = seed_data[44][sp]
        assert np.array_equal(df_e42["frame_id"].values, df_e43["frame_id"].values)
        assert np.array_equal(df_e42["frame_id"].values, df_e44["frame_id"].values)
        vr_stack = np.stack([
            df_e42["vanilla_risk"].to_numpy(dtype=np.float64),
            df_e43["vanilla_risk"].to_numpy(dtype=np.float64),
            df_e44["vanilla_risk"].to_numpy(dtype=np.float64),
        ], axis=0)
        ens_mean_risk = np.mean(vr_stack, axis=0)
        ens_std_risk = np.std(vr_stack, axis=0, ddof=1)
        # Evaluate ensemble risk against each seed's y_fail (and majority-vote y_fail)
        per_s_ens = []
        for s in seeds:
            _, df_es, _, _ = seed_data[s][sp]
            y_s = df_es["y_fail"].to_numpy(dtype=np.int64)
            roc_m, pr_m = compute_auroc_aupr(y_s, ens_mean_risk)
            aurc_m, eaurc_m = compute_aurc_eaurc(y_s, ens_mean_risk)
            ece_m, brier_m = compute_ece_brier(y_s, ens_mean_risk)
            roc_sd, pr_sd = compute_auroc_aupr(y_s, ens_std_risk)
            per_s_ens.append({
                "seed_target": s, "aupr": pr_m, "auroc": roc_m, "aurc": aurc_m, "e_aurc": eaurc_m,
                "ece": ece_m, "brier": brier_m, "std_only_aupr": pr_sd, "std_only_auroc": roc_sd,
            })
        deep_ensemble_res[sp] = {
            "aupr_mean": round(float(np.mean([d["aupr"] for d in per_s_ens])), 4),
            "aupr_std_ddof1": round(float(np.std([d["aupr"] for d in per_s_ens], ddof=1)), 4),
            "auroc_mean": round(float(np.mean([d["auroc"] for d in per_s_ens])), 4),
            "auroc_std_ddof1": round(float(np.std([d["auroc"] for d in per_s_ens], ddof=1)), 4),
            "aurc_mean": round(float(np.mean([d["aurc"] for d in per_s_ens])), 4),
            "e_aurc_mean": round(float(np.mean([d["e_aurc"] for d in per_s_ens])), 4),
            "ece_mean": round(float(np.mean([d["ece"] for d in per_s_ens])), 4),
            "brier_mean": round(float(np.mean([d["brier"] for d in per_s_ens])), 4),
            "disagreement_std_only_aupr_mean": round(float(np.mean([d["std_only_aupr"] for d in per_s_ens])), 4),
            "note": "3x detector compute (mean vanilla_risk across s42/s43/s44 evaluated against each seed's y_fail)",
        }

    # P2-23: Save ALL head artifacts (LogReg + seeded MLP/DeepSets/Row-RoPE)
    lr_lams = {}
    for s in seeds:
        _, df_cal_e, _, _ = seed_data[s]["cal"]
        fit_lr = fit_one_sided_crc(
            df_cal_e["video_id"].to_numpy(),
            df_cal_e["y_fail"].to_numpy(dtype=np.int64),
            preds_ego["cal"][s]["oof_logreg"],
            alpha=0.05,
        )
        lr_lams[f"s{s}"] = float(fit_lr["lam_hat"])
        # Save seeded neural checkpoints
        for hkey, hname, mdls in [
            ("oof_output_img_mlp", "mlp", mlp_models),
            ("oof_deepsets", "deepsets", deepsets_models),
            ("oof_anchor_set_row_rope", "row_rope", rope_models),
        ]:
            fit_h = fit_one_sided_crc(
                df_cal_e["video_id"].to_numpy(),
                df_cal_e["y_fail"].to_numpy(dtype=np.int64),
                preds_ego["cal"][s][hkey],
                alpha=0.05,
            )
            torch.save(
                {
                    "head": hkey,
                    "seeded_before_init": True,
                    "state_dict": mdls[s].state_dict(),
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                    "crc_lam_alpha05_strict_gt": float(fit_h["lam_hat"]),
                    "seed": s,
                },
                art_dir / f"{ckpt_prefix}_{hname}_s{s}.pt",
            )
    # Save primary LogReg artifact (PyTorch-loadable linear weights + numpy weights + per-seed CRC lam)
    lr_linear = nn.Linear(len(ALL_COLS), 1)
    with torch.no_grad():
        lr_linear.weight.copy_(torch.from_numpy(lr_clf.coef_.astype(np.float32)))
        lr_linear.bias.copy_(torch.from_numpy(lr_clf.intercept_.astype(np.float32)))
    torch.save(
        {
            "head": "oof_logreg",
            "C": 1.0,
            "max_iter": 500,
            "coef": lr_clf.coef_.astype(np.float64),
            "intercept": lr_clf.intercept_.astype(np.float64),
            "state_dict": lr_linear.state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "feature_cols": ALL_COLS,
            "crc_lam_alpha05_strict_gt_by_seed": lr_lams,
        },
        art_dir / f"{ckpt_prefix}_logreg.pt",
    )

    out: Dict[str, object] = {
        "detector": tag,
        "primary_operational_head": "oof_logreg",
        "neural_seeding_fixed_p2_22": True,
        "detector_f1_pct_3seed": {
            sp: {"mean": round(float(np.mean(v)), 2), "std": round(float(np.std(v, ddof=1)), 2), "per_seed": v}
            for sp, v in det_f1.items()
        },
        "oof_summary": {
            "total_frames": int(len(df_oof_full)),
            "gt_ego_frames": int(len(df_oof_ego)),
            "y_fail_rate": round(float(df_oof_ego["y_fail"].mean()), 4),
            "per_fold_f1_pct": [
                round(float(json.loads((exp_dir / f"{oof_pred_prefix}_f{k}/summary.json").read_text(encoding="utf-8"))["overall_line_iou_f1_pct"]), 2)
                for k in range(3)
            ],
        },
        "logreg_crc_lam_alpha05_strict_gt_by_seed": lr_lams,
        "deep_ensemble_3x_baseline": deep_ensemble_res,
    }

    # P2-21: Leak-free D_select head ranking strictly on select_cal+select_val (untouched by early stopping!)
    dselect_ranking = {}
    for sub_name, sub_set in [("select_cal_val", s_calval_set), ("select_val_only", s_val_set), ("select_all", None)]:
        dselect_ranking[sub_name] = {}
        for hkey in ("oof_logreg", "oof_deepsets", "oof_output_img_mlp", "oof_anchor_set_row_rope"):
            aps, rocs = [], []
            for s in seeds:
                _, df_sel_e, _, _ = seed_data[s]["select"]
                m = np.ones(len(df_sel_e), dtype=bool) if sub_set is None else df_sel_e["frame_id"].isin(sub_set).to_numpy()
                r, ap = compute_auroc_aupr(df_sel_e["y_fail"].to_numpy(dtype=np.int64)[m], preds_ego["select"][s][hkey][m])
                aps.append(ap)
                rocs.append(r)
            dselect_ranking[sub_name][hkey] = {
                "aupr_mean": round(float(np.mean(aps)), 4),
                "aupr_std": round(float(np.std(aps, ddof=1)), 4),
                "auroc_mean": round(float(np.mean(rocs)), 4),
            }
    out["d_select_head_selection_p2_21"] = dselect_ranking

    # Table 2 (3-seed ddof=1) + All-3-seed Paired Clip-Bootstrap CIs
    method_meta = [
        ("vanilla_risk", True),
        ("temp_scaling", True),
        ("ego_energy_mean", False),
        ("ego_h_loc_mean", False),
        ("mahalanobis_ood", False),
        ("oof_logreg", True),
        ("oof_deepsets", True),
        ("oof_output_img_mlp", True),
        ("oof_anchor_set_row_rope", True),
    ]
    t2_rows = []
    paired_cis = {}
    for sp in ("select", "test_in", "test"):
        paired_cis[sp] = {}
        for mname, has_prob in method_meta:
            metrics_per_seed = []
            for s in seeds:
                _, df_e, _, _ = seed_data[s][sp]
                y = df_e["y_fail"].to_numpy(dtype=np.int64)
                sc = preds_ego[sp][s][mname]
                auroc, aupr = compute_auroc_aupr(y, sc)
                aurc, eaurc = compute_aurc_eaurc(y, sc)
                sel = compute_selective_metrics(y, sc, df_e["tp"].to_numpy(), df_e["fp"].to_numpy(), df_e["fn"].to_numpy())
                ece, brier = compute_ece_brier(y, sc) if has_prob else (float("nan"), float("nan"))
                metrics_per_seed.append({
                    "aupr": aupr, "auroc": auroc, "aurc": aurc, "e_aurc": eaurc,
                    "sel_f1@80": 100.0 * sel["sel_f1@80"], "sel_f1@90": 100.0 * sel["sel_f1@90"],
                    "ece": ece, "brier": brier,
                })
            row = {"split": sp, "method": mname}
            for k in ("aupr", "auroc", "aurc", "e_aurc", "sel_f1@80", "sel_f1@90", "ece", "brier"):
                vals = [d[k] for d in metrics_per_seed]
                row[f"{k}_mean"] = round(float(np.mean(vals)), 4) if np.all(np.isfinite(vals)) else np.nan
                row[f"{k}_std_ddof1"] = round(float(np.std(vals, ddof=1)), 4) if np.all(np.isfinite(vals)) else np.nan
            t2_rows.append(row)

        if sp in ("test_in", "test"):
            for s in seeds:
                _, df_e, _, _ = seed_data[s][sp]
                y = df_e["y_fail"].to_numpy(dtype=np.int64)
                vids = df_e["video_id"].to_numpy()
                s_lr = preds_ego[sp][s]["oof_logreg"]
                s_ds = preds_ego[sp][s]["oof_deepsets"]
                s_mlp = preds_ego[sp][s]["oof_output_img_mlp"]
                paired_cis[sp][f"s{s}"] = {
                    "logreg_minus_vanilla_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "logreg_minus_entropy_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "logreg_minus_energy_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["ego_energy_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "logreg_minus_mahalanobis_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["mahalanobis_ood"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "deepsets_minus_vanilla_aupr": paired_delta_ci(vids, y, s_ds, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "deepsets_minus_entropy_aupr": paired_delta_ci(vids, y, s_ds, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_vanilla_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_entropy_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_logreg_aupr": paired_delta_ci(vids, y, s_mlp, s_lr, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "deepsets_minus_logreg_aupr": paired_delta_ci(vids, y, s_ds, s_lr, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "rope_minus_mlp_aupr": paired_delta_ci(vids, y, preds_ego[sp][s]["oof_anchor_set_row_rope"], s_mlp, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                }

    pd.DataFrame(t2_rows).to_csv(out_table2_csv, index=False)
    out["table2_paired_cis"] = paired_cis

    # Strict Right-Continuous CRC (`c > lam`): Fixed 3-Seed + 100 Exchangeable Splits
    crc_heads = ["vanilla_risk", "oof_logreg", "oof_output_img_mlp", "oof_deepsets", "oof_anchor_set_row_rope"]
    alphas = [0.05, 0.10, 0.15]
    crc_fixed = {}
    for m in crc_heads:
        crc_fixed[m] = {}
        for sp_eval in ("test_in", "test"):
            crc_fixed[m][sp_eval] = {}
            for a in alphas:
                rows_s = []
                for s in seeds:
                    _, df_cal_e, _, _ = seed_data[s]["cal"]
                    _, df_ev_e, _, _ = seed_data[s][sp_eval]
                    fit = fit_one_sided_crc(df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), preds_ego["cal"][s][m], alpha=a)
                    ev = eval_crc_with_exposure(
                        df_ev_e["video_id"].to_numpy(), df_ev_e["frame_id"].to_numpy(),
                        df_ev_e["y_fail"].to_numpy(dtype=np.int64), preds_ego[sp_eval][s][m], fit["lam_hat"],
                    )
                    rows_s.append(ev)
                agg = {}
                for k in (
                    "video_accepted_failure_mass", "frame_accepted_failure_mass", "exposure_weighted_mass",
                    "video_acceptance_rate", "frame_acceptance_rate", "exposure_weighted_accept_rate",
                    "empirical_conditional_selective_risk", "n_videos_with_ge1_accepted", "n_videos_all_abstained",
                ):
                    vals = [r[k] for r in rows_s]
                    agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
                    agg[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4)
                crc_fixed[m][sp_eval][f"alpha_{a:.2f}"] = agg
    out["crc_fixed_3seed_strict_gt"] = crc_fixed

    # 100 exchangeable 50/50 clip splits (seed=42)
    _, df_cal42_e, _, _ = seed_data[42]["cal"]
    _, df_ti42_e, _, _ = seed_data[42]["test_in"]
    df_pool_e = pd.concat([df_cal42_e, df_ti42_e], ignore_index=True)
    pool_vids = df_pool_e["video_id"].to_numpy()
    pool_fids = df_pool_e["frame_id"].to_numpy()
    pool_y = df_pool_e["y_fail"].to_numpy(dtype=np.int64)
    uniq_pool_vids = np.sort(np.unique(pool_vids))
    n_half = len(uniq_pool_vids) // 2
    rng100 = np.random.default_rng(42)
    split_cal_sets = [set(rng100.choice(uniq_pool_vids, size=n_half, replace=False)) for _ in range(100)]

    crc_100 = {"n_splits": 100, "n_pool_active_clips": int(len(uniq_pool_vids)), "methods": {}}
    for m in crc_heads:
        crc_100["methods"][m] = {}
        sc_all = np.concatenate([preds_ego["cal"][42][m], preds_ego["test_in"][42][m]], axis=0)
        for a in alphas:
            vm, fm, em, va, fa, cr, nge1 = [], [], [], [], [], [], []
            for cal_set in split_cal_sets:
                is_cal = np.array([v in cal_set for v in pool_vids], dtype=bool)
                is_te = ~is_cal
                fit = fit_one_sided_crc(pool_vids[is_cal], pool_y[is_cal], sc_all[is_cal], alpha=a)
                ev = eval_crc_with_exposure(pool_vids[is_te], pool_fids[is_te], pool_y[is_te], sc_all[is_te], fit["lam_hat"])
                vm.append(ev["video_accepted_failure_mass"])
                fm.append(ev["frame_accepted_failure_mass"])
                em.append(ev["exposure_weighted_mass"])
                va.append(ev["video_acceptance_rate"])
                fa.append(ev["frame_acceptance_rate"])
                cr.append(ev["empirical_conditional_selective_risk"])
                nge1.append(ev["n_videos_with_ge1_accepted"])
            vm_a = np.asarray(vm)
            crc_100["methods"][m][f"alpha_{a:.2f}"] = {
                "clip_mass_mean": round(float(np.mean(vm_a)), 4),
                "clip_mass_std": round(float(np.std(vm_a, ddof=1)), 4),
                "frame_mass_mean": round(float(np.mean(fm)), 4),
                "exposure_mass_mean": round(float(np.mean(em)), 4),
                "clip_acc_mean": round(float(np.mean(va)), 4),
                "frame_acc_mean": round(float(np.mean(fa)), 4),
                "cond_risk_mean": round(float(np.nanmean(cr)), 4),
                "n_videos_with_ge1_accepted_mean": round(float(np.mean(nge1)), 2),
                "frac_splits_le_alpha": round(float(np.mean(vm_a <= a)), 4),
            }
    # Add exact std vs variance reduction vs Vanilla at alpha=0.05 (prevents P2-5 ambiguity)
    van_sd = crc_100["methods"]["vanilla_risk"]["alpha_0.05"]["clip_mass_std"]
    for m in crc_heads:
        msd = crc_100["methods"][m]["alpha_0.05"]["clip_mass_std"]
        crc_100["methods"][m]["alpha_0.05"]["std_reduction_vs_vanilla_pct"] = round(100.0 * (1.0 - msd / max(1e-8, van_sd)), 1)
        crc_100["methods"][m]["alpha_0.05"]["var_reduction_vs_vanilla_pct"] = round(100.0 * (1.0 - (msd ** 2) / max(1e-8, van_sd ** 2)), 1)
    out["crc_100_splits_strict_gt"] = crc_100

    # Strictly D_cal-independent LTT — PRIMARY: oof_logreg (plus sensitivity: oof_output_img_mlp)
    uniform_grid = np.linspace(-0.95, 0.0, 20)
    ltt_res: Dict[str, object] = {"detector": tag, "primary_head": "oof_logreg", "by_head": {}}
    for hkey in ("oof_logreg", "oof_output_img_mlp"):
        h_out = {"seeds": {}, "summary": {}}
        for s in seeds:
            r_sel = preds_ego["select"][s][hkey]
            r_cal = preds_ego["cal"][s][hkey]
            _, df_cal_e, _, _ = seed_data[s]["cal"]
            dselect_grid = np.quantile(-r_sel, np.linspace(0.10, 0.98, 20))
            h_out["seeds"][f"s{s}"] = {"d_select_quantiles_grid": {}, "fixed_uniform_grid": {}}
            for a_sel in (0.05, 0.10, 0.15):
                k = f"alpha_{a_sel:.2f}"
                h_out["seeds"][f"s{s}"]["d_select_quantiles_grid"][k] = run_ltt_on_fixed_grid(
                    df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), r_cal, dselect_grid, a_sel, 0.05
                )
                h_out["seeds"][f"s{s}"]["fixed_uniform_grid"][k] = run_ltt_on_fixed_grid(
                    df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), r_cal, uniform_grid, a_sel, 0.05
                )
        for gtype in ("d_select_quantiles_grid", "fixed_uniform_grid"):
            h_out["summary"][gtype] = {}
            for a_sel in (0.05, 0.10, 0.15):
                k = f"alpha_{a_sel:.2f}"
                h_cnt = sum(1 for s in ("s42", "s43", "s44") if h_out["seeds"][s][gtype][k]["hoeffding_found_non_trivial"])
                hb_cnt = sum(1 for s in ("s42", "s43", "s44") if h_out["seeds"][s][gtype][k]["hb_found_non_trivial"])
                h_out["summary"][gtype][k] = {
                    "hoeffding_seeds_passed": f"{h_cnt}/3",
                    "hb_seeds_passed": f"{hb_cnt}/3",
                    "min_p_hoeffding": min(h_out["seeds"][s][gtype][k]["hoeffding_min_p"] for s in ("s42", "s43", "s44")),
                    "min_p_hb": min(h_out["seeds"][s][gtype][k]["hb_min_p"] for s in ("s42", "s43", "s44")),
                }
        ltt_res["by_head"][hkey] = h_out
    out_ltt_json.write_text(json.dumps(ltt_res, indent=2), encoding="utf-8")
    out["ltt_summary_logreg"] = ltt_res["by_head"]["oof_logreg"]["summary"]
    out["ltt_summary_mlp_sensitivity"] = ltt_res["by_head"]["oof_output_img_mlp"]["summary"]

    # Conditional group/session/driver + 9-session LOSO audit (PRIMARY: oof_logreg, s42, alpha=0.05)
    df_ti42_full, _, _, _ = seed_data[42]["test_in"]
    df_cal42_full, _, _, _ = seed_data[42]["cal"]
    vid_grp_ti = _assign_unfiltered_groups(df_ti42_full, part)
    ti_grps = np.array([vid_grp_ti[str(v)] for v in df_ti42_e["video_id"].values])
    ti_sess = _session_ids_from_frame_ids(df_ti42_e["frame_id"].values, clip_to_sess)
    ti_drvs, _, _ = _driver_and_exposure_weight(df_ti42_e["frame_id"].values)
    ti_y = df_ti42_e["y_fail"].to_numpy(dtype=np.int64)
    ti_vids = df_ti42_e["video_id"].to_numpy()
    ti_fids = df_ti42_e["frame_id"].to_numpy()
    pool_sess = _session_ids_from_frame_ids(pool_fids, clip_to_sess)

    def _cond_and_loso_for_head(hkey: str) -> Tuple[dict, dict, float]:
        fit05 = fit_one_sided_crc(df_cal42_e["video_id"].to_numpy(), df_cal42_e["y_fail"].to_numpy(dtype=np.int64), preds_ego["cal"][42][hkey], alpha=0.05)
        lam05 = float(fit05["lam_hat"])
        sc_ti = preds_ego["test_in"][42][hkey]

        def _sub(mask_arr: np.ndarray) -> Dict[str, object]:
            ev = eval_crc_with_exposure(ti_vids[mask_arr], ti_fids[mask_arr], ti_y[mask_arr], sc_ti[mask_arr], lam05)
            auroc, aupr = compute_auroc_aupr(ti_y[mask_arr], sc_ti[mask_arr])
            return {
                "n_gt_ego_frames": int(np.sum(mask_arr)),
                "n_active_clips": int(ev["n_eval_videos"]),
                "clip_mass": round(ev["video_accepted_failure_mass"], 4),
                "frame_mass": round(ev["frame_accepted_failure_mass"], 4),
                "exposure_mass": round(ev["exposure_weighted_mass"], 4),
                "frame_acc": round(ev["frame_acceptance_rate"], 4),
                "exceeds_005": bool(ev["video_accepted_failure_mass"] > 0.05),
                "auroc": round(auroc, 4),
                "aupr": round(aupr, 4),
            }

        cond_d = {
            "head": hkey,
            "lam_hat_alpha05": lam05,
            "by_group_g3": {GROUP_NAMES[g]: _sub(ti_grps == g) for g in (0, 1, 2)},
            "by_session": {str(sid): _sub(ti_sess == sid) for sid in sorted(np.unique(ti_sess))},
            "by_driver": {str(drv): _sub(ti_drvs == drv) for drv in sorted(np.unique(ti_drvs))},
        }

        pool_sc = np.concatenate([preds_ego["cal"][42][hkey], preds_ego["test_in"][42][hkey]], axis=0)
        loso_d = {}
        for sid in sorted(np.unique(pool_sess)):
            m_te = pool_sess == sid
            m_cal = ~m_te
            fit_lo = fit_one_sided_crc(pool_vids[m_cal], pool_y[m_cal], pool_sc[m_cal], alpha=0.05)
            ev_lo = eval_crc_with_exposure(pool_vids[m_te], pool_fids[m_te], pool_y[m_te], pool_sc[m_te], fit_lo["lam_hat"])
            loso_d[str(sid)] = {
                "n_test_clips": int(ev_lo["n_eval_videos"]),
                "clip_mass": round(ev_lo["video_accepted_failure_mass"], 4),
                "frame_acc": round(ev_lo["frame_acceptance_rate"], 4),
                "exceeds_005": bool(ev_lo["video_accepted_failure_mass"] > 0.05),
            }
        return cond_d, loso_d, lam05

    cond_lr, loso_lr, lam05_lr_42 = _cond_and_loso_for_head("oof_logreg")
    cond_mlp, loso_mlp, lam05_mlp_42 = _cond_and_loso_for_head("oof_output_img_mlp")
    out["crc_alpha05_conditional_logreg_s42"] = cond_lr
    out["loso_9session_crc_alpha05_logreg_s42"] = loso_lr
    out["crc_alpha05_conditional_mlp_sensitivity_s42"] = cond_mlp
    out["loso_9session_crc_alpha05_mlp_sensitivity_s42"] = loso_mlp

    # B4: Full-frame causal EMA (PRIMARY: LogReg; plus MLP sensitivity)
    df_sel42_full, df_sel42_e, _, _ = seed_data[42]["select"]
    m_scal = df_sel42_full["frame_id"].isin(s_cal_set).to_numpy()
    m_sval = df_sel42_full["frame_id"].isin(s_val_set).to_numpy()

    def _run_ema(preds_full_dict: Dict[str, Dict[int, np.ndarray]], hname: str) -> Dict[str, object]:
        ema_d = {"head": hname, "d_select": {}, "d_test_in_s42": {}}
        for beta in (1.0, 0.5, 0.3, 0.2):
            r_sel_e = apply_full_frame_causal_ema(df_sel42_full, preds_full_dict["select"][42], beta)
            m_sc_e = m_scal & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
            m_sv_e = m_sval & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
            fit_s = fit_one_sided_crc(df_sel42_full["video_id"].to_numpy()[m_sc_e], df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sc_e], r_sel_e[m_sc_e], alpha=0.05)
            ev_s = eval_crc_with_exposure(df_sel42_full["video_id"].to_numpy()[m_sv_e], df_sel42_full["frame_id"].to_numpy()[m_sv_e], df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_e], r_sel_e[m_sv_e], fit_s["lam_hat"])
            _, ap_s = compute_auroc_aupr(df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_e], r_sel_e[m_sv_e])
            ema_d["d_select"][f"beta_{beta:.1f}"] = {
                "select_val_aupr": round(ap_s, 4),
                "clip_mass": round(ev_s["video_accepted_failure_mass"], 4),
                "frame_acc": round(ev_s["frame_acceptance_rate"], 4),
                "chattering": measure_full_frame_chattering(df_sel42_full[m_sval], r_sel_e[m_sval], fit_s["lam_hat"]),
            }

            r_cal_e = apply_full_frame_causal_ema(df_cal42_full, preds_full_dict["cal"][42], beta)
            r_ti_e = apply_full_frame_causal_ema(df_ti42_full, preds_full_dict["test_in"][42], beta)
            m_c_e = (df_cal42_full["has_gt_ego"].to_numpy() == 1)
            m_t_e = (df_ti42_full["has_gt_ego"].to_numpy() == 1)
            fit_t = fit_one_sided_crc(df_cal42_full["video_id"].to_numpy()[m_c_e], df_cal42_full["y_fail"].to_numpy(dtype=np.int64)[m_c_e], r_cal_e[m_c_e], alpha=0.05)
            ev_t = eval_crc_with_exposure(df_ti42_full["video_id"].to_numpy()[m_t_e], df_ti42_full["frame_id"].to_numpy()[m_t_e], df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_t_e], r_ti_e[m_t_e], fit_t["lam_hat"])
            auroc_t, aupr_t = compute_auroc_aupr(df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_t_e], r_ti_e[m_t_e])
            ema_d["d_test_in_s42"][f"beta_{beta:.1f}"] = {
                "test_in_auroc": round(auroc_t, 4),
                "test_in_aupr": round(aupr_t, 4),
                "clip_mass": round(ev_t["video_accepted_failure_mass"], 4),
                "frame_mass": round(ev_t["frame_accepted_failure_mass"], 4),
                "exposure_mass": round(ev_t["exposure_weighted_mass"], 4),
                "frame_acc": round(ev_t["frame_acceptance_rate"], 4),
                "chattering": measure_full_frame_chattering(df_ti42_full, r_ti_e, fit_t["lam_hat"]),
            }
        return ema_d

    out["full_frame_causal_ema_logreg"] = _run_ema(preds_full_lr, "oof_logreg")
    out["full_frame_causal_ema_mlp_sensitivity"] = _run_ema(preds_full_mlp, "oof_output_img_mlp")

    # Matched-size (30,433 GT-ego) In-Sample vs Strict OOF Control: BOTH LogReg AND Seeded MLP!
    df_ins_full = pd.read_parquet(exp_dir / insample_full_dir / "frame_predictions.parquet")
    for col_fix in ALL_COLS:
        if df_ins_full[col_fix].isna().any():
            df_ins_full[col_fix] = df_ins_full[col_fix].fillna(0.0)
    df_ins_ego = df_ins_full[df_ins_full["has_gt_ego"] == 1].reset_index(drop=True)
    m_sf42 = df_sel42_e["frame_id"].isin(s_fit_set).to_numpy()
    m_sval42 = df_sel42_e["frame_id"].isin(s_val_set).to_numpy()
    y_sf42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sf42]
    y_sval42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sval42]

    def _fit_ctrl_logreg(df_tr_e: pd.DataFrame, lbl: str) -> Dict[str, object]:
        sc_l = StandardScaler().fit(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        x_tr = sc_l.transform(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        y_tr = df_tr_e["y_fail"].to_numpy(dtype=np.int64)
        x_pl = sc_l.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sval42]
        x_ti = sc_l.transform(df_ti42_e[ALL_COLS].to_numpy(dtype=np.float32))
        clf = LogisticRegression(C=1.0, max_iter=500).fit(x_tr, y_tr)
        p_raw = clf.predict_proba(x_ti)[:, 1]
        a_p, b_p = fit_platt(clf.decision_function(x_pl), y_sval42)
        p_pl = expit(np.clip(a_p * clf.decision_function(x_ti) + b_p, -30.0, 30.0))
        auroc, aupr = compute_auroc_aupr(ti_y, p_raw)
        ece_r, brier_r = compute_ece_brier(ti_y, p_raw)
        ece_p, brier_p = compute_ece_brier(ti_y, p_pl)
        return {
            "head": "oof_logreg", "tag": lbl, "n_train_gt_ego": int(len(df_tr_e)), "train_y_fail_rate": round(float(np.mean(y_tr)), 4),
            "test_in_aupr": round(aupr, 4), "test_in_auroc": round(auroc, 4),
            "raw_ece": round(ece_r, 4), "raw_brier": round(brier_r, 4),
            "platt_ece": round(ece_p, 4), "platt_brier": round(brier_p, 4),
            "_probs": p_raw,
        }

    def _fit_ctrl_mlp(df_tr_e: pd.DataFrame, lbl: str) -> Dict[str, object]:
        sc_l = StandardScaler().fit(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        x_tr = sc_l.transform(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        y_tr = df_tr_e["y_fail"].to_numpy(dtype=np.int64)
        x_va = sc_l.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sf42]
        x_pl = sc_l.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sval42]
        x_ti = sc_l.transform(df_ti42_e[ALL_COLS].to_numpy(dtype=np.float32))
        mdl = train_torch_monitor_seeded(
            lambda: OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15),
            x_tr, y_tr, x_va, y_sf42, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=42,
        )
        p_raw = predict_torch(mdl, x_ti, return_logits=False)
        a_p, b_p = fit_platt(predict_torch(mdl, x_pl, return_logits=True), y_sval42)
        p_pl = expit(np.clip(a_p * predict_torch(mdl, x_ti, return_logits=True) + b_p, -30.0, 30.0))
        auroc, aupr = compute_auroc_aupr(ti_y, p_raw)
        ece_r, brier_r = compute_ece_brier(ti_y, p_raw)
        ece_p, brier_p = compute_ece_brier(ti_y, p_pl)
        return {
            "head": "oof_output_img_mlp_seeded", "tag": lbl, "n_train_gt_ego": int(len(df_tr_e)), "train_y_fail_rate": round(float(np.mean(y_tr)), 4),
            "test_in_aupr": round(aupr, 4), "test_in_auroc": round(auroc, 4),
            "raw_ece": round(ece_r, 4), "raw_brier": round(brier_r, 4),
            "platt_ece": round(ece_p, 4), "platt_brier": round(brier_p, 4),
            "_probs": p_raw,
        }

    lr_oof_c = _fit_ctrl_logreg(df_oof_ego, "Strict_OOF_30433_LogReg")
    lr_ins_c = _fit_ctrl_logreg(df_ins_ego, "InSample_matched_30433_LogReg")
    mlp_oof_c = _fit_ctrl_mlp(df_oof_ego, "Strict_OOF_30433_MLP_seeded")
    mlp_ins_c = _fit_ctrl_mlp(df_ins_ego, "InSample_matched_30433_MLP_seeded")
    out["matched_insample_vs_strict_oof_logreg"] = {
        "strict_oof": {k: v for k, v in lr_oof_c.items() if not k.startswith("_")},
        "insample_matched": {k: v for k, v in lr_ins_c.items() if not k.startswith("_")},
        "paired_oof_minus_insample_aupr": paired_delta_ci(ti_vids, ti_y, lr_oof_c["_probs"], lr_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=2000, seed=42),
        "paired_oof_minus_insample_auroc": paired_delta_ci(ti_vids, ti_y, lr_oof_c["_probs"], lr_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[0], n_boot=2000, seed=42),
    }
    out["matched_insample_vs_strict_oof_mlp_seeded"] = {
        "strict_oof": {k: v for k, v in mlp_oof_c.items() if not k.startswith("_")},
        "insample_matched": {k: v for k, v in mlp_ins_c.items() if not k.startswith("_")},
        "paired_oof_minus_insample_aupr": paired_delta_ci(ti_vids, ti_y, mlp_oof_c["_probs"], mlp_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=2000, seed=42),
        "paired_oof_minus_insample_auroc": paired_delta_ci(ti_vids, ti_y, mlp_oof_c["_probs"], mlp_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[0], n_boot=2000, seed=42),
    }

    # Corridors: Primary LogReg + Sensitivity (MLP seeded, DeepSets seeded) + Naive Frame CP + Gate C Mondrian
    out["corridor_3seed_logreg"] = _compute_same_clip_corridors(seed_data, preds_ego, "oof_logreg", part, seeds)
    out["corridor_3seed_mlp_sensitivity"] = _compute_same_clip_corridors(seed_data, preds_ego, "oof_output_img_mlp", part, seeds)
    out["corridor_3seed_deepsets_sensitivity"] = _compute_same_clip_corridors(seed_data, preds_ego, "oof_deepsets", part, seeds)
    out["cp_baselines_and_gate_c"] = _compute_naive_and_mondrian_cp(seed_data, part, seeds)

    # B6: Complete Full-Frame 3-State Runtime Confusion Matrix (ALL 15,166 D_test_in + ALL 34,680 CULane test)
    df_te42_full, df_te42_e, _, _ = seed_data[42]["test"]
    out["three_state_logreg_s42"] = {
        "head": "oof_logreg",
        "lam_hat_alpha05": lam05_lr_42,
        "test_in": _compute_full_3state(df_ti42_full, preds_full_lr["test_in"][42], lam05_lr_42, "test_in"),
        "test": _compute_full_3state(df_te42_full, preds_full_lr["test"][42], lam05_lr_42, "test", frame_to_cats=frame_to_cats),
    }
    out["three_state_mlp_sensitivity_s42"] = {
        "head": "oof_output_img_mlp_seeded",
        "lam_hat_alpha05": lam05_mlp_42,
        "test_in": _compute_full_3state(df_ti42_full, preds_full_mlp["test_in"][42], lam05_mlp_42, "test_in"),
        "test": _compute_full_3state(df_te42_full, preds_full_mlp["test"][42], lam05_mlp_42, "test", frame_to_cats=frame_to_cats),
    }

    # Feature-Group Ablation: BOTH LogReg (primary, 3-seed) AND Seeded MLP (s42 sensitivity)
    fg_lr, fg_mlp = {}, {}
    for gname, cols in [("det14_only", list(DETECTOR_STAT_KEYS)), ("img9_only", list(IMAGE_STAT_KEYS)), ("full23", ALL_COLS)]:
        sc_g = StandardScaler().fit(df_oof_ego[cols].to_numpy(dtype=np.float32))
        clf_g = LogisticRegression(C=1.0, max_iter=500).fit(sc_g.transform(df_oof_ego[cols].to_numpy(dtype=np.float32)), y_oof)
        ti_rocs, ti_prs, te_rocs, te_prs = [], [], [], []
        for s in seeds:
            _, d_ti, _, _ = seed_data[s]["test_in"]
            _, d_te, _, _ = seed_data[s]["test"]
            r1, p1 = compute_auroc_aupr(d_ti["y_fail"].to_numpy(dtype=np.int64), clf_g.predict_proba(sc_g.transform(d_ti[cols].to_numpy(dtype=np.float32)))[:, 1])
            r2, p2 = compute_auroc_aupr(d_te["y_fail"].to_numpy(dtype=np.int64), clf_g.predict_proba(sc_g.transform(d_te[cols].to_numpy(dtype=np.float32)))[:, 1])
            ti_rocs.append(r1); ti_prs.append(p1); te_rocs.append(r2); te_prs.append(p2)
        fg_lr[gname] = {
            "head": "oof_logreg",
            "test_in_auroc_3seed": round(float(np.mean(ti_rocs)), 4),
            "test_in_aupr_3seed": round(float(np.mean(ti_prs)), 4),
            "test_auroc_3seed": round(float(np.mean(te_rocs)), 4),
            "test_aupr_3seed": round(float(np.mean(te_prs)), 4),
            "test_in_auroc_s42": round(float(ti_rocs[0]), 4),
            "test_auroc_s42": round(float(te_rocs[0]), 4),
        }

        mdl_g = train_torch_monitor_seeded(
            lambda c=len(cols): OutputImageStatsMonitor(in_dim=c, hidden_dim=64, dropout=0.15),
            sc_g.transform(df_oof_ego[cols].to_numpy(dtype=np.float32)), y_oof,
            sc_g.transform(df_sel42_e[cols].to_numpy(dtype=np.float32))[m_sf42], y_sf42,
            epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=42,
        )
        p_ti = predict_torch(mdl_g, sc_g.transform(df_ti42_e[cols].to_numpy(dtype=np.float32)))
        p_te = predict_torch(mdl_g, sc_g.transform(df_te42_e[cols].to_numpy(dtype=np.float32)))
        r_ti, ap_ti = compute_auroc_aupr(ti_y, p_ti)
        r_te, ap_te = compute_auroc_aupr(df_te42_e["y_fail"].to_numpy(dtype=np.int64), p_te)
        fg_mlp[gname] = {
            "head": "oof_output_img_mlp_seeded_s42",
            "test_in_aupr": round(ap_ti, 4), "test_in_auroc": round(r_ti, 4),
            "test_aupr": round(ap_te, 4), "test_auroc": round(r_te, 4),
        }
    out["feature_group_ablation_logreg"] = fg_lr
    out["feature_group_ablation_mlp_seeded_s42"] = fg_mlp

    # Per-category CULane test CIs using LogReg (s42, 1000 clip resamples)
    df_te_cat = df_te42_full.copy()
    df_te_cat["risk"] = preds_full_lr["test"][42]
    rels = df_te_cat["frame_id"].astype(str).str.lstrip("/").tolist()
    df_te_cat["cats"] = [frame_to_cats.get(r, []) for r in rels]
    cats_order = ["normal", "arrow", "crowd", "night", "curve", "shadow", "hlight", "noline"]
    per_cat = {}
    for cat in cats_order:
        mask = df_te_cat["cats"].apply(lambda cs: cat in cs) & (df_te_cat["has_gt_ego"] == 1)
        per_cat[cat] = _clip_bootstrap_category(df_te_cat[mask], lam05_lr_42, n_boot=1000, seed=42)
    per_cat_bundle = {
        "detector": short_name,
        "head": "oof_logreg",
        "seed": 42,
        "lam_hat_alpha05": lam05_lr_42,
        "per_category_culane_test_s42": per_cat,
        "three_state_s42": out["three_state_logreg_s42"],
    }

    # Risk-Coverage curves & Active-Clip Calibration-Size curve (LogReg + seeded heads)
    covs = np.linspace(0.20, 1.00, 41)
    rc_rows = []
    for sp in ("test_in", "test"):
        _, df_e, _, _ = seed_data[42][sp]
        y = df_e["y_fail"].to_numpy(dtype=np.int64)
        for mname in ("vanilla_risk", "ego_h_loc_mean", "oof_logreg", "oof_deepsets", "oof_output_img_mlp"):
            risks = _compute_rc_curve(y, preds_ego[sp][42][mname], covs)
            for cv_v, rk_v in zip(covs, risks):
                rc_rows.append({"detector": short_name, "split": sp, "method": mname, "coverage": round(float(cv_v), 4), "selective_risk": round(float(rk_v), 5)})

    cs_rows = []
    rc_c = preds_ego["cal"][42]["oof_logreg"]
    rc_t = preds_ego["test_in"][42]["oof_logreg"]
    v_c = df_cal42_e["video_id"].to_numpy()
    y_c = df_cal42_e["y_fail"].to_numpy(dtype=np.int64)
    uniq_c = np.sort(np.unique(v_c))
    rng_cs = np.random.default_rng(42)
    for n_sub in (30, 50, 70, 90, len(uniq_c)):
        n_draws = 1 if n_sub == len(uniq_c) else 30
        ms, acs = [], []
        for _ in range(n_draws):
            chosen = set(uniq_c if n_sub == len(uniq_c) else rng_cs.choice(uniq_c, size=n_sub, replace=False))
            m_sub = np.array([v in chosen for v in v_c], dtype=bool)
            lam = fit_one_sided_crc(v_c[m_sub], y_c[m_sub], rc_c[m_sub], alpha=0.05)["lam_hat"]
            ev = eval_one_sided_crc(ti_vids, ti_y, rc_t, lam)
            ms.append(ev["video_accepted_failure_mass"])
            acs.append(ev["frame_acceptance_rate"])
        cs_rows.append({
            "detector": short_name,
            "head": "oof_logreg",
            "n_cal_active_clips": int(n_sub),
            "n_draws": int(n_draws),
            "mass_mean": round(float(np.mean(ms)), 5),
            "mass_std": round(float(np.std(ms, ddof=1)), 5) if len(ms) > 1 else 0.0,
            "accept_mean": round(float(np.mean(acs)), 5),
            "accept_std": round(float(np.std(acs, ddof=1)), 5) if len(acs) > 1 else 0.0,
        })

    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json}, {out_table2_csv}, {out_ltt_json}", flush=True)
    return out, rc_rows, cs_rows, per_cat_bundle


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    clip_to_sess = _build_clip_to_session_map(culane_root)
    frame_to_cats = load_culane_test_categories()

    # Update P2-24 clarity in stage2_strict_oof_audit.json without altering fold manifests
    audit_path = PROJECT_ROOT / "data/stage2_strict_oof_audit.json"
    if audit_path.exists():
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        for k in ("ufldv2_strict_oof3", "seglane_r34_strict_oof3"):
            if k in aud:
                aud[k]["cross_fold_same_session_boundary_pairs_note"] = (
                    "Derived directly from cross_fold_session_overlaps == 0 (no session is split across folds, "
                    "so zero same-session cross-fold adjacent pairs exist; not a cross-session dHash scan)."
                )
        audit_path.write_text(json.dumps(aud, indent=2), encoding="utf-8")

    u_out, u_rc, u_cs, u_cat = run_detector_logreg_ops(
        tag="UFLDv2-R18 (Strict Session-Disjoint OOF3, LogReg Operational + Seeded Neural)",
        short_name="UFLDv2-R18",
        oof_pred_prefix="stage2_ufldv2_strict_oof3_preds",
        eval_prefix="phase_b_eval",
        insample_full_dir="phase_b_insample_s42_train_full34k",
        out_json=PROJECT_ROOT / "data/stage2_logreg_ufldv2_benchmark.json",
        out_table2_csv=PROJECT_ROOT / "data/stage2_logreg_ufldv2_table2.csv",
        out_ltt_json=PROJECT_ROOT / "data/stage2_logreg_ufldv2_ltt_dselect.json",
        ckpt_prefix="ufldv2_strict_oof",
        clip_to_sess=clip_to_sess,
        frame_to_cats=frame_to_cats,
    )

    s_out, s_rc, s_cs, s_cat = run_detector_logreg_ops(
        tag="SegLane-R34 (Dense FPN Segmentation, Strict Session-Disjoint OOF3, LogReg Operational + Seeded Neural)",
        short_name="SegLane-R34",
        oof_pred_prefix="stage2_seglane_strict_oof3_preds",
        eval_prefix="stage2_seglane_eval",
        insample_full_dir="stage2_seglane_insample_s42_train_full34k",
        out_json=PROJECT_ROOT / "data/stage2_logreg_seglane_benchmark.json",
        out_table2_csv=PROJECT_ROOT / "data/stage2_logreg_seglane_table2.csv",
        out_ltt_json=PROJECT_ROOT / "data/stage2_logreg_seglane_ltt_dselect.json",
        ckpt_prefix="seglane_r34",
        clip_to_sess=clip_to_sess,
        frame_to_cats=frame_to_cats,
    )

    pd.DataFrame(u_rc + s_rc).to_csv(PROJECT_ROOT / "data/stage2_logreg_risk_coverage_curves.csv", index=False)
    pd.DataFrame(u_cs + s_cs).to_csv(PROJECT_ROOT / "data/stage2_logreg_cal_size_curve.csv", index=False)
    (PROJECT_ROOT / "data/stage2_logreg_per_category_cis.json").write_text(
        json.dumps({"ufldv2_r18": u_cat, "seglane_r34": s_cat}, indent=2), encoding="utf-8"
    )
    print("\n=== ALL STAGE 2 LOGREG + SEEDED NEURAL BENCHMARKS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()

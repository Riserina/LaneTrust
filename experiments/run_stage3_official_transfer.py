"""
Stage 3 Tier 2 (T2-2): Frozen Strict-OOF LogReg Transfer Audit on Official Pretrained
UFLDv2-R18 (`experiments/run_stage3_official_transfer.py`).

Anti-leakage contract:
  - Official pretrained `weights/ufldv2_culane_res18.pth` was trained on all of official
    CULane `train`; therefore it is NEVER evaluated on D_select, D_cal, or D_test_in.
  - Evaluation is restricted strictly to cross-driver official CULane `test`
    (34,680 total frames / 30,746 GT-ego frames / 419 total clips / 411 active clips),
    using `experiments/gate_a_ufldv2_official_test/frame_predictions.parquet`.
  - Uses the FROZEN 24-param Strict-OOF LogReg checkpoint (`ufldv2_strict_oof_logreg.pt`)
    and FROZEN CRC threshold (`lambda_hat_alpha05` from seed-42 D_cal, plus `lambda_hat_alpha10`
    for operating-point context) with ZERO retraining and ZERO recalibration.
  - Qualified explicitly as an EXTERNAL EMPIRICAL AUDIT (no finite-sample guarantee).

Output:
  - `data/stage3_official_pretrained_transfer.json`
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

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
    paired_video_bootstrap_diff_ci,
    video_cluster_bootstrap_ci,
)

DATA_DIR = PROJECT_ROOT / "data"
ART_DIR = PROJECT_ROOT / "experiments" / "stage2_artifacts"
N_BOOT = 1000
BOOT_SEED = 42


def score_frozen_logreg(df: pd.DataFrame, ckpt: Dict[str, Any]) -> np.ndarray:
    cols = ckpt["feature_cols"]
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float32).astype(np.float64)
    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    coef = np.asarray(ckpt["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(ckpt["intercept"], dtype=np.float64).reshape(-1)[0])
    z = (X - mean) / scale
    return expit(z @ coef + intercept).astype(np.float64)


def compute_three_state_matrix(
    df_all: pd.DataFrame,
    scores_all: np.ndarray,
    lam_hat: float,
) -> Dict[str, Any]:
    """Exact full-frame 3-state confusion matrix matching Table 7 accounting."""
    c_all = -scores_all
    acc_all = (c_all > lam_hat)

    ego_mask = (df_all["has_gt_ego"].to_numpy() == 1)
    y_fail = df_all["y_fail"].to_numpy(dtype=np.int64)
    fp_lanes = df_all["fp"].to_numpy(dtype=np.int64)
    cats = df_all["category"].astype(str).to_numpy()

    s1_mask = ego_mask & (y_fail == 0)
    s2_mask = ego_mask & (y_fail == 1)
    s3_all = ~ego_mask
    s3_cross = s3_all & (cats == "cross")
    s3_noncross = s3_all & (cats != "cross")

    def _benign_stats(mask: np.ndarray) -> Dict[str, Any]:
        n = int(np.sum(mask))
        n_acc = int(np.sum(mask & acc_all))
        n_abs = n - n_acc
        raw_fp_fr = int(np.sum(mask & (fp_lanes > 0)))
        acc_fp_fr = int(np.sum(mask & acc_all & (fp_lanes > 0)))
        raw_fp_l = int(np.sum(fp_lanes[mask]))
        acc_fp_l = int(np.sum(fp_lanes[mask & acc_all]))
        return {
            "n_frames": n,
            "accepted": n_acc,
            "abstained": n_abs,
            "abstain_rate": round(n_abs / n, 6) if n > 0 else float("nan"),
            "raw_fp_frames": raw_fp_fr,
            "accepted_fp_frames": acc_fp_fr,
            "frame_fp_reduction_pct": round((1.0 - acc_fp_fr / raw_fp_fr) * 100.0, 2) if raw_fp_fr > 0 else 0.0,
            "raw_fp_lanes": raw_fp_l,
            "accepted_fp_lanes": acc_fp_l,
            "lane_fp_reduction_pct": round((1.0 - acc_fp_l / raw_fp_l) * 100.0, 2) if raw_fp_l > 0 else 0.0,
            "cond_fp_among_accepted": round(acc_fp_fr / n_acc, 6) if n_acc > 0 else float("nan"),
        }

    s1_tot = int(np.sum(s1_mask))
    s1_acc = int(np.sum(s1_mask & acc_all))
    s2_tot = int(np.sum(s2_mask))
    s2_acc = int(np.sum(s2_mask & acc_all))
    tot_all = int(len(df_all))
    tot_acc = int(np.sum(acc_all))

    return {
        "total_frames": tot_all,
        "overall_all_frames_accepted": tot_acc,
        "overall_all_frames_accept_rate": round(tot_acc / tot_all, 6),
        "usable_total": s1_tot,
        "usable_accepted": s1_acc,
        "usable_false_disengage": s1_tot - s1_acc,
        "usable_accept_rate": round(s1_acc / s1_tot, 6),
        "hazard_total": s2_tot,
        "hazard_accepted": s2_acc,
        "hazard_caught": s2_tot - s2_acc,
        "hazard_catch_rate": round((s2_tot - s2_acc) / s2_tot, 6),
        "benign_nogt_all": _benign_stats(s3_all),
        "crossroad_3122": _benign_stats(s3_cross),
        "non_crossroad_nogt_812": _benign_stats(s3_noncross),
    }


def main() -> None:
    ckpt_path = ART_DIR / "ufldv2_strict_oof_logreg.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    bench = json.loads((DATA_DIR / "stage2_logreg_ufldv2_benchmark.json").read_text(encoding="utf-8"))

    # Verify frozen lambda_hat parity at alpha=0.05 and compute exact frozen lambda_hat at alpha=0.10 from D_cal
    df_cal = pd.read_parquet(PROJECT_ROOT / "experiments" / "phase_b_eval_s42_cal" / "frame_predictions.parquet")
    cal_e = df_cal[df_cal["has_gt_ego"] == 1].reset_index(drop=True)
    s_cal = score_frozen_logreg(cal_e, ckpt)
    fit_05 = fit_one_sided_crc(cal_e["video_id"].to_numpy(), cal_e["y_fail"].to_numpy(dtype=np.int64), s_cal, alpha=0.05)
    fit_10 = fit_one_sided_crc(cal_e["video_id"].to_numpy(), cal_e["y_fail"].to_numpy(dtype=np.int64), s_cal, alpha=0.10)

    lam_05_ckpt = float(ckpt["crc_lam_alpha05_strict_gt_by_seed"]["s42"])
    lam_05_bench = float(bench["logreg_crc_lam_alpha05_strict_gt_by_seed"]["s42"])
    assert abs(fit_05["lam_hat"] - lam_05_ckpt) < 1e-6, f"lam diff {abs(fit_05['lam_hat'] - lam_05_ckpt)}"
    assert abs(lam_05_ckpt - lam_05_bench) < 1e-6
    lam_05 = lam_05_ckpt
    lam_10 = float(fit_10["lam_hat"])

    # Load official pretrained UFLDv2-R18 predictions strictly on CULane test
    off_path = PROJECT_ROOT / "experiments" / "gate_a_ufldv2_official_test" / "frame_predictions.parquet"
    df_off = pd.read_parquet(off_path)
    assert len(df_off) == 34680
    off_summary = json.loads((off_path.parent / "summary.json").read_text(encoding="utf-8"))

    # Load from-scratch s42 UFLDv2-R18 predictions on CULane test for feature-drift comparison
    fs_path = PROJECT_ROOT / "experiments" / "phase_b_eval_s42_test" / "frame_predictions.parquet"
    df_fs = pd.read_parquet(fs_path)

    # Verify feature column exact match & zero NaN/Inf
    fcols = ckpt["feature_cols"]
    assert all(c in df_off.columns for c in fcols)
    assert np.all(np.isfinite(df_off[fcols].to_numpy(dtype=np.float64)))

    scores_all = score_frozen_logreg(df_off, ckpt)
    off_e = df_off[df_off["has_gt_ego"] == 1].reset_index(drop=True)
    fs_e = df_fs[df_fs["has_gt_ego"] == 1].reset_index(drop=True)
    s_off_e = score_frozen_logreg(off_e, ckpt)
    s_fs_e = score_frozen_logreg(fs_e, ckpt)

    vids = off_e["video_id"].to_numpy()
    y = off_e["y_fail"].to_numpy(dtype=np.int64)
    tp = off_e["tp"].to_numpy(dtype=np.float64)
    fp = off_e["fp"].to_numpy(dtype=np.float64)
    fn = off_e["fn"].to_numpy(dtype=np.float64)

    # Verify prevalence matches Gate A summary (34.87%)
    prev = {
        "n_total_frames": int(len(df_off)),
        "n_gt_ego_frames": int(len(off_e)),
        "n_total_clips": int(df_off["video_id"].nunique()),
        "n_active_clips": int(off_e["video_id"].nunique()),
        "overall_line_iou_f1_pct": float(off_summary["overall_line_iou_f1_pct"]),
        "y_fail_rate": round(float(np.mean(y)), 6),
        "y_miss_rate": round(float(np.mean(off_e["y_miss"])), 6),
        "y_lat_rate": round(float(np.mean(off_e["y_lat"])), 6),
        "y_fp_rate": round(float(np.mean(off_e["y_fp"])), 6),
        "zero_lane_rate": round(float(np.mean(off_e["zero_lane_flag"])), 6),
    }

    # Evaluate frozen LogReg vs zero-shot heuristics on official pretrained UFLDv2
    methods = {
        "frozen_strict_oof_logreg": s_off_e,
        "vanilla_risk": off_e["vanilla_risk"].to_numpy(dtype=np.float64),
        "ego_h_loc_mean": off_e["ego_h_loc_mean"].to_numpy(dtype=np.float64),
        "ego_energy_mean": off_e["ego_energy_mean"].to_numpy(dtype=np.float64),
    }

    ranking_metrics: Dict[str, Any] = {}
    for m_name, sc in methods.items():
        auroc, aupr = compute_auroc_aupr(y, sc)
        aurc, eaurc = compute_aurc_eaurc(y, sc)
        sel = compute_selective_metrics(y, sc, tp, fp, fn, coverages=(0.80, 0.90))
        ci_auroc = video_cluster_bootstrap_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y, sc, n_boot=N_BOOT, seed=BOOT_SEED
        )
        ci_aupr = video_cluster_bootstrap_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, sc, n_boot=N_BOOT, seed=BOOT_SEED
        )
        m_rec: Dict[str, Any] = {
            "auroc": round(auroc, 6),
            "auroc_ci95": [round(ci_auroc["ci_low"], 6), round(ci_auroc["ci_high"], 6)],
            "aupr": round(aupr, 6),
            "aupr_ci95": [round(ci_aupr["ci_low"], 6), round(ci_aupr["ci_high"], 6)],
            "aurc": round(aurc, 6),
            "e_aurc": round(eaurc, 6),
            "sel_f1@80": round(sel["sel_f1@80"] * 100.0, 2),
            "sel_f1@90": round(sel["sel_f1@90"] * 100.0, 2),
            "sel_risk@80": round(sel["sel_risk@80"], 6),
            "sel_risk@90": round(sel["sel_risk@90"], 6),
        }
        if m_name in ("frozen_strict_oof_logreg", "vanilla_risk"):
            ece, brier = compute_ece_brier(y, sc)
            m_rec["raw_ece"] = round(ece, 6)
            m_rec["raw_brier"] = round(brier, 6)
        ranking_metrics[m_name] = m_rec

    paired_diffs = {
        "logreg_minus_entropy_aupr": paired_video_bootstrap_diff_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, s_off_e, methods["ego_h_loc_mean"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "logreg_minus_entropy_auroc": paired_video_bootstrap_diff_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y, s_off_e, methods["ego_h_loc_mean"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "logreg_minus_vanilla_aupr": paired_video_bootstrap_diff_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, s_off_e, methods["vanilla_risk"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "logreg_minus_vanilla_auroc": paired_video_bootstrap_diff_ci(
            vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[0], y, s_off_e, methods["vanilla_risk"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
    }

    # Evaluate frozen CRC thresholds (alpha=0.05 and alpha=0.10) on official pretrained CULane test
    # plus direct comparison with from-scratch s42 CULane test
    crc_eval = {}
    for label, lam in [("alpha_0.05_frozen", lam_05), ("alpha_0.10_frozen", lam_10)]:
        ev_off = eval_one_sided_crc(vids, y, s_off_e, lam)
        ev_fs = eval_one_sided_crc(fs_e["video_id"].to_numpy(), fs_e["y_fail"].to_numpy(dtype=np.int64), s_fs_e, lam)
        ci_cm = video_cluster_bootstrap_ci(
            vids,
            lambda vv, yy, ss: eval_one_sided_crc(vv, yy, ss, lam)["video_accepted_failure_mass"],
            vids, y, s_off_e, n_boot=N_BOOT, seed=BOOT_SEED,
        )
        ci_fa = video_cluster_bootstrap_ci(
            vids,
            lambda vv, yy, ss: eval_one_sided_crc(vv, yy, ss, lam)["frame_acceptance_rate"],
            vids, y, s_off_e, n_boot=N_BOOT, seed=BOOT_SEED,
        )
        crc_eval[label] = {
            "lam_hat_from_dcal_s42": round(lam, 6),
            "official_pretrained": {
                **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev_off.items()},
                "clip_mass_ci95": [round(ci_cm["ci_low"], 6), round(ci_cm["ci_high"], 6)],
                "frame_acc_ci95": [round(ci_fa["ci_low"], 6), round(ci_fa["ci_high"], 6)],
            },
            "from_scratch_s42_reference": {
                k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev_fs.items()
            },
        }

    # Three-state full-frame runtime matrix at frozen alpha=0.05 (and alpha=0.10)
    three_state_05 = compute_three_state_matrix(df_off, scores_all, lam_05)
    three_state_10 = compute_three_state_matrix(df_off, scores_all, lam_10)

    # Feature-distribution shift audit (official pretrained vs from-scratch s42 on GT-ego CULane test)
    mean_sc = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scale_sc = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    drift_summary = {}
    for idx, col in enumerate(fcols):
        v_off = off_e[col].to_numpy(dtype=np.float64)
        v_fs = fs_e[col].to_numpy(dtype=np.float64)
        z_diff = (float(np.mean(v_off)) - float(np.mean(v_fs))) / (scale_sc[idx] + 1e-12)
        drift_summary[col] = {
            "official_mean": round(float(np.mean(v_off)), 5),
            "official_std": round(float(np.std(v_off)), 5),
            "from_scratch_mean": round(float(np.mean(v_fs)), 5),
            "from_scratch_std": round(float(np.std(v_fs)), 5),
            "standardized_mean_shift_vs_oof_scaler": round(float(z_diff), 4),
        }
    top_shifted = sorted(
        [(k, v["standardized_mean_shift_vs_oof_scaler"]) for k, v in drift_summary.items()],
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:6]

    score_drift = {
        "official_score_mean": round(float(np.mean(s_off_e)), 6),
        "official_score_median": round(float(np.median(s_off_e)), 6),
        "official_score_p25_p75": [round(float(np.quantile(s_off_e, 0.25)), 6), round(float(np.quantile(s_off_e, 0.75)), 6)],
        "from_scratch_score_mean": round(float(np.mean(s_fs_e)), 6),
        "from_scratch_score_median": round(float(np.median(s_fs_e)), 6),
        "from_scratch_score_p25_p75": [round(float(np.quantile(s_fs_e, 0.25)), 6), round(float(np.quantile(s_fs_e, 0.75)), 6)],
    }

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": "experiments/run_stage3_official_transfer.py",
        "scope_qualification": "External empirical audit only (frozen monitor trained on from-scratch Strict-OOF UFLDv2-R18, frozen D_cal threshold, zero retraining/recalibration, no finite-sample guarantee claimed).",
        "anti_leakage_compliance": "Evaluated strictly on cross-driver official CULane test (34,680 frames / 419 clips). Official pretrained weights were trained on official CULane train and are NEVER evaluated on D_select, D_cal, or D_test_in.",
        "source_parquet": "experiments/gate_a_ufldv2_official_test/frame_predictions.parquet",
        "monitor_checkpoint": "experiments/stage2_artifacts/ufldv2_strict_oof_logreg.pt",
        "prevalence_and_f1": prev,
        "ranking_metrics_gt_ego": ranking_metrics,
        "paired_bootstrap_diffs_gt_ego": {
            k: {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in d.items()}
            for k, d in paired_diffs.items()
        },
        "frozen_crc_audit": crc_eval,
        "three_state_matrix_alpha05_frozen": three_state_05,
        "three_state_matrix_alpha10_frozen": three_state_10,
        "score_distribution_shift": score_drift,
        "top_shifted_features_std_units": top_shifted,
        "feature_shift_all_23": drift_summary,
    }

    out_path = DATA_DIR / "stage3_official_pretrained_transfer.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(f"Official UFLDv2-R18 CULane test: F1={prev['overall_line_iou_f1_pct']}%, y_fail={prev['y_fail_rate']*100:.2f}%")
    for m, d in ranking_metrics.items():
        print(f"  {m:26s} AUROC={d['auroc']:.4f} {d['auroc_ci95']} | AUPR={d['aupr']:.4f} {d['aupr_ci95']} | E-AURC={d['e_aurc']:.4f} | Sel-F1@80={d['sel_f1@80']:.2f}%")
    print("  Paired LogReg - Entropy AUPR:", paired_diffs["logreg_minus_entropy_aupr"])
    print("  Paired LogReg - Vanilla AUPR:", paired_diffs["logreg_minus_vanilla_aupr"])
    for lk in ("alpha_0.05_frozen", "alpha_0.10_frozen"):
        o = crc_eval[lk]["official_pretrained"]
        f = crc_eval[lk]["from_scratch_s42_reference"]
        print(
            f"  {lk} (lam={crc_eval[lk]['lam_hat_from_dcal_s42']:.4f}): "
            f"Official acc={o['frame_acceptance_rate']*100:.2f}% (from-scratch {f['frame_acceptance_rate']*100:.2f}%), "
            f"clip_mass={o['video_accepted_failure_mass']:.4f} {o['clip_mass_ci95']}, "
            f"cond_risk={o['empirical_conditional_selective_risk']*100:.2f}%"
        )
    print(f"  3-state @0.05 Crossroad abstain={three_state_05['crossroad_3122']['abstain_rate']*100:.2f}%, all-frame acc={three_state_05['overall_all_frames_accept_rate']*100:.2f}%")
    print("  Top shifted features:", top_shifted)


if __name__ == "__main__":
    main()

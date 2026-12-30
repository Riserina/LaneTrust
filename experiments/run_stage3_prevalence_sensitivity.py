"""
Stage 3 Tier 2 (T2-1): Exploratory Failure-Prevalence Sensitivity Analysis
(`experiments/run_stage3_prevalence_sensitivity.py`).

Quantifies how CRC frame acceptance, clip-weighted accepted-failure mass, and
conditional selective risk vary as detector failure prevalence drops from the
observed ~40% down to pi_target in {0.10, 0.20, 0.30, 0.40}, simulating stronger
base detectors WITHOUT importance weighting (which would break the bounded-loss
L_v(lambda) in [0, 1] requirement of CRC).

Method (strictly without-replacement failure-frame thinning):
  - All usable GT-ego frames (y_fail == 0) are retained intact.
  - When observed split prevalence pi_obs > pi_target, failure frames (y_fail == 1)
    are subsampled uniformly without replacement to retain
      n_pos_target = round(n_neg * pi_target / (1 - pi_target))
    failure frames, preserving relative clip-level difficulty heterogeneity while
    keeping every clip loss L_v(lambda) strictly bounded in [0, 1].
  - When pi_obs <= pi_target (e.g., D_cal at pi_target=0.40 where pi_obs=0.3970),
    all frames are retained and the exact achieved prevalence is recorded.
  - Frozen 24-param Strict-OOF LogReg checkpoints (and scalers) are used without
    retraining. For each of B=100 fixed-seed draws, lambda_hat_alpha is fit on
    resampled D_cal via the exact locked right-continuous rule (c > lambda) in
    `eval/metrics.py::fit_one_sided_crc` and evaluated on resampled D_test_in
    (within-pool exploratory sensitivity) and resampled CULane test (external
    empirical contrast).

Output:
  - `data/stage3_prevalence_sensitivity.json`
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import eval_one_sided_crc, fit_one_sided_crc

DATA_DIR = PROJECT_ROOT / "data"
ART_DIR = PROJECT_ROOT / "experiments" / "stage2_artifacts"

PI_TARGETS = [0.10, 0.20, 0.30, 0.40]
ALPHAS = [0.05, 0.10]
N_REPS = 100
BASE_SEED = 42


def score_frozen_logreg(df_ego: pd.DataFrame, ckpt: Dict[str, Any]) -> np.ndarray:
    cols = ckpt["feature_cols"]
    X = df_ego[cols].fillna(0.0).to_numpy(dtype=np.float32).astype(np.float64)
    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scale = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    coef = np.asarray(ckpt["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(ckpt["intercept"], dtype=np.float64).reshape(-1)[0])
    z = (X - mean) / scale
    return expit(z @ coef + intercept).astype(np.float64)


def subsample_failure_frames(
    vids: np.ndarray,
    y_fail: np.ndarray,
    scores: np.ndarray,
    pi_target: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Retain all usable frames (y_fail == 0) and subsample failure frames (y_fail == 1)
    uniformly without replacement so achieved prevalence matches pi_target (whenever
    observed prevalence > pi_target; otherwise retain all frames).
    """
    neg_idx = np.where(y_fail == 0)[0]
    pos_idx = np.where(y_fail == 1)[0]
    n_neg = len(neg_idx)
    n_pos = len(pos_idx)
    pi_obs = n_pos / (n_neg + n_pos)

    if pi_obs <= pi_target:
        keep_idx = np.arange(len(y_fail))
    else:
        n_pos_keep = int(round(n_neg * pi_target / (1.0 - pi_target)))
        n_pos_keep = max(1, min(n_pos_keep, n_pos))
        chosen_pos = rng.choice(pos_idx, size=n_pos_keep, replace=False)
        keep_idx = np.sort(np.concatenate([neg_idx, chosen_pos]))

    y_sub = y_fail[keep_idx]
    return vids[keep_idx], y_sub, scores[keep_idx], float(np.mean(y_sub))


def summarize_draws(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n_valid": 0}
    return {
        "mean": round(float(np.mean(valid)), 6),
        "std": round(float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0, 6),
        "n_valid": int(len(valid)),
    }


def run_arch(
    arch_name: str,
    ckpt_path: Path,
    cal_parquet: Path,
    test_in_parquet: Path,
    test_parquet: Path,
    seed_offset: int,
) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, weights_only=False)
    df_cal = pd.read_parquet(cal_parquet)
    df_tin = pd.read_parquet(test_in_parquet)
    df_te = pd.read_parquet(test_parquet)

    cal_e = df_cal[df_cal["has_gt_ego"] == 1].reset_index(drop=True)
    tin_e = df_tin[df_tin["has_gt_ego"] == 1].reset_index(drop=True)
    te_e = df_te[df_te["has_gt_ego"] == 1].reset_index(drop=True)

    s_cal = score_frozen_logreg(cal_e, ckpt)
    s_tin = score_frozen_logreg(tin_e, ckpt)
    s_te = score_frozen_logreg(te_e, ckpt)

    v_cal, y_cal = cal_e["video_id"].to_numpy(), cal_e["y_fail"].to_numpy(dtype=np.int64)
    v_tin, y_tin = tin_e["video_id"].to_numpy(), tin_e["y_fail"].to_numpy(dtype=np.int64)
    v_te, y_te = te_e["video_id"].to_numpy(), te_e["y_fail"].to_numpy(dtype=np.int64)

    # Sanity check against saved checkpoint lambda_hat at alpha=0.05
    base_fit_05 = fit_one_sided_crc(v_cal, y_cal, s_cal, alpha=0.05)
    ckpt_lam_05 = float(ckpt["crc_lam_alpha05_strict_gt_by_seed"]["s42"])
    lam_diff = abs(base_fit_05["lam_hat"] - ckpt_lam_05)
    assert lam_diff < 1e-6, f"{arch_name}: lambda mismatch {lam_diff}"

    base_fit_10 = fit_one_sided_crc(v_cal, y_cal, s_cal, alpha=0.10)
    unmodified_baseline = {
        "pi_obs_cal": round(float(np.mean(y_cal)), 6),
        "pi_obs_test_in": round(float(np.mean(y_tin)), 6),
        "pi_obs_test": round(float(np.mean(y_te)), 6),
        "alpha_0.05": {
            "lam_hat": round(base_fit_05["lam_hat"], 6),
            "test_in": eval_one_sided_crc(v_tin, y_tin, s_tin, base_fit_05["lam_hat"]),
            "culane_test_empirical": eval_one_sided_crc(v_te, y_te, s_te, base_fit_05["lam_hat"]),
        },
        "alpha_0.10": {
            "lam_hat": round(base_fit_10["lam_hat"], 6),
            "test_in": eval_one_sided_crc(v_tin, y_tin, s_tin, base_fit_10["lam_hat"]),
            "culane_test_empirical": eval_one_sided_crc(v_te, y_te, s_te, base_fit_10["lam_hat"]),
        },
    }

    by_pi: Dict[str, Any] = {}
    for pi_idx, pi_t in enumerate(PI_TARGETS):
        rng = np.random.default_rng(BASE_SEED + seed_offset + pi_idx * 1000)
        pi_key = f"pi_{pi_t:.2f}"
        rec: Dict[str, Any] = {
            "pi_target": pi_t,
            "n_reps": N_REPS,
            "achieved_pi_cal": [],
            "achieved_pi_test_in": [],
            "achieved_pi_test": [],
            "n_active_clips_cal": [],
            "n_active_clips_test_in": [],
            "n_active_clips_test": [],
        }
        metrics_by_a: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        for a in ALPHAS:
            ak = f"alpha_{a:.2f}"
            metrics_by_a[ak] = {
                "lam_hat": [],
                "test_in": {
                    "clip_mass": [],
                    "frame_mass": [],
                    "clip_acc": [],
                    "frame_acc": [],
                    "cond_risk": [],
                    "le_alpha": [],
                },
                "culane_test_empirical": {
                    "clip_mass": [],
                    "frame_mass": [],
                    "clip_acc": [],
                    "frame_acc": [],
                    "cond_risk": [],
                    "le_alpha": [],
                },
            }

        for _ in range(N_REPS):
            vc, yc, sc, pc_val = subsample_failure_frames(v_cal, y_cal, s_cal, pi_t, rng)
            vt, yt, st, pt_val = subsample_failure_frames(v_tin, y_tin, s_tin, pi_t, rng)
            ve, ye, se, pe_val = subsample_failure_frames(v_te, y_te, s_te, pi_t, rng)

            rec["achieved_pi_cal"].append(pc_val)
            rec["achieved_pi_test_in"].append(pt_val)
            rec["achieved_pi_test"].append(pe_val)
            rec["n_active_clips_cal"].append(int(len(np.unique(vc))))
            rec["n_active_clips_test_in"].append(int(len(np.unique(vt))))
            rec["n_active_clips_test"].append(int(len(np.unique(ve))))

            for a in ALPHAS:
                ak = f"alpha_{a:.2f}"
                fit = fit_one_sided_crc(vc, yc, sc, alpha=a)
                lam = fit["lam_hat"]
                metrics_by_a[ak]["lam_hat"].append(lam)

                ev_in = eval_one_sided_crc(vt, yt, st, lam)
                d_in = metrics_by_a[ak]["test_in"]
                d_in["clip_mass"].append(ev_in["video_accepted_failure_mass"])
                d_in["frame_mass"].append(ev_in["frame_accepted_failure_mass"])
                d_in["clip_acc"].append(ev_in["video_acceptance_rate"])
                d_in["frame_acc"].append(ev_in["frame_acceptance_rate"])
                d_in["cond_risk"].append(ev_in["empirical_conditional_selective_risk"])
                d_in["le_alpha"].append(float(ev_in["video_accepted_failure_mass"] <= a))

                ev_te = eval_one_sided_crc(ve, ye, se, lam)
                d_te = metrics_by_a[ak]["culane_test_empirical"]
                d_te["clip_mass"].append(ev_te["video_accepted_failure_mass"])
                d_te["frame_mass"].append(ev_te["frame_accepted_failure_mass"])
                d_te["clip_acc"].append(ev_te["video_acceptance_rate"])
                d_te["frame_acc"].append(ev_te["frame_acceptance_rate"])
                d_te["cond_risk"].append(ev_te["empirical_conditional_selective_risk"])
                d_te["le_alpha"].append(float(ev_te["video_accepted_failure_mass"] <= a))

        summary: Dict[str, Any] = {
            "pi_target": pi_t,
            "n_reps": N_REPS,
            "achieved_pi_cal_mean": round(float(np.mean(rec["achieved_pi_cal"])), 6),
            "achieved_pi_test_in_mean": round(float(np.mean(rec["achieved_pi_test_in"])), 6),
            "achieved_pi_test_mean": round(float(np.mean(rec["achieved_pi_test"])), 6),
            "n_active_clips_cal_mean": round(float(np.mean(rec["n_active_clips_cal"])), 2),
            "n_active_clips_test_in_mean": round(float(np.mean(rec["n_active_clips_test_in"])), 2),
            "n_active_clips_test_mean": round(float(np.mean(rec["n_active_clips_test"])), 2),
        }
        for a in ALPHAS:
            ak = f"alpha_{a:.2f}"
            summary[ak] = {
                "lam_hat": summarize_draws(metrics_by_a[ak]["lam_hat"]),
                "test_in": {
                    k: summarize_draws(v)
                    for k, v in metrics_by_a[ak]["test_in"].items()
                    if k != "le_alpha"
                },
                "culane_test_empirical": {
                    k: summarize_draws(v)
                    for k, v in metrics_by_a[ak]["culane_test_empirical"].items()
                    if k != "le_alpha"
                },
            }
            summary[ak]["test_in"]["frac_draws_le_alpha"] = round(
                float(np.mean(metrics_by_a[ak]["test_in"]["le_alpha"])), 4
            )
            summary[ak]["culane_test_empirical"]["frac_draws_le_alpha"] = round(
                float(np.mean(metrics_by_a[ak]["culane_test_empirical"]["le_alpha"])), 4
            )
        by_pi[pi_key] = summary

    return {
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "feature_cols": ckpt["feature_cols"],
        "ckpt_parity_lam_alpha05_abs_diff": lam_diff,
        "unmodified_fixed_split_s42": unmodified_baseline,
        "prevalence_grid": by_pi,
    }


def main() -> None:
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": "experiments/run_stage3_prevalence_sensitivity.py",
        "scope_qualification": "Exploratory prevalence sensitivity via without-replacement failure-frame thinning (NOT a finite-sample coverage guarantee across shifted detectors).",
        "method_notes": {
            "subsampling_rule": "Retain all usable GT-ego frames (y_fail=0); when pi_obs > pi_target, subsample failure frames (y_fail=1) uniformly without replacement to n_pos' = round(n_neg * pi_target / (1 - pi_target)). When pi_obs <= pi_target, retain all frames.",
            "why_no_importance_weighting": "Importance weighting breaks L_v(lambda) in [0, 1] boundedness required by CRC Theorem 1; without-replacement subsampling preserves bounded clip losses.",
            "crc_rule": "Strict right-continuous c(X) = -s(X) > lambda fit on resampled D_cal via eval/metrics.py::fit_one_sided_crc.",
            "pi_targets": PI_TARGETS,
            "alphas": ALPHAS,
            "n_reps": N_REPS,
            "base_seed": BASE_SEED,
        },
        "ufldv2_r18": run_arch(
            "ufldv2_r18",
            ART_DIR / "ufldv2_strict_oof_logreg.pt",
            PROJECT_ROOT / "experiments" / "phase_b_eval_s42_cal" / "frame_predictions.parquet",
            PROJECT_ROOT / "experiments" / "phase_b_eval_s42_test_in" / "frame_predictions.parquet",
            PROJECT_ROOT / "experiments" / "phase_b_eval_s42_test" / "frame_predictions.parquet",
            seed_offset=0,
        ),
        "seglane_r34": run_arch(
            "seglane_r34",
            ART_DIR / "seglane_r34_logreg.pt",
            PROJECT_ROOT / "experiments" / "stage2_seglane_eval_s42_cal" / "frame_predictions.parquet",
            PROJECT_ROOT / "experiments" / "stage2_seglane_eval_s42_test_in" / "frame_predictions.parquet",
            PROJECT_ROOT / "experiments" / "stage2_seglane_eval_s42_test" / "frame_predictions.parquet",
            seed_offset=10000,
        ),
    }

    out_path = DATA_DIR / "stage3_prevalence_sensitivity.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    for arch in ("ufldv2_r18", "seglane_r34"):
        print(f"\n=== {arch} (D_test_in exploratory sensitivity, B={N_REPS}) ===")
        for pk, d in report[arch]["prevalence_grid"].items():
            a05 = d["alpha_0.05"]["test_in"]
            a10 = d["alpha_0.10"]["test_in"]
            print(
                f"  {pk} (ach cal={d['achieved_pi_cal_mean']:.3f}, tin={d['achieved_pi_test_in_mean']:.3f}) | "
                f"a=0.05: acc={a05['frame_acc']['mean']*100:.1f}+/-{a05['frame_acc']['std']*100:.1f}%, "
                f"clip_m={a05['clip_mass']['mean']:.4f}+/-{a05['clip_mass']['std']:.4f}, "
                f"cond={a05['cond_risk']['mean']*100:.1f}% | "
                f"a=0.10: acc={a10['frame_acc']['mean']*100:.1f}+/-{a10['frame_acc']['std']*100:.1f}%, "
                f"clip_m={a10['clip_mass']['mean']:.4f}+/-{a10['clip_mass']['std']:.4f}, "
                f"cond={a10['cond_risk']['mean']*100:.1f}%"
            )


if __name__ == "__main__":
    main()

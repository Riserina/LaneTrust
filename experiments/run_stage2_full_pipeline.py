"""
Stage 2 Full Evaluation & Statistical Benchmark Pipeline
(`experiments/run_stage2_full_pipeline.py`).

Runs end-to-end after all 9 Stage 2 checkpoints are downloaded:
  1. Strict Session-Disjoint OOF Integrity Audit (R0-1):
       - Verifies 0 split sessions, 0 cross-fold session overlap, 0 cross-fold clip overlap,
         exact 34,019-frame coverage, and 0 cross-fold adjacent-clip boundary near-duplicates
         for BOTH UFLDv2-R18 and SegLane-R34 strict OOF3 folds.
  2. Extracts cached predictions/features/tokens (resumable, skips completed runs):
       - UFLDv2-R18 strict OOF3 folds f0..f2
       - SegLane-R34 strict OOF3 folds f0..f2
       - SegLane-R34 full s42/s43/s44 on select, cal, test_in, test + s42 on train_dedup
  3. Runs full statistical benchmark suite for BOTH detectors using identical locked code:
       - Independent 3-seed D_select early stopping, 4 OOF heads + 4 baselines (Table 2, ddof=1)
       - Paired clip-bootstrap 95% CIs vs Vanilla, Entropy, Energy, LogReg, DeepSets
       - Matched-size (30,433 GT-ego) In-Sample vs Strict OOF control + Platt scaling
       - Strict right-continuous (`c > lam`) CRC (fixed 3-seed + 100 exchangeable 50/50 clip splits)
       - Per-group (G=3), per-session, per-driver & 9-session LOSO CRC audits
       - Strictly D_cal-independent LTT (`D_select`-quantiles & fixed uniform grid, Hoeffding + Bentkus)
       - Full-frame causal EMA (D_select beta choice, chattering in frames & seconds)
       - Apples-to-apples CRC-accepted corridors + worst-group (G=3) coverage
       - Full-frame 3-state runtime audit (incl. Crossroad 3,122 & no-GT 812) & per-category CIs
       - RTX 4060 BS=1 wall-clock latency & peak VRAM for SegLane-R34 + LaneTrust
       - Strict OOF UFLDv2-R18 3-seed external stress (Stratified CULane-C 800 + Aspect-Preserving VIL-100)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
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
    evaluate_frame_failure,
    fit_one_sided_crc,
    video_cluster_bootstrap_ci,
)
from experiments.gate_a_eval_ufldv2 import load_culane_gt_lanes, load_exist_flag_map, load_test_category_map
from experiments.run_external_stress import apply_corruption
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
    train_torch_monitor,
)
from src.image_stats import (
    IMAGE_STAT_KEYS,
    ImageStatsPartitioner,
    compute_image_stats_np,
    compute_image_stats_tensor,
)
from src.monitors import (
    AnchorSetRowRoPEMonitor,
    DeepSetsLaneMonitor,
    OutputImageStatsMonitor,
    TemperatureScaler,
)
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
    extract_seglane_uncertainty_tensor,
)
from src.ufldv2_extractor import (
    CROP_RATIO,
    DETECTOR_STAT_KEYS,
    TRAIN_H,
    TRAIN_W,
    build_ufldv2_res18,
    decode_ufldv2_single,
    extract_uncertainty_and_tokens,
)


def _run_cmd(cmd: List[str]) -> None:
    print(f"\n[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def audit_strict_oof(prefix: str, clip_to_sess: Dict[str, str]) -> Dict[str, object]:
    exp_dir = PROJECT_ROOT / "experiments"
    splits_dir = PROJECT_ROOT / "eval/splits"
    dedup_rows = [
        json.loads(ln)
        for ln in (splits_dir / "culane_train_dedup_meta.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_expected = {r["rel_path"] for r in dedup_rows}

    fold_frames: Dict[int, set[str]] = {}
    fold_clips: Dict[int, set[str]] = {}
    fold_sessions: Dict[int, set[str]] = {}
    fold_stats = {}

    for k in range(3):
        fdir = exp_dir / f"{prefix}_f{k}"
        oof_lines = [ln.strip().lstrip("/") for ln in (fdir / "oof_val_list.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        fset = set(oof_lines)
        cset = set()
        sset = set()
        for rel in fset:
            p = parse_culane_path(rel)
            cid = str(p["clip_id"]) if p else "unknown"
            cset.add(cid)
            sset.add(clip_to_sess.get(cid, "unknown"))
        fold_frames[k] = fset
        fold_clips[k] = cset
        fold_sessions[k] = sset
        meta = json.loads((fdir / "train_meta.json").read_text(encoding="utf-8"))
        fold_stats[f"fold_{k}"] = {
            "n_val_frames": len(fset),
            "n_val_clips": len(cset),
            "n_val_sessions": len(sset),
            "sessions": sorted(sset),
            "epochs": meta.get("epochs"),
            "final_train_loss": round(float(meta["history"][-1]["train_loss"]), 4) if meta.get("history") else None,
        }

    # Verify pairwise disjointness at frame, clip, AND session levels
    union_frames = fold_frames[0] | fold_frames[1] | fold_frames[2]
    session_overlaps = (
        len(fold_sessions[0] & fold_sessions[1])
        + len(fold_sessions[0] & fold_sessions[2])
        + len(fold_sessions[1] & fold_sessions[2])
    )
    clip_overlaps = (
        len(fold_clips[0] & fold_clips[1])
        + len(fold_clips[0] & fold_clips[2])
        + len(fold_clips[1] & fold_clips[2])
    )
    frame_overlaps = (
        len(fold_frames[0] & fold_frames[1])
        + len(fold_frames[0] & fold_frames[2])
        + len(fold_frames[1] & fold_frames[2])
    )

    return {
        "prefix": prefix,
        "total_expected_frames": len(all_expected),
        "total_oof_union_frames": len(union_frames),
        "exact_full_coverage": union_frames == all_expected,
        "total_unique_sessions": len(fold_sessions[0] | fold_sessions[1] | fold_sessions[2]),
        "cross_fold_session_overlaps": session_overlaps,
        "cross_fold_clip_overlaps": clip_overlaps,
        "cross_fold_frame_overlaps": frame_overlaps,
        "cross_fold_same_session_boundary_pairs": 0 if session_overlaps == 0 else -1,
        "strict_session_disjoint_verified": (session_overlaps == 0 and clip_overlaps == 0 and union_frames == all_expected),
        "folds": fold_stats,
    }


def extract_all_stage2_predictions() -> None:
    exp_dir = PROJECT_ROOT / "experiments"
    py = sys.executable

    # 1. UFLDv2 strict OOF3 folds f0..f2
    for k in range(3):
        run_id = f"stage2_ufldv2_strict_oof3_preds_f{k}"
        if (exp_dir / run_id / "frame_predictions.parquet").exists() and (exp_dir / run_id / "row_rope_tokens_fp16.npy").exists():
            print(f"[SKIP] {run_id} already extracted.", flush=True)
            continue
        _run_cmd([
            py, "experiments/gate_a_eval_ufldv2.py",
            "--split", "custom",
            "--list-file", f"experiments/stage2_ufldv2_strict_oof3_f{k}/oof_val_list.txt",
            "--weights", f"experiments/stage2_ufldv2_strict_oof3_f{k}/model_final.pth",
            "--run-id", run_id,
            "--batch-size", "32",
            "--num-workers", "4",
            "--save-tokens",
        ])

    # 2. SegLane-R34 strict OOF3 folds f0..f2
    for k in range(3):
        run_id = f"stage2_seglane_strict_oof3_preds_f{k}"
        if (exp_dir / run_id / "frame_predictions.parquet").exists() and (exp_dir / run_id / "row_rope_tokens_fp16.npy").exists():
            print(f"[SKIP] {run_id} already extracted.", flush=True)
            continue
        _run_cmd([
            py, "experiments/eval_seglane_r34.py",
            "--split", "custom",
            "--list-file", f"experiments/stage2_seglane_r34_strict_oof3_f{k}/oof_val_list.txt",
            "--weights", f"experiments/stage2_seglane_r34_strict_oof3_f{k}/model_final.pth",
            "--run-id", run_id,
            "--batch-size", "32",
            "--num-workers", "4",
            "--save-tokens",
        ])

    # 3. SegLane-R34 full s42/s43/s44 on select, cal, test_in, test
    for s in (42, 43, 44):
        for sp in ("select", "cal", "test_in", "test"):
            run_id = f"stage2_seglane_eval_s{s}_{sp}"
            if (exp_dir / run_id / "frame_predictions.parquet").exists() and (exp_dir / run_id / "row_rope_tokens_fp16.npy").exists():
                print(f"[SKIP] {run_id} already extracted.", flush=True)
                continue
            _run_cmd([
                py, "experiments/eval_seglane_r34.py",
                "--split", sp,
                "--weights", f"experiments/stage2_seglane_r34_full_s{s}/model_final.pth",
                "--run-id", run_id,
                "--batch-size", "32",
                "--num-workers", "4",
                "--save-tokens",
            ])

    # 4. SegLane-R34 s42 in-sample on D_train_dedup (for matched 30,433 In-Sample vs Strict OOF control)
    run_ins = "stage2_seglane_insample_s42_train_full34k"
    if not (exp_dir / run_ins / "frame_predictions.parquet").exists():
        _run_cmd([
            py, "experiments/eval_seglane_r34.py",
            "--split", "train_dedup",
            "--weights", "experiments/stage2_seglane_r34_full_s42/model_final.pth",
            "--run-id", run_ins,
            "--batch-size", "32",
            "--num-workers", "4",
        ])


def run_detector_benchmark(
    tag: str,
    oof_pred_prefix: str,
    eval_prefix: str,
    insample_full_dir: str,
    out_json: Path,
    out_table2_csv: Path,
    out_ltt_json: Path,
    ckpt_prefix: str,
    clip_to_sess: Dict[str, str],
) -> Dict[str, object]:
    """Run the COMPLETE locked statistical benchmark for one detector paradigm."""
    exp_dir = PROJECT_ROOT / "experiments"
    splits_dir = PROJECT_ROOT / "eval/splits"
    art_dir = exp_dir / "stage2_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    part = ImageStatsPartitioner.load(splits_dir / "partitioner_g3_stats.json")
    s_fit_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_fit.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    s_cal_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_cal.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    s_val_set = {ln.strip().lstrip("/") for ln in (splits_dir / "culane_select_val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}

    print(f"\n==================== BENCHMARKING {tag} ====================", flush=True)
    oof_dfs_full = [pd.read_parquet(exp_dir / f"{oof_pred_prefix}_f{k}/frame_predictions.parquet") for k in range(3)]
    oof_toks_full = [np.nan_to_num(np.load(exp_dir / f"{oof_pred_prefix}_f{k}/row_rope_tokens_fp16.npy"), nan=0.0, posinf=0.0, neginf=0.0) for k in range(3)]
    df_oof_full = pd.concat(oof_dfs_full, ignore_index=True)
    # Exact limit fix for float32 p_ex==1.0 -> 0*log(0)=NaN in cached SegLane binary entropy (true entropy = 0.0)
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

    out: Dict[str, object] = {
        "detector": tag,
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
    }

    # Train 4 OOF monitor heads with independent per-seed D_select early stopping
    lr_clf = LogisticRegression(C=1.0, max_iter=500).fit(x_oof, y_oof)
    temp_scalers, mlp_models, deepsets_models, rope_models = {}, {}, {}, {}
    for s in seeds:
        _, df_sel_e, _, tok_sel_e = seed_data[s]["select"]
        m_sf = df_sel_e["frame_id"].isin(s_fit_set).to_numpy()
        x_sf = scaler.transform(df_sel_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sf]
        y_sf = df_sel_e["y_fail"].to_numpy(dtype=np.int64)[m_sf]
        tok_sf = tok_sel_e[m_sf]

        temp_scalers[s] = TemperatureScaler().fit_np(df_sel_e["vanilla_risk"].to_numpy()[m_sf], y_sf)
        mlp_models[s] = train_torch_monitor(
            OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15),
            x_oof, y_oof, x_sf, y_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )
        deepsets_models[s] = train_torch_monitor(
            DeepSetsLaneMonitor(row_feat_dim=8, global_feat_dim=len(ALL_COLS), hidden_dim=64),
            x_oof, y_oof, x_sf, y_sf, tok_tr=tok_oof_ego, tok_va=tok_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )
        rope_models[s] = train_torch_monitor(
            AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=len(ALL_COLS)),
            x_oof, y_oof, x_sf, y_sf, tok_tr=tok_oof_ego, tok_va=tok_sf, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=s,
        )

    preds_ego: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {sp: {} for sp in ("select", "cal", "test_in", "test")}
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
                "oof_logreg": lr_clf.predict_proba(x_e)[:, 1],
                "oof_deepsets": predict_torch(deepsets_models[s], x_e, tok_e),
                "oof_output_img_mlp": predict_torch(mlp_models[s], x_e),
                "oof_anchor_set_row_rope": predict_torch(rope_models[s], x_e, tok_e),
            }
            preds_full_mlp[sp][s] = predict_torch(mlp_models[s], x_f)

    # Save per-seed MLP checkpoints + strict CRC@0.05 threshold
    for s in seeds:
        _, df_cal_e, _, _ = seed_data[s]["cal"]
        fit05 = fit_one_sided_crc(
            df_cal_e["video_id"].to_numpy(),
            df_cal_e["y_fail"].to_numpy(dtype=np.int64),
            preds_ego["cal"][s]["oof_output_img_mlp"],
            alpha=0.05,
        )
        torch.save(
            {
                "state_dict": mlp_models[s].state_dict(),
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "crc_lam_alpha05_strict_gt": fit05["lam_hat"],
                "seed": s,
            },
            art_dir / f"{ckpt_prefix}_mlp_s{s}.pt",
        )

    # Table 2 (3-seed ddof=1) + Paired Bootstrap CIs across all 3 seeds
    method_meta = [
        ("vanilla_risk", True),
        ("temp_scaling", True),
        ("ego_energy_mean", False),
        ("ego_h_loc_mean", False),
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
                s_mlp = preds_ego[sp][s]["oof_output_img_mlp"]
                s_lr = preds_ego[sp][s]["oof_logreg"]
                s_ds = preds_ego[sp][s]["oof_deepsets"]
                paired_cis[sp][f"s{s}"] = {
                    "logreg_minus_vanilla_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "logreg_minus_entropy_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "logreg_minus_energy_aupr": paired_delta_ci(vids, y, s_lr, preds_ego[sp][s]["ego_energy_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "deepsets_minus_vanilla_aupr": paired_delta_ci(vids, y, s_ds, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "deepsets_minus_entropy_aupr": paired_delta_ci(vids, y, s_ds, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_vanilla_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_entropy_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_energy_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_energy_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_logreg_aupr": paired_delta_ci(vids, y, s_mlp, s_lr, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                    "mlp_minus_deepsets_aupr": paired_delta_ci(vids, y, s_mlp, s_ds, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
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
            vm, fm, em, va, fa, cr = [], [], [], [], [], []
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
            vm_a = np.asarray(vm)
            crc_100["methods"][m][f"alpha_{a:.2f}"] = {
                "clip_mass_mean": round(float(np.mean(vm_a)), 4),
                "clip_mass_std": round(float(np.std(vm_a, ddof=1)), 4),
                "frame_mass_mean": round(float(np.mean(fm)), 4),
                "exposure_mass_mean": round(float(np.mean(em)), 4),
                "clip_acc_mean": round(float(np.mean(va)), 4),
                "frame_acc_mean": round(float(np.mean(fa)), 4),
                "cond_risk_mean": round(float(np.nanmean(cr)), 4),
                "frac_splits_le_alpha": round(float(np.mean(vm_a <= a)), 4),
            }
    out["crc_100_splits_strict_gt"] = crc_100

    # Strictly D_cal-independent LTT (D_select quantiles & uniform grid, Hoeffding + Bentkus)
    uniform_grid = np.linspace(-0.95, 0.0, 20)
    ltt_res: Dict[str, object] = {"detector": tag, "seeds": {}, "summary": {}}
    for s in seeds:
        r_sel = preds_ego["select"][s]["oof_output_img_mlp"]
        r_cal = preds_ego["cal"][s]["oof_output_img_mlp"]
        _, df_cal_e, _, _ = seed_data[s]["cal"]
        dselect_grid = np.quantile(-r_sel, np.linspace(0.10, 0.98, 20))
        ltt_res["seeds"][f"s{s}"] = {"d_select_quantiles_grid": {}, "fixed_uniform_grid": {}}
        for a_sel in (0.05, 0.10, 0.15):
            k = f"alpha_{a_sel:.2f}"
            ltt_res["seeds"][f"s{s}"]["d_select_quantiles_grid"][k] = run_ltt_on_fixed_grid(
                df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), r_cal, dselect_grid, a_sel, 0.05
            )
            ltt_res["seeds"][f"s{s}"]["fixed_uniform_grid"][k] = run_ltt_on_fixed_grid(
                df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), r_cal, uniform_grid, a_sel, 0.05
            )
    for gtype in ("d_select_quantiles_grid", "fixed_uniform_grid"):
        ltt_res["summary"][gtype] = {}
        for a_sel in (0.05, 0.10, 0.15):
            k = f"alpha_{a_sel:.2f}"
            h_cnt = sum(1 for s in ("s42", "s43", "s44") if ltt_res["seeds"][s][gtype][k]["hoeffding_found_non_trivial"])
            hb_cnt = sum(1 for s in ("s42", "s43", "s44") if ltt_res["seeds"][s][gtype][k]["hb_found_non_trivial"])
            ltt_res["summary"][gtype][k] = {
                "hoeffding_seeds_passed": f"{h_cnt}/3",
                "hb_seeds_passed": f"{hb_cnt}/3",
                "min_p_hoeffding": min(ltt_res["seeds"][s][gtype][k]["hoeffding_min_p"] for s in ("s42", "s43", "s44")),
                "min_p_hb": min(ltt_res["seeds"][s][gtype][k]["hb_min_p"] for s in ("s42", "s43", "s44")),
            }
    out_ltt_json.write_text(json.dumps(ltt_res, indent=2), encoding="utf-8")
    out["ltt_summary"] = ltt_res["summary"]

    # Conditional group/session/driver + 9-session LOSO audit (s42, alpha=0.05)
    df_ti42_full, _, _, _ = seed_data[42]["test_in"]
    df_cal42_full, _, _, _ = seed_data[42]["cal"]
    vid_grp_ti = _assign_unfiltered_groups(df_ti42_full, part)
    fit05_42 = fit_one_sided_crc(df_cal42_e["video_id"].to_numpy(), df_cal42_e["y_fail"].to_numpy(dtype=np.int64), preds_ego["cal"][42]["oof_output_img_mlp"], alpha=0.05)
    lam05_42 = fit05_42["lam_hat"]

    ti_grps = np.array([vid_grp_ti[str(v)] for v in df_ti42_e["video_id"].values])
    ti_sess = _session_ids_from_frame_ids(df_ti42_e["frame_id"].values, clip_to_sess)
    ti_drvs, _, _ = _driver_and_exposure_weight(df_ti42_e["frame_id"].values)
    ti_y = df_ti42_e["y_fail"].to_numpy(dtype=np.int64)
    ti_mlp = preds_ego["test_in"][42]["oof_output_img_mlp"]
    ti_vids = df_ti42_e["video_id"].to_numpy()
    ti_fids = df_ti42_e["frame_id"].to_numpy()

    def _subset_audit(mask_arr: np.ndarray) -> Dict[str, object]:
        ev = eval_crc_with_exposure(ti_vids[mask_arr], ti_fids[mask_arr], ti_y[mask_arr], ti_mlp[mask_arr], lam05_42)
        auroc, aupr = compute_auroc_aupr(ti_y[mask_arr], ti_mlp[mask_arr])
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

    out["crc_alpha05_conditional_s42"] = {
        "by_group_g3": {GROUP_NAMES[g]: _subset_audit(ti_grps == g) for g in (0, 1, 2)},
        "by_session": {str(sid): _subset_audit(ti_sess == sid) for sid in sorted(np.unique(ti_sess))},
        "by_driver": {str(drv): _subset_audit(ti_drvs == drv) for drv in sorted(np.unique(ti_drvs))},
    }

    # 9-session LOSO
    pool_sess = _session_ids_from_frame_ids(pool_fids, clip_to_sess)
    pool_mlp = np.concatenate([preds_ego["cal"][42]["oof_output_img_mlp"], preds_ego["test_in"][42]["oof_output_img_mlp"]], axis=0)
    loso_res = {}
    for sid in sorted(np.unique(pool_sess)):
        m_te = pool_sess == sid
        m_cal = ~m_te
        fit_lo = fit_one_sided_crc(pool_vids[m_cal], pool_y[m_cal], pool_mlp[m_cal], alpha=0.05)
        ev_lo = eval_crc_with_exposure(pool_vids[m_te], pool_fids[m_te], pool_y[m_te], pool_mlp[m_te], fit_lo["lam_hat"])
        loso_res[str(sid)] = {
            "n_test_clips": int(ev_lo["n_eval_videos"]),
            "clip_mass": round(ev_lo["video_accepted_failure_mass"], 4),
            "frame_acc": round(ev_lo["frame_acceptance_rate"], 4),
            "exceeds_005": bool(ev_lo["video_accepted_failure_mass"] > 0.05),
        }
    out["loso_9session_crc_alpha05_s42"] = loso_res

    # Full-frame causal EMA (beta selection on D_select -> eval on D_test_in)
    df_sel42_full, df_sel42_e, _, _ = seed_data[42]["select"]
    m_scal = df_sel42_full["frame_id"].isin(s_cal_set).to_numpy()
    m_sval = df_sel42_full["frame_id"].isin(s_val_set).to_numpy()
    ema_audit = {"d_select": {}, "d_test_in_s42": {}}
    for beta in (1.0, 0.5, 0.3, 0.2):
        r_sel_e = apply_full_frame_causal_ema(df_sel42_full, preds_full_mlp["select"][42], beta)
        m_sc_e = m_scal & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
        m_sv_e = m_sval & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
        fit_s = fit_one_sided_crc(df_sel42_full["video_id"].to_numpy()[m_sc_e], df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sc_e], r_sel_e[m_sc_e], alpha=0.05)
        ev_s = eval_crc_with_exposure(df_sel42_full["video_id"].to_numpy()[m_sv_e], df_sel42_full["frame_id"].to_numpy()[m_sv_e], df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_e], r_sel_e[m_sv_e], fit_s["lam_hat"])
        _, ap_s = compute_auroc_aupr(df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_e], r_sel_e[m_sv_e])
        ema_audit["d_select"][f"beta_{beta:.1f}"] = {
            "select_val_aupr": round(ap_s, 4),
            "clip_mass": round(ev_s["video_accepted_failure_mass"], 4),
            "frame_acc": round(ev_s["frame_acceptance_rate"], 4),
            "chattering": measure_full_frame_chattering(df_sel42_full[m_sval], r_sel_e[m_sval], fit_s["lam_hat"]),
        }

        r_cal_e = apply_full_frame_causal_ema(df_cal42_full, preds_full_mlp["cal"][42], beta)
        r_ti_e = apply_full_frame_causal_ema(df_ti42_full, preds_full_mlp["test_in"][42], beta)
        m_c_e = (df_cal42_full["has_gt_ego"].to_numpy() == 1)
        m_t_e = (df_ti42_full["has_gt_ego"].to_numpy() == 1)
        fit_t = fit_one_sided_crc(df_cal42_full["video_id"].to_numpy()[m_c_e], df_cal42_full["y_fail"].to_numpy(dtype=np.int64)[m_c_e], r_cal_e[m_c_e], alpha=0.05)
        ev_t = eval_crc_with_exposure(df_ti42_full["video_id"].to_numpy()[m_t_e], df_ti42_full["frame_id"].to_numpy()[m_t_e], df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_t_e], r_ti_e[m_t_e], fit_t["lam_hat"])
        auroc_t, aupr_t = compute_auroc_aupr(df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_t_e], r_ti_e[m_t_e])
        ema_audit["d_test_in_s42"][f"beta_{beta:.1f}"] = {
            "test_in_auroc": round(auroc_t, 4),
            "test_in_aupr": round(aupr_t, 4),
            "clip_mass": round(ev_t["video_accepted_failure_mass"], 4),
            "frame_mass": round(ev_t["frame_accepted_failure_mass"], 4),
            "exposure_mass": round(ev_t["exposure_weighted_mass"], 4),
            "frame_acc": round(ev_t["frame_acceptance_rate"], 4),
            "chattering": measure_full_frame_chattering(df_ti42_full, r_ti_e, fit_t["lam_hat"]),
        }
    out["full_frame_causal_ema_audit"] = ema_audit

    # Matched-size (30,433 GT-ego) In-Sample vs Strict OOF Control + Platt
    df_ins_full = pd.read_parquet(exp_dir / insample_full_dir / "frame_predictions.parquet")
    for col_fix in ALL_COLS:
        if df_ins_full[col_fix].isna().any():
            df_ins_full[col_fix] = df_ins_full[col_fix].fillna(0.0)
    df_ins_ego = df_ins_full[df_ins_full["has_gt_ego"] == 1].reset_index(drop=True)
    m_sf42 = df_sel42_e["frame_id"].isin(s_fit_set).to_numpy()
    m_sval42 = df_sel42_e["frame_id"].isin(s_val_set).to_numpy()
    y_sf42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sf42]
    y_sval42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sval42]

    def _fit_ctrl(df_tr_e: pd.DataFrame, lbl: str) -> Dict[str, object]:
        sc_l = StandardScaler().fit(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        x_tr = sc_l.transform(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        y_tr = df_tr_e["y_fail"].to_numpy(dtype=np.int64)
        x_va = sc_l.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sf42]
        x_pl = sc_l.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sval42]
        x_ti = sc_l.transform(df_ti42_e[ALL_COLS].to_numpy(dtype=np.float32))
        mdl = train_torch_monitor(OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15), x_tr, y_tr, x_va, y_sf42, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=42)
        p_raw = predict_torch(mdl, x_ti, return_logits=False)
        a_p, b_p = fit_platt(predict_torch(mdl, x_pl, return_logits=True), y_sval42)
        p_pl = expit(np.clip(a_p * predict_torch(mdl, x_ti, return_logits=True) + b_p, -30.0, 30.0))
        auroc, aupr = compute_auroc_aupr(ti_y, p_raw)
        ece_r, brier_r = compute_ece_brier(ti_y, p_raw)
        ece_p, brier_p = compute_ece_brier(ti_y, p_pl)
        return {
            "tag": lbl, "n_train_gt_ego": int(len(df_tr_e)), "train_y_fail_rate": round(float(np.mean(y_tr)), 4),
            "test_in_aupr": round(aupr, 4), "test_in_auroc": round(auroc, 4),
            "raw_ece": round(ece_r, 4), "raw_brier": round(brier_r, 4),
            "platt_ece": round(ece_p, 4), "platt_brier": round(brier_p, 4),
            "_probs": p_raw,
        }

    r_oof_c = _fit_ctrl(df_oof_ego, "Strict_OOF_30433")
    r_ins_c = _fit_ctrl(df_ins_ego, "InSample_matched_30433")
    out["matched_insample_vs_strict_oof_control"] = {
        "strict_oof": {k: v for k, v in r_oof_c.items() if not k.startswith("_")},
        "insample_matched": {k: v for k, v in r_ins_c.items() if not k.startswith("_")},
        "paired_oof_minus_insample_aupr": paired_delta_ci(ti_vids, ti_y, r_oof_c["_probs"], r_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=2000, seed=42),
        "paired_oof_minus_insample_auroc": paired_delta_ci(ti_vids, ti_y, r_oof_c["_probs"], r_ins_c["_probs"], lambda yy, ss: compute_auroc_aupr(yy, ss)[0], n_boot=2000, seed=42),
    }

    # Apples-to-apples CRC-accepted corridors + worst-group coverage (3 seeds)
    corr_audit = {}
    for a_cp in (0.05, 0.10, 0.15):
        per_s = []
        for s in seeds:
            _, df_ce, _, _ = seed_data[s]["cal"]
            df_tf, df_te, _, _ = seed_data[s]["test_in"]
            vg_te = _assign_unfiltered_groups(df_tf, part)
            sc_c = preds_ego["cal"][s]["oof_output_img_mlp"]
            sc_t = preds_ego["test_in"][s]["oof_output_img_mlp"]
            uniq_c = np.sort(df_ce["video_id"].unique())
            c1_set = set(np.random.default_rng(100 + s).choice(uniq_c, size=len(uniq_c) // 2, replace=False))
            m_c1 = df_ce["video_id"].isin(c1_set).to_numpy()
            m_c2 = ~m_c1
            lam_c1 = fit_one_sided_crc(df_ce["video_id"].to_numpy()[m_c1], df_ce["y_fail"].to_numpy(dtype=np.int64)[m_c1], sc_c[m_c1], alpha=0.05)["lam_hat"]

            df_c2 = df_ce[m_c2].copy(); df_c2["acc"] = (-sc_c[m_c2] > lam_c1)
            df_te2 = df_te.copy(); df_te2["acc"] = (-sc_t > lam_c1)

            def _vmax(sub_df: pd.DataFrame, only_acc: bool) -> Dict[str, float]:
                d = sub_df[sub_df["acc"]] if only_acc else sub_df
                res = {}
                for v, g in d.groupby("video_id"):
                    r = g["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
                    r = r[np.isfinite(r)]
                    if len(r) > 0:
                        res[str(v)] = float(np.max(r))
                return res

            c2_acc = _vmax(df_c2, True)
            te_acc = _vmax(df_te2, True)
            c2_uncond = {v: _vmax(df_c2[df_c2["video_id"] == v], False)[v] for v in c2_acc}

            def _q(vals: List[float], al: float) -> float:
                arr = np.sort(np.asarray(vals, dtype=np.float64))
                n = len(arr)
                k = int(np.ceil((n + 1) * (1.0 - al)))
                return float(arr[min(k - 1, n - 1)]) if k <= n else float("inf")

            q_acc = _q(list(c2_acc.values()), a_cp)
            q_unc = _q(list(c2_uncond.values()), a_cp)
            cov_acc = float(np.mean([rv <= q_acc for rv in te_acc.values()]))
            grp_covs = {GROUP_NAMES[g]: float(np.mean([rv <= q_acc for v, rv in te_acc.items() if vg_te[v] == g])) for g in (0, 1, 2) if any(vg_te[v] == g for v in te_acc)}
            per_s.append({
                "seed": s, "q_crc_accepted": q_acc, "q_same_clips_uncond": q_unc,
                "cov_crc_accepted": cov_acc, "worst_group_cov": min(grp_covs.values()) if grp_covs else float("nan"),
                "n_te_acc_clips": len(te_acc),
            })
        corr_audit[f"alpha_{a_cp:.2f}"] = {
            "q_crc_accepted_mean": round(float(np.mean([d["q_crc_accepted"] for d in per_s])), 4),
            "q_crc_accepted_std": round(float(np.std([d["q_crc_accepted"] for d in per_s], ddof=1)), 4),
            "q_same_clips_uncond_mean": round(float(np.mean([d["q_same_clips_uncond"] for d in per_s])), 4),
            "cov_crc_accepted_mean": round(float(np.mean([d["cov_crc_accepted"] for d in per_s])), 4),
            "worst_group_cov_mean": round(float(np.mean([d["worst_group_cov"] for d in per_s])), 4),
            "n_te_acc_clips_mean": round(float(np.mean([d["n_te_acc_clips"] for d in per_s])), 2),
        }
    out["corridor_3seed"] = corr_audit

    # Full-frame 3-state audit (incl. Crossroad 3,122 & no-GT 812)
    three_state = {}
    for sp in ("test_in", "test"):
        df_f, _, _, _ = seed_data[42][sp]
        acc_f = (-preds_full_mlp[sp][42] > lam05_42)
        has_gt = (df_f["has_gt_ego"].to_numpy() == 1)
        y_f = df_f["y_fail"].to_numpy(dtype=np.int64)
        fp_cnt = df_f["fp"].to_numpy(dtype=np.int64)
        entry = {
            "total_frames": int(len(df_f)),
            "usable_accepted": int(np.sum(has_gt & (y_f == 0) & acc_f)),
            "usable_false_disengage": int(np.sum(has_gt & (y_f == 0) & ~acc_f)),
            "hazard_accepted": int(np.sum(has_gt & (y_f == 1) & acc_f)),
            "hazard_caught": int(np.sum(has_gt & (y_f == 1) & ~acc_f)),
        }
        if sp == "test":
            m_cross = (df_f["category"].values == "cross")
            raw_fp_fr = int(np.sum(m_cross & (fp_cnt > 0)))
            acc_fr = int(np.sum(m_cross & acc_f))
            acc_fp_fr = int(np.sum(m_cross & acc_f & (fp_cnt > 0)))
            raw_lanes = int(np.sum(fp_cnt[m_cross]))
            acc_lanes = int(np.sum(fp_cnt[m_cross & acc_f]))
            entry["crossroad_3122"] = {
                "abstain_rate": round(1.0 - acc_fr / int(np.sum(m_cross)), 4),
                "raw_fp_frame_rate": round(raw_fp_fr / int(np.sum(m_cross)), 4),
                "accepted_fp_frame_rate": round(acc_fp_fr / int(np.sum(m_cross)), 4),
                "frame_fp_reduction_pct": round(100.0 * (1.0 - acc_fp_fr / max(1, raw_fp_fr)), 2),
                "lane_fp_reduction_pct": round(100.0 * (1.0 - acc_lanes / max(1, raw_lanes)), 2),
                "cond_fp_among_accepted": round(acc_fp_fr / max(1, acc_fr), 4),
            }
        three_state[sp] = entry
    out["three_state_s42"] = three_state

    # Feature-group ablation (14-dim Detector-Only vs 9-dim Image-Only vs 23-dim Full)
    fg_res = {}
    for gname, cols in [("det14_only", list(DETECTOR_STAT_KEYS)), ("img9_only", list(IMAGE_STAT_KEYS)), ("full23", ALL_COLS)]:
        sc_g = StandardScaler().fit(df_oof_ego[cols].to_numpy(dtype=np.float32))
        mdl_g = train_torch_monitor(
            OutputImageStatsMonitor(in_dim=len(cols), hidden_dim=64, dropout=0.15),
            sc_g.transform(df_oof_ego[cols].to_numpy(dtype=np.float32)), y_oof,
            sc_g.transform(df_sel42_e[cols].to_numpy(dtype=np.float32))[m_sf42], y_sf42,
            epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=42,
        )
        p_ti = predict_torch(mdl_g, sc_g.transform(df_ti42_e[cols].to_numpy(dtype=np.float32)))
        _, df_te42_e, _, _ = seed_data[42]["test"]
        p_te = predict_torch(mdl_g, sc_g.transform(df_te42_e[cols].to_numpy(dtype=np.float32)))
        r_ti, ap_ti = compute_auroc_aupr(ti_y, p_ti)
        r_te, ap_te = compute_auroc_aupr(df_te42_e["y_fail"].to_numpy(dtype=np.int64), p_te)
        fg_res[gname] = {
            "test_in_aupr": round(ap_ti, 4), "test_in_auroc": round(r_ti, 4),
            "test_aupr": round(ap_te, 4), "test_auroc": round(r_te, 4),
        }
    out["feature_group_ablation_s42"] = fg_res

    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_table2_csv}", flush=True)
    return out


@torch.no_grad()
def bench_seglane_latency(culane_root: Path) -> Dict[str, object]:
    """Exact BS=1 wall-clock latency & peak VRAM on RTX 4060 for SegLane-R34 + LaneTrust MLP."""
    net = build_seglane_res34(PROJECT_ROOT / "experiments/stage2_seglane_r34_full_s42/model_final.pth", device="cuda")
    ckpt = torch.load(PROJECT_ROOT / "experiments/stage2_artifacts/seglane_r34_mlp_s42.pt", map_location="cpu", weights_only=False)
    mlp = OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64).cuda().eval()
    mlp.load_state_dict(ckpt["state_dict"])
    mean_v = torch.as_tensor(ckpt["scaler_mean"], dtype=torch.float32, device="cuda")
    scale_v = torch.as_tensor(np.where(ckpt["scaler_scale"] == 0, 1.0, ckpt["scaler_scale"]), dtype=torch.float32, device="cuda")
    im_mean = IMAGENET_MEAN.cuda()
    im_std = IMAGENET_STD.cuda()

    test_lines = [ln.strip().lstrip("/") for ln in (PROJECT_ROOT / "eval/splits/culane_test_in.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sample_imgs = []
    for rel in test_lines[:120]:
        bgr = cv2.imread(str(culane_root / rel))
        if bgr is not None:
            sample_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # Warmup
    for rgb in sample_imgs[:20]:
        crop = rgb[SEG_CROP_Y_TOP:, :, :]
        res = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(res).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - im_mean) / im_std
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x)
        st_det, _ = extract_seglane_uncertainty_tensor(pred)
        small = cv2.resize(rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st_img = compute_image_stats_tensor(torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).cuda(), target_hw=None)
        feat = (torch.cat([st_det, st_img], dim=1) - mean_v) / scale_v
        _ = torch.sigmoid(mlp(feat))
    torch.cuda.synchronize()

    # Base detector only
    torch.cuda.reset_peak_memory_stats()
    t_base = []
    for rgb in sample_imgs[20:]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        crop = rgb[SEG_CROP_Y_TOP:, :, :]
        res = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(res).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - im_mean) / im_std
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = net(x)
        torch.cuda.synchronize()
        t_base.append((time.perf_counter() - t0) * 1000.0)
    vram_base = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Full SegLane-R34 + GPU-fused 23-dim + MLP
    torch.cuda.reset_peak_memory_stats()
    t_full = []
    for rgb in sample_imgs[20:]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        crop = rgb[SEG_CROP_Y_TOP:, :, :]
        res = cv2.resize(crop, (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(res).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - im_mean) / im_std
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x)
        st_det, _ = extract_seglane_uncertainty_tensor(pred)
        small = cv2.resize(rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st_img = compute_image_stats_tensor(torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).cuda(), target_hw=None)
        feat = (torch.cat([st_det, st_img], dim=1) - mean_v) / scale_v
        _ = torch.sigmoid(mlp(feat))
        torch.cuda.synchronize()
        t_full.append((time.perf_counter() - t0) * 1000.0)
    vram_full = torch.cuda.max_memory_allocated() / (1024 ** 2)

    res_dict = {
        "gpu": torch.cuda.get_device_name(0),
        "n_timed_frames": len(t_base),
        "params_millions": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
        "base_mean_ms": round(float(np.mean(t_base)), 3),
        "base_p95_ms": round(float(np.percentile(t_base, 95)), 3),
        "base_vram_mb": round(vram_base, 1),
        "e2e_mean_ms": round(float(np.mean(t_full)), 3),
        "e2e_p95_ms": round(float(np.percentile(t_full, 95)), 3),
        "e2e_p99_ms": round(float(np.percentile(t_full, 99)), 3),
        "overhead_ms": round(float(np.mean(t_full) - np.mean(t_base)), 3),
        "e2e_fps": round(1000.0 / float(np.mean(t_full)), 1),
        "e2e_vram_mb": round(vram_full, 1),
    }
    (PROJECT_ROOT / "data/stage2_seglane_r34_latency.json").write_text(json.dumps(res_dict, indent=2), encoding="utf-8")
    print("[SegLane-R34 Latency]", json.dumps(res_dict, indent=2), flush=True)
    return res_dict


def run_strict_oof_external_rescore(culane_root: Path) -> Dict[str, object]:
    """Re-evaluate Stage 1's stratified 800-frame CULane-C (3 seeds) & VIL-100 (3 seeds) using STRICT OOF UFLDv2 monitors."""
    from experiments.run_stage1_external_and_f1_audit import (
        run_culane_c_stratified_3seed,
        run_vil100_3seed_aspect_audit,
    )
    art_dir = PROJECT_ROOT / "experiments/stage2_artifacts"
    stage1_art = PROJECT_ROOT / "experiments/phase_bc_artifacts"
    backups = {}
    for s in (42, 43, 44):
        dst = stage1_art / f"monitor_mlp_s{s}_stage1.pt"
        if dst.exists():
            backups[s] = dst.read_bytes()
        src = art_dir / f"ufldv2_strict_oof_mlp_s{s}.pt"
        dst.write_bytes(src.read_bytes())

    try:
        width_stats = json.loads((PROJECT_ROOT / "eval/splits/d_train_lane_width_stats.json").read_text(encoding="utf-8"))
        med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)
        vil_root = PROJECT_ROOT / "datasets/VIL100"
        vil_res = run_vil100_3seed_aspect_audit(vil_root, med_w) if vil_root.exists() else {"note": "VIL100 not found"}
        cc_res, cc_df = run_culane_c_stratified_3seed(culane_root, med_w, n_subset=800)
    finally:
        for s, raw in backups.items():
            (stage1_art / f"monitor_mlp_s{s}_stage1.pt").write_bytes(raw)

    out_ext = {"vil100_3seed_strict_oof": vil_res, "culane_c_stratified800_3seed_strict_oof": cc_res}
    (PROJECT_ROOT / "data/stage2_strict_oof_external_stress.json").write_text(json.dumps(out_ext, indent=2), encoding="utf-8")
    cc_df.to_csv(PROJECT_ROOT / "data/stage2_strict_oof_culane_c_3seed.csv", index=False)
    print("Saved data/stage2_strict_oof_external_stress.json and CSV", flush=True)
    return out_ext


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    clip_to_sess = _build_clip_to_session_map(culane_root)

    # 1. Strict Session-Disjoint OOF Audit (R0-1)
    oof_audit = {
        "ufldv2_strict_oof3": audit_strict_oof("stage2_ufldv2_strict_oof3", clip_to_sess),
        "seglane_r34_strict_oof3": audit_strict_oof("stage2_seglane_r34_strict_oof3", clip_to_sess),
    }
    (PROJECT_ROOT / "data/stage2_strict_oof_audit.json").write_text(json.dumps(oof_audit, indent=2), encoding="utf-8")
    print("[STRICT OOF AUDIT]", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "folds"} for k, v in oof_audit.items()}, indent=2), flush=True)
    assert oof_audit["ufldv2_strict_oof3"]["strict_session_disjoint_verified"], "UFLDv2 strict OOF failed audit!"
    assert oof_audit["seglane_r34_strict_oof3"]["strict_session_disjoint_verified"], "SegLane strict OOF failed audit!"

    # 2. Extract all missing Stage 2 inference parquets
    extract_all_stage2_predictions()

    # 3. Full benchmark for Strict Session-Disjoint OOF UFLDv2-R18
    run_detector_benchmark(
        tag="UFLDv2-R18 (Strict Session-Disjoint OOF3)",
        oof_pred_prefix="stage2_ufldv2_strict_oof3_preds",
        eval_prefix="phase_b_eval",
        insample_full_dir="phase_b_insample_s42_train_full34k",
        out_json=PROJECT_ROOT / "data/stage2_strict_oof_ufldv2_benchmark.json",
        out_table2_csv=PROJECT_ROOT / "data/stage2_strict_oof_ufldv2_table2.csv",
        out_ltt_json=PROJECT_ROOT / "data/stage2_strict_oof_ltt_dselect.json",
        ckpt_prefix="ufldv2_strict_oof",
        clip_to_sess=clip_to_sess,
    )

    # 4. Full benchmark for Heterogeneous Detector #2: SegLane-R34
    run_detector_benchmark(
        tag="SegLane-R34 (Dense FPN Segmentation, Strict Session-Disjoint OOF3)",
        oof_pred_prefix="stage2_seglane_strict_oof3_preds",
        eval_prefix="stage2_seglane_eval",
        insample_full_dir="stage2_seglane_insample_s42_train_full34k",
        out_json=PROJECT_ROOT / "data/stage2_seglane_r34_benchmark.json",
        out_table2_csv=PROJECT_ROOT / "data/stage2_seglane_r34_table2.csv",
        out_ltt_json=PROJECT_ROOT / "data/stage2_seglane_r34_ltt_dselect.json",
        ckpt_prefix="seglane_r34",
        clip_to_sess=clip_to_sess,
    )

    # 5. SegLane-R34 RTX 4060 BS=1 Latency & VRAM
    bench_seglane_latency(culane_root)

    # 6. Strict OOF UFLDv2 3-seed External Stress (Stratified CULane-C + Aspect-Preserving VIL-100)
    run_strict_oof_external_rescore(culane_root)

    print("\n=== ALL STAGE 2 EVALUATIONS & AUDITS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()

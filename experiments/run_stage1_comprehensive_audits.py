"""
Stage 1 Comprehensive Statistical, CRC, EMA, Matched In-Sample & Diagnostic Audit Suite
(`experiments/run_stage1_comprehensive_audits.py`).

Runs strictly locally using saved `frame_predictions.parquet` and `row_rope_tokens_fp16.npy`
(after `phase_b_eval_s43_select`, `phase_b_eval_s44_select`, and `phase_b_insample_s42_train_full34k`
are generated). Closes:
  - R0-4: Strict right-continuous CRC (`c > lam`) across ALL evaluations
  - R1-1: OOF -> full detector score drift table
  - R1-2 / R2-4: Exact 4-tuple denominators (total frames / GT-ego frames / total clips / active clips)
  - R1-3: Apples-to-apples same-accepted-subset corridor comparison + worst-group (G=3) coverage
  - R1-5 / R2-15: 30frame vs 90frame exposure-time weighting + full-frame causal EMA (including no-GT frames)
                  + chattering/burst in seconds & 30frame subset + EMA AUPR trade-off (beta chosen on D_select)
  - R1-8: Per-category clip-bootstrap 95% CIs on CULane test
  - R1-10: 9-session leave-one-session-out (LOSO) sensitivity on D_eval_pool + session/clip/frame table
  - R1-11 / R1-18: Full-frame 3-state confusion matrix (incl. 3,122 Crossroad + 812 non-crossroad no-GT)
                   + explicit frame-level vs lane-level Crossroad reduction & conditional FP=100% audit
  - R1-12: Independent per-seed D_select early stopping / Platt / TempScaling + per-seed bootstrap CIs
  - R1-14: Per-group (G=3) & per-session accepted-failure mass + bootstrap CIs
  - R1-15 / R2-2: Matched-size (30,433 GT-ego) AND subsampled (8,948 GT-ego) In-Sample vs OOF controls
                  using the EXACT same trainer & hyperparameters (+ Platt control & paired bootstrap CI)
  - R1-16: All 4 monitor heads (LogReg, MLP, DeepSets, Row-RoPE) in fixed 3-seed CRC AND 100-split CRC
  - R1-17: Paired clip-bootstrap CIs vs Row-Anchor Entropy & Ego Logit Energy
  - R2-28: `clips with >=1 accepted frame` & `all-abstained clips` counts

Outputs:
  - `data/stage1_comprehensive_audits.json`
  - `data/stage1_table2_independent_3seed.csv`
  - `experiments/phase_bc_artifacts/monitor_mlp_s42_stage1.pt` (and s43, s44)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.audit_culane import group_clips_into_recordings, load_list_file, parse_culane_path
from eval.metrics import (
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_ece_brier,
    compute_selective_metrics,
    eval_one_sided_crc,
    fit_one_sided_crc,
    video_cluster_bootstrap_ci,
)
from src.image_stats import IMAGE_STAT_KEYS, ImageStatsPartitioner
from src.monitors import (
    AnchorSetRowRoPEMonitor,
    DeepSetsLaneMonitor,
    OutputImageStatsMonitor,
    TemperatureScaler,
)
from src.ufldv2_extractor import DETECTOR_STAT_KEYS

DET_COLS = list(DETECTOR_STAT_KEYS)
IMG_COLS = list(IMAGE_STAT_KEYS)
ALL_COLS = DET_COLS + IMG_COLS
GROUP_NAMES = ["low_light", "degraded_day", "clear_day"]


def _driver_and_exposure_weight(frame_ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return per-frame (driver_str, frame_interval_sec, exposure_weight):
      - driver_23_30frame / driver_182_30frame / driver_37_30frame / driver_100_30frame: 1.0 sec/frame (weight 1.0)
      - driver_161_90frame / driver_193_90frame: 3.0 sec/frame (weight 3.0)
    """
    drivers = []
    dt_sec = []
    for fid in frame_ids:
        top = str(fid).split("/")[0]
        drivers.append(top)
        dt_sec.append(3.0 if "90frame" in top else 1.0)
    dt = np.asarray(dt_sec, dtype=np.float64)
    return np.asarray(drivers), dt, dt.copy()


def _build_clip_to_session_map(culane_root: Path) -> Dict[str, str]:
    list_dir = culane_root / "list"
    all_tv = load_list_file(list_dir / "train.txt") + load_list_file(list_dir / "val.txt")
    return group_clips_into_recordings(all_tv, session_gap_minutes=5)


def _session_ids_from_frame_ids(frame_ids: Sequence[str], clip_to_sess: Dict[str, str]) -> np.ndarray:
    out = []
    for fid in frame_ids:
        p = parse_culane_path(str(fid))
        cid = str(p["clip_id"]) if p else "unknown"
        out.append(clip_to_sess.get(cid, "unknown"))
    return np.asarray(out)


def _load_split(exp_dir: Path, name: str, require_tokens: bool = True):
    d = exp_dir / name
    df_full = pd.read_parquet(d / "frame_predictions.parquet")
    tok_full = np.load(d / "row_rope_tokens_fp16.npy") if (require_tokens and (d / "row_rope_tokens_fp16.npy").exists()) else None
    mask = (df_full["has_gt_ego"] == 1).to_numpy()
    df_ego = df_full[mask].reset_index(drop=True)
    tok_ego = tok_full[mask] if tok_full is not None else None
    return df_full, df_ego, tok_full, tok_ego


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
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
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
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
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


@torch.no_grad()
def predict_torch(
    model: nn.Module,
    x: np.ndarray,
    tok: np.ndarray | None = None,
    return_logits: bool = False,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = model.to(dev).eval()
    out = []
    for i in range(0, len(x), 512):
        bx = torch.from_numpy(x[i : i + 512].astype(np.float32)).to(dev)
        if tok is None:
            logits = m(bx)
        else:
            bt = torch.from_numpy(tok[i : i + 512].astype(np.float32)).to(dev)
            logits = m(bt, bx)
        out.append((logits if return_logits else torch.sigmoid(logits)).cpu().numpy())
    m.cpu()
    return np.concatenate(out, axis=0)


def fit_platt(logits_sel: np.ndarray, y_sel: np.ndarray) -> Tuple[float, float]:
    def nll(params):
        a, b = params
        p = expit(np.clip(a * logits_sel + b, -30.0, 30.0))
        return -float(np.mean(y_sel * np.log(p + 1e-12) + (1.0 - y_sel) * np.log(1.0 - p + 1e-12)))
    res = minimize(nll, x0=[1.0, 0.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def eval_crc_with_exposure(
    video_ids: np.ndarray,
    frame_ids: np.ndarray,
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    lam_hat: float,
) -> Dict[str, float]:
    """Right-continuous CRC eval (`c > lam_hat`) with clip-weighted, frame-weighted, AND exposure-time weighted metrics."""
    base = eval_one_sided_crc(video_ids, y_fail, risk_scores, lam_hat)
    _, _, exp_w = _driver_and_exposure_weight(frame_ids)
    c = -np.asarray(risk_scores, dtype=np.float64)
    acc = (c > lam_hat).astype(np.float64)
    y = np.asarray(y_fail, dtype=np.float64)

    w_sum = float(np.sum(exp_w))
    exp_mass = float(np.sum(exp_w * y * acc) / w_sum)
    exp_acc = float(np.sum(exp_w * acc) / w_sum)
    exp_cond = float(np.sum(exp_w * y * acc) / np.sum(exp_w * acc)) if np.sum(exp_w * acc) > 0 else float("nan")
    base["exposure_weighted_mass"] = exp_mass
    base["exposure_weighted_accept_rate"] = exp_acc
    base["exposure_weighted_cond_risk"] = exp_cond
    return base


def apply_full_frame_causal_ema(df_full: pd.DataFrame, risk_full: np.ndarray, beta: float) -> np.ndarray:
    """
    True deployment-faithful causal EMA updated on EVERY frame chronologically within each video
    (including no-GT / Crossroad frames — never skipping frames based on GT availability!).
    """
    out = np.empty_like(risk_full, dtype=np.float64)
    # Group by video_id preserving frame_id chronological order
    order_df = pd.DataFrame({"video_id": df_full["video_id"].values, "frame_id": df_full["frame_id"].values, "idx": np.arange(len(df_full))})
    for _, grp in order_df.groupby("video_id", sort=False):
        grp_s = grp.sort_values("frame_id")
        idxs = grp_s["idx"].to_numpy()
        s_prev = float(risk_full[idxs[0]])
        out[idxs[0]] = s_prev
        for k in range(1, len(idxs)):
            s_prev = beta * float(risk_full[idxs[k]]) + (1.0 - beta) * s_prev
            out[idxs[k]] = s_prev
    return out


def measure_full_frame_chattering(
    df_full: pd.DataFrame,
    risk_full: np.ndarray,
    lam_hat: float,
) -> Dict[str, object]:
    """
    Measure accept/abstain transition chattering on ALL consecutive frames within each clip
    (never skipping no-GT frames), reporting BOTH frame-based AND second-based metrics,
    plus separate 30frame-only (1s/frame) and 90frame-only (3s/frame) breakdowns!
    """
    c = -np.asarray(risk_full, dtype=np.float64)
    acc = (c > lam_hat).astype(np.int32)
    drivers, dt_sec, _ = _driver_and_exposure_weight(df_full["frame_id"].values)

    def _stats_on_subset(sub_mask: np.ndarray) -> Dict[str, float]:
        sub_df = pd.DataFrame({
            "video_id": df_full["video_id"].values[sub_mask],
            "frame_id": df_full["frame_id"].values[sub_mask],
            "acc": acc[sub_mask],
            "dt": dt_sec[sub_mask],
        })
        total_pairs = 0
        total_flips = 0
        burst_frames = []
        burst_secs = []
        for _, grp in sub_df.groupby("video_id", sort=False):
            g = grp.sort_values("frame_id")
            a = g["acc"].to_numpy()
            dt = g["dt"].to_numpy()
            if len(a) >= 2:
                total_pairs += len(a) - 1
                total_flips += int(np.sum(a[1:] != a[:-1]))
            # Measure abstention (a == 0) bursts in frames and seconds
            cur_f = 0
            cur_s = 0.0
            for val, dti in zip(a, dt):
                if val == 0:
                    cur_f += 1
                    cur_s += float(dti)
                else:
                    if cur_f > 0:
                        burst_frames.append(cur_f)
                        burst_secs.append(cur_s)
                        cur_f, cur_s = 0, 0.0
            if cur_f > 0:
                burst_frames.append(cur_f)
                burst_secs.append(cur_s)
        return {
            "n_frames": int(np.sum(sub_mask)),
            "n_clips": int(sub_df["video_id"].nunique()),
            "flip_rate": round(total_flips / max(1, total_pairs), 4),
            "median_abstain_burst_frames": round(float(np.median(burst_frames)), 2) if burst_frames else 0.0,
            "mean_abstain_burst_frames": round(float(np.mean(burst_frames)), 2) if burst_frames else 0.0,
            "median_abstain_burst_sec": round(float(np.median(burst_secs)), 2) if burst_secs else 0.0,
            "mean_abstain_burst_sec": round(float(np.mean(burst_secs)), 2) if burst_secs else 0.0,
        }

    all_m = np.ones(len(df_full), dtype=bool)
    m_30 = np.array(["30frame" in d for d in drivers], dtype=bool)
    m_90 = np.array(["90frame" in d for d in drivers], dtype=bool)
    return {
        "all_frames": _stats_on_subset(all_m),
        "subset_30frame_1s": _stats_on_subset(m_30),
        "subset_90frame_3s": _stats_on_subset(m_90),
    }


def _assign_unfiltered_groups(df_full: pd.DataFrame, part: ImageStatsPartitioner) -> Dict[str, int]:
    vid_grp = {}
    for vid, grp in df_full.groupby("video_id"):
        st = {k: float(grp[k].mean()) for k in ("lum_mean", "near_edge_mean", "glare_ratio")}
        vid_grp[str(vid)] = int(part.predict_one(st))
    return vid_grp


def paired_delta_ci(
    vids: np.ndarray,
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    ci = video_cluster_bootstrap_ci(
        vids,
        lambda yy, sa, sb: metric_fn(yy, sa) - metric_fn(yy, sb),
        y, s_a, s_b,
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "delta": round(ci["point"], 4),
        "ci_lo": round(ci["ci_low"], 4),
        "ci_hi": round(ci["ci_high"], 4),
    }


def main() -> None:
    exp_dir = PROJECT_ROOT / "experiments"
    splits_dir = PROJECT_ROOT / "eval/splits"
    art_dir = exp_dir / "phase_bc_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    part = ImageStatsPartitioner.load(splits_dir / "partitioner_g3_stats.json")
    clip_to_sess = _build_clip_to_session_map(PROJECT_ROOT / "datasets/CULane")
    s_fit_set = {
        ln.strip().lstrip("/")
        for ln in (splits_dir / "culane_select_fit.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    s_cal_set = {
        ln.strip().lstrip("/")
        for ln in (splits_dir / "culane_select_cal.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    s_val_set = {
        ln.strip().lstrip("/")
        for ln in (splits_dir / "culane_select_val.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    out: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. Load 3-fold OOF and all 3 seeds (NOW with independent per-seed D_select!)
    # ------------------------------------------------------------------
    oof_dfs_full = [pd.read_parquet(exp_dir / f"phase_b_oof3_preds_f{k}/frame_predictions.parquet") for k in range(3)]
    oof_toks_full = [np.load(exp_dir / f"phase_b_oof3_preds_f{k}/row_rope_tokens_fp16.npy") for k in range(3)]
    df_oof_full = pd.concat(oof_dfs_full, ignore_index=True)
    tok_oof_full = np.concatenate(oof_toks_full, axis=0)
    m_oof_ego = (df_oof_full["has_gt_ego"] == 1).to_numpy()
    df_oof_ego = df_oof_full[m_oof_ego].reset_index(drop=True)
    tok_oof_ego = tok_oof_full[m_oof_ego]
    y_oof = df_oof_ego["y_fail"].to_numpy(dtype=np.int64)

    scaler = StandardScaler().fit(df_oof_ego[ALL_COLS].to_numpy(dtype=np.float32))
    x_oof = scaler.transform(df_oof_ego[ALL_COLS].to_numpy(dtype=np.float32))

    seeds = [42, 43, 44]
    seed_data = {}
    for s in seeds:
        seed_data[s] = {}
        for sp in ("select", "cal", "test_in", "test"):
            seed_data[s][sp] = _load_split(exp_dir, f"phase_b_eval_s{s}_{sp}", require_tokens=True)

    # Exact 4-tuple denominators (R1-2 / R2-4)
    denoms = {
        "oof_d_train_dedup": {
            "total_frames": int(len(df_oof_full)),
            "gt_ego_frames": int(len(df_oof_ego)),
            "total_clips": int(df_oof_full["video_id"].nunique()),
            "active_clips": int(df_oof_ego["video_id"].nunique()),
            "y_fail_rate_on_gt_ego": round(float(df_oof_ego["y_fail"].mean()), 4),
            "y_fail_rate_on_all_frames_zero_for_nogt": round(float(df_oof_full["y_fail"].mean()), 4),
        }
    }
    for sp in ("select", "cal", "test_in", "test"):
        df_f, df_e, _, _ = seed_data[42][sp]
        denoms[sp] = {
            "total_frames": int(len(df_f)),
            "gt_ego_frames": int(len(df_e)),
            "no_gt_ego_frames": int(len(df_f) - len(df_e)),
            "total_clips": int(df_f["video_id"].nunique()),
            "active_clips": int(df_e["video_id"].nunique()),
        }
    out["denominators_4tuple"] = denoms

    # ------------------------------------------------------------------
    # 2. Train monitors with INDEPENDENT per-seed D_select early stopping (R1-12)
    # ------------------------------------------------------------------
    print("[Stage 1] Training 4 OOF heads with independent per-seed D_select early stopping...", flush=True)
    lr_clf = LogisticRegression(C=1.0, max_iter=500).fit(x_oof, y_oof)
    temp_scalers = {}
    mlp_models, deepsets_models, rope_models = {}, {}, {}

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

    # Score all splits (both ego-only AND full-frame for EMA & 3-state confusion!)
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

    # Save per-seed MLP checkpoints + strict CRC@0.05 threshold for Stage 1 external stress (3-seed!)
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
            art_dir / f"monitor_mlp_s{s}_stage1.pt",
        )

    # ------------------------------------------------------------------
    # 3. Main 3-Seed Table 2 (ddof=1) + Per-Seed Bootstrap CIs + Paired vs Entropy/Energy (R1-12, R1-17)
    # ------------------------------------------------------------------
    print("[Stage 1] Computing Table 2 (independent 3-seed) & paired CIs vs Entropy/Energy...", flush=True)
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
    per_seed_cis = {}
    paired_cis = {}

    for sp in ("test_in", "test"):
        per_seed_cis[sp] = {}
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

        # Per-seed CIs for MLP + Paired CIs across ALL 3 seeds vs Vanilla, Row-Anchor Entropy, Ego Energy, LogReg, DeepSets
        for s in seeds:
            _, df_e, _, _ = seed_data[s][sp]
            y = df_e["y_fail"].to_numpy(dtype=np.int64)
            vids = df_e["video_id"].to_numpy()
            s_mlp = preds_ego[sp][s]["oof_output_img_mlp"]
            per_seed_cis[sp][f"s{s}_mlp_aupr"] = video_cluster_bootstrap_ci(
                vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, s_mlp, n_boot=1000, seed=s
            )
            paired_cis[sp][f"s{s}"] = {
                "mlp_minus_vanilla_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["vanilla_risk"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                "mlp_minus_entropy_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                "mlp_minus_entropy_eaurc": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_aurc_eaurc(yy, ss)[1], n_boot=1000, seed=s),
                "mlp_minus_energy_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["ego_energy_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                "mlp_minus_logreg_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["oof_logreg"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                "mlp_minus_deepsets_aupr": paired_delta_ci(vids, y, s_mlp, preds_ego[sp][s]["oof_deepsets"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
                "logreg_minus_entropy_aupr": paired_delta_ci(vids, y, preds_ego[sp][s]["oof_logreg"], preds_ego[sp][s]["ego_h_loc_mean"], lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=1000, seed=s),
            }

    pd.DataFrame(t2_rows).to_csv(PROJECT_ROOT / "data/stage1_table2_independent_3seed.csv", index=False)
    out["table2_per_seed_cis"] = per_seed_cis
    out["table2_paired_cis_all_3seeds"] = paired_cis

    # ------------------------------------------------------------------
    # 4. OOF -> Full Detector Score Drift Table (R1-1)
    # ------------------------------------------------------------------
    oof_mlp_s42 = predict_torch(mlp_models[42], x_oof)
    drift_tbl = {
        "oof_d_train_dedup_gt_ego": {
            "n_gt_ego": int(len(df_oof_ego)),
            "y_fail_rate": round(float(df_oof_ego["y_fail"].mean()), 4),
            "vanilla_risk_mean": round(float(df_oof_ego["vanilla_risk"].mean()), 4),
            "vanilla_risk_std": round(float(df_oof_ego["vanilla_risk"].std(ddof=1)), 4),
            "mlp_s42_score_mean": round(float(np.mean(oof_mlp_s42)), 4),
            "mlp_s42_score_std": round(float(np.std(oof_mlp_s42, ddof=1)), 4),
        }
    }
    for sp in ("select", "cal", "test_in", "test"):
        _, df_e, _, _ = seed_data[42][sp]
        sc = preds_ego[sp][42]["oof_output_img_mlp"]
        drift_tbl[f"full_s42_{sp}"] = {
            "n_gt_ego": int(len(df_e)),
            "y_fail_rate": round(float(df_e["y_fail"].mean()), 4),
            "vanilla_risk_mean": round(float(df_e["vanilla_risk"].mean()), 4),
            "vanilla_risk_std": round(float(df_e["vanilla_risk"].std(ddof=1)), 4),
            "mlp_s42_score_mean": round(float(np.mean(sc)), 4),
            "mlp_s42_score_std": round(float(np.std(sc, ddof=1)), 4),
        }
    out["oof_to_full_score_drift"] = drift_tbl

    # ------------------------------------------------------------------
    # 5. Strict Right-Continuous CRC (`c > lam`): ALL 4 Heads + Vanilla (Fixed 3-Seed + 100 Splits + Per-Group/Per-Session + LOSO)
    #    (Closes R0-4, R1-5, R1-10, R1-14, R1-16, R2-28)
    # ------------------------------------------------------------------
    print("[Stage 1] Running strict right-continuous CRC (fixed 3-seed, 100 splits, per-group/session, LOSO)...", flush=True)
    crc_heads = ["vanilla_risk", "oof_logreg", "oof_output_img_mlp", "oof_deepsets", "oof_anchor_set_row_rope"]
    alphas = [0.05, 0.10, 0.15]

    crc_fixed_3seed = {}
    for m in crc_heads:
        crc_fixed_3seed[m] = {}
        for sp_eval in ("test_in", "test"):
            crc_fixed_3seed[m][sp_eval] = {}
            for a in alphas:
                rows_s = []
                for s in seeds:
                    _, df_cal_e, _, _ = seed_data[s]["cal"]
                    _, df_ev_e, _, _ = seed_data[s][sp_eval]
                    fit = fit_one_sided_crc(df_cal_e["video_id"].to_numpy(), df_cal_e["y_fail"].to_numpy(dtype=np.int64), preds_ego["cal"][s][m], alpha=a)
                    ev = eval_crc_with_exposure(
                        df_ev_e["video_id"].to_numpy(),
                        df_ev_e["frame_id"].to_numpy(),
                        df_ev_e["y_fail"].to_numpy(dtype=np.int64),
                        preds_ego[sp_eval][s][m],
                        fit["lam_hat"],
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
                crc_fixed_3seed[m][sp_eval][f"alpha_{a:.2f}"] = agg
    out["crc_fixed_3seed_all_heads_strict_gt"] = crc_fixed_3seed

    # 100 exchangeable 50/50 clip splits (seed=42) across ALL 5 methods (incl. Row-RoPE!)
    _, df_cal42_e, _, _ = seed_data[42]["cal"]
    _, df_ti42_e, _, _ = seed_data[42]["test_in"]
    df_pool_e = pd.concat([df_cal42_e, df_ti42_e], ignore_index=True)
    pool_vids = df_pool_e["video_id"].to_numpy()
    pool_fids = df_pool_e["frame_id"].to_numpy()
    pool_y = df_pool_e["y_fail"].to_numpy(dtype=np.int64)
    uniq_pool_vids = np.sort(np.unique(pool_vids))
    n_pool_v = len(uniq_pool_vids)
    n_half = n_pool_v // 2

    pool_scores = {
        m: np.concatenate([preds_ego["cal"][42][m], preds_ego["test_in"][42][m]], axis=0)
        for m in crc_heads
    }

    rng100 = np.random.default_rng(42)
    split_cal_sets = [set(rng100.choice(uniq_pool_vids, size=n_half, replace=False)) for _ in range(100)]

    crc_100_splits = {"n_splits": 100, "rng_seed": 42, "n_pool_active_clips": int(n_pool_v), "n_cal_per_split": int(n_half), "methods": {}}
    for m in crc_heads:
        crc_100_splits["methods"][m] = {}
        sc_all = pool_scores[m]
        for a in alphas:
            vm, fm, em, va, fa, ea, cr = [], [], [], [], [], [], []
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
                ea.append(ev["exposure_weighted_accept_rate"])
                cr.append(ev["empirical_conditional_selective_risk"])
            vm_a = np.asarray(vm)
            crc_100_splits["methods"][m][f"alpha_{a:.2f}"] = {
                "clip_mass_mean": round(float(np.mean(vm_a)), 4),
                "clip_mass_std": round(float(np.std(vm_a, ddof=1)), 4),
                "frame_mass_mean": round(float(np.mean(fm)), 4),
                "exposure_mass_mean": round(float(np.mean(em)), 4),
                "clip_acc_mean": round(float(np.mean(va)), 4),
                "frame_acc_mean": round(float(np.mean(fa)), 4),
                "exposure_acc_mean": round(float(np.mean(ea)), 4),
                "cond_risk_mean": round(float(np.nanmean(cr)), 4),
                "frac_splits_le_alpha": round(float(np.mean(vm_a <= a)), 4),
                "frac_splits_exceed_alpha": round(float(np.mean(vm_a > a)), 4),
            }
    out["crc_100_splits_all_heads_strict_gt"] = crc_100_splits

    # Per-group (G=3), per-session, and per-driver CRC mass on s42 fixed split (R1-14, R1-5)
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

    def _subset_crc_audit(mask_arr: np.ndarray) -> Dict[str, object]:
        ev = eval_crc_with_exposure(ti_vids[mask_arr], ti_fids[mask_arr], ti_y[mask_arr], ti_mlp[mask_arr], lam05_42)
        auroc, aupr = compute_auroc_aupr(ti_y[mask_arr], ti_mlp[mask_arr])
        ci_m = video_cluster_bootstrap_ci(
            ti_vids[mask_arr],
            lambda yy, ss, vv: eval_one_sided_crc(vv, yy, ss, lam05_42)["video_accepted_failure_mass"],
            ti_y[mask_arr], ti_mlp[mask_arr], ti_vids[mask_arr],
            n_boot=1000, seed=42,
        )
        return {
            "n_gt_ego_frames": int(np.sum(mask_arr)),
            "n_active_clips": int(ev["n_eval_videos"]),
            "clip_mass": round(ev["video_accepted_failure_mass"], 4),
            "clip_mass_ci95": [round(ci_m["ci_low"], 4), round(ci_m["ci_high"], 4)],
            "exceeds_005": bool(ev["video_accepted_failure_mass"] > 0.05),
            "frame_mass": round(ev["frame_accepted_failure_mass"], 4),
            "exposure_mass": round(ev["exposure_weighted_mass"], 4),
            "frame_acc": round(ev["frame_acceptance_rate"], 4),
            "cond_risk": round(ev["empirical_conditional_selective_risk"], 4) if np.isfinite(ev["empirical_conditional_selective_risk"]) else None,
            "auroc": round(auroc, 4),
            "aupr": round(aupr, 4),
        }

    out["crc_alpha05_conditional_audit_s42_test_in"] = {
        "by_group_g3": {GROUP_NAMES[g]: _subset_crc_audit(ti_grps == g) for g in (0, 1, 2)},
        "by_session": {str(sid): _subset_crc_audit(ti_sess == sid) for sid in sorted(np.unique(ti_sess))},
        "by_driver": {str(drv): _subset_crc_audit(ti_drvs == drv) for drv in sorted(np.unique(ti_drvs))},
    }

    # 9-Session Leave-One-Session-Out (LOSO) sensitivity on D_eval_pool (R1-10)
    pool_sess = _session_ids_from_frame_ids(pool_fids, clip_to_sess)
    pool_mlp = pool_scores["oof_output_img_mlp"]
    loso_res = {}
    for sid in sorted(np.unique(pool_sess)):
        m_te = pool_sess == sid
        m_cal = ~m_te
        fit_lo = fit_one_sided_crc(pool_vids[m_cal], pool_y[m_cal], pool_mlp[m_cal], alpha=0.05)
        ev_lo = eval_crc_with_exposure(pool_vids[m_te], pool_fids[m_te], pool_y[m_te], pool_mlp[m_te], fit_lo["lam_hat"])
        loso_res[str(sid)] = {
            "n_cal_clips": int(fit_lo["n_cal_videos"]),
            "n_test_clips": int(ev_lo["n_eval_videos"]),
            "n_test_frames": int(np.sum(m_te)),
            "clip_mass": round(ev_lo["video_accepted_failure_mass"], 4),
            "frame_mass": round(ev_lo["frame_accepted_failure_mass"], 4),
            "frame_acc": round(ev_lo["frame_acceptance_rate"], 4),
            "exceeds_005": bool(ev_lo["video_accepted_failure_mass"] > 0.05),
        }
    out["loso_9session_crc_alpha05_s42"] = loso_res

    # ------------------------------------------------------------------
    # 6. True Full-Frame Causal EMA (incl. No-GT frames) + D_select Beta Selection (R1-5, R2-15, R0-2)
    # ------------------------------------------------------------------
    print("[Stage 1] Running true full-frame causal EMA (incl. no-GT frames) with D_select beta selection...", flush=True)
    df_sel42_full, df_sel42_e, _, _ = seed_data[42]["select"]
    m_scal = df_sel42_full["frame_id"].isin(s_cal_set).to_numpy()
    m_sval = df_sel42_full["frame_id"].isin(s_val_set).to_numpy()

    ema_audit = {"d_select_beta_selection": {}, "d_test_in_full_frame_ema_s42": {}}
    for beta in (1.0, 0.5, 0.3, 0.2):
        # Strictly select/evaluate beta on D_select (select_cal -> select_val) first!
        r_sel_ema = apply_full_frame_causal_ema(df_sel42_full, preds_full_mlp["select"][42], beta)
        m_sc_ego = m_scal & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
        m_sv_ego = m_sval & (df_sel42_full["has_gt_ego"].to_numpy() == 1)
        fit_s = fit_one_sided_crc(
            df_sel42_full["video_id"].to_numpy()[m_sc_ego],
            df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sc_ego],
            r_sel_ema[m_sc_ego],
            alpha=0.05,
        )
        ev_s = eval_crc_with_exposure(
            df_sel42_full["video_id"].to_numpy()[m_sv_ego],
            df_sel42_full["frame_id"].to_numpy()[m_sv_ego],
            df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_ego],
            r_sel_ema[m_sv_ego],
            fit_s["lam_hat"],
        )
        chat_s = measure_full_frame_chattering(df_sel42_full[m_sval], r_sel_ema[m_sval], fit_s["lam_hat"])
        _, ap_s = compute_auroc_aupr(df_sel42_full["y_fail"].to_numpy(dtype=np.int64)[m_sv_ego], r_sel_ema[m_sv_ego])
        ema_audit["d_select_beta_selection"][f"beta_{beta:.1f}"] = {
            "select_val_aupr": round(ap_s, 4),
            "clip_mass": round(ev_s["video_accepted_failure_mass"], 4),
            "exposure_mass": round(ev_s["exposure_weighted_mass"], 4),
            "frame_acc": round(ev_s["frame_acceptance_rate"], 4),
            "chattering": chat_s,
        }

        # Apply identically to D_cal -> D_test_in across ALL frames (including no-GT!)
        r_cal_ema = apply_full_frame_causal_ema(df_cal42_full, preds_full_mlp["cal"][42], beta)
        r_ti_ema = apply_full_frame_causal_ema(df_ti42_full, preds_full_mlp["test_in"][42], beta)
        m_cal_ego = (df_cal42_full["has_gt_ego"].to_numpy() == 1)
        m_ti_ego = (df_ti42_full["has_gt_ego"].to_numpy() == 1)
        fit_t = fit_one_sided_crc(
            df_cal42_full["video_id"].to_numpy()[m_cal_ego],
            df_cal42_full["y_fail"].to_numpy(dtype=np.int64)[m_cal_ego],
            r_cal_ema[m_cal_ego],
            alpha=0.05,
        )
        ev_t = eval_crc_with_exposure(
            df_ti42_full["video_id"].to_numpy()[m_ti_ego],
            df_ti42_full["frame_id"].to_numpy()[m_ti_ego],
            df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_ti_ego],
            r_ti_ema[m_ti_ego],
            fit_t["lam_hat"],
        )
        auroc_t, aupr_t = compute_auroc_aupr(df_ti42_full["y_fail"].to_numpy(dtype=np.int64)[m_ti_ego], r_ti_ema[m_ti_ego])
        chat_t = measure_full_frame_chattering(df_ti42_full, r_ti_ema, fit_t["lam_hat"])
        ema_audit["d_test_in_full_frame_ema_s42"][f"beta_{beta:.1f}"] = {
            "test_in_auroc": round(auroc_t, 4),
            "test_in_aupr": round(aupr_t, 4),
            "clip_mass": round(ev_t["video_accepted_failure_mass"], 4),
            "frame_mass": round(ev_t["frame_accepted_failure_mass"], 4),
            "exposure_mass": round(ev_t["exposure_weighted_mass"], 4),
            "frame_acc": round(ev_t["frame_acceptance_rate"], 4),
            "exposure_acc": round(ev_t["exposure_weighted_accept_rate"], 4),
            "chattering": chat_t,
        }
    out["full_frame_causal_ema_audit"] = ema_audit

    # ------------------------------------------------------------------
    # 7. Matched-Size In-Sample vs OOF Control (R1-15, R2-2)
    # ------------------------------------------------------------------
    print("[Stage 1] Running matched-size (30,433 & 8,948 GT-ego) In-Sample vs OOF controls...", flush=True)
    ins_full_path = exp_dir / "phase_b_insample_s42_train_full34k/frame_predictions.parquet"
    ins_10k_path = exp_dir / "phase_b_insample_s42_train/frame_predictions.parquet"
    df_ins_full = pd.read_parquet(ins_full_path)
    df_ins_ego = df_ins_full[df_ins_full["has_gt_ego"] == 1].reset_index(drop=True)

    _, df_sel42_e, _, _ = seed_data[42]["select"]
    m_sf42 = df_sel42_e["frame_id"].isin(s_fit_set).to_numpy()
    m_sval42 = df_sel42_e["frame_id"].isin(s_val_set).to_numpy()
    y_sf42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sf42]
    y_sval42 = df_sel42_e["y_fail"].to_numpy(dtype=np.int64)[m_sval42]

    def _fit_and_eval_ctrl(df_tr_e: pd.DataFrame, tag: str) -> Dict[str, object]:
        sc_loc = StandardScaler().fit(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        x_tr = sc_loc.transform(df_tr_e[ALL_COLS].to_numpy(dtype=np.float32))
        y_tr = df_tr_e["y_fail"].to_numpy(dtype=np.int64)
        x_va = sc_loc.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sf42]
        x_platt = sc_loc.transform(df_sel42_e[ALL_COLS].to_numpy(dtype=np.float32))[m_sval42]
        x_ti = sc_loc.transform(df_ti42_e[ALL_COLS].to_numpy(dtype=np.float32))

        mdl = train_torch_monitor(
            OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64, dropout=0.15),
            x_tr, y_tr, x_va, y_sf42, epochs=25, batch_size=256, lr=1e-3, weight_decay=1e-3, seed=42,
        )
        p_raw = predict_torch(mdl, x_ti, return_logits=False)
        lg_platt = predict_torch(mdl, x_platt, return_logits=True)
        lg_ti = predict_torch(mdl, x_ti, return_logits=True)
        a_p, b_p = fit_platt(lg_platt, y_sval42)
        p_platt = expit(np.clip(a_p * lg_ti + b_p, -30.0, 30.0))

        auroc, aupr = compute_auroc_aupr(ti_y, p_raw)
        ece_r, brier_r = compute_ece_brier(ti_y, p_raw)
        ece_p, brier_p = compute_ece_brier(ti_y, p_platt)
        return {
            "tag": tag,
            "n_train_gt_ego": int(len(df_tr_e)),
            "train_y_fail_rate": round(float(np.mean(y_tr)), 4),
            "test_in_aupr": round(aupr, 4),
            "test_in_auroc": round(auroc, 4),
            "raw_ece": round(ece_r, 4),
            "raw_brier": round(brier_r, 4),
            "platt_ece": round(ece_p, 4),
            "platt_brier": round(brier_p, 4),
            "_probs_raw": p_raw,
            "_probs_platt": p_platt,
        }

    r_oof_30k = _fit_and_eval_ctrl(df_oof_ego, "OOF_full_30433")
    r_ins_30k = _fit_and_eval_ctrl(df_ins_ego, "InSample_matched_30433")

    # Also run 8,948-frame matched subsample control if 10k parquet exists
    ins_ctrl_summary = {
        "oof_full_30433": {k: v for k, v in r_oof_30k.items() if not k.startswith("_")},
        "insample_matched_30433": {k: v for k, v in r_ins_30k.items() if not k.startswith("_")},
        "paired_oof_minus_insample_30433_aupr": paired_delta_ci(
            ti_vids, ti_y, r_oof_30k["_probs_raw"], r_ins_30k["_probs_raw"],
            lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=2000, seed=42,
        ),
        "paired_oof_minus_insample_30433_auroc": paired_delta_ci(
            ti_vids, ti_y, r_oof_30k["_probs_raw"], r_ins_30k["_probs_raw"],
            lambda yy, ss: compute_auroc_aupr(yy, ss)[0], n_boot=2000, seed=42,
        ),
    }
    if ins_10k_path.exists():
        df_ins_10k = pd.read_parquet(ins_10k_path)
        df_ins_10k_e = df_ins_10k[df_ins_10k["has_gt_ego"] == 1].reset_index(drop=True)
        # Match OOF to exact same frame_ids as 10k in-sample subset
        fids_10k = set(df_ins_10k_e["frame_id"].values)
        df_oof_sub = df_oof_ego[df_oof_ego["frame_id"].isin(fids_10k)].reset_index(drop=True)
        r_oof_sub = _fit_and_eval_ctrl(df_oof_sub, "OOF_sub_8948")
        r_ins_sub = _fit_and_eval_ctrl(df_ins_10k_e, "InSample_sub_8948")
        ins_ctrl_summary["oof_sub_matched_8948"] = {k: v for k, v in r_oof_sub.items() if not k.startswith("_")}
        ins_ctrl_summary["insample_sub_8948"] = {k: v for k, v in r_ins_sub.items() if not k.startswith("_")}
        ins_ctrl_summary["paired_oof_minus_insample_8948_aupr"] = paired_delta_ci(
            ti_vids, ti_y, r_oof_sub["_probs_raw"], r_ins_sub["_probs_raw"],
            lambda yy, ss: compute_auroc_aupr(yy, ss)[1], n_boot=2000, seed=42,
        )
    out["matched_insample_vs_oof_control"] = ins_ctrl_summary

    # ------------------------------------------------------------------
    # 8. Apples-to-Apples Same-Accepted-Subset Corridor Comparison + Worst-Group Coverage (R1-3)
    # ------------------------------------------------------------------
    print("[Stage 1] Running apples-to-apples CRC-accepted corridor & worst-group audit (3 seeds)...", flush=True)
    corr_audit = {}
    for a_cp in (0.05, 0.10, 0.15):
        per_s = []
        for s in seeds:
            df_cf, df_ce, _, _ = seed_data[s]["cal"]
            df_tf, df_te, _, _ = seed_data[s]["test_in"]
            vg_te = _assign_unfiltered_groups(df_tf, part)
            sc_c = preds_ego["cal"][s]["oof_output_img_mlp"]
            sc_t = preds_ego["test_in"][s]["oof_output_img_mlp"]

            uniq_c = np.sort(df_ce["video_id"].unique())
            rng_c = np.random.default_rng(100 + s)
            c1_set = set(rng_c.choice(uniq_c, size=len(uniq_c) // 2, replace=False))
            m_c1 = df_ce["video_id"].isin(c1_set).to_numpy()
            m_c2 = ~m_c1

            fit_c1 = fit_one_sided_crc(df_ce["video_id"].to_numpy()[m_c1], df_ce["y_fail"].to_numpy(dtype=np.int64)[m_c1], sc_c[m_c1], alpha=0.05)
            lam_c1 = fit_c1["lam_hat"]

            # Cal2 scores: (a) CRC-accepted matched frames ONLY; (b) ALL matched frames on the SAME cal2 clips
            df_c2 = df_ce[m_c2].copy()
            df_c2["acc"] = (-sc_c[m_c2] > lam_c1)
            df_te2 = df_te.copy()
            df_te2["acc"] = (-sc_t > lam_c1)

            def _vid_max_res(sub_df: pd.DataFrame, only_acc: bool) -> Dict[str, float]:
                d = sub_df[sub_df["acc"]] if only_acc else sub_df
                res = {}
                for v, g in d.groupby("video_id"):
                    r = g["matched_ego_max_norm_err"].to_numpy(dtype=np.float64)
                    r = r[np.isfinite(r)]
                    if len(r) > 0:
                        res[str(v)] = float(np.max(r))
                return res

            c2_acc = _vid_max_res(df_c2, only_acc=True)
            te_acc = _vid_max_res(df_te2, only_acc=True)
            # Same-clip unconditional (all matched frames on the exact same clips that had >=1 accepted matched frame)
            c2_all_same_clips = {v: _vid_max_res(df_c2[df_c2["video_id"] == v], only_acc=False)[v] for v in c2_acc}
            te_all_same_clips = {v: _vid_max_res(df_te2[df_te2["video_id"] == v], only_acc=False)[v] for v in te_acc}

            def _cp_q(vals: List[float], alpha: float) -> float:
                arr = np.sort(np.asarray(vals, dtype=np.float64))
                n = len(arr)
                k = int(np.ceil((n + 1) * (1.0 - alpha)))
                return float(arr[min(k - 1, n - 1)]) if k <= n else float("inf")

            q_acc = _cp_q(list(c2_acc.values()), a_cp)
            q_same_uncond = _cp_q(list(c2_all_same_clips.values()), a_cp)

            cov_acc = float(np.mean([rv <= q_acc for rv in te_acc.values()]))
            # Worst-group coverage (G=3) of CRC-accepted corridor on accepted clips
            grp_covs = {}
            for g in (0, 1, 2):
                g_vals = [rv <= q_acc for v, rv in te_acc.items() if vg_te[v] == g]
                grp_covs[GROUP_NAMES[g]] = (len(g_vals), float(np.mean(g_vals)) if g_vals else float("nan"))
            wgc_acc = min(v[1] for v in grp_covs.values() if np.isfinite(v[1]))

            # Evaluate unconditional q_same_uncond on te_acc (apples-to-apples: evaluating both quantiles on accepted frames!)
            cov_uncond_on_same_all = float(np.mean([rv <= q_same_uncond for rv in te_all_same_clips.values()]))
            cov_uncond_on_acc_frames = float(np.mean([rv <= q_same_uncond for rv in te_acc.values()]))

            per_s.append({
                "seed": s,
                "n_cal2_acc_clips": len(c2_acc),
                "n_te_acc_clips": len(te_acc),
                "n_te_zero_acc_clips": int(df_te["video_id"].nunique() - len(te_acc)),
                "q_crc_accepted": q_acc,
                "q_same_clips_unconditioned": q_same_uncond,
                "cov_crc_accepted": cov_acc,
                "worst_group_cov_crc_accepted": wgc_acc,
                "per_group_cov_n": {k: {"n": v[0], "cov": round(v[1], 4)} for k, v in grp_covs.items()},
                "cov_same_clips_uncond_all_frames": cov_uncond_on_same_all,
                "cov_same_clips_uncond_on_acc_frames": cov_uncond_on_acc_frames,
            })

        corr_audit[f"alpha_{a_cp:.2f}"] = {
            "q_crc_accepted_mean": round(float(np.mean([d["q_crc_accepted"] for d in per_s])), 4),
            "q_crc_accepted_std": round(float(np.std([d["q_crc_accepted"] for d in per_s], ddof=1)), 4),
            "q_same_clips_uncond_mean": round(float(np.mean([d["q_same_clips_unconditioned"] for d in per_s])), 4),
            "q_same_clips_uncond_std": round(float(np.std([d["q_same_clips_unconditioned"] for d in per_s], ddof=1)), 4),
            "cov_crc_accepted_mean": round(float(np.mean([d["cov_crc_accepted"] for d in per_s])), 4),
            "worst_group_cov_crc_accepted_mean": round(float(np.mean([d["worst_group_cov_crc_accepted"] for d in per_s])), 4),
            "n_te_acc_clips_mean": round(float(np.mean([d["n_te_acc_clips"] for d in per_s])), 2),
            "per_seed": per_s,
        }
    out["corridor_apples_to_apples_and_worst_group_3seed"] = corr_audit

    # ------------------------------------------------------------------
    # 9. Full-Frame 3-State Confusion Matrix (incl. Crossroad + 812 no-GT) & Per-Category CIs (R1-8, R1-11, R1-18)
    # ------------------------------------------------------------------
    print("[Stage 1] Computing 3-state full-frame runtime audit & per-category CIs...", flush=True)
    three_state = {}
    for sp in ("test_in", "test"):
        df_f, _, _, _ = seed_data[42][sp]
        r_f = preds_full_mlp[sp][42]
        acc_f = (-r_f > lam05_42)
        has_gt = (df_f["has_gt_ego"].to_numpy() == 1)
        y_f = df_f["y_fail"].to_numpy(dtype=np.int64)
        fp_cnt = df_f["fp"].to_numpy(dtype=np.int64)

        m_usable = has_gt & (y_f == 0)
        m_haz = has_gt & (y_f == 1)
        m_nogt = ~has_gt
        m_nogt_fp = m_nogt & (fp_cnt > 0)

        entry = {
            "total_frames": int(len(df_f)),
            "usable_gt_ok": {"n": int(np.sum(m_usable)), "accepted": int(np.sum(m_usable & acc_f)), "abstained_false_disengage": int(np.sum(m_usable & ~acc_f))},
            "hazardous_gt_fail": {"n": int(np.sum(m_haz)), "accepted_missed_hazard": int(np.sum(m_haz & acc_f)), "abstained_caught": int(np.sum(m_haz & ~acc_f))},
            "benign_no_gt_ego_all": {
                "n": int(np.sum(m_nogt)),
                "accepted": int(np.sum(m_nogt & acc_f)),
                "abstained": int(np.sum(m_nogt & ~acc_f)),
                "raw_fp_frames": int(np.sum(m_nogt_fp)),
                "accepted_fp_frames": int(np.sum(m_nogt_fp & acc_f)),
                "raw_fp_lanes": int(np.sum(fp_cnt[m_nogt])),
                "accepted_fp_lanes": int(np.sum(fp_cnt[m_nogt & acc_f])),
            },
        }
        if sp == "test":
            m_cross = (df_f["category"].values == "cross")
            m_noncross_nogt = m_nogt & (~m_cross)
            raw_cross_fp_fr = int(np.sum(m_cross & (fp_cnt > 0)))
            acc_cross_fr = int(np.sum(m_cross & acc_f))
            acc_cross_fp_fr = int(np.sum(m_cross & acc_f & (fp_cnt > 0)))
            raw_cross_lanes = int(np.sum(fp_cnt[m_cross]))
            acc_cross_lanes = int(np.sum(fp_cnt[m_cross & acc_f]))
            entry["crossroad_3122"] = {
                "n_frames": int(np.sum(m_cross)),
                "raw_fp_frame_rate": round(raw_cross_fp_fr / int(np.sum(m_cross)), 4),
                "accepted_frames": acc_cross_fr,
                "abstain_rate": round(1.0 - acc_cross_fr / int(np.sum(m_cross)), 4),
                "accepted_fp_frames": acc_cross_fp_fr,
                "accepted_fp_rate_over_all_cross": round(acc_cross_fp_fr / int(np.sum(m_cross)), 4),
                "conditional_fp_rate_among_accepted": round(acc_cross_fp_fr / max(1, acc_cross_fr), 4),
                "frame_level_fp_reduction_pct": round(100.0 * (1.0 - acc_cross_fp_fr / max(1, raw_cross_fp_fr)), 2),
                "raw_fp_lanes": raw_cross_lanes,
                "accepted_fp_lanes": acc_cross_lanes,
                "lane_level_fp_reduction_pct": round(100.0 * (1.0 - acc_cross_lanes / max(1, raw_cross_lanes)), 2),
            }
            entry["non_crossroad_no_gt_ego_812"] = {
                "n_frames": int(np.sum(m_noncross_nogt)),
                "accepted_frames": int(np.sum(m_noncross_nogt & acc_f)),
                "abstain_rate": round(1.0 - float(np.mean(acc_f[m_noncross_nogt])), 4),
                "raw_fp_frames": int(np.sum(m_noncross_nogt & (fp_cnt > 0))),
                "accepted_fp_frames": int(np.sum(m_noncross_nogt & acc_f & (fp_cnt > 0))),
            }
        three_state[sp] = entry
    out["three_state_full_frame_audit_s42"] = three_state

    # Per-category clip-bootstrap 95% CIs on CULane test (s42) (R1-8)
    _, df_te42_e, _, _ = seed_data[42]["test"]
    sc_te42 = preds_ego["test"][42]["oof_output_img_mlp"]
    per_cat_cis = {}
    for cat, grp in df_te42_e.groupby("category"):
        idx = grp.index.to_numpy()
        yy = grp["y_fail"].to_numpy(dtype=np.int64)
        ss = sc_te42[idx]
        vv = grp["video_id"].to_numpy()
        ff = grp["frame_id"].to_numpy()
        ci_roc = video_cluster_bootstrap_ci(vv, lambda a, b: compute_auroc_aupr(a, b)[0], yy, ss, n_boot=1000, seed=42)
        ci_pr = video_cluster_bootstrap_ci(vv, lambda a, b: compute_auroc_aupr(a, b)[1], yy, ss, n_boot=1000, seed=42)
        ev_c = eval_crc_with_exposure(vv, ff, yy, ss, lam05_42)
        ci_m = video_cluster_bootstrap_ci(
            vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam05_42)["video_accepted_failure_mass"],
            yy, ss, vv, n_boot=1000, seed=42,
        )
        per_cat_cis[str(cat)] = {
            "n_gt_ego_frames": int(len(grp)),
            "n_active_clips": int(grp["video_id"].nunique()),
            "y_fail_rate": round(float(np.mean(yy)), 4),
            "auroc": round(ci_roc["point"], 4),
            "auroc_ci95": [round(ci_roc["ci_low"], 4), round(ci_roc["ci_high"], 4)],
            "aupr": round(ci_pr["point"], 4),
            "aupr_ci95": [round(ci_pr["ci_low"], 4), round(ci_pr["ci_high"], 4)],
            "clip_mass": round(ev_c["video_accepted_failure_mass"], 4),
            "clip_mass_ci95": [round(ci_m["ci_low"], 4), round(ci_m["ci_high"], 4)],
            "frame_acc": round(ev_c["frame_acceptance_rate"], 4),
            "exceeds_005": bool(ev_c["video_accepted_failure_mass"] > 0.05),
        }
    out["culane_test_per_category_cis_s42"] = per_cat_cis

    out_path = PROJECT_ROOT / "data/stage1_comprehensive_audits.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

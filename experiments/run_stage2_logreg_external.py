"""
Stage 2 Strict-OOF LogReg (Primary) + Seeded MLP (Sensitivity) External Stress & Mask-IoU Audit
(`experiments/run_stage2_logreg_external.py`).

Closes B2 (external head consistency), B3 (CULane-C 3-seed per-seed max + all-seed CIs + Glare S5
single-seed flag), P2-15 (raw & LF-normalized manifest SHA-256), P2-19 (all-seed CULane-C CIs &
20-video VIL-100 CIs), and P2-32 (Stage-2 Strict OOF Mask-IoU sensitivity on systematic 1/3 subsample).

Reads locked manifest `eval/splits/culane_c_stratified800.txt` WITHOUT modifying it.
Saves:
  - `data/stage2_logreg_external_stress.json`
  - `data/stage2_logreg_culane_c_3seed.csv`
  - `data/stage2_logreg_mask_iou_sensitivity.json`
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.audit_culane import parse_culane_path
from eval.metrics import (
    compute_auroc_aupr,
    eval_one_sided_crc,
    evaluate_frame_failure,
    video_cluster_bootstrap_ci,
)
from experiments.gate_a_eval_ufldv2 import load_culane_gt_lanes, load_exist_flag_map, load_test_category_map
from experiments.run_external_stress import apply_corruption
from experiments.run_stage1_external_and_f1_audit import _preprocess_vil100_frame_and_gt
from src.image_stats import IMAGE_STAT_KEYS, compute_image_stats_np
from src.monitors import OutputImageStatsMonitor
from src.ufldv2_extractor import (
    CROP_RATIO,
    CULANE_H,
    CULANE_W,
    DETECTOR_STAT_KEYS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRAIN_H,
    TRAIN_W,
    build_ufldv2_res18,
    decode_ufldv2_single,
    extract_uncertainty_and_tokens,
)

ALL_COLS = list(DETECTOR_STAT_KEYS) + list(IMAGE_STAT_KEYS)


def _load_logreg_artifact(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    coef = np.asarray(ck["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(ck["intercept"], dtype=np.float64).reshape(-1)[0])
    mean = np.asarray(ck["scaler_mean"], dtype=np.float64)
    scale = np.where(np.asarray(ck["scaler_scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(ck["scaler_scale"], dtype=np.float64))
    lams = {k: float(v) for k, v in ck["crc_lam_alpha05_strict_gt_by_seed"].items()}
    return coef, intercept, mean, scale, lams


def _score_logreg(df: pd.DataFrame, coef: np.ndarray, intercept: float, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = (df[ALL_COLS].fillna(0.0).to_numpy(dtype=np.float64) - mean) / scale
    logits = np.clip(x @ coef + intercept, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _load_seeded_mlp(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mean = np.asarray(ck["scaler_mean"], dtype=np.float32)
    scale = np.where(np.asarray(ck["scaler_scale"], dtype=np.float32) == 0.0, 1.0, np.asarray(ck["scaler_scale"], dtype=np.float32))
    lam = float(ck["crc_lam_alpha05_strict_gt"])
    mdl = OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64).cuda().eval()
    mdl.load_state_dict(ck["state_dict"])
    return mdl, mean, scale, lam


@torch.no_grad()
def _score_mlp(df: pd.DataFrame, mdl, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = (df[ALL_COLS].fillna(0.0).to_numpy(dtype=np.float32) - mean) / scale
    out = []
    for i in range(0, len(x), 512):
        out.append(torch.sigmoid(mdl(torch.from_numpy(x[i : i + 512]).cuda())).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def run_culane_c_3seed_logreg(culane_root: Path, med_w: np.ndarray) -> Tuple[dict, pd.DataFrame]:
    manifest_path = PROJECT_ROOT / "eval/splits/culane_c_stratified800.txt"
    raw_bytes = manifest_path.read_bytes()
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    sha_raw_full = hashlib.sha256(raw_bytes).hexdigest()
    sha_lf_full = hashlib.sha256(lf_bytes).hexdigest()

    selected_rels = [ln.strip().lstrip("/") for ln in lf_bytes.decode("utf-8").splitlines() if ln.strip()]
    cat_map = load_test_category_map(culane_root)
    cat_counts: Dict[str, int] = {}
    for rel in selected_rels:
        c = cat_map.get(rel, "unknown")
        cat_counts[c] = cat_counts.get(c, 0) + 1
    assert cat_counts.get("cross", 0) == 0, "Manifest contains crossroad frames!"

    imgs_cache, gts_cache, vids_cache = [], [], []
    for rel in tqdm(selected_rels, desc="Preloading locked CULane-C manifest (800 fr)"):
        bgr = cv2.imread(str(culane_root / rel))
        imgs_cache.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        gts_cache.append(load_culane_gt_lanes(culane_root / (rel[:-4] + ".lines.txt")))
        p = parse_culane_path(rel)
        vids_cache.append(str(p["clip_id"]) if p else "unknown")

    clip_vc = pd.Series(vids_cache).value_counts()
    clip_hist = {int(k): int(v) for k, v in clip_vc.value_counts().sort_index().items()}

    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    art_dir = PROJECT_ROOT / "experiments/stage2_artifacts"
    lr_coef, lr_int, lr_mu, lr_sd, lr_lams = _load_logreg_artifact(art_dir / "ufldv2_strict_oof_logreg.pt")
    mlps = {s: _load_seeded_mlp(art_dir / f"ufldv2_strict_oof_mlp_s{s}.pt") for s in (42, 43, 44)}
    nets = {s: build_ufldv2_res18(PROJECT_ROOT / f"experiments/phase_b_ufldv2_full_s{s}/model_final.pth", device="cuda") for s in (42, 43, 44)}

    conditions = [("clean", 0)] + [(c, sv) for c in ("fog", "glare", "motion_blur", "rain", "dirt") for sv in (1, 2, 3, 4, 5)]
    csv_rows = []
    json_conds = {}

    for ctype, sev in conditions:
        rng_c = np.random.default_rng(1000 + sev)
        corrupted_stats = []
        corrupted_u8_t = []
        for img_rgb in imgs_cache:
            c_img = apply_corruption(img_rgb, ctype, sev, rng_c)
            small = cv2.resize(c_img, (410, 148), interpolation=cv2.INTER_AREA)
            corrupted_stats.append(compute_image_stats_np(small))
            res = cv2.resize(c_img, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
            crop = res[-TRAIN_H:, :, :]
            corrupted_u8_t.append(torch.from_numpy(crop).permute(2, 0, 1).to(torch.uint8))

        seed_lr, seed_mlp = {}, {}
        for s in (42, 43, 44):
            net = nets[s]
            f_rows = []
            bs = 16
            for start in range(0, len(corrupted_u8_t), bs):
                bx = torch.stack(corrupted_u8_t[start : start + bs], dim=0).cuda()
                x = (bx.float().div_(255.0) - mean_t) / std_t
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = net(x)
                scalars, _ = extract_uncertainty_and_tokens(pred)
                lr_c, er_c = pred["loc_row"].float().cpu(), pred["exist_row"].float().cpu()
                lc_c, ec_c = pred["loc_col"].float().cpu(), pred["exist_col"].float().cpu()
                for bi in range(len(bx)):
                    j = start + bi
                    planes = decode_ufldv2_single(lr_c[bi], er_c[bi], lc_c[bi], ec_c[bi], img_w=CULANE_W, img_h=CULANE_H)
                    fr = evaluate_frame_failure(planes, gts_cache[j], exist_flags=None, median_lane_width_by_row=med_w)
                    row = {"video_id": vids_cache[j], "has_gt_ego": int(fr.has_gt_ego), "y_fail": fr.y_fail, "tp": fr.tp, "fp": fr.fp, "fn": fr.fn}
                    for k, v in scalars.items():
                        row[k] = float(v[bi])
                    row.update(corrupted_stats[j])
                    f_rows.append(row)

            df_c = pd.DataFrame(f_rows)
            ego = df_c[df_c["has_gt_ego"] == 1].reset_index(drop=True)
            y_f = ego["y_fail"].to_numpy(dtype=np.int64)
            vv = ego["video_id"].to_numpy()
            tp_s, fp_s, fn_s = float(df_c["tp"].sum()), float(df_c["fp"].sum()), float(df_c["fn"].sum())
            f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)

            def _eval_head_seed(risk_arr: np.ndarray, lam_h: float) -> Dict[str, object]:
                auroc, aupr = compute_auroc_aupr(y_f, risk_arr) if len(np.unique(y_f)) > 1 else (float("nan"), float("nan"))
                crc_ev = eval_one_sided_crc(vv, y_f, risk_arr, lam_h)
                ci_fm = video_cluster_bootstrap_ci(
                    vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam_h)["frame_accepted_failure_mass"],
                    y_f, risk_arr, vv, n_boot=1000, seed=s,
                )
                ci_cm = video_cluster_bootstrap_ci(
                    vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam_h)["video_accepted_failure_mass"],
                    y_f, risk_arr, vv, n_boot=1000, seed=s,
                )
                return {
                    "n_gt_ego": int(len(ego)),
                    "f1_pct": round(f1, 4),
                    "y_fail_rate": round(float(np.mean(y_f)), 4),
                    "auroc": round(auroc, 4) if np.isfinite(auroc) else None,
                    "aupr": round(aupr, 4) if np.isfinite(aupr) else None,
                    "frame_mass": round(crc_ev["frame_accepted_failure_mass"], 4),
                    "frame_mass_ci95": [round(ci_fm["ci_low"], 4), round(ci_fm["ci_high"], 4)],
                    "clip_mass": round(crc_ev["video_accepted_failure_mass"], 4),
                    "clip_mass_ci95": [round(ci_cm["ci_low"], 4), round(ci_cm["ci_high"], 4)],
                    "frame_acc": round(crc_ev["frame_acceptance_rate"], 4),
                }

            r_lr = _score_logreg(ego, lr_coef, lr_int, lr_mu, lr_sd)
            seed_lr[f"s{s}"] = _eval_head_seed(r_lr, lr_lams[f"s{s}"])

            mlp_m, m_arr, sc_arr, lam_m = mlps[s]
            r_mlp = _score_mlp(ego, mlp_m, m_arr, sc_arr)
            seed_mlp[f"s{s}"] = _eval_head_seed(r_mlp, lam_m)

        def _agg_3s(sd: Dict[str, dict]) -> Dict[str, object]:
            row = {"corruption": ctype, "severity": sev, "n_frames": len(selected_rels), "n_gt_ego_s42": sd["s42"]["n_gt_ego"]}
            for k in ("f1_pct", "y_fail_rate", "auroc", "aupr", "frame_mass", "clip_mass", "frame_acc"):
                vals = [sd[f"s{s}"][k] for s in (42, 43, 44) if sd[f"s{s}"][k] is not None]
                row[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else np.nan
                row[f"{k}_std_ddof1"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) >= 2 else np.nan
                if k in ("frame_mass", "clip_mass"):
                    row[f"{k}_per_seed_max"] = round(float(np.max(vals)), 4)
                    row[f"{k}_per_seed_min"] = round(float(np.min(vals)), 4)
            row["n_seeds_valid_auroc"] = int(sum(1 for s in (42, 43, 44) if sd[f"s{s}"]["auroc"] is not None))
            row["frame_mass_ci95_hi_max_3seed"] = round(float(max(sd[f"s{s}"]["frame_mass_ci95"][1] for s in (42, 43, 44))), 4)
            row["clip_mass_ci95_hi_max_3seed"] = round(float(max(sd[f"s{s}"]["clip_mass_ci95"][1] for s in (42, 43, 44))), 4)
            row["s42_frame_mass_ci95_lo"] = sd["s42"]["frame_mass_ci95"][0]
            row["s42_frame_mass_ci95_hi"] = sd["s42"]["frame_mass_ci95"][1]
            row["s43_frame_mass_ci95_hi"] = sd["s43"]["frame_mass_ci95"][1]
            row["s44_frame_mass_ci95_hi"] = sd["s44"]["frame_mass_ci95"][1]
            return row

        agg_lr = _agg_3s(seed_lr)
        agg_mlp = _agg_3s(seed_mlp)
        csv_rows.append(agg_lr)
        json_conds[f"{ctype}_s{sev}"] = {
            "logreg_agg_3seed": agg_lr,
            "logreg_per_seed": seed_lr,
            "mlp_seeded_agg_3seed": agg_mlp,
            "mlp_seeded_per_seed": seed_mlp,
        }
        print(
            f"  [CULane-C LogReg 3s] {ctype:11s} s{sev} | F1={agg_lr['f1_pct_mean']:5.2f}% | "
            f"FrMass mean={agg_lr['frame_mass_mean']:.4f} max={agg_lr['frame_mass_per_seed_max']:.4f} "
            f"(CI_hi_max={agg_lr['frame_mass_ci95_hi_max_3seed']:.4f}) | Acc={agg_lr['frame_acc_mean']:.2%} | valid_auc={agg_lr['n_seeds_valid_auroc']}/3",
            flush=True,
        )

    df_lr = pd.DataFrame(csv_rows)

    def _global_bounds(prefix: str) -> Dict[str, object]:
        max_mean_fm = -1.0; max_mean_fm_c = ""
        max_mean_cm = -1.0; max_mean_cm_c = ""
        max_ps_fm = -1.0; max_ps_fm_cs = ""
        max_ps_cm = -1.0; max_ps_cm_cs = ""
        max_ci_fm = -1.0; max_ci_fm_cs = ""
        max_ci_cm = -1.0; max_ci_cm_cs = ""
        for cname, d in json_conds.items():
            agg = d[f"{prefix}_agg_3seed"]
            ps = d[f"{prefix}_per_seed"]
            if agg["frame_mass_mean"] > max_mean_fm:
                max_mean_fm = agg["frame_mass_mean"]; max_mean_fm_c = cname
            if agg["clip_mass_mean"] > max_mean_cm:
                max_mean_cm = agg["clip_mass_mean"]; max_mean_cm_c = cname
            for sk, sv in ps.items():
                if sv["frame_mass"] > max_ps_fm:
                    max_ps_fm = sv["frame_mass"]; max_ps_fm_cs = f"{cname}_{sk}"
                if sv["clip_mass"] > max_ps_cm:
                    max_ps_cm = sv["clip_mass"]; max_ps_cm_cs = f"{cname}_{sk}"
                if sv["frame_mass_ci95"][1] > max_ci_fm:
                    max_ci_fm = sv["frame_mass_ci95"][1]; max_ci_fm_cs = f"{cname}_{sk}"
                if sv["clip_mass_ci95"][1] > max_ci_cm:
                    max_ci_cm = sv["clip_mass_ci95"][1]; max_ci_cm_cs = f"{cname}_{sk}"
        return {
            "max_3seed_mean_frame_mass": max_mean_fm, "max_3seed_mean_frame_mass_cond": max_mean_fm_c,
            "max_3seed_mean_clip_mass": max_mean_cm, "max_3seed_mean_clip_mass_cond": max_mean_cm_c,
            "max_per_seed_frame_mass": max_ps_fm, "max_per_seed_frame_mass_cond_seed": max_ps_fm_cs,
            "max_per_seed_clip_mass": max_ps_cm, "max_per_seed_clip_mass_cond_seed": max_ps_cm_cs,
            "max_ci95_hi_frame_mass_3seed": max_ci_fm, "max_ci95_hi_frame_mass_cond_seed": max_ci_fm_cs,
            "max_ci95_hi_clip_mass_3seed": max_ci_cm, "max_ci95_hi_clip_mass_cond_seed": max_ci_cm_cs,
        }

    meta = {
        "protocol": "Locked stratified proportional 8-category non-crossroad subset (0 crossroad frames), 3 detector seeds, strict c > lam CRC@0.05; PRIMARY head = 24-param LogReg",
        "primary_head": "oof_logreg",
        "manifest_path": "eval/splits/culane_c_stratified800.txt",
        "manifest_sha256_lf_normalized": sha_lf_full,
        "manifest_sha256_raw_file_bytes": sha_raw_full,
        "n_frames": len(selected_rels),
        "n_crossroad_frames": 0,
        "category_counts": cat_counts,
        "n_unique_mp4_clips": int(len(clip_vc)),
        "frames_per_clip_histogram": clip_hist,
        "global_bounds_logreg": _global_bounds("logreg"),
        "global_bounds_mlp_seeded": _global_bounds("mlp_seeded"),
        "conditions": json_conds,
    }
    return meta, df_lr


def run_vil100_3seed_logreg(vil_root: Path, med_w: np.ndarray) -> Dict[str, object]:
    test_lines = [ln.strip().lstrip("/") for ln in (vil_root / "data/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    art_dir = PROJECT_ROOT / "experiments/stage2_artifacts"
    lr_coef, lr_int, lr_mu, lr_sd, lr_lams = _load_logreg_artifact(art_dir / "ufldv2_strict_oof_logreg.pt")
    mlps = {s: _load_seeded_mlp(art_dir / f"ufldv2_strict_oof_mlp_s{s}.pt") for s in (42, 43, 44)}

    items = []
    for rel in test_lines:
        img_path = vil_root / rel
        sub = rel.replace("JPEGImages/", "")
        json_path = vil_root / "Json" / (sub + ".json")
        if not img_path.exists() or not json_path.exists():
            continue
        jdata = json.loads(json_path.read_text(encoding="utf-8"))
        gt_raw = []
        for lane_obj in jdata.get("annotations", {}).get("lane", []):
            pts = np.asarray(lane_obj.get("points", []), dtype=np.float64)
            if pts.ndim == 2 and len(pts) >= 2:
                gt_raw.append(pts)
        items.append((img_path, sub, sub.split("/")[0], gt_raw))

    modes = ["anisotropic_direct_resize", "aspect_preserving_bottom_crop", "aspect_preserving_letterbox"]
    results: Dict[str, object] = {
        "primary_head": "oof_logreg",
        "n_total_frames": len(items),
        "ego_rule_note": "Uses locked eval/metrics.py heuristic [-0.25W, 1.25W]; see data/stage1_ego_rule_sensitivity.json for literal center-band sensitivity.",
        "modes": {},
    }

    for mode in modes:
        print(f"\n[Stage 2 LogReg VIL-100] Preprocessing mode = {mode} (3 seeds)...", flush=True)
        canvases_small_stats, det_tensors, gts_mapped, vids_list = [], [], [], []
        for img_path, sub, vid_id, gt_raw in tqdm(items, desc=f"Prep VIL-100 [{mode}]"):
            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            canvas, gt_m = _preprocess_vil100_frame_and_gt(rgb, gt_raw, mode)
            small = cv2.resize(canvas, (410, 148), interpolation=cv2.INTER_AREA)
            canvases_small_stats.append(compute_image_stats_np(small))
            res = cv2.resize(canvas, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
            crop = res[-TRAIN_H:, :, :]
            det_tensors.append(torch.from_numpy(crop).permute(2, 0, 1).to(torch.uint8))
            gts_mapped.append(gt_m)
            vids_list.append(vid_id)

        per_seed = {}
        for seed in (42, 43, 44):
            net = build_ufldv2_res18(PROJECT_ROOT / f"experiments/phase_b_ufldv2_full_s{seed}/model_final.pth", device="cuda")
            rows = []
            bs = 16
            for start in range(0, len(det_tensors), bs):
                batch_u8 = torch.stack(det_tensors[start : start + bs], dim=0).cuda()
                x = (batch_u8.float().div_(255.0) - mean_t) / std_t
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = net(x)
                scalars, _ = extract_uncertainty_and_tokens(pred)
                lr_c, er_c = pred["loc_row"].float().cpu(), pred["exist_row"].float().cpu()
                lc_c, ec_c = pred["loc_col"].float().cpu(), pred["exist_col"].float().cpu()
                for bi in range(len(batch_u8)):
                    j = start + bi
                    planes = decode_ufldv2_single(lr_c[bi], er_c[bi], lc_c[bi], ec_c[bi], img_w=CULANE_W, img_h=CULANE_H)
                    fr = evaluate_frame_failure(planes, gts_mapped[j], exist_flags=None, median_lane_width_by_row=med_w)
                    row = {"video_id": vids_list[j], "has_gt_ego": int(fr.has_gt_ego), "y_fail": fr.y_fail, "tp": fr.tp, "fp": fr.fp, "fn": fr.fn}
                    for k, v in scalars.items():
                        row[k] = float(v[bi])
                    row.update(canvases_small_stats[j])
                    rows.append(row)

            df = pd.DataFrame(rows)
            ego = df[df["has_gt_ego"] == 1].reset_index(drop=True)
            y_f = ego["y_fail"].to_numpy(dtype=np.int64)
            vv = ego["video_id"].to_numpy()
            van_r = ego["vanilla_risk"].to_numpy(dtype=np.float64)
            lr_r = _score_logreg(ego, lr_coef, lr_int, lr_mu, lr_sd)
            mlp_m, m_arr, sc_arr, lam_m = mlps[seed]
            mlp_r = _score_mlp(ego, mlp_m, m_arr, sc_arr)

            tp_s, fp_s, fn_s = float(df["tp"].sum()), float(df["fp"].sum()), float(df["fn"].sum())
            f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)
            v_roc, v_pr = compute_auroc_aupr(y_f, van_r)
            lr_roc, lr_pr = compute_auroc_aupr(y_f, lr_r)
            m_roc, m_pr = compute_auroc_aupr(y_f, mlp_r)

            lam_lr = lr_lams[f"s{seed}"]
            crc_lr = eval_one_sided_crc(vv, y_f, lr_r, lam_lr)
            crc_mlp = eval_one_sided_crc(vv, y_f, mlp_r, lam_m)

            lr_roc_ci = video_cluster_bootstrap_ci(vv, lambda a, b: compute_auroc_aupr(a, b)[0], y_f, lr_r, n_boot=1000, seed=seed)
            lr_cm_ci = video_cluster_bootstrap_ci(vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam_lr)["video_accepted_failure_mass"], y_f, lr_r, vv, n_boot=1000, seed=seed)
            lr_fa_ci = video_cluster_bootstrap_ci(vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam_lr)["frame_acceptance_rate"], y_f, lr_r, vv, n_boot=1000, seed=seed)

            per_seed[f"s{seed}"] = {
                "n_gt_ego_frames": int(len(ego)),
                "n_active_videos": int(ego["video_id"].nunique()),
                "f1_pct": round(f1, 2),
                "y_fail_rate": round(float(np.mean(y_f)), 4),
                "vanilla_auroc": round(v_roc, 4),
                "logreg_auroc": round(lr_roc, 4),
                "logreg_auroc_ci95": [round(lr_roc_ci["ci_low"], 4), round(lr_roc_ci["ci_high"], 4)],
                "logreg_aupr": round(lr_pr, 4),
                "logreg_crc05_clip_mass": round(crc_lr["video_accepted_failure_mass"], 4),
                "logreg_crc05_clip_mass_ci95": [round(lr_cm_ci["ci_low"], 4), round(lr_cm_ci["ci_high"], 4)],
                "logreg_crc05_frame_mass": round(crc_lr["frame_accepted_failure_mass"], 4),
                "logreg_crc05_frame_acc": round(crc_lr["frame_acceptance_rate"], 4),
                "logreg_crc05_frame_acc_ci95": [round(lr_fa_ci["ci_low"], 4), round(lr_fa_ci["ci_high"], 4)],
                "logreg_n_videos_ge1_accepted": int(crc_lr["n_videos_with_ge1_accepted"]),
                "mlp_seeded_auroc": round(m_roc, 4),
                "mlp_seeded_crc05_clip_mass": round(crc_mlp["video_accepted_failure_mass"], 4),
                "mlp_seeded_crc05_frame_acc": round(crc_mlp["frame_acceptance_rate"], 4),
            }

        agg = {}
        for k in (
            "f1_pct", "y_fail_rate", "vanilla_auroc",
            "logreg_auroc", "logreg_aupr", "logreg_crc05_clip_mass", "logreg_crc05_frame_mass", "logreg_crc05_frame_acc",
            "mlp_seeded_auroc", "mlp_seeded_crc05_clip_mass", "mlp_seeded_crc05_frame_acc",
        ):
            vals = [per_seed[f"s{s}"][k] for s in (42, 43, 44)]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std_ddof1"] = round(float(np.std(vals, ddof=1)), 4)

        results["modes"][mode] = {"summary_3seed": agg, "per_seed": per_seed}
        print(
            f"  [{mode}] 3s F1={agg['f1_pct_mean']:.2f}% | fail={agg['y_fail_rate_mean']:.3f} | "
            f"LogReg AUROC={agg['logreg_auroc_mean']:.4f} (Van {agg['vanilla_auroc_mean']:.4f}) | "
            f"FrMass={agg['logreg_crc05_frame_mass_mean']:.4f} | Acc={agg['logreg_crc05_frame_acc_mean']:.2%}",
            flush=True,
        )
    return results


def run_mask_iou_sensitivity_stage2(culane_root: Path, med_w: np.ndarray) -> Dict[str, object]:
    """Re-score systematic every-3rd-frame subsample of D_test_in (4,623 GT-ego) with Stage-2 Strict OOF LogReg & seeded MLP."""
    print("\n[Stage 2 Mask-IoU Sensitivity] Running {0.3, 0.5, 0.7} with Strict OOF LogReg & seeded MLP...", flush=True)
    art_dir = PROJECT_ROOT / "experiments/stage2_artifacts"
    lr_coef, lr_int, lr_mu, lr_sd, _ = _load_logreg_artifact(art_dir / "ufldv2_strict_oof_logreg.pt")
    mlp_m, m_arr, sc_arr, _ = _load_seeded_mlp(art_dir / "ufldv2_strict_oof_mlp_s42.pt")

    net_s42 = build_ufldv2_res18(PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth", device="cuda")
    df_ti = pd.read_parquet(PROJECT_ROOT / "experiments/phase_b_eval_s42_test_in/frame_predictions.parquet")
    flag_map = load_exist_flag_map(culane_root)

    lr_all = _score_logreg(df_ti, lr_coef, lr_int, lr_mu, lr_sd)
    mlp_all = _score_mlp(df_ti, mlp_m, m_arr, sc_arr)
    van_all = df_ti["vanilla_risk"].to_numpy(dtype=np.float64)

    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    sub_idx = np.arange(0, len(df_ti), 3)
    iou_rec = {t: {"ym": [], "yl": [], "yf": [], "van": [], "lr": [], "mlp": []} for t in (0.3, 0.5, 0.7)}

    bs = 16
    for start in tqdm(range(0, len(sub_idx), bs), desc="Stage-2 Mask-IoU sensitivity"):
        idxs = sub_idx[start : start + bs]
        batch_t, valid_idxs = [], []
        for idx_i in idxs:
            rel = str(df_ti.iloc[idx_i]["frame_id"])
            bgr = cv2.imread(str(culane_root / rel))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = cv2.resize(rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
            crop = res[-TRAIN_H:, :, :]
            batch_t.append(torch.from_numpy(crop).permute(2, 0, 1).float().div_(255.0))
            valid_idxs.append(idx_i)
        if not batch_t:
            continue
        x = (torch.stack(batch_t, dim=0).cuda() - mean_t) / std_t
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net_s42(x)
        lr_c, er_c = pred["loc_row"].float().cpu(), pred["exist_row"].float().cpu()
        lc_c, ec_c = pred["loc_col"].float().cpu(), pred["exist_col"].float().cpu()
        for bi, idx_i in enumerate(valid_idxs):
            rel = str(df_ti.iloc[idx_i]["frame_id"])
            planes = decode_ufldv2_single(lr_c[bi], er_c[bi], lc_c[bi], ec_c[bi], img_w=CULANE_W, img_h=CULANE_H)
            gt = load_culane_gt_lanes(culane_root / (rel[:-4] + ".lines.txt"))
            ef = flag_map.get(rel)
            for thr in (0.3, 0.5, 0.7):
                fr = evaluate_frame_failure(planes, gt, exist_flags=ef, median_lane_width_by_row=med_w, iou_thresh=thr)
                if fr.has_gt_ego:
                    iou_rec[thr]["ym"].append(fr.y_miss)
                    iou_rec[thr]["yl"].append(fr.y_lat)
                    iou_rec[thr]["yf"].append(fr.y_fail)
                    iou_rec[thr]["van"].append(float(van_all[idx_i]))
                    iou_rec[thr]["lr"].append(float(lr_all[idx_i]))
                    iou_rec[thr]["mlp"].append(float(mlp_all[idx_i]))

    summary = {
        "sampling_rule": "Deterministic systematic every-3rd-frame subsample of D_test_in (5,056 total frames -> 4,623 GT-ego frames across all 121 clips)",
        "detector": "UFLDv2-R18 s42",
        "primary_head": "oof_logreg (Stage-2 Strict Session-Disjoint OOF)",
        "thresholds": {},
    }
    for thr in (0.3, 0.5, 0.7):
        ym = np.asarray(iou_rec[thr]["ym"], dtype=np.int64)
        yl = np.asarray(iou_rec[thr]["yl"], dtype=np.int64)
        yf = np.asarray(iou_rec[thr]["yf"], dtype=np.int64)
        sv = np.asarray(iou_rec[thr]["van"], dtype=np.float64)
        sl = np.asarray(iou_rec[thr]["lr"], dtype=np.float64)
        sm = np.asarray(iou_rec[thr]["mlp"], dtype=np.float64)
        nm = (ym == 0)
        summary["thresholds"][f"iou_{thr:.1f}"] = {
            "n_gt_ego_frames": int(len(yf)),
            "y_fail_rate": round(float(np.mean(yf)), 4),
            "y_miss_rate": round(float(np.mean(ym)), 4),
            "y_lat_and_miss_overlap": round(float(np.mean((ym == 1) & (yl == 1))), 4),
            "silent_lat_pos_rate_given_no_miss": round(float(np.mean(yl[nm])), 4),
            "overall_vanilla_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yf, sv)],
            "overall_logreg_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yf, sl)],
            "overall_mlp_seeded_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yf, sm)],
            "overall_delta_logreg_minus_van_aupr_pp": round(100.0 * (compute_auroc_aupr(yf, sl)[1] - compute_auroc_aupr(yf, sv)[1]), 2),
            "silent_lat_vanilla_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yl[nm], sv[nm])],
            "silent_lat_logreg_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yl[nm], sl[nm])],
            "silent_lat_mlp_seeded_auroc_aupr": [round(x, 4) for x in compute_auroc_aupr(yl[nm], sm[nm])],
        }
    return summary


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    vil_root = PROJECT_ROOT / "datasets/VIL100"
    width_stats = json.loads((PROJECT_ROOT / "eval/splits/d_train_lane_width_stats.json").read_text(encoding="utf-8"))
    med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)

    cc_meta, cc_df = run_culane_c_3seed_logreg(culane_root, med_w)
    cc_df.to_csv(PROJECT_ROOT / "data/stage2_logreg_culane_c_3seed.csv", index=False)

    vil_res = run_vil100_3seed_logreg(vil_root, med_w)
    out_ext = {
        "vil100_3seed_logreg": vil_res,
        "culane_c_stratified800_3seed_logreg": cc_meta,
    }
    (PROJECT_ROOT / "data/stage2_logreg_external_stress.json").write_text(json.dumps(out_ext, indent=2), encoding="utf-8")
    print("[SAVED] data/stage2_logreg_external_stress.json & data/stage2_logreg_culane_c_3seed.csv", flush=True)

    iou_res = run_mask_iou_sensitivity_stage2(culane_root, med_w)
    (PROJECT_ROOT / "data/stage2_logreg_mask_iou_sensitivity.json").write_text(json.dumps(iou_res, indent=2), encoding="utf-8")
    print("[SAVED] data/stage2_logreg_mask_iou_sensitivity.json", flush=True)
    print("\n=== ALL STAGE 2 LOGREG EXTERNAL & MASK-IOU AUDITS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()

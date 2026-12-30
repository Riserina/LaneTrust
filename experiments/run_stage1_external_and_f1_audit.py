"""
Stage 1 External Stress Tests (Stratified 3-Seed CULane-C, Aspect-Preserving VIL-100),
Official CULane F1 Parity Investigation, and Mask-IoU Sensitivity Audit
(`experiments/run_stage1_external_and_f1_audit.py`).

Closes:
  - R0-7 / R2-26: True stratified 8-category non-crossroad CULane-C (0 crossroad frames,
                  saved frame manifest + SHA-256, 3 detector seeds + bootstrap CIs, explicit
                  frame-level empirical & real-clip breakdown)
  - R1-7: VIL-100 aspect-preserving preprocessing controls (`aspect_preserving_bottom_crop` &
          `aspect_preserving_letterbox` vs `anisotropic_direct_resize`), geometric ego-rule
          audit on VIL-100 GT, 3 seeds + 20-video clip-bootstrap 95% CIs
  - R0-8: Official CULane F1 breakdown (incl. vs excl. Crossroad, per-category, half-res vs
          full-res spline 30px mask IoU audit)
  - R2-27: Mask-IoU threshold sensitivity (`iou_thresh in {0.3, 0.5, 0.7}`) on silent `Y_lat | no miss`

Outputs:
  - `eval/splits/culane_c_stratified800.txt`
  - `data/stage1_official_f1_and_iou_audit.json`
  - `data/stage1_vil100_aspect_3seed.json`
  - `data/stage1_culane_c_stratified_3seed.json`
  - `data/stage1_culane_c_stratified_3seed.csv`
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
from scipy.interpolate import interp1d
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.audit_culane import parse_culane_path
from eval.metrics import (
    DEFAULT_NEAR_Y_SAMPLES,
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_mask_iou_matrix,
    eval_one_sided_crc,
    evaluate_frame_failure,
    video_cluster_bootstrap_ci,
)
from experiments.gate_a_eval_ufldv2 import (
    load_culane_gt_lanes,
    load_exist_flag_map,
    load_test_category_map,
)
from experiments.run_external_stress import apply_corruption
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
NON_CROSS_CATS = ["normal", "crowd", "hlight", "shadow", "noline", "arrow", "curve", "night"]


def _load_stage1_mlp(ckpt_path: Path):
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mean_arr = np.asarray(bundle["scaler_mean"], dtype=np.float32)
    scale_arr = np.asarray(bundle["scaler_scale"], dtype=np.float32)
    lam_gt = float(bundle["crc_lam_alpha05_strict_gt"])
    model = OutputImageStatsMonitor(in_dim=len(ALL_COLS), hidden_dim=64).cuda().eval()
    model.load_state_dict(bundle["state_dict"])
    return model, mean_arr, np.where(scale_arr == 0, 1.0, scale_arr), lam_gt


@torch.no_grad()
def _score_mlp(df: pd.DataFrame, model, mean_arr, scale_arr) -> np.ndarray:
    x = (df[ALL_COLS].to_numpy(dtype=np.float32) - mean_arr) / scale_arr
    preds = []
    for i in range(0, len(x), 512):
        bx = torch.from_numpy(x[i : i + 512]).cuda()
        preds.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(preds, axis=0)


# ---------------------------------------------------------------------------
# 1. Official CULane F1 Parity Investigation (R0-8) & IoU Sensitivity (R2-27)
# ---------------------------------------------------------------------------

def audit_official_f1_and_iou(culane_root: Path, med_w: np.ndarray) -> Dict[str, object]:
    df_off = pd.read_parquet(PROJECT_ROOT / "experiments/gate_a_ufldv2_official_test/frame_predictions.parquet")
    tp_all, fp_all, fn_all = float(df_off["tp"].sum()), float(df_off["fp"].sum()), float(df_off["fn"].sum())
    f1_incl_cross = 200.0 * tp_all / max(1.0, 2.0 * tp_all + fp_all + fn_all)

    df_nc = df_off[df_off["category"] != "cross"]
    tp_nc, fp_nc, fn_nc = float(df_nc["tp"].sum()), float(df_nc["fp"].sum()), float(df_nc["fn"].sum())
    f1_excl_cross = 200.0 * tp_nc / max(1.0, 2.0 * tp_nc + fp_nc + fn_nc)

    per_cat = {}
    cat_f1s = []
    for cat in NON_CROSS_CATS + ["cross"]:
        g = df_off[df_off["category"] == cat]
        ctp, cfp, cfn = float(g["tp"].sum()), float(g["fp"].sum()), float(g["fn"].sum())
        if cat == "cross":
            per_cat[cat] = {"n_frames": int(len(g)), "fp_count": int(cfp), "raw_fp_frame_rate": round(float((g["fp"] > 0).mean()), 4)}
        else:
            f1c = 200.0 * ctp / max(1.0, 2.0 * ctp + cfp + cfn)
            cat_f1s.append(f1c)
            per_cat[cat] = {"n_frames": int(len(g)), "tp": int(ctp), "fp": int(cfp), "fn": int(cfn), "f1_pct": round(f1c, 2)}

    # Check half-res (820x295, stroke 15) vs full-res (1640x590, stroke 30) on 1,500 stratified test frames
    net_off = build_ufldv2_res18(PROJECT_ROOT / "weights/ufldv2_culane_res18.pth", device="cuda")
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    sample_rels = df_off["frame_id"].iloc[np.linspace(0, len(df_off) - 1, 1500, dtype=int)].tolist()
    tp_half = fp_half = fn_half = 0
    tp_full = fp_full = fn_full = 0

    for rel in tqdm(sample_rels, desc="Official F1 half-vs-full-res IoU audit"):
        bgr = cv2.imread(str(culane_root / rel))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = cv2.resize(rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
        crop = res[-TRAIN_H:, :, :]
        x = (torch.from_numpy(crop).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net_off(x)
        planes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(), pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(), pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W, img_h=CULANE_H,
        )
        gt = load_culane_gt_lanes(culane_root / (rel[:-4] + ".lines.txt"))
        r_half = evaluate_frame_failure(planes, gt, exist_flags=None, median_lane_width_by_row=med_w, iou_thresh=0.5)
        tp_half += r_half.tp; fp_half += r_half.fp; fn_half += r_half.fn

        # Full-res 1640x590, width=30px mask IoU matching official CULane C++ evaluator
        n_p, n_g = len(planes), len(gt)
        if n_p > 0 and n_g > 0:
            from scipy.optimize import linear_sum_assignment
            mat = compute_mask_iou_matrix(planes, gt, img_w=CULANE_W, img_h=CULANE_H, thickness=30, scale=1.0)
            ri, ci = linear_sum_assignment(-mat)
            m_tp = sum(1 for r, c in zip(ri, ci) if mat[r, c] >= 0.5)
            tp_full += m_tp; fp_full += (n_p - m_tp); fn_full += (n_g - m_tp)
        else:
            fp_full += n_p; fn_full += n_g

    f1_sub_half = 200.0 * tp_half / max(1, 2 * tp_half + fp_half + fn_half)
    f1_sub_full = 200.0 * tp_full / max(1, 2 * tp_full + fp_full + fn_full)

    # R2-27: Mask-IoU threshold sensitivity {0.3, 0.5, 0.7} on D_test_in (s42) for silent Y_lat | no miss
    print("[Stage 1] Running Mask-IoU sensitivity {0.3, 0.5, 0.7} on D_test_in (s42)...", flush=True)
    net_s42 = build_ufldv2_res18(PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth", device="cuda")
    df_ti = pd.read_parquet(PROJECT_ROOT / "experiments/phase_b_eval_s42_test_in/frame_predictions.parquet")
    flag_map = load_exist_flag_map(culane_root)
    mlp42, m42, sc42, _ = _load_stage1_mlp(PROJECT_ROOT / "experiments/phase_bc_artifacts/monitor_mlp_s42_stage1.pt")
    mlp_scores_all = _score_mlp(df_ti, mlp42, m42, sc42)
    van_scores_all = df_ti["vanilla_risk"].to_numpy(dtype=np.float64)

    # Subsample every 3rd frame of D_test_in (~5,055 frames across all 121 clips) for fast exact IoU sweep
    sub_idx = np.arange(0, len(df_ti), 3)
    iou_records = {t: {"has_gt": [], "y_miss": [], "y_lat": [], "y_fp": [], "y_fail": [], "van": [], "mlp": []} for t in (0.3, 0.5, 0.7)}

    bs = 16
    for start in tqdm(range(0, len(sub_idx), bs), desc="IoU thresh sensitivity (D_test_in)"):
        idxs = sub_idx[start : start + bs]
        batch_t = []
        valid_idxs = []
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
                    iou_records[thr]["y_miss"].append(fr.y_miss)
                    iou_records[thr]["y_lat"].append(fr.y_lat)
                    iou_records[thr]["y_fp"].append(fr.y_fp)
                    iou_records[thr]["y_fail"].append(fr.y_fail)
                    iou_records[thr]["van"].append(float(van_scores_all[idx_i]))
                    iou_records[thr]["mlp"].append(float(mlp_scores_all[idx_i]))

    iou_summary = {}
    for thr in (0.3, 0.5, 0.7):
        ym = np.asarray(iou_records[thr]["y_miss"], dtype=np.int64)
        yl = np.asarray(iou_records[thr]["y_lat"], dtype=np.int64)
        yf = np.asarray(iou_records[thr]["y_fail"], dtype=np.int64)
        sv = np.asarray(iou_records[thr]["van"], dtype=np.float64)
        sm = np.asarray(iou_records[thr]["mlp"], dtype=np.float64)
        nm = (ym == 0)
        v_roc_all, v_pr_all = compute_auroc_aupr(yf, sv)
        m_roc_all, m_pr_all = compute_auroc_aupr(yf, sm)
        v_roc_lat, v_pr_lat = compute_auroc_aupr(yl[nm], sv[nm])
        m_roc_lat, m_pr_lat = compute_auroc_aupr(yl[nm], sm[nm])
        iou_summary[f"iou_{thr:.1f}"] = {
            "n_gt_ego_frames": int(len(yf)),
            "y_fail_rate": round(float(np.mean(yf)), 4),
            "y_miss_rate": round(float(np.mean(ym)), 4),
            "y_lat_rate_all": round(float(np.mean(yl)), 4),
            "y_lat_and_miss_overlap": round(float(np.mean((ym == 1) & (yl == 1))), 4),
            "silent_lat_pos_rate_given_no_miss": round(float(np.mean(yl[nm])), 4),
            "overall_vanilla_auroc_aupr": [round(v_roc_all, 4), round(v_pr_all, 4)],
            "overall_mlp_auroc_aupr": [round(m_roc_all, 4), round(m_pr_all, 4)],
            "silent_lat_vanilla_auroc_aupr": [round(v_roc_lat, 4), round(v_pr_lat, 4)],
            "silent_lat_mlp_auroc_aupr": [round(m_roc_lat, 4), round(m_pr_lat, 4)],
        }

    return {
        "official_ufldv2_test_f1_incl_crossroad": round(f1_incl_cross, 2),
        "official_ufldv2_test_f1_excl_crossroad": round(f1_excl_cross, 2),
        "official_ufldv2_macro_8cat_f1": round(float(np.mean(cat_f1s)), 2),
        "official_reference_paper_f1": 75.0,
        "half_vs_full_res_1500frame_check": {
            "n_frames": len(sample_rels),
            "half_res_820x295_stroke15_f1": round(f1_sub_half, 2),
            "full_res_1640x590_stroke30_f1": round(f1_sub_full, 2),
            "delta_half_minus_full_pp": round(f1_sub_half - f1_sub_full, 2),
        },
        "per_category_official": per_cat,
        "mask_iou_sensitivity_s42_test_in": iou_summary,
    }


# ---------------------------------------------------------------------------
# 2. VIL-100 Aspect-Preserving vs Anisotropic Control (3 Seeds + 20-Video CI) (R1-7)
# ---------------------------------------------------------------------------

def _preprocess_vil100_frame_and_gt(
    img_rgb: np.ndarray,
    gt_lanes_raw: List[np.ndarray],
    mode: str,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Map VIL-100 frame & GT into CULane (1640, 590) evaluation plane under three controlled modes:
      - `anisotropic_direct_resize`: direct stretch (1920x1080 -> 1640x590), matches original script
      - `aspect_preserving_bottom_crop`: crop bottom rows matching 1640:590 aspect ratio (zero vertical
         squashing; removes excess sky above road), then isotropic scale to 1640x590
      - `aspect_preserving_letterbox`: isotropic scale to fit height 590 (1049x590), centered horizontally
         in 1640x590 canvas (zero cropping, zero vertical squashing)
    """
    orig_h, orig_w = img_rgb.shape[:2]
    target_ar = CULANE_W / float(CULANE_H)  # 2.77966

    if mode == "anisotropic_direct_resize":
        canvas = cv2.resize(img_rgb, (CULANE_W, CULANE_H), interpolation=cv2.INTER_LINEAR)
        sx, sy = CULANE_W / float(orig_w), CULANE_H / float(orig_h)
        gt_out = [np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=1) for pts in gt_lanes_raw]
        return canvas, gt_out

    if mode == "aspect_preserving_bottom_crop":
        crop_h = int(round(orig_w / target_ar))  # ~691 for 1920w
        y0 = max(0, orig_h - crop_h)
        cropped_rgb = img_rgb[y0:, :, :]
        canvas = cv2.resize(cropped_rgb, (CULANE_W, CULANE_H), interpolation=cv2.INTER_LINEAR)
        sx = CULANE_W / float(orig_w)
        sy = CULANE_H / float(orig_h - y0)
        gt_out = []
        for pts in gt_lanes_raw:
            xs = pts[:, 0] * sx
            ys = (pts[:, 1] - y0) * sy
            keep = ys >= 0.0
            if np.sum(keep) >= 2:
                gt_out.append(np.stack([xs[keep], ys[keep]], axis=1))
        return canvas, gt_out

    if mode == "aspect_preserving_letterbox":
        scale = min(CULANE_W / float(orig_w), CULANE_H / float(orig_h))
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        x_pad = (CULANE_W - new_w) // 2
        y_pad = (CULANE_H - new_h) // 2
        canvas = np.zeros((CULANE_H, CULANE_W, 3), dtype=np.uint8)
        canvas[y_pad : y_pad + new_h, x_pad : x_pad + new_w] = resized
        gt_out = [np.stack([pts[:, 0] * scale + x_pad, pts[:, 1] * scale + y_pad], axis=1) for pts in gt_lanes_raw]
        return canvas, gt_out

    raise ValueError(f"Unknown mode: {mode}")


def run_vil100_3seed_aspect_audit(vil_root: Path, med_w: np.ndarray) -> Dict[str, object]:
    test_lines = [ln.strip().lstrip("/") for ln in (vil_root / "data/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    # Preload paths & GT JSONs once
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
    results: Dict[str, object] = {"n_total_frames": len(items), "modes": {}}

    for mode in modes:
        print(f"\n[Stage 1 VIL-100] Preprocessing mode = {mode} (3 seeds)...", flush=True)
        # Pre-transform frames & GT for this mode once (2,000 frames)
        canvases_small_stats = []
        det_tensors = []
        gts_mapped = []
        vids_list = []
        fids_list = []
        n_any_gt = 0
        n_geo_ego = 0

        for img_path, sub, vid_id, gt_raw in tqdm(items, desc=f"Prep VIL-100 [{mode}]"):
            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            canvas, gt_m = _preprocess_vil100_frame_and_gt(rgb, gt_raw, mode)
            if len(gt_m) > 0:
                n_any_gt += 1
            small = cv2.resize(canvas, (410, 148), interpolation=cv2.INTER_AREA)
            canvases_small_stats.append(compute_image_stats_np(small))
            res = cv2.resize(canvas, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
            crop = res[-TRAIN_H:, :, :]
            det_tensors.append(torch.from_numpy(crop).permute(2, 0, 1).to(torch.uint8))
            gts_mapped.append(gt_m)
            vids_list.append(vid_id)
            fids_list.append(sub)

        per_seed = {}
        for seed in (42, 43, 44):
            net = build_ufldv2_res18(PROJECT_ROOT / f"experiments/phase_b_ufldv2_full_s{seed}/model_final.pth", device="cuda")
            mlp, m_arr, sc_arr, lam05 = _load_stage1_mlp(PROJECT_ROOT / f"experiments/phase_bc_artifacts/monitor_mlp_s{seed}_stage1.pt")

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
                    if seed == 42 and fr.has_gt_ego:
                        n_geo_ego += 1
                    row = {
                        "video_id": vids_list[j], "has_gt_ego": int(fr.has_gt_ego),
                        "y_fail": fr.y_fail, "y_miss": fr.y_miss, "tp": fr.tp, "fp": fr.fp, "fn": fr.fn,
                    }
                    for k, v in scalars.items():
                        row[k] = float(v[bi])
                    row.update(canvases_small_stats[j])
                    rows.append(row)

            df = pd.DataFrame(rows)
            ego = df[df["has_gt_ego"] == 1].reset_index(drop=True)
            mlp_r = _score_mlp(ego, mlp, m_arr, sc_arr)
            van_r = ego["vanilla_risk"].to_numpy(dtype=np.float64)
            y_f = ego["y_fail"].to_numpy(dtype=np.int64)
            vv = ego["video_id"].to_numpy()

            tp_s, fp_s, fn_s = float(df["tp"].sum()), float(df["fp"].sum()), float(df["fn"].sum())
            f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)
            v_roc, v_pr = compute_auroc_aupr(y_f, van_r)
            m_roc, m_pr = compute_auroc_aupr(y_f, mlp_r)
            crc_ev = eval_one_sided_crc(vv, y_f, mlp_r, lam05)
            roc_ci = video_cluster_bootstrap_ci(vv, lambda a, b: compute_auroc_aupr(a, b)[0], y_f, mlp_r, n_boot=1000, seed=seed)
            pr_ci = video_cluster_bootstrap_ci(vv, lambda a, b: compute_auroc_aupr(a, b)[1], y_f, mlp_r, n_boot=1000, seed=seed)

            per_seed[f"s{seed}"] = {
                "n_gt_ego_frames": int(len(ego)),
                "n_active_videos": int(ego["video_id"].nunique()),
                "f1_pct": round(f1, 2),
                "y_fail_rate": round(float(np.mean(y_f)), 4),
                "vanilla_auroc": round(v_roc, 4),
                "mlp_auroc": round(m_roc, 4),
                "mlp_auroc_ci95": [round(roc_ci["ci_low"], 4), round(roc_ci["ci_high"], 4)],
                "mlp_aupr": round(m_pr, 4),
                "mlp_aupr_ci95": [round(pr_ci["ci_low"], 4), round(pr_ci["ci_high"], 4)],
                "crc05_clip_mass": round(crc_ev["video_accepted_failure_mass"], 4),
                "crc05_frame_mass": round(crc_ev["frame_accepted_failure_mass"], 4),
                "crc05_frame_acc": round(crc_ev["frame_acceptance_rate"], 4),
                "n_videos_ge1_accepted": int(crc_ev["n_videos_with_ge1_accepted"]),
            }

        agg = {}
        for k in ("f1_pct", "y_fail_rate", "vanilla_auroc", "mlp_auroc", "mlp_aupr", "crc05_clip_mass", "crc05_frame_acc"):
            vals = [per_seed[f"s{s}"][k] for s in (42, 43, 44)]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std_ddof1"] = round(float(np.std(vals, ddof=1)), 4)

        results["modes"][mode] = {
            "geo_ego_rule_detection_rate_among_gt_frames": round(n_geo_ego / max(1, n_any_gt), 4),
            "summary_3seed": agg,
            "per_seed": per_seed,
        }
        print(f"  [{mode}] 3-seed F1={agg['f1_pct_mean']:.2f}% | fail={agg['y_fail_rate_mean']:.3f} | AUROC={agg['mlp_auroc_mean']:.4f} | acc={agg['crc05_frame_acc_mean']:.2%}", flush=True)

    return results


# ---------------------------------------------------------------------------
# 3. True Stratified Non-Crossroad 3-Seed CULane-C (R0-7, R1-8, R2-26)
# ---------------------------------------------------------------------------

def run_culane_c_stratified_3seed(culane_root: Path, med_w: np.ndarray, n_subset: int = 800) -> Tuple[dict, pd.DataFrame]:
    cat_map = load_test_category_map(culane_root)
    test_lines = [ln.strip().split()[0].lstrip("/") for ln in (culane_root / "list/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_cat: Dict[str, List[str]] = {c: [] for c in NON_CROSS_CATS}
    for rel in test_lines:
        cat = cat_map.get(rel, "unknown")
        if cat in by_cat:
            by_cat[cat].append(rel)

    # Exact proportional stratified sampling across the 8 non-crossroad categories (0 crossroad frames!)
    total_nc = sum(len(v) for v in by_cat.values())
    rng_sel = np.random.default_rng(42)
    quotas = {c: int(round(n_subset * len(by_cat[c]) / total_nc)) for c in NON_CROSS_CATS}
    # Adjust rounding diff on largest category ("normal") so total == n_subset exactly
    quotas["normal"] += n_subset - sum(quotas.values())

    selected_rels = []
    cat_counts = {}
    for c in NON_CROSS_CATS:
        arr = sorted(by_cat[c])
        idx = np.sort(rng_sel.choice(len(arr), size=quotas[c], replace=False))
        chosen = [arr[i] for i in idx]
        selected_rels.extend(chosen)
        cat_counts[c] = len(chosen)

    manifest_text = "\n".join(selected_rels) + "\n"
    manifest_path = PROJECT_ROOT / "eval/splits/culane_c_stratified800.txt"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()[:16]

    # Preload 800 RGB frames & GT once
    imgs_cache, gts_cache, vids_cache = [], [], []
    for rel in tqdm(selected_rels, desc="Preloading stratified non-crossroad CULane-C (800 fr)"):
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

    # Load all 3 detector seeds + 3 stage1 MLP checkpoints
    nets = {s: build_ufldv2_res18(PROJECT_ROOT / f"experiments/phase_b_ufldv2_full_s{s}/model_final.pth", device="cuda") for s in (42, 43, 44)}
    mlps = {s: _load_stage1_mlp(PROJECT_ROOT / f"experiments/phase_bc_artifacts/monitor_mlp_s{s}_stage1.pt") for s in (42, 43, 44)}

    conditions = [("clean", 0)] + [(c, sv) for c in ("fog", "glare", "motion_blur", "rain", "dirt") for sv in (1, 2, 3, 4, 5)]
    csv_rows = []
    json_conds = {}

    for ctype, sev in conditions:
        # Generate deterministic corrupted images once for this condition (shared across all 3 seeds!)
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

        seed_metrics = {}
        for s in (42, 43, 44):
            net = nets[s]
            mlp_m, m_arr, sc_arr, lam05 = mlps[s]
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
            mlp_r = _score_mlp(ego, mlp_m, m_arr, sc_arr)
            y_f = ego["y_fail"].to_numpy(dtype=np.int64)
            vv = ego["video_id"].to_numpy()
            tp_s, fp_s, fn_s = float(df_c["tp"].sum()), float(df_c["fp"].sum()), float(df_c["fn"].sum())
            f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)
            auroc, aupr = compute_auroc_aupr(y_f, mlp_r) if len(np.unique(y_f)) > 1 else (float("nan"), float("nan"))
            crc_ev = eval_one_sided_crc(vv, y_f, mlp_r, lam05)
            seed_metrics[f"s{s}"] = {
                "n_gt_ego": int(len(ego)),
                "f1_pct": f1,
                "y_fail_rate": float(np.mean(y_f)),
                "auroc": auroc,
                "aupr": aupr,
                "frame_mass": crc_ev["frame_accepted_failure_mass"],
                "clip_mass": crc_ev["video_accepted_failure_mass"],
                "frame_acc": crc_ev["frame_acceptance_rate"],
            }
            if s == 42:
                # Clip-cluster bootstrap CI for frame_mass on s42
                ci_fm = video_cluster_bootstrap_ci(
                    vv, lambda a, b, v: eval_one_sided_crc(v, a, b, lam05)["frame_accepted_failure_mass"],
                    y_f, mlp_r, vv, n_boot=1000, seed=42,
                )
                seed_metrics["s42_frame_mass_ci95"] = [round(ci_fm["ci_low"], 4), round(ci_fm["ci_high"], 4)]

        row_agg = {"corruption": ctype, "severity": sev, "n_frames": len(selected_rels), "n_gt_ego_s42": seed_metrics["s42"]["n_gt_ego"]}
        for k in ("f1_pct", "y_fail_rate", "auroc", "aupr", "frame_mass", "clip_mass", "frame_acc"):
            vals = [seed_metrics[f"s{s}"][k] for s in (42, 43, 44)]
            row_agg[f"{k}_mean"] = round(float(np.nanmean(vals)), 4) if np.any(np.isfinite(vals)) else np.nan
            row_agg[f"{k}_std_ddof1"] = round(float(np.nanstd(vals, ddof=1)), 4) if np.sum(np.isfinite(vals)) >= 2 else np.nan
        row_agg["s42_frame_mass_ci95_lo"] = seed_metrics["s42_frame_mass_ci95"][0]
        row_agg["s42_frame_mass_ci95_hi"] = seed_metrics["s42_frame_mass_ci95"][1]
        csv_rows.append(row_agg)
        json_conds[f"{ctype}_s{sev}"] = {"agg_3seed": row_agg, "per_seed": seed_metrics}
        print(f"  [CULane-C 3s] {ctype:11s} s{sev} | F1={row_agg['f1_pct_mean']:5.2f}% | fail={row_agg['y_fail_rate_mean']:.3f} | FrMass={row_agg['frame_mass_mean']:.4f} | ClipMass={row_agg['clip_mass_mean']:.4f} | Acc={row_agg['frame_acc_mean']:.2%}", flush=True)

    meta = {
        "protocol": "True stratified proportional 8-category non-crossroad subset (0 crossroad frames), 3 detector seeds, strict c > lam CRC@0.05",
        "manifest_path": "eval/splits/culane_c_stratified800.txt",
        "manifest_sha256": manifest_sha,
        "n_frames": len(selected_rels),
        "n_crossroad_frames": 0,
        "category_counts": cat_counts,
        "n_unique_mp4_clips": int(len(clip_vc)),
        "frames_per_clip_histogram": clip_hist,
        "conditions": json_conds,
    }
    return meta, pd.DataFrame(csv_rows)


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    vil_root = PROJECT_ROOT / "datasets/VIL100"
    width_stats = json.loads((PROJECT_ROOT / "eval/splits/d_train_lane_width_stats.json").read_text(encoding="utf-8"))
    med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)

    print("=== PART 1: Official CULane F1 & Mask-IoU Sensitivity Audit ===", flush=True)
    f1_iou = audit_official_f1_and_iou(culane_root, med_w)
    (PROJECT_ROOT / "data/stage1_official_f1_and_iou_audit.json").write_text(json.dumps(f1_iou, indent=2), encoding="utf-8")

    print("\n=== PART 2: VIL-100 3-Seed Aspect-Preserving vs Anisotropic Control ===", flush=True)
    vil_res = run_vil100_3seed_aspect_audit(vil_root, med_w)
    (PROJECT_ROOT / "data/stage1_vil100_aspect_3seed.json").write_text(json.dumps(vil_res, indent=2), encoding="utf-8")

    print("\n=== PART 3: Stratified Non-Crossroad 3-Seed CULane-C ===", flush=True)
    c_meta, c_df = run_culane_c_stratified_3seed(culane_root, med_w, n_subset=800)
    (PROJECT_ROOT / "data/stage1_culane_c_stratified_3seed.json").write_text(json.dumps(c_meta, indent=2), encoding="utf-8")
    c_df.to_csv(PROJECT_ROOT / "data/stage1_culane_c_stratified_3seed.csv", index=False)
    print("\nALL STAGE 1 EXTERNAL & F1/IOU AUDITS COMPLETE.")


if __name__ == "__main__":
    main()

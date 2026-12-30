"""
External Video (`VIL-100`) & Controlled Severity (`CULane-C`) Stress Evaluation
(`experiments/run_external_stress.py`).

Strictly external empirical evaluation (NO tuning, NO finite-sample guarantee claims):
  1. `VIL-100` (official `test.txt` 20 external driving videos, ~2,000 frames):
     Evaluates CULane-trained `UFLDv2-R18` + frozen OOF failure monitor & CRC threshold.
  2. `CULane-C` (online severity 1..5 corruptions: rain, fog, glare, motion_blur, dirt
     on a deterministic stratified 1,000-frame subset of `CULane test` — NEVER `D_cal`!).

Outputs structured CSVs directly to `data/external_stress.csv` and `data/culane_c_severity.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    DEFAULT_NEAR_Y_SAMPLES,
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_selective_metrics,
    eval_one_sided_crc,
    evaluate_frame_failure,
    video_cluster_bootstrap_ci,
)
from src.image_stats import compute_image_stats_np
from src.monitors import OutputImageStatsMonitor
from src.ufldv2_extractor import (
    CROP_RATIO,
    CULANE_H,
    CULANE_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRAIN_H,
    TRAIN_W,
    build_ufldv2_res18,
    decode_ufldv2_single,
    extract_uncertainty_and_tokens,
)

SCALAR_FEAT_COLS = [
    "vanilla_conf", "vanilla_max_conf", "vanilla_risk", "ego_yes_mean",
    "ego_yes_min_lane", "ego_h_ex_mean", "ego_h_loc_mean", "ego_energy_mean",
    "near_ego_h_loc_mean", "near_ego_yes_mean", "ego_var_x_mean",
    "n_active_ego", "n_active_total", "zero_lane_flag",
    "lum_mean", "lum_std", "dark_ratio", "glare_ratio", "contrast_p90_p10",
    "edge_h_mean", "edge_v_mean", "strong_edge_ratio", "near_edge_mean",
]


def apply_corruption(img_rgb: np.ndarray, ctype: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic parameterized severity 1..5 driving-vision corruptions (CULane-C)."""
    if severity <= 0 or ctype == "clean":
        return img_rgb
    img = img_rgb.astype(np.float32)
    h, w, _ = img.shape

    if ctype == "fog":
        alpha = [0.0, 0.18, 0.30, 0.44, 0.58, 0.72][severity]
        # Vertical haze gradient stronger near horizon
        grad = np.linspace(1.0, 0.55, h, dtype=np.float32)[:, None, None]
        veil = 225.0 * np.ones_like(img)
        out = img * (1.0 - alpha * grad) + veil * (alpha * grad)
    elif ctype == "glare":
        strength = [0.0, 0.45, 0.75, 1.05, 1.35, 1.70][severity]
        cx = int(w * rng.uniform(0.35, 0.65))
        cy = int(h * rng.uniform(0.38, 0.55))
        yy, xx = np.ogrid[:h, :w]
        sigma = w * (0.08 + 0.03 * severity)
        halo = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
        out = img + 255.0 * strength * halo[:, :, None]
    elif ctype == "motion_blur":
        ksize = [1, 5, 9, 15, 21, 29][severity]
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0 / ksize
        out = cv2.filter2D(img, -1, kernel)
    elif ctype == "rain":
        n_drops = [0, 350, 750, 1200, 1800, 2600][severity]
        streak_len = [0, 10, 14, 18, 24, 30][severity]
        overlay = img.copy()
        xs = rng.integers(0, w, size=n_drops)
        ys = rng.integers(0, h, size=n_drops)
        slant = int(streak_len * 0.25)
        for x0, y0 in zip(xs, ys):
            cv2.line(overlay, (int(x0), int(y0)), (int(x0 + slant), int(y0 + streak_len)), (220, 225, 235), 1)
        alpha = 0.25 + 0.08 * severity
        out = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0)
        out = out * (1.0 - 0.06 * severity)  # rain darkens ambient road contrast
    elif ctype == "dirt":
        # Mud/dust smudges & darkened low-contrast patches on windshield
        n_blobs = [0, 12, 24, 40, 60, 85][severity]
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_blobs):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(int(h * 0.25), h))
            rad = int(rng.integers(15, 30 + 10 * severity))
            cv2.circle(mask, (cx, cy), rad, float(rng.uniform(0.3, 0.7)), -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        mask = np.clip(mask * (0.25 + 0.14 * severity), 0.0, 0.85)[:, :, None]
        mud = np.array([75.0, 68.0, 58.0], dtype=np.float32)[None, None, :]
        out = img * (1.0 - mask) + mud * mask
    else:
        raise ValueError(f"Unknown corruption type: {ctype}")

    return np.clip(out, 0, 255).astype(np.uint8)


def score_batch_monitor(
    df: pd.DataFrame,
    monitor_ckpt: Path,
) -> Tuple[np.ndarray, float]:
    bundle = torch.load(monitor_ckpt, map_location="cpu", weights_only=False)
    mean_arr = np.asarray(bundle["scaler_mean"], dtype=np.float32)
    scale_arr = np.asarray(bundle["scaler_scale"], dtype=np.float32)
    lam_crc_05 = float(bundle["crc_lam_alpha05"])

    model = OutputImageStatsMonitor(in_dim=len(SCALAR_FEAT_COLS), hidden_dim=64).cuda().eval()
    model.load_state_dict(bundle["state_dict"])

    x = (df[SCALAR_FEAT_COLS].to_numpy(dtype=np.float32) - mean_arr) / np.where(scale_arr == 0, 1.0, scale_arr)
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            bx = torch.from_numpy(x[i : i + 512]).cuda()
            preds.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(preds, axis=0), lam_crc_05


def eval_vil100(
    net: torch.nn.Module,
    vil_root: Path,
    med_w: np.ndarray,
    monitor_ckpt: Path,
) -> Dict[str, object]:
    test_lines = [ln.strip().lstrip("/") for ln in (vil_root / "data/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    rows = []
    for rel in tqdm(test_lines, desc="VIL-100 [test]"):
        # rel is like JPEGImages/0_Road001_Trim003_frames/00000.jpg
        img_path = vil_root / rel
        sub = rel.replace("JPEGImages/", "")
        json_path = vil_root / "Json" / (sub + ".json")
        if not img_path.exists() or not json_path.exists():
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        small_rgb = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st = compute_image_stats_np(small_rgb)

        resized = cv2.resize(img_rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
        cropped = resized[-TRAIN_H:, :, :]
        x = (torch.from_numpy(cropped).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x)
        scalars, _ = extract_uncertainty_and_tokens(pred)
        pred_lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(),
            pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(),
            pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W,
            img_h=CULANE_H,
        )

        # Load VIL-100 GT lanes and scale to CULane (1640, 590) coordinates
        jdata = json.loads(json_path.read_text(encoding="utf-8"))
        sx = CULANE_W / float(orig_w)
        sy = CULANE_H / float(orig_h)
        gt_lanes = []
        for lane_obj in jdata.get("annotations", {}).get("lane", []):
            pts = np.asarray(lane_obj.get("points", []), dtype=np.float64)
            if pts.ndim == 2 and len(pts) >= 2:
                pts_scaled = np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=1)
                gt_lanes.append(pts_scaled)

        fr = evaluate_frame_failure(
            pred_lanes, gt_lanes, exist_flags=None, median_lane_width_by_row=med_w, near_y_samples=DEFAULT_NEAR_Y_SAMPLES
        )
        vid_id = sub.split("/")[0]
        row = {
            "frame_id": sub,
            "video_id": vid_id,
            "scene": jdata.get("info", {}).get("scenes", "unknown"),
            "has_gt_ego": int(fr.has_gt_ego),
            "y_miss": fr.y_miss,
            "y_lat": fr.y_lat,
            "y_fp": fr.y_fp,
            "y_fail": fr.y_fail,
            "tp": fr.tp,
            "fp": fr.fp,
            "fn": fr.fn,
        }
        for k, v in scalars.items():
            row[k] = float(v[0])
        row.update(st)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "experiments" / "external_vil100_ufldv2_s42"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "frame_predictions.parquet", index=False)

    ego = df[df["has_gt_ego"] == 1].reset_index(drop=True)
    mlp_risk, lam_05 = score_batch_monitor(ego, monitor_ckpt)
    van_risk = ego["vanilla_risk"].to_numpy(dtype=np.float64)
    y_fail = ego["y_fail"].to_numpy(dtype=np.int64)
    vids = ego["video_id"].to_numpy()

    tp_s, fp_s, fn_s = float(df["tp"].sum()), float(df["fp"].sum()), float(df["fn"].sum())
    f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)

    auroc_v, aupr_v = compute_auroc_aupr(y_fail, van_risk)
    aurc_v, _ = compute_aurc_eaurc(y_fail, van_risk)
    auroc_m, aupr_m = compute_auroc_aupr(y_fail, mlp_risk)
    aurc_m, _ = compute_aurc_eaurc(y_fail, mlp_risk)
    sel_m = compute_selective_metrics(y_fail, mlp_risk, ego["tp"].to_numpy(), ego["fp"].to_numpy(), ego["fn"].to_numpy())
    crc_ev = eval_one_sided_crc(vids, y_fail, mlp_risk, lam_05)
    aupr_ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y_fail, mlp_risk, n_boot=1000, seed=42)

    return {
        "dataset": "VIL-100 (test)",
        "n_frames": int(len(df)),
        "n_videos": int(df["video_id"].nunique()),
        "f1_pct": round(f1, 2),
        "y_fail_rate": round(float(np.mean(y_fail)), 4),
        "vanilla_auroc": round(auroc_v, 4),
        "vanilla_aupr": round(aupr_v, 4),
        "vanilla_aurc": round(aurc_v, 4),
        "lanetrust_auroc": round(auroc_m, 4),
        "lanetrust_aupr": round(aupr_m, 4),
        "lanetrust_aupr_ci95": [round(aupr_ci["ci_low"], 4), round(aupr_ci["ci_high"], 4)],
        "lanetrust_aurc": round(aurc_m, 4),
        "sel_f1@80": round(100.0 * sel_m["sel_f1@80"], 2),
        "sel_f1@90": round(100.0 * sel_m["sel_f1@90"], 2),
        "crc_alpha05_emp_mass": round(crc_ev["video_accepted_failure_mass"], 4),
        "crc_alpha05_accept_rate": round(crc_ev["frame_acceptance_rate"], 4),
    }


def eval_culane_c(
    net: torch.nn.Module,
    culane_root: Path,
    med_w: np.ndarray,
    monitor_ckpt: Path,
    n_subset: int = 800,
) -> pd.DataFrame:
    test_lines = [ln.strip().split()[0].lstrip("/") for ln in (culane_root / "list/test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = np.linspace(0, len(test_lines) - 1, n_subset, dtype=int)
    sub_rels = [test_lines[i] for i in idx]

    # Preload RGB images + GT lanes once (only 800 frames -> fast in RAM)
    imgs_cache = []
    gts_cache = []
    vids_cache = []
    for rel in tqdm(sub_rels, desc="Preloading CULane-C subset"):
        bgr = cv2.imread(str(culane_root / rel))
        if bgr is None:
            continue
        imgs_cache.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        lpath = culane_root / (rel[:-4] + ".lines.txt")
        lanes = []
        if lpath.exists():
            for ln in lpath.read_text(encoding="utf-8").splitlines():
                vals = [float(v) for v in ln.strip().split()]
                if len(vals) >= 4:
                    lanes.append(np.asarray(vals, dtype=np.float64).reshape(-1, 2))
        gts_cache.append(lanes)
        p = parse_culane_path(rel)
        vids_cache.append(str(p["clip_id"]) if p else "unknown")

    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    summary_rows = []
    conditions = [("clean", 0)] + [(c, s) for c in ("fog", "glare", "motion_blur", "rain", "dirt") for s in (1, 2, 3, 4, 5)]

    for ctype, sev in conditions:
        rng = np.random.default_rng(1000 + sev)
        frame_rows = []
        bs = 16
        for start in range(0, len(imgs_cache), bs):
            batch_t = []
            batch_st = []
            for j in range(start, min(start + bs, len(imgs_cache))):
                c_img = apply_corruption(imgs_cache[j], ctype, sev, rng)
                small = cv2.resize(c_img, (410, 148), interpolation=cv2.INTER_AREA)
                batch_st.append(compute_image_stats_np(small))
                res = cv2.resize(c_img, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
                crop = res[-TRAIN_H:, :, :]
                batch_t.append(torch.from_numpy(crop).permute(2, 0, 1).float().div_(255.0))
            x = (torch.stack(batch_t, dim=0).cuda() - mean_t) / std_t
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            scalars, _ = extract_uncertainty_and_tokens(pred)
            lr_c, er_c = pred["loc_row"].float().cpu(), pred["exist_row"].float().cpu()
            lc_c, ec_c = pred["loc_col"].float().cpu(), pred["exist_col"].float().cpu()
            for bi in range(len(batch_t)):
                j = start + bi
                planes = decode_ufldv2_single(lr_c[bi], er_c[bi], lc_c[bi], ec_c[bi], img_w=CULANE_W, img_h=CULANE_H)
                fr = evaluate_frame_failure(
                    planes, gts_cache[j], exist_flags=None, median_lane_width_by_row=med_w, near_y_samples=DEFAULT_NEAR_Y_SAMPLES
                )
                row = {
                    "video_id": vids_cache[j],
                    "has_gt_ego": int(fr.has_gt_ego),
                    "y_fail": fr.y_fail,
                    "tp": fr.tp,
                    "fp": fr.fp,
                    "fn": fr.fn,
                }
                for k, v in scalars.items():
                    row[k] = float(v[bi])
                row.update(batch_st[bi])
                frame_rows.append(row)

        df_c = pd.DataFrame(frame_rows)
        ego = df_c[df_c["has_gt_ego"] == 1].reset_index(drop=True)
        mlp_risk, lam_05 = score_batch_monitor(ego, monitor_ckpt)
        y_fail = ego["y_fail"].to_numpy(dtype=np.int64)
        vids = ego["video_id"].to_numpy()
        tp_s, fp_s, fn_s = float(df_c["tp"].sum()), float(df_c["fp"].sum()), float(df_c["fn"].sum())
        f1 = 200.0 * tp_s / max(1.0, 2.0 * tp_s + fp_s + fn_s)
        auroc_m, aupr_m = compute_auroc_aupr(y_fail, mlp_risk)
        aurc_m, _ = compute_aurc_eaurc(y_fail, mlp_risk)
        crc_ev = eval_one_sided_crc(vids, y_fail, mlp_risk, lam_05)
        sel_m = compute_selective_metrics(y_fail, mlp_risk, ego["tp"].to_numpy(), ego["fp"].to_numpy(), ego["fn"].to_numpy())
        summary_rows.append(
            {
                "corruption": ctype,
                "severity": sev,
                "n_frames": int(len(df_c)),
                "f1_pct": round(f1, 2),
                "y_fail_rate": round(float(np.mean(y_fail)), 4),
                "auroc": round(auroc_m, 4),
                "aupr": round(aupr_m, 4),
                "aurc": round(aurc_m, 4),
                "sel_f1@80": round(100.0 * sel_m["sel_f1@80"], 2),
                "crc_alpha05_emp_mass": round(crc_ev["video_accepted_failure_mass"], 4),
                "crc_alpha05_accept_rate": round(crc_ev["frame_acceptance_rate"], 4),
            }
        )
        print(f"  [CULane-C] {ctype:11s} sev={sev} | F1={f1:5.2f}% | fail={np.mean(y_fail):.3f} | AUPR={aupr_m:.4f} | CRC@0.05 mass={crc_ev['video_accepted_failure_mass']:.4f} (acc={crc_ev['frame_acceptance_rate']:.2%})", flush=True)

    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth")
    parser.add_argument("--monitor-ckpt", type=Path, default=PROJECT_ROOT / "experiments/phase_bc_artifacts/monitor_mlp_s42.pt")
    parser.add_argument("--culane-root", type=Path, default=PROJECT_ROOT / "datasets/CULane")
    parser.add_argument("--vil-root", type=Path, default=PROJECT_ROOT / "datasets/VIL100")
    parser.add_argument("--culane-c-frames", type=int, default=800)
    args = parser.parse_args()

    width_stats = json.loads((PROJECT_ROOT / "eval/splits/d_train_lane_width_stats.json").read_text(encoding="utf-8"))
    med_w = np.asarray(width_stats["median_ego_width_px"], dtype=np.float64)
    net = build_ufldv2_res18(args.weights, device="cuda")

    vil_res = eval_vil100(net, args.vil_root, med_w, args.monitor_ckpt)
    print("\n=== VIL-100 RESULT ===")
    print(json.dumps(vil_res, indent=2))
    (PROJECT_ROOT / "data/external_vil100.json").write_text(json.dumps(vil_res, indent=2), encoding="utf-8")

    df_c = eval_culane_c(net, args.culane_root, med_w, args.monitor_ckpt, n_subset=args.culane_c_frames)
    df_c.to_csv(PROJECT_ROOT / "data/culane_c_severity.csv", index=False)
    print("\nSaved data/culane_c_severity.csv")


if __name__ == "__main__":
    main()

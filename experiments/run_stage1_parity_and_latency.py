"""
Stage 1 Feature Parity Unit Verification & True RTX 4060 Latency / VRAM / FPS Benchmark
(`experiments/run_stage1_parity_and_latency.py`).

Closes R0-3, R1-8 (Peak VRAM & FPS), and R2-22:
  1. Verifies exact numerical parity across >=100 diverse real CULane frames (day, night,
     glare, zero-lane, crossroad) between offline training/eval 23-dim features and the
     single-source-of-truth pure-GPU feature extractors (`extract_detector_stats_and_tokens_tensor`
     and `compute_image_stats_tensor`), plus end-to-end risk score parity through `monitor_mlp_s42.pt`.
  2. Benchmarks true wall-clock latency (mean, p50, p95, p99), Peak VRAM (MB), and measured FPS
     with explicit timing boundaries for:
       - Base detector FP16 forward only (GPU-resident crop)
       - Actual deployed CPU image-stats path (cv2.resize 410x148 + compute_image_stats_np)
       - Unoptimized native 1640x590 CPU stats reference
       - GPU-aligned 23-dim feature extraction + MLP forward only
       - GPU-resident full-frame E2E (resize/crop + UFLDv2 FP16 + aligned 23-dim + MLP)
       - Full sensor-to-decision E2E (H2D uint8 590x1640x3 -> GPU -> CRC scalar D2H)
       - Full sensor-to-polyline E2E (including CPU `decode_ufldv2_single`)
       - Isolated forward latency & exact parameter counts for LogReg, MLP, DeepSets, Row-RoPE.

Saves structured artifact to `data/stage1_feature_parity_and_latency.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_stats import IMAGE_STAT_KEYS, compute_image_stats_np, compute_image_stats_tensor
from src.monitors import (
    AnchorSetRowRoPEMonitor,
    DeepSetsLaneMonitor,
    OutputImageStatsMonitor,
)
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
    extract_detector_stats_and_tokens_tensor,
    extract_uncertainty_and_tokens,
)

ALL_23_KEYS = list(DETECTOR_STAT_KEYS) + list(IMAGE_STAT_KEYS)


def _summarize_ms(times_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(float(np.std(arr, ddof=1)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "measured_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _select_diverse_frames(culane_root: Path, n_frames: int = 120) -> List[str]:
    """Select >=100 diverse real frames covering day, night, glare, zero-lane, and crossroad."""
    df_ti = pd.read_parquet(PROJECT_ROOT / "experiments/phase_b_eval_s42_test_in/frame_predictions.parquet")
    df_te = pd.read_parquet(PROJECT_ROOT / "experiments/phase_b_eval_s42_test/frame_predictions.parquet")

    picks: List[str] = []
    # 1) Low-light / night frames from test_in
    picks.extend(df_ti.nsmallest(25, "lum_mean")["frame_id"].tolist())
    # 2) High-glare frames from test_in
    picks.extend(df_ti.nlargest(25, "glare_ratio")["frame_id"].tolist())
    # 3) Zero-lane frames from test_in
    zl = df_ti[df_ti["zero_lane_flag"] == 1]["frame_id"].tolist()
    picks.extend(zl[:20])
    # 4) Clear daytime frames from test_in
    clear = df_ti[(df_ti["lum_mean"] > 0.35) & (df_ti["n_active_ego"] == 2)]["frame_id"].tolist()
    picks.extend(clear[:: max(1, len(clear) // 25)][:25])
    # 5) Crossroad frames from CULane test
    cross = df_te[df_te["category"] == "cross"]["frame_id"].tolist()
    picks.extend(cross[:: max(1, len(cross) // 25)][:25])

    # Deduplicate preserving order & verify files exist
    uniq = []
    seen = set()
    for rel in picks:
        if rel not in seen and (culane_root / rel).exists():
            seen.add(rel)
            uniq.append(rel)
        if len(uniq) >= n_frames:
            break
    return uniq


def run_feature_parity_test(
    net: torch.nn.Module,
    culane_root: Path,
    monitor_ckpt: Path,
) -> Dict[str, object]:
    rels = _select_diverse_frames(culane_root, n_frames=120)
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)  # 533

    bundle = torch.load(monitor_ckpt, map_location="cpu", weights_only=False)
    scaler_mean = torch.tensor(bundle["scaler_mean"], dtype=torch.float32, device="cuda").view(1, -1)
    scaler_scale = torch.tensor(
        np.where(np.asarray(bundle["scaler_scale"]) == 0, 1.0, bundle["scaler_scale"]),
        dtype=torch.float32,
        device="cuda",
    ).view(1, -1)
    mlp = OutputImageStatsMonitor(in_dim=23, hidden_dim=64).cuda().eval()
    mlp.load_state_dict(bundle["state_dict"])

    diff_det = []
    diff_img_same_small = []
    diff_img_full_gpu_area = []
    diff_risk_same_small = []
    diff_risk_full_gpu_area = []

    with torch.no_grad():
        for rel in rels:
            bgr = cv2.imread(str(culane_root / rel))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # [590, 1640, 3] uint8

            # --- Offline reference path (exact gate_a_eval_ufldv2.py path) ---
            small_np = cv2.resize(rgb, (410, 148), interpolation=cv2.INTER_AREA)
            st_np_dict = compute_image_stats_np(small_np)
            st_np = np.array([st_np_dict[k] for k in IMAGE_STAT_KEYS], dtype=np.float32)

            resized = cv2.resize(rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
            cropped = resized[-TRAIN_H:, :, :]
            x_det = (torch.from_numpy(cropped).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = net(x_det)
            scalars_np_dict, _ = extract_uncertainty_and_tokens(pred)
            det_np = np.array([float(scalars_np_dict[k][0]) for k in DETECTOR_STAT_KEYS], dtype=np.float32)

            # --- GPU Single-Source-of-Truth path (a): exact same 410x148 tensor ---
            det_gpu, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
            small_t = torch.from_numpy(small_np).permute(2, 0, 1).unsqueeze(0).cuda()
            img_gpu_same = compute_image_stats_tensor(small_t, target_hw=None)

            # --- GPU Single-Source-of-Truth path (b): full 590x1640 uint8 -> GPU area-downsample ---
            full_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
            img_gpu_full = compute_image_stats_tensor(full_t, target_hw=(148, 410))

            diff_det.append(np.abs(det_np - det_gpu[0].cpu().numpy()))
            diff_img_same_small.append(np.abs(st_np - img_gpu_same[0].cpu().numpy()))
            diff_img_full_gpu_area.append(np.abs(st_np - img_gpu_full[0].cpu().numpy()))

            # Risk score parity through frozen OOF MLP
            f23_ref = torch.from_numpy(np.concatenate([det_np, st_np])).unsqueeze(0).cuda()
            f23_same = torch.cat([det_gpu, img_gpu_same], dim=1)
            f23_full = torch.cat([det_gpu, img_gpu_full], dim=1)

            r_ref = float(torch.sigmoid(mlp((f23_ref - scaler_mean) / scaler_scale)).item())
            r_same = float(torch.sigmoid(mlp((f23_same - scaler_mean) / scaler_scale)).item())
            r_full = float(torch.sigmoid(mlp((f23_full - scaler_mean) / scaler_scale)).item())
            diff_risk_same_small.append(abs(r_ref - r_same))
            diff_risk_full_gpu_area.append(abs(r_ref - r_full))

    arr_det = np.asarray(diff_det)               # [N, 14]
    arr_same = np.asarray(diff_img_same_small)   # [N, 9]
    arr_full = np.asarray(diff_img_full_gpu_area)  # [N, 9]

    per_feat_same = {
        **{k: float(arr_det[:, i].max()) for i, k in enumerate(DETECTOR_STAT_KEYS)},
        **{k: float(arr_same[:, i].max()) for i, k in enumerate(IMAGE_STAT_KEYS)},
    }
    per_feat_full = {
        **{k: float(arr_det[:, i].max()) for i, k in enumerate(DETECTOR_STAT_KEYS)},
        **{k: float(arr_full[:, i].max()) for i, k in enumerate(IMAGE_STAT_KEYS)},
    }

    return {
        "n_frames_tested": len(rels),
        "detector_14_max_abs_diff": float(arr_det.max()),
        "image_9_same_410x148_max_abs_diff": float(arr_same.max()),
        "image_9_full_gpu_area_max_abs_diff": float(arr_full.max()),
        "image_9_full_gpu_area_mean_abs_diff": float(arr_full.mean()),
        "mlp_risk_same_410x148_max_abs_diff": float(np.max(diff_risk_same_small)),
        "mlp_risk_full_gpu_area_max_abs_diff": float(np.max(diff_risk_full_gpu_area)),
        "mlp_risk_full_gpu_area_mean_abs_diff": float(np.mean(diff_risk_full_gpu_area)),
        "per_feature_max_abs_diff_same_410x148": {k: round(v, 8) for k, v in per_feat_same.items()},
        "per_feature_max_abs_diff_full_gpu_area": {k: round(v, 6) for k, v in per_feat_full.items()},
    }


def run_latency_vram_benchmark(
    net: torch.nn.Module,
    culane_root: Path,
    monitor_ckpt: Path,
    n_warmup: int = 30,
    n_iters: int = 200,
) -> Dict[str, object]:
    sample_rel = _select_diverse_frames(culane_root, n_frames=1)[0]
    img_bgr = cv2.imread(str(culane_root / sample_rel))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # 590x1640x3 uint8
    small_rgb = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)

    full_h = int(TRAIN_H / CROP_RATIO)  # 533
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()

    bundle = torch.load(monitor_ckpt, map_location="cpu", weights_only=False)
    scaler_mean = torch.tensor(bundle["scaler_mean"], dtype=torch.float32, device="cuda").view(1, -1)
    scaler_scale = torch.tensor(
        np.where(np.asarray(bundle["scaler_scale"]) == 0, 1.0, bundle["scaler_scale"]),
        dtype=torch.float32,
        device="cuda",
    ).view(1, -1)
    lam_crc_05 = float(bundle["crc_lam_alpha05"])

    logreg = nn.Linear(23, 1).cuda().eval()
    mlp = OutputImageStatsMonitor(in_dim=23, hidden_dim=64).cuda().eval()
    mlp.load_state_dict(bundle["state_dict"])
    deepsets = DeepSetsLaneMonitor(row_feat_dim=8, global_feat_dim=23, hidden_dim=64).cuda().eval()
    row_rope = AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=23).cuda().eval()

    params = {
        "oof_logreg": int(sum(p.numel() for p in logreg.parameters())),
        "oof_mlp_23": int(sum(p.numel() for p in mlp.parameters())),
        "oof_deepsets": int(sum(p.numel() for p in deepsets.parameters())),
        "oof_row_rope": int(sum(p.numel() for p in row_rope.parameters())),
        "ufldv2_res18": int(sum(p.numel() for p in net.parameters())),
    }

    # Pre-built inputs
    resized = cv2.resize(img_rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
    cropped = resized[-TRAIN_H:, :, :]
    x_crop_gpu = (torch.from_numpy(cropped).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
    full_rgb_gpu = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda()  # [1, 3, 590, 1640] uint8
    dummy_x23 = torch.randn(1, 23, device="cuda")
    dummy_tok = torch.randn(1, 18, 4, 8, device="cuda")

    def _bench_gpu(fn) -> Dict[str, float]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(n_warmup):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        res = _summarize_ms(ts)
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        return res

    def _bench_cpu(fn) -> Dict[str, float]:
        for _ in range(20):
            fn()
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return _summarize_ms(ts)

    # 1) Base detector FP16 only (GPU-resident cropped input)
    def fn_base():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return net(x_crop_gpu)

    # 2) Isolated monitor forwards (GPU)
    def fn_logreg():
        return logreg(dummy_x23)

    def fn_mlp():
        return mlp(dummy_x23)

    def fn_deepsets():
        return deepsets(dummy_tok, dummy_x23)

    def fn_row_rope():
        return row_rope(dummy_tok, dummy_x23)

    # Pre-run detector once to get pred dict for isolated aligned feature+MLP benchmark
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        sample_pred = net(x_crop_gpu)

    def fn_gpu_aligned_feat23_plus_mlp():
        det_t, _ = extract_detector_stats_and_tokens_tensor(sample_pred, return_tokens=False)
        img_t = compute_image_stats_tensor(full_rgb_gpu, target_hw=(148, 410))
        f23 = (torch.cat([det_t, img_t], dim=1) - scaler_mean) / scaler_scale
        return torch.sigmoid(mlp(f23))

    # 3) GPU-resident full-frame E2E (GPU resize/crop + UFLDv2 FP16 + aligned 23-dim + MLP)
    def fn_e2e_gpu_resident_fullframe():
        x_f = full_rgb_gpu.float().div_(255.0)
        x_res = F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)
        x_in = (x_res[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        f23 = (torch.cat([det_t, img_t], dim=1) - scaler_mean) / scaler_scale
        risk = torch.sigmoid(mlp(f23))
        return (-risk > lam_crc_05)

    # 4) Full sensor-to-decision E2E (CPU uint8 590x1640x3 -> H2D -> GPU resize/crop + det + aligned 23-dim + MLP -> D2H bool)
    def fn_e2e_sensor_to_decision():
        x_u8 = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda(non_blocking=False)
        x_f = x_u8.float().div_(255.0)
        x_res = F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)
        x_in = (x_res[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        f23 = (torch.cat([det_t, img_t], dim=1) - scaler_mean) / scaler_scale
        risk_val = float(torch.sigmoid(mlp(f23)).item())
        return (-risk_val) > lam_crc_05

    # 5) Full sensor-to-polyline E2E (also includes CPU decode_ufldv2_single)
    def fn_e2e_sensor_to_polyline():
        x_u8 = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda(non_blocking=False)
        x_f = x_u8.float().div_(255.0)
        x_res = F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)
        x_in = (x_res[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        f23 = (torch.cat([det_t, img_t], dim=1) - scaler_mean) / scaler_scale
        risk_val = float(torch.sigmoid(mlp(f23)).item())
        lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(),
            pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(),
            pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W,
            img_h=CULANE_H,
        )
        return (-risk_val) > lam_crc_05, len(lanes)

    # 6) CPU paths: actual deployed path (resize+410x148), 410x148 only, and unoptimized native 1640x590
    def fn_cpu_deployed():
        sm = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
        return compute_image_stats_np(sm)

    def fn_cpu_410x148_only():
        return compute_image_stats_np(small_rgb)

    def fn_cpu_native():
        return compute_image_stats_np(img_rgb)

    # 7) Hybrid deployed E2E: CPU resize+410x148 image stats + GPU detector + GPU detector stats + MLP
    def fn_e2e_hybrid_cpu_img_gpu_det():
        sm = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st = compute_image_stats_np(sm)
        img_vec = torch.tensor([[st[k] for k in IMAGE_STAT_KEYS]], dtype=torch.float32, device="cuda")
        res_np = cv2.resize(img_rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
        crop_np = res_np[-TRAIN_H:, :, :]
        x_in = (torch.from_numpy(crop_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        f23 = (torch.cat([det_t, img_vec], dim=1) - scaler_mean) / scaler_scale
        risk_val = float(torch.sigmoid(mlp(f23)).item())
        return (-risk_val) > lam_crc_05

    return {
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "n_warmup": n_warmup,
        "n_iters": n_iters,
        "params": params,
        "ufldv2_fp16_gpu_only": _bench_gpu(fn_base),
        "logreg_forward_only": _bench_gpu(fn_logreg),
        "mlp_forward_only": _bench_gpu(fn_mlp),
        "deepsets_forward_only": _bench_gpu(fn_deepsets),
        "row_rope_forward_only": _bench_gpu(fn_row_rope),
        "gpu_aligned_feat23_plus_mlp_only": _bench_gpu(fn_gpu_aligned_feat23_plus_mlp),
        "e2e_gpu_resident_fullframe_det_plus_aligned_mlp": _bench_gpu(fn_e2e_gpu_resident_fullframe),
        "e2e_sensor_h2d_to_crc_decision": _bench_gpu(fn_e2e_sensor_to_decision),
        "e2e_sensor_h2d_to_polyline_plus_crc": _bench_gpu(fn_e2e_sensor_to_polyline),
        "e2e_hybrid_cpu_410x148_plus_gpu_det": _bench_gpu(fn_e2e_hybrid_cpu_img_gpu_det),
        "cpu_deployed_resize_plus_410x148_stats": _bench_cpu(fn_cpu_deployed),
        "cpu_410x148_stats_only": _bench_cpu(fn_cpu_410x148_only),
        "cpu_native_1640x590_stats_unoptimized": _bench_cpu(fn_cpu_native),
    }


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    weights = PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth"
    monitor_ckpt = PROJECT_ROOT / "experiments/phase_bc_artifacts/monitor_mlp_s42.pt"

    net = build_ufldv2_res18(weights, device="cuda")

    print("Running 120-frame feature parity verification...", flush=True)
    parity = run_feature_parity_test(net, culane_root, monitor_ckpt)
    print(json.dumps(parity, indent=2), flush=True)

    print("\nRunning RTX 4060 latency / Peak VRAM / FPS benchmark...", flush=True)
    bench = run_latency_vram_benchmark(net, culane_root, monitor_ckpt)
    print(json.dumps(bench, indent=2), flush=True)

    out = {"feature_parity": parity, "latency_vram_fps": bench}
    out_path = PROJECT_ROOT / "data/stage1_feature_parity_and_latency.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

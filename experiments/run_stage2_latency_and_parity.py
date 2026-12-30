"""
B5 Unified-Boundary RTX 4060 BS=1 Latency, VRAM, FPS & Complete Feature Parity Audit
(`experiments/run_stage2_latency_and_parity.py`).

Closes ALL B5 requirements:
  1. Uses Stage-2 strict-OOF checkpoints (`ufldv2_strict_oof_logreg.pt`, `ufldv2_strict_oof_mlp_s42.pt`,
     `seglane_r34_logreg.pt`, `seglane_r34_mlp_s42.pt`) — zero legacy Stage-1 checkpoint provenance.
  2. Benchmarks BOTH UFLDv2-R18 and SegLane-R34 under IDENTICAL timing boundaries and IDENTICAL
     iterations (`n_warmup=30`, `n_iters=200`), reporting mean, std, p50, p95, p99, measured FPS,
     and Peak VRAM (MB):
       - Base detector FP16 GPU-only (cropped tensor on GPU)
       - GPU-resident full-frame E2E -> aligned 23-d + LogReg + CRC bool (no polyline decode)
       - Sensor H2D uint8 -> GPU resize/crop -> detector -> aligned 23-d + LogReg -> CRC bool
       - Full Sensor H2D uint8 -> GPU resize/crop -> detector -> aligned 23-d + LogReg -> CPU polyline decode + CRC bool
       - Full Sensor H2D uint8 -> ... -> seeded MLP -> CPU polyline decode + CRC bool
       - Hybrid CPU 410x148 image stats + GPU detector -> LogReg -> CPU polyline decode + CRC bool
       - Isolated forward-only latency & exact parameter counts for LogReg, MLP, DeepSets, Row-RoPE
       - CPU deployed 410x148 stats vs unoptimized native 1640x590 stats.
  3. Complete 120-frame parity audit:
       - Explicit disclosure that 14 detector features share a single tensor function (wrapper check = 0.0,
         not an independent CPU/GPU re-implementation)
       - Independent NumPy vs GPU PyTorch 9 image-stats parity on matched 410x148 AND GPU area resize
       - LogReg (primary) & MLP risk score parity for BOTH UFLDv2-R18 and SegLane-R34
       - Quantitative audit of GPU `F.interpolate(bilinear)` vs offline `cv2.resize(INTER_LINEAR)`
         detector input difference (max/mean input diff, 14-d feature diff, LogReg risk diff,
         and CRC@0.05 decision agreement rate across 120 diverse frames) for BOTH architectures!

Saves: `data/stage2_latency_and_parity.json`.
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

from experiments.run_stage1_parity_and_latency import _select_diverse_frames, _summarize_ms
from src.image_stats import IMAGE_STAT_KEYS, compute_image_stats_np, compute_image_stats_tensor
from src.monitors import AnchorSetRowRoPEMonitor, DeepSetsLaneMonitor, OutputImageStatsMonitor
from src.seglane_detector import (
    SEG_CROP_Y_TOP,
    SEG_IN_H,
    SEG_IN_W,
    build_seglane_res34,
    decode_seglane_single,
    extract_seglane_uncertainty_tensor,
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


def _load_logreg_gpu(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lin = nn.Linear(23, 1).cuda().eval()
    lin.load_state_dict(ck["state_dict"])
    mu = torch.tensor(ck["scaler_mean"], dtype=torch.float32, device="cuda").view(1, -1)
    sc = torch.tensor(np.where(np.asarray(ck["scaler_scale"]) == 0, 1.0, ck["scaler_scale"]), dtype=torch.float32, device="cuda").view(1, -1)
    lam = float(ck["crc_lam_alpha05_strict_gt_by_seed"]["s42"])
    return lin, mu, sc, lam


def _load_mlp_gpu(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mdl = OutputImageStatsMonitor(in_dim=23, hidden_dim=64).cuda().eval()
    mdl.load_state_dict(ck["state_dict"])
    mu = torch.tensor(ck["scaler_mean"], dtype=torch.float32, device="cuda").view(1, -1)
    sc = torch.tensor(np.where(np.asarray(ck["scaler_scale"]) == 0, 1.0, ck["scaler_scale"]), dtype=torch.float32, device="cuda").view(1, -1)
    lam = float(ck["crc_lam_alpha05_strict_gt"])
    return mdl, mu, sc, lam


@torch.no_grad()
def run_complete_parity_audit(
    ufld_net: nn.Module,
    seg_net: nn.Module,
    culane_root: Path,
    art_dir: Path,
) -> Dict[str, object]:
    rels = _select_diverse_frames(culane_root, n_frames=120)
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)  # 533

    u_lr, u_mu, u_sc, u_lam = _load_logreg_gpu(art_dir / "ufldv2_strict_oof_logreg.pt")
    u_mlp, _, _, _ = _load_mlp_gpu(art_dir / "ufldv2_strict_oof_mlp_s42.pt")
    s_lr, s_mu, s_sc, s_lam = _load_logreg_gpu(art_dir / "seglane_r34_logreg.pt")
    s_mlp, _, _, _ = _load_mlp_gpu(art_dir / "seglane_r34_mlp_s42.pt")

    diff_u_det_wrapper = []
    diff_img_same = []
    diff_img_area = []
    diff_u_lr_same, diff_u_lr_area, diff_u_mlp_same = [], [], []
    diff_s_lr_same, diff_s_lr_area, diff_s_mlp_same = [], [], []

    # GPU bilinear vs OpenCV INTER_LINEAR detector input audit (B5)
    u_bilin_px, u_bilin_det, u_bilin_risk, u_bilin_dec_agree = [], [], [], []
    s_bilin_px, s_bilin_det, s_bilin_risk, s_bilin_dec_agree = [], [], [], []

    for rel in rels:
        bgr = cv2.imread(str(culane_root / rel))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # [590, 1640, 3] uint8
        full_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
        full_f = full_t.float().div_(255.0)

        # Offline 9 image stats
        small_np = cv2.resize(rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st_np_d = compute_image_stats_np(small_np)
        st_np = np.array([st_np_d[k] for k in IMAGE_STAT_KEYS], dtype=np.float32)
        st_np_t = torch.from_numpy(st_np).unsqueeze(0).cuda()

        # GPU 9 image stats (matched 410x148 vs GPU area resize)
        small_t = torch.from_numpy(small_np).permute(2, 0, 1).unsqueeze(0).cuda()
        img_same = compute_image_stats_tensor(small_t, target_hw=None)
        img_area = compute_image_stats_tensor(full_f, target_hw=(148, 410))
        diff_img_same.append(np.abs(st_np - img_same[0].cpu().numpy()))
        diff_img_area.append(np.abs(st_np - img_area[0].cpu().numpy()))

        # --- UFLDv2-R18 ---
        res_cv = cv2.resize(rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)[-TRAIN_H:, :, :]
        x_u_cv = torch.from_numpy(res_cv).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
        x_u_gpu = F.interpolate(full_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :]
        u_bilin_px.append(float((x_u_cv - x_u_gpu).abs().mean().item()))

        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred_u_cv = ufld_net((x_u_cv - mean_t) / std_t)
            pred_u_gpu = ufld_net((x_u_gpu - mean_t) / std_t)
        sc_u_np, _ = extract_uncertainty_and_tokens(pred_u_cv)
        det_u_np = np.array([float(sc_u_np[k][0]) for k in DETECTOR_STAT_KEYS], dtype=np.float32)
        det_u_cv, _ = extract_detector_stats_and_tokens_tensor(pred_u_cv, return_tokens=False)
        det_u_gpu, _ = extract_detector_stats_and_tokens_tensor(pred_u_gpu, return_tokens=False)
        diff_u_det_wrapper.append(np.abs(det_u_np - det_u_cv[0].cpu().numpy()))
        u_bilin_det.append(np.abs(det_u_cv[0].cpu().numpy() - det_u_gpu[0].cpu().numpy()))

        f_u_ref = torch.cat([det_u_cv, st_np_t], dim=1)
        f_u_same = torch.cat([det_u_cv, img_same], dim=1)
        f_u_area = torch.cat([det_u_cv, img_area], dim=1)
        f_u_full_gpu = torch.cat([det_u_gpu, img_area], dim=1)

        ru_ref = float(torch.sigmoid(u_lr((f_u_ref - u_mu) / u_sc)).item())
        ru_same = float(torch.sigmoid(u_lr((f_u_same - u_mu) / u_sc)).item())
        ru_area = float(torch.sigmoid(u_lr((f_u_area - u_mu) / u_sc)).item())
        ru_full_gpu = float(torch.sigmoid(u_lr((f_u_full_gpu - u_mu) / u_sc)).item())
        diff_u_lr_same.append(abs(ru_ref - ru_same))
        diff_u_lr_area.append(abs(ru_ref - ru_area))
        u_bilin_risk.append(abs(ru_ref - ru_full_gpu))
        u_bilin_dec_agree.append(int((-ru_ref > u_lam) == (-ru_full_gpu > u_lam)))

        rm_u_ref = float(torch.sigmoid(u_mlp((f_u_ref - u_mu) / u_sc)).item())
        rm_u_same = float(torch.sigmoid(u_mlp((f_u_same - u_mu) / u_sc)).item())
        diff_u_mlp_same.append(abs(rm_u_ref - rm_u_same))

        # --- SegLane-R34 ---
        crop_s_cv = cv2.resize(rgb[SEG_CROP_Y_TOP:, :, :], (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        x_s_cv = torch.from_numpy(crop_s_cv).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda()
        x_s_gpu = F.interpolate(full_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False)
        s_bilin_px.append(float((x_s_cv - x_s_gpu).abs().mean().item()))

        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred_s_cv = seg_net((x_s_cv - mean_t) / std_t)
            pred_s_gpu = seg_net((x_s_gpu - mean_t) / std_t)
        det_s_cv, _ = extract_seglane_uncertainty_tensor(pred_s_cv)
        det_s_gpu, _ = extract_seglane_uncertainty_tensor(pred_s_gpu)
        s_bilin_det.append(np.abs(det_s_cv[0].cpu().numpy() - det_s_gpu[0].cpu().numpy()))

        f_s_ref = torch.cat([det_s_cv, st_np_t], dim=1)
        f_s_same = torch.cat([det_s_cv, img_same], dim=1)
        f_s_area = torch.cat([det_s_cv, img_area], dim=1)
        f_s_full_gpu = torch.cat([det_s_gpu, img_area], dim=1)

        rs_ref = float(torch.sigmoid(s_lr((f_s_ref - s_mu) / s_sc)).item())
        rs_same = float(torch.sigmoid(s_lr((f_s_same - s_mu) / s_sc)).item())
        rs_area = float(torch.sigmoid(s_lr((f_s_area - s_mu) / s_sc)).item())
        rs_full_gpu = float(torch.sigmoid(s_lr((f_s_full_gpu - s_mu) / s_sc)).item())
        diff_s_lr_same.append(abs(rs_ref - rs_same))
        diff_s_lr_area.append(abs(rs_ref - rs_area))
        s_bilin_risk.append(abs(rs_ref - rs_full_gpu))
        s_bilin_dec_agree.append(int((-rs_ref > s_lam) == (-rs_full_gpu > s_lam)))

        rm_s_ref = float(torch.sigmoid(s_mlp((f_s_ref - s_mu) / s_sc)).item())
        rm_s_same = float(torch.sigmoid(s_mlp((f_s_same - s_mu) / s_sc)).item())
        diff_s_mlp_same.append(abs(rm_s_ref - rm_s_same))

    arr_img_same = np.asarray(diff_img_same)
    arr_img_area = np.asarray(diff_img_area)
    arr_u_bdet = np.asarray(u_bilin_det)
    arr_s_bdet = np.asarray(s_bilin_det)

    return {
        "n_frames_tested": len(rels),
        "detector_14_parity_note": (
            "Both offline evaluation and online GPU inference call the exact same PyTorch tensor function "
            "(`extract_detector_stats_and_tokens_tensor` for UFLDv2; `extract_seglane_uncertainty_tensor` for SegLane), "
            "so 0.0 is a shared-implementation wrapper consistency check rather than an independent CPU/GPU re-implementation."
        ),
        "ufldv2_detector_14_wrapper_max_abs_diff": float(np.max(diff_u_det_wrapper)),
        "image_9_independent_numpy_vs_gpu_matched_410x148_max_abs_diff": float(arr_img_same.max()),
        "image_9_full_gpu_area_vs_cv2_inter_area_max_abs_diff": float(arr_img_area.max()),
        "image_9_full_gpu_area_vs_cv2_inter_area_mean_abs_diff": float(arr_img_area.mean()),
        "logreg_risk_matched_410x148_max_abs_diff": {
            "ufldv2": float(np.max(diff_u_lr_same)),
            "seglane": float(np.max(diff_s_lr_same)),
        },
        "logreg_risk_gpu_area_only_max_mean_diff": {
            "ufldv2_max": float(np.max(diff_u_lr_area)),
            "ufldv2_mean": float(np.mean(diff_u_lr_area)),
            "seglane_max": float(np.max(diff_s_lr_area)),
            "seglane_mean": float(np.mean(diff_s_lr_area)),
        },
        "mlp_seeded_risk_matched_410x148_max_abs_diff": {
            "ufldv2": float(np.max(diff_u_mlp_same)),
            "seglane": float(np.max(diff_s_mlp_same)),
        },
        "gpu_bilinear_plus_area_vs_offline_cv2_e2e_audit": {
            "ufldv2": {
                "input_tensor_mean_abs_diff": round(float(np.mean(u_bilin_px)), 6),
                "det14_mean_abs_diff": round(float(arr_u_bdet.mean()), 6),
                "det14_max_abs_diff": round(float(arr_u_bdet.max()), 6),
                "logreg_risk_mean_abs_diff": round(float(np.mean(u_bilin_risk)), 6),
                "logreg_risk_max_abs_diff": round(float(np.max(u_bilin_risk)), 6),
                "crc05_decision_agreement_rate": round(float(np.mean(u_bilin_dec_agree)), 4),
            },
            "seglane": {
                "input_tensor_mean_abs_diff": round(float(np.mean(s_bilin_px)), 6),
                "det14_mean_abs_diff": round(float(arr_s_bdet.mean()), 6),
                "det14_max_abs_diff": round(float(arr_s_bdet.max()), 6),
                "logreg_risk_mean_abs_diff": round(float(np.mean(s_bilin_risk)), 6),
                "logreg_risk_max_abs_diff": round(float(np.max(s_bilin_risk)), 6),
                "crc05_decision_agreement_rate": round(float(np.mean(s_bilin_dec_agree)), 4),
            },
        },
    }


def run_unified_latency_vram_benchmark(
    ufld_net: nn.Module,
    seg_net: nn.Module,
    culane_root: Path,
    art_dir: Path,
    n_warmup: int = 30,
    n_iters: int = 200,
) -> Dict[str, object]:
    sample_rel = _select_diverse_frames(culane_root, n_frames=1)[0]
    img_bgr = cv2.imread(str(culane_root / sample_rel))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    small_rgb = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)

    full_h = int(TRAIN_H / CROP_RATIO)  # 533
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()

    u_lr, u_mu, u_sc, u_lam = _load_logreg_gpu(art_dir / "ufldv2_strict_oof_logreg.pt")
    u_mlp, _, _, u_lam_mlp = _load_mlp_gpu(art_dir / "ufldv2_strict_oof_mlp_s42.pt")
    s_lr, s_mu, s_sc, s_lam = _load_logreg_gpu(art_dir / "seglane_r34_logreg.pt")
    s_mlp, _, _, s_lam_mlp = _load_mlp_gpu(art_dir / "seglane_r34_mlp_s42.pt")

    deepsets = DeepSetsLaneMonitor(row_feat_dim=8, global_feat_dim=23, hidden_dim=64).cuda().eval()
    row_rope = AnchorSetRowRoPEMonitor(row_feat_dim=8, global_feat_dim=23).cuda().eval()

    params = {
        "oof_logreg": int(sum(p.numel() for p in u_lr.parameters())),
        "oof_mlp_23": int(sum(p.numel() for p in u_mlp.parameters())),
        "oof_deepsets": int(sum(p.numel() for p in deepsets.parameters())),
        "oof_row_rope": int(sum(p.numel() for p in row_rope.parameters())),
        "ufldv2_res18": int(sum(p.numel() for p in ufld_net.parameters())),
        "seglane_r34": int(sum(p.numel() for p in seg_net.parameters())),
    }

    # Pre-built inputs
    u_crop_np = cv2.resize(img_rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)[-TRAIN_H:, :, :]
    x_u_crop_gpu = (torch.from_numpy(u_crop_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t

    s_crop_np = cv2.resize(img_rgb[SEG_CROP_Y_TOP:, :, :], (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
    x_s_crop_gpu = (torch.from_numpy(s_crop_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t

    full_rgb_gpu = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda()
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

    # --- UFLDv2-R18 pipelines ---
    def u_base():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return ufld_net(x_u_crop_gpu)

    def u_gpu_res_lr():
        x_f = full_rgb_gpu.float().div_(255.0)
        x_in = (F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = ufld_net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk = torch.sigmoid(u_lr((torch.cat([det_t, img_t], dim=1) - u_mu) / u_sc))
        return (-risk > u_lam)

    def u_sensor_crc_lr():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = ufld_net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(u_lr((torch.cat([det_t, img_t], dim=1) - u_mu) / u_sc)).item())
        return (-risk_val) > u_lam

    def u_sensor_poly_crc_lr():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = ufld_net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(u_lr((torch.cat([det_t, img_t], dim=1) - u_mu) / u_sc)).item())
        lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(), pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(), pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W, img_h=CULANE_H,
        )
        return (-risk_val) > u_lam, len(lanes)

    def u_sensor_poly_crc_mlp():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = ufld_net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(u_mlp((torch.cat([det_t, img_t], dim=1) - u_mu) / u_sc)).item())
        lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(), pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(), pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W, img_h=CULANE_H,
        )
        return (-risk_val) > u_lam_mlp, len(lanes)

    def u_hybrid_cpu_poly_crc_lr():
        sm = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st = compute_image_stats_np(sm)
        img_vec = torch.tensor([[st[k] for k in IMAGE_STAT_KEYS]], dtype=torch.float32, device="cuda")
        crop_np = cv2.resize(img_rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)[-TRAIN_H:, :, :]
        x_in = (torch.from_numpy(crop_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = ufld_net(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        risk_val = float(torch.sigmoid(u_lr((torch.cat([det_t, img_vec], dim=1) - u_mu) / u_sc)).item())
        lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(), pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(), pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W, img_h=CULANE_H,
        )
        return (-risk_val) > u_lam, len(lanes)

    # --- SegLane-R34 pipelines (EXACT SAME BOUNDARIES & n_iters=200!) ---
    def s_base():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return seg_net(x_s_crop_gpu)

    def s_gpu_res_lr():
        x_f = full_rgb_gpu.float().div_(255.0)
        x_in = (F.interpolate(x_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = seg_net(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk = torch.sigmoid(s_lr((torch.cat([det_t, img_t], dim=1) - s_mu) / s_sc))
        return (-risk > s_lam)

    def s_sensor_crc_lr():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = seg_net(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(s_lr((torch.cat([det_t, img_t], dim=1) - s_mu) / s_sc)).item())
        return (-risk_val) > s_lam

    def s_sensor_poly_crc_lr():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = seg_net(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(s_lr((torch.cat([det_t, img_t], dim=1) - s_mu) / s_sc)).item())
        lanes = decode_seglane_single(
            pred["seg_logits"][0].float().cpu(),
            pred["exist_logits"][0].float().cpu(),
            img_w=CULANE_W,
            img_h=CULANE_H,
        )
        return (-risk_val) > s_lam, len(lanes)

    def s_sensor_poly_crc_mlp():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = seg_net(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        risk_val = float(torch.sigmoid(s_mlp((torch.cat([det_t, img_t], dim=1) - s_mu) / s_sc)).item())
        lanes = decode_seglane_single(
            pred["seg_logits"][0].float().cpu(),
            pred["exist_logits"][0].float().cpu(),
            img_w=CULANE_W,
            img_h=CULANE_H,
        )
        return (-risk_val) > s_lam_mlp, len(lanes)

    def s_hybrid_cpu_poly_crc_lr():
        sm = cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA)
        st = compute_image_stats_np(sm)
        img_vec = torch.tensor([[st[k] for k in IMAGE_STAT_KEYS]], dtype=torch.float32, device="cuda")
        crop_np = cv2.resize(img_rgb[SEG_CROP_Y_TOP:, :, :], (SEG_IN_W, SEG_IN_H), interpolation=cv2.INTER_LINEAR)
        x_in = (torch.from_numpy(crop_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = seg_net(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        risk_val = float(torch.sigmoid(s_lr((torch.cat([det_t, img_vec], dim=1) - s_mu) / s_sc)).item())
        lanes = decode_seglane_single(
            pred["seg_logits"][0].float().cpu(),
            pred["exist_logits"][0].float().cpu(),
            img_w=CULANE_W,
            img_h=CULANE_H,
        )
        return (-risk_val) > s_lam, len(lanes)

    # Measure isolated VRAM cleanly per model by clearing peak stats (note both nets are resident, so also measure standalone VRAM below!)
    bench = {
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "n_warmup": n_warmup,
        "n_iters": n_iters,
        "sample_frame": sample_rel,
        "checkpoints": {
            "ufldv2_detector": "experiments/phase_b_ufldv2_full_s42/model_final.pth",
            "ufldv2_logreg": "experiments/stage2_artifacts/ufldv2_strict_oof_logreg.pt",
            "ufldv2_mlp_seeded": "experiments/stage2_artifacts/ufldv2_strict_oof_mlp_s42.pt",
            "seglane_detector": "experiments/stage2_seglane_r34_full_s42/model_final.pth",
            "seglane_logreg": "experiments/stage2_artifacts/seglane_r34_logreg.pt",
            "seglane_mlp_seeded": "experiments/stage2_artifacts/seglane_r34_mlp_s42.pt",
        },
        "params": params,
        "monitor_forward_only": {
            "oof_logreg": _bench_gpu(lambda: u_lr(dummy_x23)),
            "oof_mlp_23": _bench_gpu(lambda: u_mlp(dummy_x23)),
            "oof_deepsets": _bench_gpu(lambda: deepsets(dummy_tok, dummy_x23)),
            "oof_row_rope": _bench_gpu(lambda: row_rope(dummy_tok, dummy_x23)),
        },
        "ufldv2_r18": {
            "base_fp16_gpu_only": _bench_gpu(u_base),
            "e2e_gpu_resident_logreg": _bench_gpu(u_gpu_res_lr),
            "e2e_sensor_h2d_to_crc_logreg": _bench_gpu(u_sensor_crc_lr),
            "e2e_sensor_h2d_to_polyline_plus_crc_logreg": _bench_gpu(u_sensor_poly_crc_lr),
            "e2e_sensor_h2d_to_polyline_plus_crc_mlp": _bench_gpu(u_sensor_poly_crc_mlp),
            "e2e_hybrid_cpu_410x148_polyline_plus_crc_logreg": _bench_gpu(u_hybrid_cpu_poly_crc_lr),
        },
        "seglane_r34": {
            "base_fp16_gpu_only": _bench_gpu(s_base),
            "e2e_gpu_resident_logreg": _bench_gpu(s_gpu_res_lr),
            "e2e_sensor_h2d_to_crc_logreg": _bench_gpu(s_sensor_crc_lr),
            "e2e_sensor_h2d_to_polyline_plus_crc_logreg": _bench_gpu(s_sensor_poly_crc_lr),
            "e2e_sensor_h2d_to_polyline_plus_crc_mlp": _bench_gpu(s_sensor_poly_crc_mlp),
            "e2e_hybrid_cpu_410x148_polyline_plus_crc_logreg": _bench_gpu(s_hybrid_cpu_poly_crc_lr),
        },
        "cpu_image_stats": {
            "deployed_resize_plus_410x148": _bench_cpu(lambda: compute_image_stats_np(cv2.resize(img_rgb, (410, 148), interpolation=cv2.INTER_AREA))),
            "stats_410x148_only": _bench_cpu(lambda: compute_image_stats_np(small_rgb)),
            "unoptimized_native_1640x590": _bench_cpu(lambda: compute_image_stats_np(img_rgb)),
        },
    }
    return bench


def _measure_standalone_peak_vram(culane_root: Path, art_dir: Path) -> Dict[str, float]:
    """Measure true standalone peak VRAM per architecture when only that detector + LogReg is on GPU."""
    sample_rel = _select_diverse_frames(culane_root, n_frames=1)[0]
    img_rgb = cv2.cvtColor(cv2.imread(str(culane_root / sample_rel)), cv2.COLOR_BGR2RGB)
    full_h = int(TRAIN_H / CROP_RATIO)
    mean_t = IMAGENET_MEAN.cuda()
    std_t = IMAGENET_STD.cuda()

    res = {}
    # UFLDv2 standalone
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net_u = build_ufldv2_res18(PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth", device="cuda")
    u_lr, u_mu, u_sc, u_lam = _load_logreg_gpu(art_dir / "ufldv2_strict_oof_logreg.pt")
    with torch.no_grad():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f, size=(full_h, TRAIN_W), mode="bilinear", align_corners=False)[:, :, -TRAIN_H:, :] - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net_u(x_in)
        det_t, _ = extract_detector_stats_and_tokens_tensor(pred, return_tokens=False)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        _ = torch.sigmoid(u_lr((torch.cat([det_t, img_t], dim=1) - u_mu) / u_sc)).item()
        torch.cuda.synchronize()
    res["ufldv2_standalone_e2e_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
    del net_u, u_lr, u_mu, u_sc, pred, det_t, img_t, x_f, x_in
    torch.cuda.empty_cache()

    # SegLane standalone
    torch.cuda.reset_peak_memory_stats()
    net_s = build_seglane_res34(PROJECT_ROOT / "experiments/stage2_seglane_r34_full_s42/model_final.pth", device="cuda")
    s_lr, s_mu, s_sc, s_lam = _load_logreg_gpu(art_dir / "seglane_r34_logreg.pt")
    with torch.no_grad():
        x_f = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255.0)
        x_in = (F.interpolate(x_f[:, :, SEG_CROP_Y_TOP:, :], size=(SEG_IN_H, SEG_IN_W), mode="bilinear", align_corners=False) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net_s(x_in)
        det_t, _ = extract_seglane_uncertainty_tensor(pred)
        img_t = compute_image_stats_tensor(x_f, target_hw=(148, 410))
        _ = torch.sigmoid(s_lr((torch.cat([det_t, img_t], dim=1) - s_mu) / s_sc)).item()
        torch.cuda.synchronize()
    res["seglane_standalone_e2e_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
    del net_s, s_lr, s_mu, s_sc, pred, det_t, img_t, x_f, x_in
    torch.cuda.empty_cache()
    return res


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    art_dir = PROJECT_ROOT / "experiments/stage2_artifacts"

    print("[B5] Measuring standalone per-architecture peak VRAM...", flush=True)
    vram_standalone = _measure_standalone_peak_vram(culane_root, art_dir)
    print(json.dumps(vram_standalone, indent=2), flush=True)

    ufld_net = build_ufldv2_res18(PROJECT_ROOT / "experiments/phase_b_ufldv2_full_s42/model_final.pth", device="cuda")
    seg_net = build_seglane_res34(PROJECT_ROOT / "experiments/stage2_seglane_r34_full_s42/model_final.pth", device="cuda")

    print("\n[B5] Running 120-frame complete parity & GPU-bilinear vs cv2 audit...", flush=True)
    parity = run_complete_parity_audit(ufld_net, seg_net, culane_root, art_dir)
    print(json.dumps(parity, indent=2), flush=True)

    print("\n[B5] Running unified-boundary 200-iter RTX 4060 latency benchmark...", flush=True)
    bench = run_unified_latency_vram_benchmark(ufld_net, seg_net, culane_root, art_dir, n_warmup=30, n_iters=200)
    bench["standalone_peak_vram_mb"] = vram_standalone
    print(json.dumps(bench, indent=2), flush=True)

    out = {"feature_parity": parity, "latency_vram_fps": bench}
    out_path = PROJECT_ROOT / "data/stage2_latency_and_parity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()

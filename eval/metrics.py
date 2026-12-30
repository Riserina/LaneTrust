"""
LaneTrust Locked Evaluation Metrics & Statistical Harness (`eval/metrics.py`).

Implements `eval/PROTOCOL.md` verbatim:
  - LineIoU + Hungarian optimal matching
  - Operational 3-mode frame failure definition (miss/zero-lane, near-field lateral violation, critical FP)
  - Separate handling of no-GT / crossroad frames (never silently safe)
  - Failure AUROC/AUPR, AURC/E-AURC, Selective F1@coverage, Failure ECE/Brier
  - Video-level One-Sided Conformal Risk Control (safety score c = -s, non-increasing loss)
  - Video-level Mondrian Conformal Corridor over matched ego-lane points ONLY (no +inf on misses)
  - Video-level cluster bootstrap 95% CIs & paired difference tests
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Native CULane coordinates
CULANE_W = 1640.0
CULANE_H = 590.0
DEFAULT_Y_SAMPLES = np.arange(260.0, 590.0, 10.0, dtype=np.float64)
DEFAULT_NEAR_Y_SAMPLES = np.arange(400.0, 590.0, 10.0, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Lane Geometry, Interpolation & LineIoU Matching
# ---------------------------------------------------------------------------

def interpolate_lane_x(
    lane_pts: np.ndarray,
    y_samples: np.ndarray = DEFAULT_Y_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate lane x-coordinates at fixed y_samples (no extrapolation)."""
    x_out = np.full(len(y_samples), np.nan, dtype=np.float64)
    valid = np.zeros(len(y_samples), dtype=bool)
    if lane_pts is None or len(lane_pts) < 2:
        return x_out, valid

    pts = np.asarray(lane_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) lane points, got shape {pts.shape}")

    # Sort ascending by y and deduplicate identical y values by mean x
    order = np.argsort(pts[:, 1])
    pts = pts[order]
    ys_unique, inv = np.unique(pts[:, 1], return_inverse=True)
    if len(ys_unique) < 2:
        return x_out, valid
    xs_unique = np.zeros_like(ys_unique)
    counts = np.zeros_like(ys_unique)
    np.add.at(xs_unique, inv, pts[:, 0])
    np.add.at(counts, inv, 1.0)
    xs_unique /= counts

    in_range = (y_samples >= ys_unique[0]) & (y_samples <= ys_unique[-1])
    if np.any(in_range):
        x_out[in_range] = np.interp(y_samples[in_range], ys_unique, xs_unique)
        valid[in_range] = True
    return x_out, valid


def compute_line_iou(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    y_samples: np.ndarray = DEFAULT_Y_SAMPLES,
    half_width: float = 15.0,
) -> float:
    """
    Angle-aware LaneIoU (CLRerNet WACV 2024 convention) in native pixel coordinates.
    Scales horizontal strip half-width by sqrt(1 + (dx/dy)^2) to match perpendicular
    30 px lane width on slanted outer/ego lanes.
    """
    px, pv = interpolate_lane_x(pred_pts, y_samples)
    gx, gv = interpolate_lane_x(gt_pts, y_samples)

    both = pv & gv
    only_p = pv & (~gv)
    only_g = (~pv) & gv

    def _local_hw(xs: np.ndarray, vis: np.ndarray) -> np.ndarray:
        hw = np.full(len(y_samples), half_width, dtype=np.float64)
        idx_v = np.where(vis)[0]
        if len(idx_v) >= 2:
            dx = np.gradient(xs[idx_v], y_samples[idx_v])
            hw[idx_v] = half_width * np.sqrt(1.0 + dx * dx)
        return hw

    hwp = _local_hw(px, pv)
    hwg = _local_hw(gx, gv)

    inter = 0.0
    union = 0.0
    if np.any(both):
        hw_b = 0.5 * (hwp[both] + hwg[both])
        p_l, p_r = px[both] - hw_b, px[both] + hw_b
        g_l, g_r = gx[both] - hw_b, gx[both] + hw_b
        ovr = np.maximum(0.0, np.minimum(p_r, g_r) - np.maximum(p_l, g_l))
        uni = np.maximum(p_r, g_r) - np.minimum(p_l, g_l)
        inter += float(np.sum(ovr))
        union += float(np.sum(uni))

    union += float(np.sum(2.0 * hwp[only_p])) + float(np.sum(2.0 * hwg[only_g]))
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_mask_iou_matrix(
    pred_lanes: Sequence[np.ndarray],
    gt_lanes: Sequence[np.ndarray],
    img_w: int = int(CULANE_W),
    img_h: int = int(CULANE_H),
    thickness: int = 30,
    scale: float = 0.5,
) -> np.ndarray:
    """
    Official CULane binary-mask IoU (30 px perpendicular polyline dilation).
    Default scale=0.5 (820x295, thickness=15) matches native 1640x590 to <0.002 IoU at 4x speed.
    """
    w_s = int(round(img_w * scale))
    h_s = int(round(img_h * scale))
    th_s = max(1, int(round(thickness * scale)))

    p_masks = []
    for p in pred_lanes:
        m = np.zeros((h_s, w_s), dtype=np.uint8)
        if p is not None and len(p) >= 2:
            pts = np.round(np.asarray(p, dtype=np.float64) * scale).astype(np.int32)
            cv2.polylines(m, [pts], False, 1, thickness=th_s)
        p_masks.append(m)

    g_masks = []
    for g in gt_lanes:
        m = np.zeros((h_s, w_s), dtype=np.uint8)
        if g is not None and len(g) >= 2:
            pts = np.round(np.asarray(g, dtype=np.float64) * scale).astype(np.int32)
            cv2.polylines(m, [pts], False, 1, thickness=th_s)
        g_masks.append(m)

    mat = np.zeros((len(pred_lanes), len(gt_lanes)), dtype=np.float64)
    for i, m1 in enumerate(p_masks):
        for j, m2 in enumerate(g_masks):
            inter = int(np.count_nonzero(m1 & m2))
            if inter > 0:
                union = int(np.count_nonzero(m1 | m2))
                mat[i, j] = inter / union
    return mat


def match_lanes_hungarian(
    pred_lanes: Sequence[np.ndarray],
    gt_lanes: Sequence[np.ndarray],
    y_samples: np.ndarray = DEFAULT_Y_SAMPLES,
    half_width: float = 15.0,
    iou_thresh: float = 0.5,
    match_mode: str = "mask_iou",
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Optimal one-to-one matching via Hungarian algorithm (`mask_iou` primary or `lane_iou` sensitivity)."""
    n_p = len(pred_lanes)
    n_g = len(gt_lanes)
    if n_p == 0 or n_g == 0:
        return [], list(range(n_p)), list(range(n_g))

    if match_mode == "mask_iou":
        iou_mat = compute_mask_iou_matrix(pred_lanes, gt_lanes)
    elif match_mode == "lane_iou":
        iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
        for i, p in enumerate(pred_lanes):
            for j, g in enumerate(gt_lanes):
                iou_mat[i, j] = compute_line_iou(p, g, y_samples=y_samples, half_width=half_width)
    else:
        raise ValueError(f"Unknown match_mode: {match_mode}")

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matched: List[Tuple[int, int, float]] = []
    matched_p = set()
    matched_g = set()
    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_thresh:
            matched.append((int(r), int(c), float(iou_mat[r, c])))
            matched_p.add(int(r))
            matched_g.add(int(c))

    unmatched_p = [i for i in range(n_p) if i not in matched_p]
    unmatched_g = [j for j in range(n_g) if j not in matched_g]
    return matched, unmatched_p, unmatched_g


# ---------------------------------------------------------------------------
# 2. Ego-Lane Identification & Operational Frame Failure Endpoint
# ---------------------------------------------------------------------------

def _bottom_anchor_x(lane_pts: np.ndarray, ref_y: float = 530.0) -> Optional[float]:
    pts = np.asarray(lane_pts, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return None
    order = np.argsort(pts[:, 1])
    pts = pts[order]
    # Use linear extrapolation from bottom-most segment if ref_y exceeds max y
    if pts[0, 1] <= ref_y <= pts[-1, 1]:
        return float(np.interp(ref_y, pts[:, 1], pts[:, 0]))
    p1, p2 = pts[-2], pts[-1]
    dy = p2[1] - p1[1]
    if abs(dy) < 1e-6:
        return float(p2[0])
    return float(p2[0] + (p2[0] - p1[0]) * (ref_y - p2[1]) / dy)


def identify_ego_gt_indices(
    gt_lanes: Sequence[np.ndarray],
    exist_flags: Optional[Sequence[int]] = None,
    img_w: float = CULANE_W,
    ref_y: float = 590.0,
    margin: float = 0.25,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Return (ego_left_gt_idx, ego_right_gt_idx) indexing into `gt_lanes`.
    If 4-slot `exist_flags` [e0, e1, e2, e3] is given (available for 100% of
    CULane train+val via train_gt.txt / val_gt.txt) and matches `len(gt_lanes)`,
    map slots 1 (ego-left) and 2 (ego-right) directly (100% exact).
    Otherwise (external sets without 4-slot flags), use the calibrated geometric
    bottom-anchor rule at ref_y=590 with margin=0.25 (97.69% agreement on CULane).
    """
    if exist_flags is not None and len(exist_flags) == 4:
        present_slots = [s for s, flag in enumerate(exist_flags) if int(flag) == 1]
        if len(present_slots) == len(gt_lanes):
            slot_to_idx = {slot: idx for idx, slot in enumerate(present_slots)}
            return slot_to_idx.get(1, None), slot_to_idx.get(2, None)

    x_c = img_w / 2.0
    lo_x = -margin * img_w
    hi_x = (1.0 + margin) * img_w
    left_best = (None, -np.inf)
    right_best = (None, np.inf)
    for idx, lane in enumerate(gt_lanes):
        bx = _bottom_anchor_x(lane, ref_y=ref_y)
        if bx is None:
            continue
        if lo_x <= bx < x_c:
            if bx > left_best[1]:
                left_best = (idx, bx)
        elif x_c <= bx <= hi_x:
            if bx < right_best[1]:
                right_best = (idx, bx)
    return left_best[0], right_best[0]


@dataclass
class FrameFailureResult:
    has_gt_ego: bool
    y_miss: int
    y_lat: int
    y_fp: int
    y_fail: int
    crossroad_fp: int
    matched_ego_max_norm_err: float  # NaN when no matched ego lane in near-field
    tp: int
    fp: int
    fn: int


def evaluate_frame_failure(
    pred_lanes: Sequence[np.ndarray],
    gt_lanes: Sequence[np.ndarray],
    exist_flags: Optional[Sequence[int]] = None,
    median_lane_width_by_row: Optional[np.ndarray] = None,
    y_samples: np.ndarray = DEFAULT_Y_SAMPLES,
    near_y_samples: np.ndarray = DEFAULT_NEAR_Y_SAMPLES,
    half_width: float = 15.0,
    iou_thresh: float = 0.5,
    delta_lat: float = 0.15,
    img_w: float = CULANE_W,
    fp_min_rows: int = 3,
) -> FrameFailureResult:
    """Compute operational 3-mode frame failure and detection TP/FP/FN."""
    matched, unmatched_p, unmatched_g = match_lanes_hungarian(
        pred_lanes, gt_lanes, y_samples=y_samples, half_width=half_width, iou_thresh=iou_thresh
    )
    tp, fp, fn = len(matched), len(unmatched_p), len(unmatched_g)
    ego_l, ego_r = identify_ego_gt_indices(gt_lanes, exist_flags=exist_flags, img_w=img_w)
    ego_gt_indices = [i for i in (ego_l, ego_r) if i is not None]
    has_gt_ego = len(ego_gt_indices) > 0

    if not has_gt_ego:
        # Crossroad / no-GT-ego frame: excluded from y_miss, flagged separately
        crossroad_fp = int(len(pred_lanes) > 0)
        return FrameFailureResult(
            has_gt_ego=False,
            y_miss=0,
            y_lat=0,
            y_fp=crossroad_fp,
            y_fail=crossroad_fp,
            crossroad_fp=crossroad_fp,
            matched_ego_max_norm_err=float("nan"),
            tp=tp,
            fp=fp,
            fn=fn,
        )

    gt_to_pred = {g_idx: p_idx for p_idx, g_idx, _ in matched}

    # 1) Ego-lane miss / zero-lane
    y_miss = int(len(pred_lanes) == 0 or any(g not in gt_to_pred for g in ego_gt_indices))

    # Row-wise local ego lane width
    if median_lane_width_by_row is None:
        # Nominal perspective width fallback (calibrated strictly on D_train in Gate A)
        fallback_w = np.linspace(350.0, 950.0, len(near_y_samples), dtype=np.float64)
    else:
        fallback_w = np.asarray(median_lane_width_by_row, dtype=np.float64)

    lx, lv = (
        interpolate_lane_x(gt_lanes[ego_l], near_y_samples)
        if ego_l is not None
        else (np.full(len(near_y_samples), np.nan), np.zeros(len(near_y_samples), dtype=bool))
    )
    rx, rv = (
        interpolate_lane_x(gt_lanes[ego_r], near_y_samples)
        if ego_r is not None
        else (np.full(len(near_y_samples), np.nan), np.zeros(len(near_y_samples), dtype=bool))
    )

    local_w = fallback_w.copy()
    both_ego_valid = lv & rv & ((rx - lx) > 40.0)
    local_w[both_ego_valid] = rx[both_ego_valid] - lx[both_ego_valid]

    # 2) Near-field lateral violation on matched ego lanes
    max_norm_err = float("nan")
    errs = []
    for g_idx in ego_gt_indices:
        if g_idx not in gt_to_pred:
            continue
        p_idx = gt_to_pred[g_idx]
        gx, gv = interpolate_lane_x(gt_lanes[g_idx], near_y_samples)
        px, pv = interpolate_lane_x(pred_lanes[p_idx], near_y_samples)
        ok = gv & pv
        if np.any(ok):
            norm_e = np.abs(gx[ok] - px[ok]) / local_w[ok]
            errs.append(float(np.max(norm_e)))
    if errs:
        max_norm_err = float(max(errs))
    y_lat = int(np.isfinite(max_norm_err) and max_norm_err > delta_lat)

    # 3) Critical hallucination FP inside ego corridor
    corr_l = np.full(len(near_y_samples), 0.25 * img_w, dtype=np.float64)
    corr_r = np.full(len(near_y_samples), 0.75 * img_w, dtype=np.float64)
    corr_l[lv] = lx[lv] - 0.25 * local_w[lv]
    corr_r[rv] = rx[rv] + 0.25 * local_w[rv]

    y_fp = 0
    for p_idx in unmatched_p:
        px, pv = interpolate_lane_x(pred_lanes[p_idx], near_y_samples)
        inside = pv & (px >= corr_l) & (px <= corr_r)
        # Check >= fp_min_rows consecutive rows
        run = 0
        for flag in inside:
            run = run + 1 if flag else 0
            if run >= fp_min_rows:
                y_fp = 1
                break
        if y_fp:
            break

    y_fail = int(y_miss or y_lat or y_fp)
    return FrameFailureResult(
        has_gt_ego=True,
        y_miss=y_miss,
        y_lat=y_lat,
        y_fp=y_fp,
        y_fail=y_fail,
        crossroad_fp=0,
        matched_ego_max_norm_err=max_norm_err,
        tp=tp,
        fp=fp,
        fn=fn,
    )


# ---------------------------------------------------------------------------
# 3. Failure Detection & Selective Risk Metrics
# ---------------------------------------------------------------------------

def compute_auroc_aupr(y_true: np.ndarray, risk_scores: np.ndarray) -> Tuple[float, float]:
    """Exact AUROC & step-wise Average Precision (AUPR) without external dependencies."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(risk_scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")

    # Sort descending by score; handle ties via average rank for AUROC
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Distinct threshold indices (end of each tie block)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct, len(s_sorted) - 1]

    tps = np.cumsum(y_sorted)[thresh_idx].astype(np.float64)
    fps = (1.0 + thresh_idx) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    aupr = float(np.sum((rec - rec_prev) * prec))
    return auroc, aupr


def compute_aurc_eaurc(y_fail: np.ndarray, risk_scores: np.ndarray) -> Tuple[float, float]:
    """
    Area Under the Risk-Coverage curve (AURC) and Excess AURC (E-AURC).
    Lower risk_score = safer (accepted first).
    """
    y = np.asarray(y_fail, dtype=np.float64)
    s = np.asarray(risk_scores, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan"), float("nan")

    # Sort ascending by risk score (safest first)
    order = np.argsort(s, kind="mergesort")
    y_sorted = y[order]
    cum_err = np.cumsum(y_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ranks
    aurc = float(np.mean(risks))

    # Optimal AURC (oracle ordering: all 0s before 1s)
    r = float(np.mean(y))
    if r == 0.0:
        opt_aurc = 0.0
    else:
        opt_order = np.sort(y)
        opt_aurc = float(np.mean(np.cumsum(opt_order) / ranks))
    return aurc, aurc - opt_aurc


def compute_selective_metrics(
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    tp_arr: np.ndarray,
    fp_arr: np.ndarray,
    fn_arr: np.ndarray,
    coverages: Sequence[float] = (0.80, 0.90),
) -> Dict[str, float]:
    """Selective F1 and selective failure risk at strictly matched coverages."""
    y = np.asarray(y_fail, dtype=np.float64)
    s = np.asarray(risk_scores, dtype=np.float64)
    tp = np.asarray(tp_arr, dtype=np.float64)
    fp = np.asarray(fp_arr, dtype=np.float64)
    fn = np.asarray(fn_arr, dtype=np.float64)
    n = len(y)
    order = np.argsort(s, kind="mergesort")

    out: Dict[str, float] = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        tp_s, fp_s, fn_s = float(np.sum(tp[idx])), float(np.sum(fp[idx])), float(np.sum(fn[idx]))
        denom = 2.0 * tp_s + fp_s + fn_s
        sel_f1 = (2.0 * tp_s / denom) if denom > 0 else 0.0
        sel_risk = float(np.mean(y[idx]))
        tag = int(round(cov * 100))
        out[f"sel_f1@{tag}"] = sel_f1
        out[f"sel_risk@{tag}"] = sel_risk
    return out


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """Expected Calibration Error (equal-width bins) & Brier score."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece), brier


# ---------------------------------------------------------------------------
# 4. Video-Level One-Sided CRC & Mondrian Corridor Calibration
# ---------------------------------------------------------------------------

def fit_one_sided_crc(
    video_ids: Sequence[str],
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    alpha: float = 0.05,
    B: float = 1.0,
) -> Dict[str, float]:
    """
    Right-continuous (càdlàg) One-Sided Conformal Risk Control on exchangeable clip units.
    Safety score c(X) = -s(X); accept iff c(X) > lambda (strict inequality).
    Bounded loss L_i(lambda) = Y_i^fail * 1{c_i > lambda} is non-increasing and right-continuous
    in lambda, strictly satisfying Theorem 1 of Angelopoulos et al. (ICLR 2024).
    Controls expected clip-weighted accepted-failure mass E[L_V(lambda_hat)] <= alpha.
    """
    vids = np.asarray(video_ids)
    y = np.asarray(y_fail, dtype=np.float64)
    c = -np.asarray(risk_scores, dtype=np.float64)  # higher c = safer

    unique_vids, inv = np.unique(vids, return_inverse=True)
    n = len(unique_vids)
    if n == 0:
        raise ValueError("Empty calibration set")

    alpha_min = B / (n + 1.0)
    # Because L_v(lam) is right-continuous and piecewise constant on [c_(k), c_(k+1)),
    # the infimum over R is attained in {-inf} U unique(c) (or +inf if alpha < alpha_min).
    cand_lams = np.r_[-np.inf, np.sort(np.unique(c)), np.inf]

    vid_sizes = np.bincount(inv).astype(np.float64)

    # Binary search on cand_lams (L_v(lam) is monotonically non-increasing in lam)
    lo, hi = 0, len(cand_lams) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        lam = float(cand_lams[mid])
        frame_loss = y * (c > lam)
        vid_loss = np.bincount(inv, weights=frame_loss, minlength=n) / vid_sizes
        r_hat = float(np.mean(vid_loss))
        upper = (n / (n + 1.0)) * r_hat + B / (n + 1.0)
        if upper <= alpha:
            hi = mid
        else:
            lo = mid + 1

    lam_hat = float(cand_lams[lo])
    frame_loss = y * (c > lam_hat)
    emp_cal_loss = float(np.mean(np.bincount(inv, weights=frame_loss, minlength=n) / vid_sizes))

    return {
        "lam_hat": lam_hat,
        "alpha": float(alpha),
        "n_cal_videos": int(n),
        "alpha_min": float(alpha_min),
        "cal_video_loss": float(emp_cal_loss),
    }


def eval_one_sided_crc(
    video_ids: Sequence[str],
    y_fail: np.ndarray,
    risk_scores: np.ndarray,
    lam_hat: float,
) -> Dict[str, float]:
    """Evaluate clip-weighted & frame-weighted accepted-failure mass, acceptance rate & cond. risk (strict c > lam)."""
    vids = np.asarray(video_ids)
    y = np.asarray(y_fail, dtype=np.float64)
    c = -np.asarray(risk_scores, dtype=np.float64)
    accepted = (c > lam_hat).astype(np.float64)
    frame_loss = y * accepted

    unique_vids, inv = np.unique(vids, return_inverse=True)
    n = len(unique_vids)
    vid_sizes = np.bincount(inv).astype(np.float64)
    vid_loss = np.bincount(inv, weights=frame_loss, minlength=n) / vid_sizes
    vid_acc = np.bincount(inv, weights=accepted, minlength=n) / vid_sizes
    vid_n_acc = np.bincount(inv, weights=accepted, minlength=n)

    n_acc = float(np.sum(accepted))
    cond_risk = float(np.sum(frame_loss) / n_acc) if n_acc > 0 else float("nan")
    return {
        "video_accepted_failure_mass": float(np.mean(vid_loss)),
        "frame_accepted_failure_mass": float(np.mean(frame_loss)),
        "video_acceptance_rate": float(np.mean(vid_acc)),
        "frame_acceptance_rate": float(np.mean(accepted)),
        "empirical_conditional_selective_risk": cond_risk,
        "n_eval_videos": int(n),
        "n_videos_with_ge1_accepted": int(np.sum(vid_n_acc >= 1.0)),
        "n_videos_all_abstained": int(np.sum(vid_n_acc == 0.0)),
    }


def fit_video_mondrian_corridor(
    video_ids: Sequence[str],
    video_groups: Sequence[int],
    frame_matched_norm_residuals: np.ndarray,
    alpha: float = 0.05,
    min_group_n: int = 19,
) -> Dict[int, Dict[str, float]]:
    """
    Video-level Mondrian CP quantiles over MATCHED ego-lane residuals ONLY.
    Frames/videos with NaN residual (no matched ego lane) are EXCLUDED from R_v
    and reported separately under miss/abstention rate — NEVER set to +infinity.
    """
    vids = np.asarray(video_ids)
    grps = np.asarray(video_groups, dtype=np.int64)
    res = np.asarray(frame_matched_norm_residuals, dtype=np.float64)

    # Aggregate R_v = max matched normalized residual per video
    vid_r: Dict[str, float] = {}
    vid_g: Dict[str, int] = {}
    for v, g, r in zip(vids, grps, res):
        if np.isfinite(r):
            if v not in vid_r or r > vid_r[v]:
                vid_r[v] = float(r)
            vid_g[v] = int(g)

    by_group: Dict[int, List[float]] = {}
    for v, rv in vid_r.items():
        by_group.setdefault(vid_g[v], []).append(rv)

    quantiles: Dict[int, Dict[str, float]] = {}
    for g, vals in sorted(by_group.items()):
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        n_g = len(arr)
        k = int(np.ceil((n_g + 1) * (1.0 - alpha)))
        q_hat = float(arr[min(k - 1, n_g - 1)]) if k <= n_g else float("inf")
        quantiles[g] = {
            "q_hat": q_hat,
            "n_cal_videos": int(n_g),
            "meets_min_n": bool(n_g >= min_group_n),
        }
    return quantiles


# ---------------------------------------------------------------------------
# 5. Video-Level Cluster Bootstrap 95% CIs
# ---------------------------------------------------------------------------

def video_cluster_bootstrap_ci(
    video_ids: Sequence[str],
    metric_fn: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric video-level cluster bootstrap percentile CI."""
    vids = np.asarray(video_ids)
    arrs = [np.asarray(a) for a in arrays]
    point = float(metric_fn(*arrs))

    # Map each unique video to its frame indices
    unique_vids = np.unique(vids)
    vid_to_idx = [np.where(vids == v)[0] for v in unique_vids]
    n_v = len(unique_vids)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_v, size=n_v)
        idx = np.concatenate([vid_to_idx[c] for c in chosen])
        boots[b] = float(metric_fn(*(a[idx] for a in arrs)))

    valid_b = boots[np.isfinite(boots)]
    tail = (1.0 - ci) / 2.0
    lo = float(np.quantile(valid_b, tail)) if len(valid_b) > 0 else float("nan")
    hi = float(np.quantile(valid_b, 1.0 - tail)) if len(valid_b) > 0 else float("nan")
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "n_videos": int(n_v),
        "n_boot_valid": int(len(valid_b)),
    }


def paired_video_bootstrap_diff_ci(
    video_ids: Sequence[str],
    metric_fn: Callable[..., float],
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired video-cluster bootstrap CI for metric(A) - metric(B)."""
    def _diff(y: np.ndarray, sa: np.ndarray, sb: np.ndarray) -> float:
        return float(metric_fn(y, sa)) - float(metric_fn(y, sb))

    return video_cluster_bootstrap_ci(
        video_ids, _diff, y_true, scores_a, scores_b, n_boot=n_boot, ci=ci, seed=seed
    )

"""Unit self-tests for `eval/metrics.py` verifying mathematical invariants."""

import numpy as np

from metrics import (
    compute_auroc_aupr,
    compute_aurc_eaurc,
    compute_line_iou,
    eval_one_sided_crc,
    evaluate_frame_failure,
    fit_one_sided_crc,
    fit_video_mondrian_corridor,
    video_cluster_bootstrap_ci,
)


def _make_lane(x_top: float, x_bot: float, y_top: float = 280.0, y_bot: float = 580.0) -> np.ndarray:
    ys = np.linspace(y_top, y_bot, 20)
    xs = np.linspace(x_top, x_bot, 20)
    return np.stack([xs, ys], axis=1)


def test_line_iou_and_failure_modes() -> None:
    gt_l = _make_lane(700, 450)
    gt_r = _make_lane(940, 1190)

    # Identical prediction -> IoU 1.0, zero failure
    assert abs(compute_line_iou(gt_l, gt_l) - 1.0) < 1e-6
    res_ok = evaluate_frame_failure([gt_l, gt_r], [gt_l, gt_r], exist_flags=[0, 1, 1, 0])
    assert res_ok.has_gt_ego and res_ok.y_fail == 0 and res_ok.tp == 2

    # Missing ego-right -> y_miss = 1
    res_miss = evaluate_frame_failure([gt_l], [gt_l, gt_r], exist_flags=[0, 1, 1, 0])
    assert res_miss.y_miss == 1 and res_miss.y_fail == 1

    # Crossroad (no GT ego) with hallucinated lane -> excluded from y_miss, flagged crossroad_fp
    res_cross = evaluate_frame_failure([gt_l], [], exist_flags=[0, 0, 0, 0])
    assert (not res_cross.has_gt_ego) and res_cross.y_miss == 0 and res_cross.crossroad_fp == 1


def test_one_sided_crc_monotonicity_and_bound() -> None:
    rng = np.random.default_rng(0)
    # 100 videos, 10 frames each; risk_score positively correlates with failure
    n_vids = 100
    vids = np.repeat([f"v{i:03d}" for i in range(n_vids)], 10)
    risk = rng.uniform(0.0, 1.0, size=n_vids * 10)
    y_fail = (risk + rng.normal(0.0, 0.15, size=n_vids * 10) > 0.7).astype(int)

    fit = fit_one_sided_crc(vids[:500], y_fail[:500], risk[:500], alpha=0.05)
    ev = eval_one_sided_crc(vids[500:], y_fail[500:], risk[500:], fit["lam_hat"])
    assert fit["n_cal_videos"] == 50
    assert 0.0 <= ev["video_accepted_failure_mass"] <= 0.15
    assert ev["frame_acceptance_rate"] > 0.3


def test_mondrian_corridor_excludes_misses() -> None:
    vids = ["v0", "v0", "v1", "v2"] + [f"v{i}" for i in range(3, 25)]
    grps = [0] * len(vids)
    # v1 has NaN (no matched ego lane) — must be excluded, NOT +inf
    res = [0.05, 0.10, np.nan, 0.08] + list(np.linspace(0.01, 0.20, 22))
    q = fit_video_mondrian_corridor(vids, grps, np.asarray(res), alpha=0.05, min_group_n=19)
    assert q[0]["n_cal_videos"] == 24  # 25 unique videos minus v1
    assert np.isfinite(q[0]["q_hat"])
    assert q[0]["meets_min_n"] is True


def test_ranking_and_bootstrap() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    auroc, aupr = compute_auroc_aupr(y, s)
    assert abs(auroc - 1.0) < 1e-6 and abs(aupr - 1.0) < 1e-6
    aurc, eaurc = compute_aurc_eaurc(y, s)
    assert abs(eaurc) < 1e-6

    vids = np.array(["v0", "v0", "v1", "v1", "v2", "v2"])
    ci = video_cluster_bootstrap_ci(vids, lambda yy, ss: compute_auroc_aupr(yy, ss)[1], y, s, n_boot=200)
    assert abs(ci["point"] - 1.0) < 1e-6


if __name__ == "__main__":
    test_line_iou_and_failure_modes()
    test_one_sided_crc_monotonicity_and_bound()
    test_mondrian_corridor_excludes_misses()
    test_ranking_and_bootstrap()
    print("ALL EVAL METRICS SELF-TESTS PASSED.")

"""
Read-Only Sensitivity Audit of External Ego-Lane Geometric Rule (B1 — Option A)
(`experiments/audit_ego_rule_sensitivity.py`).

Compares the locked code rule in `eval/metrics.py::identify_ego_gt_indices`
  - Code rule: closest bottom-anchor x at y_ref=590 on each side of W/2 within [-0.25W, 1.25W]
  - Literal center-band rule: closest bottom-anchor x at y_ref=590 on each side of W/2 within [0.25W, 0.75W] (W/2 +/- 0.25W)

Audits:
  1. VIL-100 test (2,000 frames, 20 videos) using ACTUAL per-image resolutions (474x960, 720x1280, 1080x1920, etc.)
     across all three preprocessing modes (`anisotropic_direct_resize`, `aspect_preserving_bottom_crop`,
     `aspect_preserving_letterbox`).
  2. CULane `test` (34,680 frames) and stratified `culane_c_stratified800.txt` (800 frames).
  3. CULane `train+val` (98,555 frames) exact agreement against ground-truth 4-slot `exist_flags`.

Does NOT modify `eval/metrics.py` or any split files.
Saves output to `data/stage1_ego_rule_sensitivity.json`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import CULANE_H, CULANE_W, _bottom_anchor_x, identify_ego_gt_indices
from experiments.gate_a_eval_ufldv2 import load_culane_gt_lanes, load_exist_flag_map


def identify_ego_literal_center_band(
    gt_lanes: Sequence[np.ndarray],
    img_w: float = CULANE_W,
    ref_y: float = 590.0,
    half_band: float = 0.25,
) -> Tuple[Optional[int], Optional[int]]:
    """Literal W/2 +/- 0.25W center band rule: [0.25W, 0.75W]."""
    x_c = img_w / 2.0
    lo_x = x_c - half_band * img_w
    hi_x = x_c + half_band * img_w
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


def map_vil100_gt_only(
    orig_w: int,
    orig_h: int,
    gt_lanes_raw: List[np.ndarray],
    mode: str,
) -> List[np.ndarray]:
    """Exact geometric mapping matching `_preprocess_vil100_frame_and_gt` using true per-image dimensions."""
    target_ar = CULANE_W / float(CULANE_H)
    if mode == "anisotropic_direct_resize":
        sx, sy = CULANE_W / float(orig_w), CULANE_H / float(orig_h)
        return [np.stack([pts[:, 0] * sx, pts[:, 1] * sy], axis=1) for pts in gt_lanes_raw]

    if mode == "aspect_preserving_bottom_crop":
        crop_h = int(round(orig_w / target_ar))
        y0 = max(0, orig_h - crop_h)
        sx = CULANE_W / float(orig_w)
        sy = CULANE_H / float(orig_h - y0)
        gt_out = []
        for pts in gt_lanes_raw:
            xs = pts[:, 0] * sx
            ys = (pts[:, 1] - y0) * sy
            keep = ys >= 0.0
            if int(np.sum(keep)) >= 2:
                gt_out.append(np.stack([xs[keep], ys[keep]], axis=1))
        return gt_out

    if mode == "aspect_preserving_letterbox":
        scale = min(CULANE_W / float(orig_w), CULANE_H / float(orig_h))
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        x_pad = (CULANE_W - new_w) // 2
        y_pad = (CULANE_H - new_h) // 2
        return [np.stack([pts[:, 0] * scale + x_pad, pts[:, 1] * scale + y_pad], axis=1) for pts in gt_lanes_raw]

    raise ValueError(f"Unknown mode: {mode}")


def audit_vil100(vil_root: Path) -> Dict[str, object]:
    test_lines = [
        ln.strip().lstrip("/")
        for ln in (vil_root / "data/test.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    res_counter: Counter[str] = Counter()
    items = []
    for rel in test_lines:
        img_path = vil_root / rel
        sub = rel.replace("JPEGImages/", "")
        json_path = vil_root / "Json" / (sub + ".json")
        if not img_path.exists() or not json_path.exists():
            continue
        jdata = json.loads(json_path.read_text(encoding="utf-8"))
        # Read actual image dimensions from image file (never assume 1920x1080)
        bgr = cv2.imread(str(img_path))
        orig_h, orig_w = bgr.shape[:2]
        res_counter[f"{orig_h}x{orig_w}"] += 1
        gt_raw = []
        for lane_obj in jdata.get("annotations", {}).get("lane", []):
            pts = np.asarray(lane_obj.get("points", []), dtype=np.float64)
            if pts.ndim == 2 and len(pts) >= 2:
                gt_raw.append(pts)
        items.append((orig_w, orig_h, gt_raw))

    modes = ["anisotropic_direct_resize", "aspect_preserving_bottom_crop", "aspect_preserving_letterbox"]
    mode_results = {}
    for mode in modes:
        n_any_gt = 0
        code_has_ego = 0
        lit_has_ego = 0
        exact_pair_match = 0
        both_has_ego = 0
        code_only_has_ego = 0
        code_both_sides = 0
        lit_both_sides = 0
        for orig_w, orig_h, gt_raw in items:
            gt_m = map_vil100_gt_only(orig_w, orig_h, gt_raw, mode)
            if len(gt_m) == 0:
                continue
            n_any_gt += 1
            c_pair = identify_ego_gt_indices(gt_m, exist_flags=None, img_w=CULANE_W)
            l_pair = identify_ego_literal_center_band(gt_m, img_w=CULANE_W)
            c_has = (c_pair[0] is not None) or (c_pair[1] is not None)
            l_has = (l_pair[0] is not None) or (l_pair[1] is not None)
            if c_has:
                code_has_ego += 1
            if l_has:
                lit_has_ego += 1
            if c_has and l_has:
                both_has_ego += 1
            if c_has and not l_has:
                code_only_has_ego += 1
            if c_pair == l_pair:
                exact_pair_match += 1
            if c_pair[0] is not None and c_pair[1] is not None:
                code_both_sides += 1
            if l_pair[0] is not None and l_pair[1] is not None:
                lit_both_sides += 1

        mode_results[mode] = {
            "n_gt_bearing_frames": n_any_gt,
            "code_rule_has_ego_count": code_has_ego,
            "code_rule_has_ego_rate": round(code_has_ego / max(1, n_any_gt), 4),
            "code_rule_both_ego_sides_rate": round(code_both_sides / max(1, n_any_gt), 4),
            "literal_center_band_has_ego_count": lit_has_ego,
            "literal_center_band_has_ego_rate": round(lit_has_ego / max(1, n_any_gt), 4),
            "literal_center_band_both_ego_sides_rate": round(lit_both_sides / max(1, n_any_gt), 4),
            "exact_ego_pair_agreement_rate": round(exact_pair_match / max(1, n_any_gt), 4),
            "frames_code_has_ego_but_literal_none": code_only_has_ego,
        }

    return {
        "n_total_frames": len(items),
        "actual_resolution_histogram_HxW": dict(sorted(res_counter.items())),
        "modes": mode_results,
    }


def audit_culane_list(culane_root: Path, rel_paths: List[str], flag_map: Optional[Dict[str, List[int]]] = None) -> Dict[str, object]:
    n_total = len(rel_paths)
    n_any_gt = 0
    code_has_ego = 0
    lit_has_ego = 0
    exact_pair_agree_code_vs_lit = 0
    has_ego_agree_code_vs_lit = 0

    code_exact_vs_slot = 0
    lit_exact_vs_slot = 0
    code_has_vs_slot = 0
    lit_has_vs_slot = 0
    n_slot_checked = 0

    for rel in rel_paths:
        gt = load_culane_gt_lanes(culane_root / (rel[:-4] + ".lines.txt"))
        if len(gt) > 0:
            n_any_gt += 1
        c_pair = identify_ego_gt_indices(gt, exist_flags=None, img_w=CULANE_W)
        l_pair = identify_ego_literal_center_band(gt, img_w=CULANE_W)
        c_has = (c_pair[0] is not None) or (c_pair[1] is not None)
        l_has = (l_pair[0] is not None) or (l_pair[1] is not None)
        if c_has:
            code_has_ego += 1
        if l_has:
            lit_has_ego += 1
        if c_pair == l_pair:
            exact_pair_agree_code_vs_lit += 1
        if c_has == l_has:
            has_ego_agree_code_vs_lit += 1

        if flag_map is not None and rel in flag_map:
            ef = flag_map[rel]
            s_pair = identify_ego_gt_indices(gt, exist_flags=ef, img_w=CULANE_W)
            s_has = (s_pair[0] is not None) or (s_pair[1] is not None)
            n_slot_checked += 1
            if c_pair == s_pair:
                code_exact_vs_slot += 1
            if l_pair == s_pair:
                lit_exact_vs_slot += 1
            if c_has == s_has:
                code_has_vs_slot += 1
            if l_has == s_has:
                lit_has_vs_slot += 1

    res: Dict[str, object] = {
        "n_total_frames": n_total,
        "n_gt_bearing_frames": n_any_gt,
        "code_rule_has_ego_count": code_has_ego,
        "code_rule_has_ego_rate_all": round(code_has_ego / max(1, n_total), 4),
        "code_rule_has_ego_rate_among_gt": round(code_has_ego / max(1, n_any_gt), 4),
        "literal_center_band_has_ego_count": lit_has_ego,
        "literal_center_band_has_ego_rate_all": round(lit_has_ego / max(1, n_total), 4),
        "literal_center_band_has_ego_rate_among_gt": round(lit_has_ego / max(1, n_any_gt), 4),
        "has_ego_agreement_code_vs_literal": round(has_ego_agree_code_vs_lit / max(1, n_total), 4),
        "exact_pair_agreement_code_vs_literal": round(exact_pair_agree_code_vs_lit / max(1, n_total), 4),
        "delta_has_ego_frames_code_minus_literal": code_has_ego - lit_has_ego,
    }
    if n_slot_checked > 0:
        res["slot_gt_validation"] = {
            "n_slot_frames": n_slot_checked,
            "code_rule_exact_pair_agreement": round(code_exact_vs_slot / n_slot_checked, 4),
            "literal_center_band_exact_pair_agreement": round(lit_exact_vs_slot / n_slot_checked, 4),
            "code_rule_has_ego_agreement": round(code_has_vs_slot / n_slot_checked, 4),
            "literal_center_band_has_ego_agreement": round(lit_has_vs_slot / n_slot_checked, 4),
        }
    return res


def main() -> None:
    culane_root = PROJECT_ROOT / "datasets/CULane"
    vil_root = PROJECT_ROOT / "datasets/VIL100"

    print("[B1 Audit] Auditing VIL-100 across 3 modes with actual per-image resolutions...", flush=True)
    vil_res = audit_vil100(vil_root)

    print("[B1 Audit] Auditing CULane test (34,680 frames)...", flush=True)
    test_rels = [
        ln.strip().split()[0].lstrip("/")
        for ln in (culane_root / "list/test.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    culane_test_res = audit_culane_list(culane_root, test_rels, flag_map=None)

    print("[B1 Audit] Auditing CULane-C stratified 800 manifest...", flush=True)
    cc_rels = [
        ln.strip().lstrip("/")
        for ln in (PROJECT_ROOT / "eval/splits/culane_c_stratified800.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    culane_c_res = audit_culane_list(culane_root, cc_rels, flag_map=None)

    print("[B1 Audit] Auditing CULane train+val (98,555 frames) against exact 4-slot exist_flags...", flush=True)
    flag_map = load_exist_flag_map(culane_root)
    tv_rels = list(flag_map.keys())
    culane_tv_res = audit_culane_list(culane_root, tv_rels, flag_map=flag_map)

    out = {
        "rule_definitions": {
            "locked_code_rule": "eval/metrics.py::identify_ego_gt_indices: closest lane left of W/2 in [-0.25W, W/2) and closest lane right of W/2 in [W/2, 1.25W] at y_ref=590",
            "literal_center_band_rule": "W/2 +/- 0.25W = [0.25W, 0.75W] at y_ref=590",
            "option_selected": "Option A (retain locked eval/metrics.py rule; fix manuscript prose, remove vacuous VIL-100 100% validation claim, report sensitivity)",
        },
        "vil100_test": vil_res,
        "culane_test": culane_test_res,
        "culane_c_stratified800": culane_c_res,
        "culane_train_val_vs_4slot": culane_tv_res,
    }
    out_path = PROJECT_ROOT / "data/stage1_ego_rule_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

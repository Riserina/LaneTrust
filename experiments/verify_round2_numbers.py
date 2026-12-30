"""
Automated numeric traceability & submission-hygiene verifier for the
2026-12-29 LaneTrust Independent Round 2 & Round 3 revisions.

Upgraded per Round-3 audit (R3-01) to perform TABLE-SCOPED, CELL-BY-CELL
verification of Table 7 (every row, every cell, both lambda_hat values, and
all-frame footnote counts/percentages), as well as table-scoped checks for
Tables 2, 3A, 3B, 4a-d, 5, 6a-b, and prose/PDF/BibTeX invariants.

Saves full audit report to data/round2_verification.json and exits 1 if any
numeric mismatch or hygiene violation is found.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAPER = ROOT / "paper"
LIT = ROOT / "literature"


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_table2_csv(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"]
            m = row["method"]
            out.setdefault(sp, {})[m] = {
                k: float(v) if v not in ("", "nan", "None") else float("nan")
                for k, v in row.items()
                if k not in ("split", "method")
            }
    return out


def fmt(val: float, dec: int = 4) -> str:
    q = Decimal("1") if dec == 0 else Decimal("0." + "0" * (dec - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def fmt_variants(val: float, dec: int = 3) -> List[str]:
    q = Decimal("1") if dec == 0 else Decimal("0." + "0" * (dec - 1) + "1")
    s_up = str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))
    s_ev = f"{val:.{dec}f}"
    out = []
    for s in (s_up, s_ev):
        if s not in out:
            out.append(s)
        if s.startswith("0.") and s[1:] not in out:
            out.append(s[1:])
        if s.startswith("-0.") and ("-" + s[2:]) not in out:
            out.append("-" + s[2:])
    return out


def fmt_int_tex(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def round_half_up(val: float, dec: int = 1, scale_pct: bool = False) -> str:
    d = Decimal(str(val)) * (Decimal("100") if scale_pct else Decimal("1"))
    q = Decimal("1") if dec == 0 else Decimal("0." + "0" * (dec - 1) + "1")
    return str(d.quantize(q, rounding=ROUND_HALF_UP))


def extract_table_block(tex: str, label: str) -> str:
    # Match the table* environment containing \label{<label>}
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.S):
        if f"\\label{{{label}}}" in m.group(0):
            return m.group(0)
    raise ValueError(f"Could not locate table with \\label{{{label}}}")


def main() -> int:
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    hl_lines = [l.strip() for l in (PAPER / "highlights.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    log_text = (PAPER / "main.log").read_text(encoding="utf-8", errors="replace")

    tab2_tex = extract_table_block(tex, "tab:main_bench")
    tab3_tex = extract_table_block(tex, "tab:crc_corridor")
    tab4_tex = extract_table_block(tex, "tab:ablations")
    tab5_tex = extract_table_block(tex, "tab:latency")
    tab6_tex = extract_table_block(tex, "tab:external")
    tab7_tex = extract_table_block(tex, "tab:three_state")
    tab8_tex = extract_table_block(tex, "tab:prev_sens")
    tab9_tex = extract_table_block(tex, "tab:official_transfer")

    u = load_json(DATA / "stage2_logreg_ufldv2_benchmark.json")
    s = load_json(DATA / "stage2_logreg_seglane_benchmark.json")
    u_t2 = load_table2_csv(DATA / "stage2_logreg_ufldv2_table2.csv")
    s_t2 = load_table2_csv(DATA / "stage2_logreg_seglane_table2.csv")
    pc = load_json(DATA / "stage2_logreg_per_category_cis.json")
    ext = load_json(DATA / "stage2_logreg_external_stress.json")
    miou = load_json(DATA / "stage2_logreg_mask_iou_sensitivity.json")
    lat = load_json(DATA / "stage2_latency_and_parity.json")
    ego = load_json(DATA / "stage1_ego_rule_sensitivity.json")
    oof_a = load_json(DATA / "stage2_strict_oof_audit.json")
    prev_sens = load_json(DATA / "stage3_prevalence_sensitivity.json")
    off_tr = load_json(DATA / "stage3_official_pretrained_transfer.json")
    bib = load_json(LIT / "verified_metadata.json")

    checks: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []

    def check_in(scope_text: str, group: str, name: str, expected_substrs: List[str], source: str, raw_val: Any = None):
        found = any(sub in scope_text for sub in expected_substrs)
        rec = {
            "group": group,
            "name": name,
            "expected_any": expected_substrs,
            "raw_val": raw_val,
            "source": source,
            "ok": found,
        }
        checks.append(rec)
        if not found:
            mismatches.append(rec)

    def check_bool(group: str, name: str, ok: bool, detail: Any, source: str):
        rec = {"group": group, "name": name, "ok": bool(ok), "detail": detail, "source": source}
        checks.append(rec)
        if not ok:
            mismatches.append(rec)

    # ------------------------------------------------------------------
    # 1. B1 Ego-rule sensitivity (prose)
    # ------------------------------------------------------------------
    sv = ego["culane_train_val_vs_4slot"]["slot_gt_validation"]
    check_in(tex, "B1_ego", "train_val_code_exact_pair", [f"{sv['code_rule_exact_pair_agreement']*100:.2f}\\%"], "stage1_ego_rule_sensitivity.json", sv["code_rule_exact_pair_agreement"])
    check_in(tex, "B1_ego", "train_val_code_has_ego", [f"{sv['code_rule_has_ego_agreement']*100:.2f}\\%"], "stage1_ego_rule_sensitivity.json", sv["code_rule_has_ego_agreement"])
    check_in(tex, "B1_ego", "train_val_literal_exact_pair", [f"{sv['literal_center_band_exact_pair_agreement']*100:.2f}\\%"], "stage1_ego_rule_sensitivity.json", sv["literal_center_band_exact_pair_agreement"])
    check_in(tex, "B1_ego", "train_val_literal_has_ego", [f"{sv['literal_center_band_has_ego_agreement']*100:.2f}\\%"], "stage1_ego_rule_sensitivity.json", sv["literal_center_band_has_ego_agreement"])
    for mode_k, lbl in [
        ("anisotropic_direct_resize", "vil_aniso_literal"),
        ("aspect_preserving_bottom_crop", "vil_botcrop_literal"),
        ("aspect_preserving_letterbox", "vil_letterbox_literal"),
    ]:
        r = ego["vil100_test"]["modes"][mode_k]["literal_center_band_has_ego_rate"]
        check_in(tex, "B1_ego", lbl, [f"{r*100:.2f}\\%"], "stage1_ego_rule_sensitivity.json", r)

    # ------------------------------------------------------------------
    # 2. P2-21 D_select head selection (select_cal + select_val)
    # ------------------------------------------------------------------
    for arch_name, d in [("ufldv2", u), ("seglane", s)]:
        sel_tbl = d["d_select_head_selection_p2_21"]["select_cal_val"]
        for head in ["oof_logreg", "oof_deepsets", "oof_output_img_mlp", "oof_anchor_set_row_rope"]:
            v = sel_tbl[head]["aupr_mean"]
            check_in(tex, "P2_21_dselect", f"{arch_name}_{head}_sel_aupr", [fmt(v, 4)], f"stage2_logreg_{arch_name}_benchmark.json", v)

    # ------------------------------------------------------------------
    # 3. Table 2 (table-scoped: all 40 rows x 6 metrics)
    # ------------------------------------------------------------------
    for arch_name, d, t2 in [("ufldv2", u, u_t2), ("seglane", s, s_t2)]:
        for split in ["test_in", "test"]:
            tbl = t2[split]
            for m_key in [
                "vanilla_risk", "temp_scaling", "ego_energy_mean", "ego_h_loc_mean",
                "mahalanobis_ood", "oof_logreg", "oof_deepsets", "oof_output_img_mlp", "oof_anchor_set_row_rope"
            ]:
                row = tbl[m_key]
                for metric in ["aupr", "auroc", "e_aurc"]:
                    mv = row[f"{metric}_mean"]
                    sv_ = row[f"{metric}_std_ddof1"]
                    check_in(tab2_tex, "Table2", f"{arch_name}_{split}_{m_key}_{metric}", [f"{mv:.4f}\\pm{sv_:.4f}"], f"stage2_logreg_{arch_name}_table2.csv", {"mean": mv, "std": sv_})
                mv = row["sel_f1@80_mean"]
                sv_ = row["sel_f1@80_std_ddof1"]
                check_in(tab2_tex, "Table2", f"{arch_name}_{split}_{m_key}_self1_80", [f"{mv:.2f}\\pm{sv_:.2f}"], f"stage2_logreg_{arch_name}_table2.csv", {"mean": mv, "std": sv_})
                for metric in ["ece", "brier"]:
                    mv = row[f"{metric}_mean"]
                    sv_ = row[f"{metric}_std_ddof1"]
                    if not math.isnan(mv):
                        check_in(tab2_tex, "Table2", f"{arch_name}_{split}_{m_key}_{metric}", [f"{mv:.4f}\\pm{sv_:.4f}"], f"stage2_logreg_{arch_name}_table2.csv", {"mean": mv, "std": sv_})
            de = d["deep_ensemble_3x_baseline"][split]
            check_in(tab2_tex, "Table2", f"{arch_name}_{split}_deep_ens_aupr", [f"{de['aupr_mean']:.4f}\\pm{de['aupr_std_ddof1']:.4f}"], f"stage2_logreg_{arch_name}_benchmark.json", de["aupr_mean"])
            check_in(tab2_tex, "Table2", f"{arch_name}_{split}_deep_ens_auroc", [f"{de['auroc_mean']:.4f}\\pm{de['auroc_std_ddof1']:.4f}"], f"stage2_logreg_{arch_name}_benchmark.json", de["auroc_mean"])
            check_in(tab2_tex, "Table2", f"{arch_name}_{split}_deep_ens_eaurc", [f"{de['e_aurc_mean']:.4f}"], f"stage2_logreg_{arch_name}_benchmark.json", de["e_aurc_mean"])

    # ------------------------------------------------------------------
    # 4. Table 3A & 3B (table-scoped)
    # ------------------------------------------------------------------
    for arch_name, d in [("ufldv2", u), ("seglane", s)]:
        c100 = d["crc_100_splits_strict_gt"]["methods"]
        for m_key in ["vanilla_risk", "oof_logreg", "oof_output_img_mlp", "oof_deepsets", "oof_anchor_set_row_rope"]:
            for a_str in ["alpha_0.05", "alpha_0.10", "alpha_0.15"]:
                cm = c100[m_key][a_str]["clip_mass_mean"]
                fm = c100[m_key][a_str]["frame_mass_mean"]
                em = c100[m_key][a_str]["exposure_mass_mean"]
                cr = c100[m_key][a_str]["cond_risk_mean"]
                sp = int(round(c100[m_key][a_str]["frac_splits_le_alpha"] * 100))
                check_in(tab3_tex, "Table3A", f"{arch_name}_{m_key}_{a_str}_clip", fmt_variants(cm, 3), f"stage2_logreg_{arch_name}_benchmark.json", cm)
                check_in(tab3_tex, "Table3A", f"{arch_name}_{m_key}_{a_str}_frame", fmt_variants(fm, 3), f"stage2_logreg_{arch_name}_benchmark.json", fm)
                check_in(tab3_tex, "Table3A", f"{arch_name}_{m_key}_{a_str}_exp", fmt_variants(em, 3), f"stage2_logreg_{arch_name}_benchmark.json", em)
                check_in(tab3_tex, "Table3A", f"{arch_name}_{m_key}_{a_str}_cond", fmt_variants(cr, 3), f"stage2_logreg_{arch_name}_benchmark.json", cr)
                check_in(tab3_tex, "Table3A", f"{arch_name}_{m_key}_{a_str}_splits", [str(sp)], f"stage2_logreg_{arch_name}_benchmark.json", sp)

        for cp_a in ["cp_alpha_0.05", "cp_alpha_0.10", "cp_alpha_0.15"]:
            cor = d["corridor_3seed_logreg"]["cp_levels"][cp_a]
            check_in(tab3_tex, "Table3B", f"{arch_name}_{cp_a}_q_crc", fmt_variants(cor["q_crc_accepted_mean"], 3), f"stage2_logreg_{arch_name}_benchmark.json", cor["q_crc_accepted_mean"])
            check_in(tab3_tex, "Table3B", f"{arch_name}_{cp_a}_q_unc", fmt_variants(cor["q_same_clips_uncond_mean"], 3), f"stage2_logreg_{arch_name}_benchmark.json", cor["q_same_clips_uncond_mean"])
            check_in(tab3_tex, "Table3B", f"{arch_name}_{cp_a}_joint", [round_half_up(cor["cov_crc_accepted_mean"], 1, True)], f"stage2_logreg_{arch_name}_benchmark.json", cor["cov_crc_accepted_mean"])
            check_in(tab3_tex, "Table3B", f"{arch_name}_{cp_a}_worst", [round_half_up(cor["worst_group_cov_mean"], 1, True)], f"stage2_logreg_{arch_name}_benchmark.json", cor["worst_group_cov_mean"])
        cor95 = d["corridor_3seed_logreg"]["cp_levels"]["cp_alpha_0.05"]
        check_in(tab3_tex, "Table3B", f"{arch_name}_corridor_shrink_95", [f"{cor95['shrink_pct_from_means']:.1f}\\%"], f"stage2_logreg_{arch_name}_benchmark.json", cor95["shrink_pct_from_means"])

    # ------------------------------------------------------------------
    # 5. Table 4a-d (table-scoped)
    # ------------------------------------------------------------------
    for arch_name, d in [("ufldv2", u), ("seglane", s)]:
        ms = d["matched_insample_vs_strict_oof_logreg"]
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_oof_aupr", fmt_variants(ms["strict_oof"]["test_in_aupr"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["strict_oof"]["test_in_aupr"])
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_ins_aupr", fmt_variants(ms["insample_matched"]["test_in_aupr"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["insample_matched"]["test_in_aupr"])
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_oof_ece", fmt_variants(ms["strict_oof"]["raw_ece"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["strict_oof"]["raw_ece"])
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_ins_ece", fmt_variants(ms["insample_matched"]["raw_ece"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["insample_matched"]["raw_ece"])
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_oof_raw_brier", fmt_variants(ms["strict_oof"]["raw_brier"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["strict_oof"]["raw_brier"])
        check_in(tab4_tex, "Table4a", f"{arch_name}_matched_oof_platt_brier", fmt_variants(ms["strict_oof"]["platt_brier"], 4), f"stage2_logreg_{arch_name}_benchmark.json", ms["strict_oof"]["platt_brier"])

    for tau in ["iou_0.3", "iou_0.5", "iou_0.7"]:
        r = miou["thresholds"][tau]
        check_in(tab4_tex, "Table4c", f"miou_{tau}_lr_aupr", fmt_variants(r["overall_logreg_auroc_aupr"][1], 3), "stage2_logreg_mask_iou_sensitivity.json", r["overall_logreg_auroc_aupr"][1])
        check_in(tab4_tex, "Table4c", f"miou_{tau}_silent_lr", fmt_variants(r["silent_lat_logreg_auroc_aupr"][1], 3), "stage2_logreg_mask_iou_sensitivity.json", r["silent_lat_logreg_auroc_aupr"][1])
        check_in(tab4_tex, "Table4c", f"miou_{tau}_silent_van", fmt_variants(r["silent_lat_vanilla_auroc_aupr"][1], 3), "stage2_logreg_mask_iou_sensitivity.json", r["silent_lat_vanilla_auroc_aupr"][1])

    for beta in ["beta_1.0", "beta_0.5", "beta_0.3", "beta_0.2"]:
        r = u["full_frame_causal_ema_logreg"]["d_test_in_s42"][beta]
        check_in(tab4_tex, "Table4d", f"ema_{beta}_clip_mass", fmt_variants(r["clip_mass"], 4), "stage2_logreg_ufldv2_benchmark.json", r["clip_mass"])
        check_in(tab4_tex, "Table4d", f"ema_{beta}_flip_all", [f"{r['chattering']['all_frames']['flip_rate']*100:.1f}"], "stage2_logreg_ufldv2_benchmark.json", r["chattering"]["all_frames"]["flip_rate"])
        pct_val = round_half_up(r["frame_acc"], 1, True)
        check_in(tab4_tex, "Table4d", f"ema_{beta}_fr_acc", [f"{pct_val}\\%"], "stage2_logreg_ufldv2_benchmark.json", r["frame_acc"])

    # ------------------------------------------------------------------
    # 6. Table 5 (B5 Unified RTX 4060 Latency & Parity, table-scoped)
    # ------------------------------------------------------------------
    lf = lat["latency_vram_fps"]
    for arch_k, lbl in [("ufldv2_r18", "ufldv2"), ("seglane_r34", "seglane")]:
        for cfg_k in [
            "base_fp16_gpu_only",
            "e2e_gpu_resident_logreg",
            "e2e_sensor_h2d_to_polyline_plus_crc_logreg",
            "e2e_sensor_h2d_to_polyline_plus_crc_mlp",
            "e2e_hybrid_cpu_410x148_polyline_plus_crc_logreg",
        ]:
            c = lf[arch_k][cfg_k]
            check_in(tab5_tex, "Table5_B5", f"{lbl}_{cfg_k}_mean", [f"{c['mean_ms']:.2f}"], "stage2_latency_and_parity.json", c["mean_ms"])
            check_in(tab5_tex, "Table5_B5", f"{lbl}_{cfg_k}_p95", [f"{c['p95_ms']:.2f}"], "stage2_latency_and_parity.json", c["p95_ms"])
            check_in(tab5_tex, "Table5_B5", f"{lbl}_{cfg_k}_p99", [f"{c['p99_ms']:.2f}"], "stage2_latency_and_parity.json", c["p99_ms"])
            check_in(tab5_tex, "Table5_B5", f"{lbl}_{cfg_k}_fps", [f"{c['measured_fps']:.1f}"], "stage2_latency_and_parity.json", c["measured_fps"])
    check_in(tab5_tex, "Table5_B5", "ufldv2_vram", [f"{lf['standalone_peak_vram_mb']['ufldv2_standalone_e2e_peak_vram_mb']:,.1f}".replace(",", "{,}")], "stage2_latency_and_parity.json", lf["standalone_peak_vram_mb"]["ufldv2_standalone_e2e_peak_vram_mb"])
    check_in(tab5_tex, "Table5_B5", "seglane_vram", [f"{lf['standalone_peak_vram_mb']['seglane_standalone_e2e_peak_vram_mb']:.1f}"], "stage2_latency_and_parity.json", lf["standalone_peak_vram_mb"]["seglane_standalone_e2e_peak_vram_mb"])
    check_in(tab5_tex, "Table5_B5", "logreg_head_fwd", [f"{lf['monitor_forward_only']['oof_logreg']['mean_ms']:.3f}"], "stage2_latency_and_parity.json", lf["monitor_forward_only"]["oof_logreg"]["mean_ms"])

    # ------------------------------------------------------------------
    # 7. Table 6 (External: per-category, CULane-C 3-seed, VIL-100 3-seed, table-scoped)
    # ------------------------------------------------------------------
    for cat in ["normal", "arrow", "crowd", "night", "curve", "shadow", "hlight", "noline"]:
        r = pc["ufldv2_r18"]["per_category_culane_test_s42"][cat]
        check_in(tab6_tex, "Table6a", f"cat_{cat}_n_ego", [f"{r['n_gt_ego_frames']}/{r['n_active_clips']}"], "stage2_logreg_per_category_cis.json", (r["n_gt_ego_frames"], r["n_active_clips"]))
        check_in(tab6_tex, "Table6a", f"cat_{cat}_yfail", [f"{round_half_up(r['y_fail_rate']*100, 1)}\\%"], "stage2_logreg_per_category_cis.json", r["y_fail_rate"])
        check_in(tab6_tex, "Table6a", f"cat_{cat}_auroc", fmt_variants(r["auroc"], 3), "stage2_logreg_per_category_cis.json", r["auroc"])
        check_in(tab6_tex, "Table6a", f"cat_{cat}_aupr", fmt_variants(r["aupr"], 3), "stage2_logreg_per_category_cis.json", r["aupr"])
        check_in(tab6_tex, "Table6a", f"cat_{cat}_clip_mass", fmt_variants(r["clip_mass"], 3), "stage2_logreg_per_category_cis.json", r["clip_mass"])

    gb = ext["culane_c_stratified800_3seed_logreg"]["global_bounds_logreg"]
    check_in(tab6_tex, "Table6b", "culane_c_max_mean_frame", [f"{gb['max_3seed_mean_frame_mass']:.4f}"], "stage2_logreg_external_stress.json", gb["max_3seed_mean_frame_mass"])
    check_in(tab6_tex, "Table6b", "culane_c_max_mean_clip", [f"{gb['max_3seed_mean_clip_mass']:.4f}"], "stage2_logreg_external_stress.json", gb["max_3seed_mean_clip_mass"])
    check_in(tab6_tex, "Table6b", "culane_c_max_seed_frame", [f"{gb['max_per_seed_frame_mass']:.4f}"], "stage2_logreg_external_stress.json", gb["max_per_seed_frame_mass"])
    check_in(tab6_tex, "Table6b", "culane_c_max_seed_clip", [f"{gb['max_per_seed_clip_mass']:.4f}"], "stage2_logreg_external_stress.json", gb["max_per_seed_clip_mass"])
    check_in(tab6_tex, "Table6b", "culane_c_max_upper_ci", [f"{gb['max_ci95_hi_clip_mass_3seed']:.4f}"], "stage2_logreg_external_stress.json", gb["max_ci95_hi_clip_mass_3seed"])

    for mode in ["anisotropic_direct_resize", "aspect_preserving_bottom_crop", "aspect_preserving_letterbox"]:
        vr = ext["vil100_3seed_logreg"]["modes"][mode]["summary_3seed"]
        check_in(tab6_tex, "Table6b", f"vil_{mode}_auroc", fmt_variants(vr["logreg_auroc_mean"], 3), "stage2_logreg_external_stress.json", vr["logreg_auroc_mean"])
        check_in(tab6_tex, "Table6b", f"vil_{mode}_f1", [f"{vr['f1_pct_mean']:.1f}"], "stage2_logreg_external_stress.json", vr["f1_pct_mean"])
        check_in(tab6_tex, "Table6b", f"vil_{mode}_yfail", [f"{vr['y_fail_rate_mean']*100:.1f}\\%"], "stage2_logreg_external_stress.json", vr["y_fail_rate_mean"])

    # ------------------------------------------------------------------
    # 8. Table 7 (FULL CELL-BY-CELL + LAMBDA + FOOTNOTE AUDIT, R3-01!)
    # ------------------------------------------------------------------
    # Split Table 7 body into UFLDv2 block and SegLane block so values cannot cross-match
    m_ufld = re.search(r"\\textbf\{UFLDv2-R18\}.*?(?=\\textbf\{SegLane-R34\})", tab7_tex, re.S)
    m_seg = re.search(r"\\textbf\{SegLane-R34\}.*?\\bottomrule", tab7_tex, re.S)
    m_fn7 = re.search(r"\\begin\{minipage\}.*?\\end\{minipage\}", tab7_tex, re.S)
    check_bool("Table7_3State", "table7_blocks_parsed", bool(m_ufld and m_seg and m_fn7), "regex split", "paper/main.tex")
    t7_blocks = {"ufldv2_r18": m_ufld.group(0) if m_ufld else "", "seglane_r34": m_seg.group(0) if m_seg else ""}
    t7_fn = m_fn7.group(0) if m_fn7 else ""

    for arch_key in ["ufldv2_r18", "seglane_r34"]:
        blk = t7_blocks[arch_key]
        lam = pc[arch_key]["lam_hat_alpha05"]
        check_in(blk, "Table7_3State", f"{arch_key}_lam_hat_alpha05", fmt_variants(lam, 3), "stage2_logreg_per_category_cis.json", lam)

        st_in = pc[arch_key]["three_state_s42"]["test_in"]
        st_te = pc[arch_key]["three_state_s42"]["test"]

        # D_test_in State 1 (Usable)
        check_in(blk, "Table7_3State", f"{arch_key}_testin_s1_row", [
            f"${fmt_int_tex(st_in['usable_total'])}$ & ${fmt_int_tex(st_in['usable_accepted'])}$ & ${fmt_int_tex(st_in['usable_false_disengage'])}$ & ${round_half_up(st_in['usable_accept_rate']*100, 1)}\\%$"
        ], "stage2_logreg_per_category_cis.json", st_in["usable_accepted"])
        # D_test_in State 2 (Hazardous)
        check_in(blk, "Table7_3State", f"{arch_key}_testin_s2_row", [
            f"${fmt_int_tex(st_in['hazard_total'])}$ & ${fmt_int_tex(st_in['hazard_accepted'])}$ & ${fmt_int_tex(st_in['hazard_caught'])}$ & ${round_half_up(st_in['hazard_catch_rate']*100, 1)}\\%$"
        ], "stage2_logreg_per_category_cis.json", st_in["hazard_caught"])
        # D_test_in State 3 (Benign No-GT)
        b_in = st_in["benign_nogt_all"]
        lane_red_in = (1.0 - b_in["accepted_fp_lanes"] / b_in["raw_fp_lanes"]) * 100.0
        check_in(blk, "Table7_3State", f"{arch_key}_testin_s3_row", [
            f"${fmt_int_tex(b_in['n_frames'])}$ & ${b_in['accepted']}$ & ${fmt_int_tex(b_in['abstained'])}$ & ${round_half_up(b_in['abstain_rate']*100, 1)}\\%$ abst. & ${b_in['raw_fp_frames']}$ & ${b_in['accepted_fp_frames']}$ ($-{round_half_up(lane_red_in, 1)}\\%$)"
        ], "stage2_logreg_per_category_cis.json", b_in)

        # CULane test States 1/2 (EXACT FULL ROW CHECK — prevents R3-01!)
        check_in(blk, "Table7_3State", f"{arch_key}_test_s12_exact_row", [
            f"${fmt_int_tex(st_te['usable_total'])}/{fmt_int_tex(st_te['hazard_total'])}$ & ${fmt_int_tex(st_te['usable_accepted'])}/{fmt_int_tex(st_te['hazard_accepted'])}$ & ${fmt_int_tex(st_te['usable_false_disengage'])}/{fmt_int_tex(st_te['hazard_caught'])}$ & ${round_half_up(st_te['usable_accept_rate']*100, 1)}/{round_half_up(st_te['hazard_catch_rate']*100, 1)}\\%$"
        ], "stage2_logreg_per_category_cis.json", {
            "usable": (st_te["usable_total"], st_te["usable_accepted"], st_te["usable_false_disengage"], st_te["usable_accept_rate"]),
            "hazard": (st_te["hazard_total"], st_te["hazard_accepted"], st_te["hazard_caught"], st_te["hazard_catch_rate"]),
        })

        # CULane test State 3 (Crossroad / Non-Crossroad No-GT EXACT ROW)
        cr = st_te["crossroad_3122"]
        nc = st_te["non_crossroad_nogt_812"]
        check_in(blk, "Table7_3State", f"{arch_key}_test_s3_exact_row", [
            f"${fmt_int_tex(cr['n_frames'])}/{nc['n_frames']}$ & ${cr['accepted']}/{nc['accepted']}$ & ${fmt_int_tex(cr['abstained'])}/{nc['abstained']}$ & $\\mathbf{{{round_half_up(cr['abstain_rate']*100, 1)}}}/\\mathbf{{{round_half_up(nc['abstain_rate']*100, 1)}\\%}}$ & ${cr['raw_fp_frames']}/{nc['raw_fp_frames']}$ & ${cr['accepted_fp_frames']}$ ($-{round_half_up(cr['lane_fp_reduction_pct'], 1)}\\%$)/${nc['accepted_fp_frames']}$ ($-{round_half_up(nc['lane_fp_reduction_pct'], 1)}\\%$)"
        ], "stage2_logreg_per_category_cis.json", {"crossroad": cr, "non_cross": nc})

        # Table 7 footnote all-frame totals
        check_in(t7_fn, "Table7_3State", f"{arch_key}_fn_testin_allfr", [
            f"${fmt_int_tex(st_in['overall_all_frames_accepted'])}/{fmt_int_tex(st_in['total_frames'])}$ (${round_half_up(st_in['overall_all_frames_accept_rate']*100, 1)}\\%$)"
        ], "stage2_logreg_per_category_cis.json", st_in["overall_all_frames_accepted"])
        check_in(t7_fn, "Table7_3State", f"{arch_key}_fn_test_allfr", [
            f"${fmt_int_tex(st_te['overall_all_frames_accepted'])}/{fmt_int_tex(st_te['total_frames'])}$ (${round_half_up(st_te['overall_all_frames_accept_rate']*100, 1)}\\%$)"
        ], "stage2_logreg_per_category_cis.json", st_te["overall_all_frames_accepted"])

    # ------------------------------------------------------------------
    # 8B. Table 8 (Tier 2 T2-1 Prevalence Sensitivity, table-scoped)
    # ------------------------------------------------------------------
    for arch_key in ["ufldv2_r18", "seglane_r34"]:
        pg = prev_sens[arch_key]["prevalence_grid"]
        for pi_key in ["pi_0.10", "pi_0.20", "pi_0.30", "pi_0.40"]:
            for a_key in ["alpha_0.05", "alpha_0.10"]:
                d_in = pg[pi_key][a_key]["test_in"]
                acc_m = round_half_up(d_in["frame_acc"]["mean"], 1, True)
                acc_s = round_half_up(d_in["frame_acc"]["std"], 1, True)
                cm_m = d_in["clip_mass"]["mean"]
                cr_m = round_half_up(d_in["cond_risk"]["mean"], 1, True)
                check_in(tab8_tex, "Table8_PrevSens", f"{arch_key}_{pi_key}_{a_key}_acc", [f"{acc_m}\\pm {acc_s}"], "stage3_prevalence_sensitivity.json", d_in["frame_acc"])
                check_in(tab8_tex, "Table8_PrevSens", f"{arch_key}_{pi_key}_{a_key}_clip_mass", fmt_variants(cm_m, 4), "stage3_prevalence_sensitivity.json", cm_m)
                check_in(tab8_tex, "Table8_PrevSens", f"{arch_key}_{pi_key}_{a_key}_cond_risk", [cr_m], "stage3_prevalence_sensitivity.json", d_in["cond_risk"]["mean"])

    # ------------------------------------------------------------------
    # 8C. Table 9 (Tier 2 T2-2 Official Pretrained Transfer Audit, table-scoped)
    # ------------------------------------------------------------------
    rm = off_tr["ranking_metrics_gt_ego"]
    for m_key in ["vanilla_risk", "ego_energy_mean", "ego_h_loc_mean", "frozen_strict_oof_logreg"]:
        r = rm[m_key]
        check_in(tab9_tex, "Table9_Transfer", f"{m_key}_auroc", [fmt(r["auroc"], 4)], "stage3_official_pretrained_transfer.json", r["auroc"])
        check_in(tab9_tex, "Table9_Transfer", f"{m_key}_aupr", [fmt(r["aupr"], 4)], "stage3_official_pretrained_transfer.json", r["aupr"])
        check_in(tab9_tex, "Table9_Transfer", f"{m_key}_eaurc", [fmt(r["e_aurc"], 4)], "stage3_official_pretrained_transfer.json", r["e_aurc"])
        check_in(tab9_tex, "Table9_Transfer", f"{m_key}_self1_80", [f"{r['sel_f1@80']:.2f}"], "stage3_official_pretrained_transfer.json", r["sel_f1@80"])

    for lk, ts_key in [("alpha_0.05_frozen", "three_state_matrix_alpha05_frozen"), ("alpha_0.10_frozen", "three_state_matrix_alpha10_frozen")]:
        c_rec = off_tr["frozen_crc_audit"][lk]
        o_rec = c_rec["official_pretrained"]
        f_rec = c_rec["from_scratch_s42_reference"]
        cr_rec = off_tr[ts_key]["crossroad_3122"]
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_lam", [fmt(c_rec["lam_hat_from_dcal_s42"], 4)], "stage3_official_pretrained_transfer.json", c_rec["lam_hat_from_dcal_s42"])
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_clip_mass", [fmt(o_rec["video_accepted_failure_mass"], 4)], "stage3_official_pretrained_transfer.json", o_rec["video_accepted_failure_mass"])
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_off_acc", [f"{round_half_up(o_rec['frame_acceptance_rate'], 2, True)}\\%"], "stage3_official_pretrained_transfer.json", o_rec["frame_acceptance_rate"])
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_fs_acc", [f"{round_half_up(f_rec['frame_acceptance_rate'], 2, True)}\\%"], "stage3_official_pretrained_transfer.json", f_rec["frame_acceptance_rate"])
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_cond_risk", [f"{round_half_up(o_rec['empirical_conditional_selective_risk'], 2, True)}\\%"], "stage3_official_pretrained_transfer.json", o_rec["empirical_conditional_selective_risk"])
        check_in(tab9_tex, "Table9_Transfer", f"{lk}_cross_abst", [f"{round_half_up(cr_rec['abstain_rate'], 2, True)}\\%"], "stage3_official_pretrained_transfer.json", cr_rec["abstain_rate"])

    # ------------------------------------------------------------------
    # 9. Strict OOF, Bibliography, PDF & Hygiene Invariants
    # ------------------------------------------------------------------
    check_bool("OOF", "strict_session_disjoint_verified", oof_a["ufldv2_strict_oof3"]["strict_session_disjoint_verified"] is True and oof_a["ufldv2_strict_oof3"]["cross_fold_session_overlaps"] == 0 and oof_a["seglane_r34_strict_oof3"]["strict_session_disjoint_verified"] is True and oof_a["seglane_r34_strict_oof3"]["cross_fold_session_overlaps"] == 0, {"ufldv2": oof_a["ufldv2_strict_oof3"]["cross_fold_session_overlaps"], "seglane": oof_a["seglane_r34_strict_oof3"]["cross_fold_session_overlaps"]}, "stage2_strict_oof_audit.json")
    check_bool("BibTeX", "all_citations_verified_with_metadata", bib["verified_entries"] == 31 and bib["metadata_matched_entries"] == 31 and len(bib["failed_entries"]) == 0 and len(bib["metadata_mismatches"]) == 0, {"verified": bib["verified_entries"], "matched": bib["metadata_matched_entries"], "failed": len(bib["failed_entries"]), "mismatches": len(bib["metadata_mismatches"])}, "literature/verified_metadata.json")
    check_bool("LaTeX", "zero_errors_zero_overfull", len([l for l in log_text.splitlines() if l.startswith("!")]) == 0 and "Overfull \\hbox" not in log_text and "Undefined" not in log_text, "checked main.log", "paper/main.log")
    check_bool("LaTeX", "no_resizebox_tables", "\\resizebox" not in tex, "checked main.tex", "paper/main.tex")
    check_bool("LaTeX", "no_stray_markdown_bold", "**" not in tex, "checked main.tex", "paper/main.tex")
    check_bool("LaTeX", "author_metadata_present", "\\author[" in tex and "\\affiliation[" in tex and "\\ead{" in tex, "checked main.tex", "paper/main.tex")
    check_bool("LaTeX", "public_archive_url_present", "https://github.com/Riserina/LaneTrust" in tex and "PENDING" not in tex, "checked main.tex", "paper/main.tex")

    # PDF checks
    doc = pymupdf.open(PAPER / "main.pdf")
    t3_main = [f for p in doc for f in p.get_fonts(full=True) if "Type3" in str(f)]
    t3_figs = []
    for fp in sorted((PAPER / "figures").glob("*.pdf")):
        fd = pymupdf.open(fp)
        t3_figs.extend([(fp.name, f) for p in fd for f in p.get_fonts(full=True) if "Type3" in str(f)])
    check_bool("PDF", "zero_type3_fonts", len(t3_main) == 0 and len(t3_figs) == 0, {"main": len(t3_main), "figs": len(t3_figs)}, "paper/main.pdf")

    p1_txt = doc[0].get_text("text")
    m_pdf = re.search(r"Abstract\s+(.*?)\s+Keywords:", p1_txt, re.S)
    abs_words = len(re.sub(r"-\n", "", m_pdf.group(1)).split()) if m_pdf else -1
    check_bool("PDF", "abstract_le_250_words", 150 <= abs_words <= 250, {"rendered_words": abs_words}, "paper/main.pdf")

    hl_raw = [l for l in hl_lines if l.startswith("-")]
    hl_bullets = [re.sub(r"^[-*•]\s*", "", l) for l in hl_raw]
    check_bool("Highlights", "five_bullets_le_85_chars_with_and_without_bullet", len(hl_bullets) == 5 and all(len(b) <= 85 for b in hl_bullets) and all(len(r) <= 85 for r in hl_raw), {"without_bullet": [len(b) for b in hl_bullets], "with_bullet": [len(r) for r in hl_raw]}, "paper/highlights.txt")

    pg_fig6 = pg_tab8 = pg_tab9 = pg_conc = -1
    for i, page in enumerate(doc, 1):
        txt = page.get_text("text")
        if "Figure 6:" in txt and pg_fig6 == -1:
            pg_fig6 = i
        if re.search(r"(?m)^Table 8:", txt) and pg_tab8 == -1:
            pg_tab8 = i
        if re.search(r"(?m)^Table 9:", txt) and pg_tab9 == -1:
            pg_tab9 = i
        if re.search(r"(?m)^8\.\s+Conclusion\b", txt) and pg_conc == -1:
            pg_conc = i
    check_bool("PDF", "all_tables_and_fig6_before_or_top_of_conclusion", 0 < pg_fig6 <= pg_conc and 0 < pg_tab8 <= pg_conc and 0 < pg_tab9 <= pg_conc, {"fig6_page": pg_fig6, "tab8_page": pg_tab8, "tab9_page": pg_tab9, "conclusion_page": pg_conc}, "paper/main.pdf")
    check_bool("Repo", "protocol_deviations_archived", (ROOT / "PROTOCOL_DEVIATIONS.md").exists() and "\\label{tab:deviations}" not in tex, "PROTOCOL_DEVIATIONS.md exists and tab:deviations removed from main.tex", "PROTOCOL_DEVIATIONS.md")
    m_abs_tex = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_tex = m_abs_tex.group(1) if m_abs_tex else ""
    check_bool("Hygiene", "abstract_narrative_rules", ("AI contribution" not in abs_tex) and ("no guarantee claimed" not in abs_tex) and ("100-split clip mass" not in tex) and ("beats DeepSets" not in tex), "checked abstract and red-line phrases", "paper/main.tex")

    report = {
        "generated_at": "2026-12-30",
        "verifier_version": "round4_eaai_v3_tier2",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(mismatches),
        "mismatch_count": len(mismatches),
        "abstract_rendered_words": abs_words,
        "pdf_pages": len(doc),
        "mismatches": mismatches,
        "checks": checks,
    }
    out_path = DATA / "round2_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Round-4 Tier-2 Cell-by-Cell Verification: {report['checks_passed']}/{report['checks_total']} passed, mismatches={report['mismatch_count']}")
    print(f"PDF pages={report['pdf_pages']}, Abstract words={abs_words}, Fig6 p.{pg_fig6}, Tab8 p.{pg_tab8}, Tab9 p.{pg_tab9}, Conclusion p.{pg_conc}")
    if mismatches:
        print("MISMATCHES:")
        for m in mismatches[:20]:
            print(" ", m)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

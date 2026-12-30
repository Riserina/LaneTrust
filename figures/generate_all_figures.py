"""
Publication-Grade Matplotlib Figure Generator for LaneTrust Stage 2 LogReg-Primary Revision (Elsevier EAAI / ESWA)
(`figures/generate_all_figures.py`).

Publication-grade Elsevier elsarticle vector PDF figures (>=7 pt text, 0 Type 3 fonts):
  - Font preset: `times` (Times New Roman + STIX math, matching Elsevier `elsarticle` 5p twocolumn)
  - 1:1 print dimensions: 7.16 in double-column
  - ALL text spans (titles, axes, ticks, legends, bar labels, callout boxes) >= 7.0 pt!
  - pdf.fonttype = 42, ps.fonttype = 42 -> ZERO Type 3 fonts
  - Full 4-sided closed frames, inward bottom/left ticks only
  - Solid flat Transformer pastel bar fills ONLY (ZERO hatch patterns!), flush shared edges, zero label-bar overlap
  - 100% traceable verbatim to `data/stage2_logreg_*.json/.csv` (primary 24-param LogReg head)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_stats import IMAGE_STAT_KEYS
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
)

OUT_DIR = PROJECT_ROOT / "figures"
PAPER_FIG_DIR = PROJECT_ROOT / "paper" / "figures"
DATA_DIR = PROJECT_ROOT / "data"
EXP_DIR = PROJECT_ROOT / "experiments"
ALL_COLS = list(DETECTOR_STAT_KEYS) + list(IMAGE_STAT_KEYS)

TF_FILL = {
    "sky": "#D5EAF8",
    "peach": "#FCE6D2",
    "rose": "#F8E1E4",
    "mint": "#D9F0DC",
    "lavender": "#E2DDF5",
    "yellow": "#FBF2CE",
    "teal": "#D3EEEB",
    "gray": "#E9EDF2",
}
TF_LINE = {
    "sky": "#3E7CB1",
    "peach": "#C87D32",
    "rose": "#B8524B",
    "mint": "#3F8B4B",
    "lavender": "#7E5A9B",
    "yellow": "#B89328",
    "teal": "#2E8B84",
    "gray": "#6E7681",
    "stroke": "#2D3748",
    "ink": "#1A1A1A",
}


def set_paper_style(base_pt: float = 8.0) -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": base_pt,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.68,
            "axes.edgecolor": "#262626",
            "axes.axisbelow": True,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.55,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CBD5E1",
            "legend.borderpad": 0.25,
            "legend.labelspacing": 0.24,
            "legend.handlelength": 1.35,
            "legend.handletextpad": 0.35,
            "lines.solid_capstyle": "round",
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )


def save_both(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[SAVED] figures/{stem}.pdf & .png -> paper/figures/{stem}.pdf")


# ---------------------------------------------------------------------------
# Fig. 3: Cross-Architecture Failure Detection, Risk-Coverage & Matched LogReg OOF Control
# ---------------------------------------------------------------------------
def make_fig3_cross_arch_and_oof() -> None:
    set_paper_style(8.0)
    t2_u = pd.read_csv(DATA_DIR / "stage2_logreg_ufldv2_table2.csv")
    t2_s = pd.read_csv(DATA_DIR / "stage2_logreg_seglane_table2.csv")
    df_rc = pd.read_csv(DATA_DIR / "stage2_logreg_risk_coverage_curves.csv")
    u_json = json.loads((DATA_DIR / "stage2_logreg_ufldv2_benchmark.json").read_text(encoding="utf-8"))
    s_json = json.loads((DATA_DIR / "stage2_logreg_seglane_benchmark.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.72), gridspec_kw={"width_ratios": [1.16, 1.00, 1.24]})

    # Panel (a): Cross-Architecture 3-Seed AUPR
    ax = axes[0]
    det_groups = ["UFLDv2\n(Test-In)", "UFLDv2\n(Test)", "SegLane\n(Test-In)", "SegLane\n(Test)"]
    meths = [
        ("vanilla_risk", "Vanilla", TF_FILL["gray"]),
        ("ego_h_loc_mean", "Entropy", TF_FILL["peach"]),
        ("oof_logreg", "OOF LogReg", TF_FILL["mint"]),
        ("oof_deepsets", "OOF DeepSets", TF_FILL["sky"]),
    ]
    x = np.arange(len(det_groups))
    w = 0.21
    for i, (mkey, mlbl, fcol) in enumerate(meths):
        mus, sds = [], []
        for df_t, sp in [(t2_u, "test_in"), (t2_u, "test"), (t2_s, "test_in"), (t2_s, "test")]:
            r = df_t[(df_t["split"] == sp) & (df_t["method"] == mkey)].iloc[0]
            mus.append(float(r["aupr_mean"]))
            sds.append(float(r["aupr_std_ddof1"]))
        off = (i - (len(meths) - 1) / 2) * w
        ax.bar(
            x + off, mus, width=w, yerr=sds, capsize=1.6,
            color=fcol, edgecolor=TF_LINE["stroke"], lw=0.68,
            error_kw={"elinewidth": 0.72, "ecolor": TF_LINE["stroke"]},
            label=mlbl, zorder=3,
        )
    ax.set_title("(a) Cross-Arch AUPR (3-Seed)", fontweight="bold", pad=4.0)
    ax.set_xticks(x)
    ax.set_xticklabels(det_groups, fontsize=7.0)
    ax.set_ylabel("Failure AUPR", labelpad=2.0)
    ax.set_ylim(0.74, 1.015)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", fontsize=7.0, ncol=2, borderpad=0.22, columnspacing=0.55, handlelength=0.95)

    # Panel (b): Risk-Coverage on Cross-Driver CULane Test (s42)
    ax_b = axes[1]
    rc_styles = [
        ("UFLDv2-R18", "vanilla_risk", "UFLDv2 Van.", TF_LINE["gray"], "--", "o", 1.15),
        ("UFLDv2-R18", "oof_logreg", "UFLDv2 LogReg", TF_LINE["sky"], "-", "D", 1.65),
        ("SegLane-R34", "vanilla_risk", "SegLane Van.", TF_LINE["peach"], ":", "s", 1.25),
        ("SegLane-R34", "oof_logreg", "SegLane LogReg", TF_LINE["mint"], "-", "^", 1.65),
    ]
    for det, mk_name, lbl, col, ls, mk, lw in rc_styles:
        sub = df_rc[(df_rc["detector"] == det) & (df_rc["split"] == "test") & (df_rc["method"] == mk_name)]
        ax_b.plot(
            sub["coverage"] * 100.0, sub["selective_risk"] * 100.0,
            label=lbl, color=col, ls=ls, marker=mk, markevery=6, ms=3.2,
            mec="white", mew=0.45, lw=lw, zorder=6 if "LogReg" in lbl else 3,
        )
    ax_b.set_title("(b) Risk–Coverage (Test)", fontweight="bold", pad=4.0)
    ax_b.set_xlabel("Coverage [%]", labelpad=2.0)
    ax_b.set_ylabel("Selective Risk [%]", labelpad=2.0)
    ax_b.set_xlim(20, 100)
    ax_b.set_ylim(0, 44)
    ax_b.grid(True)
    ax_b.legend(loc="upper left", fontsize=7.0, handlelength=1.15)

    # Panel (c): Matched-Size (30,433 vs 30,433) Strict OOF vs In-Sample Control (Primary LogReg!)
    ax_c = axes[2]
    u_oof = u_json["matched_insample_vs_strict_oof_logreg"]["strict_oof"]
    u_ins = u_json["matched_insample_vs_strict_oof_logreg"]["insample_matched"]
    s_oof = s_json["matched_insample_vs_strict_oof_logreg"]["strict_oof"]
    s_ins = s_json["matched_insample_vs_strict_oof_logreg"]["insample_matched"]

    cats_c = ["UFLDv2\nAUPR", "UFLDv2\nECE", "SegLane\nAUPR", "SegLane\nECE"]
    v_ins = [u_ins["test_in_aupr"], u_ins["raw_ece"], s_ins["test_in_aupr"], s_ins["raw_ece"]]
    v_oof = [u_oof["test_in_aupr"], u_oof["raw_ece"], s_oof["test_in_aupr"], s_oof["raw_ece"]]
    xc = np.arange(len(cats_c))
    wc = 0.42
    b1 = ax_c.bar(xc - wc / 2, v_ins, wc, color=TF_FILL["rose"], edgecolor=TF_LINE["stroke"], lw=0.68, label="In-Sample", zorder=3)
    b2 = ax_c.bar(xc + wc / 2, v_oof, wc, color=TF_FILL["sky"], edgecolor=TF_LINE["stroke"], lw=0.68, label="Strict OOF", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + 0.022, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, color=TF_LINE["ink"])
    ax_c.set_title("(c) Matched OOF LogReg (30.4k)", fontweight="bold", pad=4.0)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=7.0)
    ax_c.set_ylabel("Metric Value", labelpad=2.0)
    ax_c.set_ylim(0.0, 1.22)
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper center", fontsize=7.0, ncol=2, frameon=True, columnspacing=0.6, handlelength=0.95)

    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.20, top=0.87, wspace=0.33)
    save_both(fig, "fig3_risk_coverage")


# ---------------------------------------------------------------------------
# Fig. 4: 100-Split Right-Continuous CRC, Active-Clip Cal Curve & LogReg Same-Clip Corridors
# ---------------------------------------------------------------------------
def make_fig4_crc_and_corridors() -> None:
    set_paper_style(8.0)
    u_json = json.loads((DATA_DIR / "stage2_logreg_ufldv2_benchmark.json").read_text(encoding="utf-8"))
    s_json = json.loads((DATA_DIR / "stage2_logreg_seglane_benchmark.json").read_text(encoding="utf-8"))
    df_cs = pd.read_csv(DATA_DIR / "stage2_logreg_cal_size_curve.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.72), gridspec_kw={"width_ratios": [1.05, 1.05, 1.18]})

    # Panel (a): 100-Split Right-Continuous (`c > lam`) Video CRC (Primary LogReg vs Vanilla)
    ax = axes[0]
    alphas = np.array([0.05, 0.10, 0.15])
    ax.plot([0.03, 0.17], [0.03, 0.17], color=TF_LINE["ink"], ls="--", lw=0.9, label="Target ($y=\\alpha$)")
    ax.fill_between([0.03, 0.17], [0.0, 0.0], [0.03, 0.17], color=TF_FILL["mint"], alpha=0.25, lw=0)

    c_u = u_json["crc_100_splits_strict_gt"]["methods"]
    c_s = s_json["crc_100_splits_strict_gt"]["methods"]
    series = [
        (c_u["vanilla_risk"], "UFLDv2 Van.", TF_LINE["rose"], "s", ":"),
        (c_u["oof_logreg"], "UFLDv2 LogReg", TF_LINE["sky"], "D", "-"),
        (c_s["oof_logreg"], "SegLane LogReg", TF_LINE["mint"], "^", "-."),
    ]
    for d_m, lbl, col, mk, ls in series:
        mu = [d_m[f"alpha_{a:.2f}"]["clip_mass_mean"] for a in alphas]
        sd = [d_m[f"alpha_{a:.2f}"]["clip_mass_std"] for a in alphas]
        ax.errorbar(alphas, mu, yerr=sd, label=lbl, color=col, marker=mk, mec="white", mew=0.45, ls=ls, lw=1.45, ms=4.0, capsize=2.0, zorder=5)
    ax.set_title("(a) 100-Split Strict CRC ($c>\\lambda$)", fontweight="bold", pad=4.0)
    ax.set_xlabel("Target Risk Bound $\\alpha$", labelpad=2.0)
    ax.set_ylabel("Clip Mass $\\hat{\\mathbb{E}}[L_V]$", labelpad=2.0)
    ax.set_xticks(alphas)
    ax.set_xlim(0.035, 0.165)
    ax.set_ylim(0.015, 0.175)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, handlelength=1.15)

    # Panel (b): Active-Clip Calibration-Size Curve (LogReg, 30 draws for n<118, 1 draw at n=118)
    ax_b = axes[1]
    u_cs = df_cs[df_cs["detector"] == "UFLDv2-R18"]
    s_cs = df_cs[df_cs["detector"] == "SegLane-R34"]
    ax_b.axhline(0.05, color=TF_LINE["rose"], ls="--", lw=0.95, label="$\\alpha{=}0.05$")
    ax_b.errorbar(u_cs["n_cal_active_clips"], u_cs["mass_mean"], yerr=u_cs["mass_std"],
                  color=TF_LINE["sky"], marker="D", mec="white", mew=0.45, lw=1.50, ms=3.8, capsize=2.0, label="UFLDv2 LogReg")
    ax_b.errorbar(s_cs["n_cal_active_clips"], s_cs["mass_mean"], yerr=s_cs["mass_std"],
                  color=TF_LINE["mint"], marker="^", mec="white", mew=0.45, ls="-.", lw=1.45, ms=4.0, capsize=2.0, label="SegLane LogReg")
    ax_b.set_title("(b) Active-Clip Cal. Size ($\\alpha{=}0.05$)", fontweight="bold", pad=4.0)
    ax_b.set_xlabel("Active Cal. Clips $n_{\\mathrm{cal}}$", labelpad=2.0)
    ax_b.set_ylabel("Clip-Weighted Mass", labelpad=2.0)
    ax_b.set_xticks([30, 50, 70, 90, 118])
    ax_b.set_ylim(0.005, 0.062)
    ax_b.grid(True)
    ax_b.legend(loc="lower right", fontsize=7.0, handlelength=1.15)

    # Panel (c): Apples-to-Apples Same-Clip LogReg Corridor Half-Width q (95% / 90% / 85%)
    ax_c = axes[2]
    cu = u_json["corridor_3seed_logreg"]["cp_levels"]
    cs = s_json["corridor_3seed_logreg"]["cp_levels"]
    x = np.arange(3)
    w = 0.21
    q_u_unc = [cu[f"cp_alpha_{a:.2f}"]["q_same_clips_uncond_mean"] for a in alphas]
    q_u_acc = [cu[f"cp_alpha_{a:.2f}"]["q_crc_accepted_mean"] for a in alphas]
    q_s_unc = [cs[f"cp_alpha_{a:.2f}"]["q_same_clips_uncond_mean"] for a in alphas]
    q_s_acc = [cs[f"cp_alpha_{a:.2f}"]["q_crc_accepted_mean"] for a in alphas]

    ax_c.bar(x - 1.5 * w, q_u_unc, w, color=TF_FILL["rose"], edgecolor=TF_LINE["stroke"], lw=0.68, label="UFLD Unc.", zorder=3)
    ax_c.bar(x - 0.5 * w, q_u_acc, w, color=TF_FILL["sky"], edgecolor=TF_LINE["stroke"], lw=0.68, label="UFLD CRC", zorder=3)
    ax_c.bar(x + 0.5 * w, q_s_unc, w, color=TF_FILL["peach"], edgecolor=TF_LINE["stroke"], lw=0.68, label="Seg Unc.", zorder=3)
    ax_c.bar(x + 1.5 * w, q_s_acc, w, color=TF_FILL["mint"], edgecolor=TF_LINE["stroke"], lw=0.68, label="Seg CRC", zorder=3)
    ax_c.axhline(0.15, color=TF_LINE["ink"], ls=":", lw=0.95, label="Lat. tol. 0.15")

    ax_c.set_title("(c) LogReg Same-Clip Corridor $\\hat{q}$", fontweight="bold", pad=4.0)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["95%", "90%", "85%"], fontsize=7.2)
    ax_c.set_xlabel("Corridor Target ($1{-}\\alpha_{\\mathrm{cp}}$)", labelpad=2.0, fontsize=8.0)
    ax_c.set_ylabel("Half-Width $\\hat{q}$ [Lane W.]", labelpad=2.0)
    ax_c.set_ylim(0.0, 1.06)
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper right", fontsize=7.0, ncol=2, columnspacing=0.45, handlelength=0.85, borderpad=0.20)

    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.19, top=0.87, wspace=0.33)
    save_both(fig, "fig4_crc_and_units")


# ---------------------------------------------------------------------------
# Fig. 5: External Stress Tests — 3-Seed Stratified CULane-C & 3-Mode VIL-100 Control (LogReg)
# ---------------------------------------------------------------------------
def make_fig5_external_stress() -> None:
    set_paper_style(8.0)
    df_c = pd.read_csv(DATA_DIR / "stage2_logreg_culane_c_3seed.csv")
    ext_j = json.loads((DATA_DIR / "stage2_logreg_external_stress.json").read_text(encoding="utf-8"))
    gb = ext_j["culane_c_stratified800_3seed_logreg"]["global_bounds_logreg"]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.0, 1.02, 1.24]})

    clean = df_c[df_c["corruption"] == "clean"].iloc[0]
    corr_styles = [
        ("fog", "Fog", TF_LINE["sky"], "o", "-"),
        ("glare", "Glare", TF_LINE["rose"], "s", "--"),
        ("motion_blur", "Blur", TF_LINE["peach"], "^", "-."),
        ("rain", "Rain", TF_LINE["lavender"], "D", ":"),
        ("dirt", "Dirt/Mud", TF_LINE["mint"], "v", "-"),
    ]
    sevs = np.array([0, 1, 2, 3, 4, 5])

    max_acc = float(clean["frame_acc_mean"]) * 100.0
    for ckey, lbl, col, mk, ls in corr_styles:
        sub = df_c[df_c["corruption"] == ckey].sort_values("severity")
        f1_mu = np.r_[clean["f1_pct_mean"], sub["f1_pct_mean"].to_numpy()]
        f1_sd = np.r_[clean["f1_pct_std_ddof1"], sub["f1_pct_std_ddof1"].to_numpy()]
        acc_mu = np.r_[clean["frame_acc_mean"] * 100, sub["frame_acc_mean"].to_numpy() * 100]
        acc_sd = np.r_[clean["frame_acc_std_ddof1"] * 100, sub["frame_acc_std_ddof1"].to_numpy() * 100]
        max_acc = max(max_acc, float(np.max(acc_mu + acc_sd)))

        axes[0].errorbar(sevs, f1_mu, yerr=f1_sd, label=lbl, color=col, marker=mk, mec="white", mew=0.45, ls=ls, lw=1.40, ms=3.6, capsize=1.8)
        axes[1].errorbar(sevs, acc_mu, yerr=acc_sd, label=lbl, color=col, marker=mk, mec="white", mew=0.45, ls=ls, lw=1.40, ms=3.6, capsize=1.8)

    axes[0].set_title("(a) CULane-C (3s): F1 Drop", fontweight="bold", pad=4.0)
    axes[0].set_xlabel("Corruption Severity", labelpad=2.0)
    axes[0].set_ylabel("Lane F1 [%]", labelpad=2.0)
    axes[0].set_xticks(sevs)
    axes[0].set_ylim(5, 80)
    axes[0].grid(True)

    max_mean_m = max(gb["max_3seed_mean_frame_mass"], gb["max_3seed_mean_clip_mass"])
    max_ps_m = max(gb["max_per_seed_frame_mass"], gb["max_per_seed_clip_mass"])
    axes[1].set_title("(b) LogReg CRC@0.05 Acc.", fontweight="bold", pad=4.0)
    axes[1].set_xlabel("Corruption Severity", labelpad=2.0)
    axes[1].set_ylabel("Frame Accept [%]", labelpad=2.0)
    axes[1].set_xticks(sevs)
    axes[1].set_ylim(-1.5, max(24.0, max_acc + 9.0))
    axes[1].grid(True)
    axes[1].text(
        0.15, max(24.0, max_acc + 9.0) * 0.96,
        f"26 shifts (3s LogReg):\nClip mass mean $\\leq${max_mean_m:.3f};\nmax {max_ps_m:.3f} (not plotted)",
        ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.22", fc=TF_FILL["mint"], ec=TF_LINE["mint"], lw=0.7),
    )

    # Panel (c): VIL-100 3-Mode Aspect-Preserving Control (3 Seeds, LogReg vs Vanilla)
    ax_c = axes[2]
    vil_m = ext_j["vil100_3seed_logreg"]["modes"]
    modes = [
        ("anisotropic_direct_resize", "Aniso.\nResize"),
        ("aspect_preserving_bottom_crop", "Bot-\nCrop"),
        ("aspect_preserving_letterbox", "Letter-\nbox"),
    ]
    xm = np.arange(len(modes))
    wm = 0.40
    van_mu = [vil_m[m]["summary_3seed"]["vanilla_auroc_mean"] for m, _ in modes]
    van_sd = [vil_m[m]["summary_3seed"]["vanilla_auroc_std_ddof1"] for m, _ in modes]
    lr_mu = [vil_m[m]["summary_3seed"]["logreg_auroc_mean"] for m, _ in modes]
    lr_sd = [vil_m[m]["summary_3seed"]["logreg_auroc_std_ddof1"] for m, _ in modes]

    b1 = ax_c.bar(xm - wm / 2, van_mu, wm, yerr=van_sd, capsize=2.0, color=TF_FILL["rose"], edgecolor=TF_LINE["stroke"], lw=0.68, label="Vanilla", zorder=3)
    b2 = ax_c.bar(xm + wm / 2, lr_mu, wm, yerr=lr_sd, capsize=2.0, color=TF_FILL["sky"], edgecolor=TF_LINE["stroke"], lw=0.68, label="OOF LogReg", zorder=3)
    ax_c.axhline(0.50, color=TF_LINE["gray"], ls="--", lw=0.80, label="Random")
    for bars, sds in [(b1, van_sd), (b2, lr_sd)]:
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax_c.set_title("(c) VIL-100 Controls (3s)", fontweight="bold", pad=4.0)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels([lbl for _, lbl in modes], fontsize=7.2)
    ax_c.set_ylabel("Failure AUROC", labelpad=2.0)
    ax_c.set_ylim(0.0, 1.20)
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="lower left", fontsize=7.0, handlelength=1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.45, 1.03), columnspacing=1.0, fontsize=7.4)
    fig.subplots_adjust(left=0.064, right=0.992, bottom=0.19, top=0.83, wspace=0.32)
    save_both(fig, "fig5_external_stress")


# ---------------------------------------------------------------------------
# Fig. 6: Qualitative Gallery Re-Scored with Strict OOF LogReg + Strict c > lam
# ---------------------------------------------------------------------------
def make_fig6_qualitative_gallery() -> None:
    set_paper_style(8.0)
    df_te = pd.read_parquet(EXP_DIR / "phase_b_eval_s42_test/frame_predictions.parquet")
    df_vil = pd.read_parquet(EXP_DIR / "external_vil100_ufldv2_s42/frame_predictions.parquet")

    bundle = torch.load(EXP_DIR / "stage2_artifacts/ufldv2_strict_oof_logreg.pt", map_location="cpu", weights_only=False)
    coef = np.asarray(bundle["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(bundle["intercept"], dtype=np.float64).reshape(-1)[0])
    mu_s = np.asarray(bundle["scaler_mean"], dtype=np.float64)
    sd_s = np.where(np.asarray(bundle["scaler_scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(bundle["scaler_scale"], dtype=np.float64))
    lam_05 = float(bundle["crc_lam_alpha05_strict_gt_by_seed"]["s42"])
    risk_thresh = -lam_05

    def _score_df(df: pd.DataFrame) -> np.ndarray:
        x = (df[ALL_COLS].fillna(0.0).to_numpy(dtype=np.float64) - mu_s) / sd_s
        return 1.0 / (1.0 + np.exp(-np.clip(x @ coef + intercept, -40.0, 40.0)))

    df_te["lr_risk"] = _score_df(df_te)
    df_vil["lr_risk"] = _score_df(df_vil)

    picks = []
    c1_pool = df_te[(df_te["category"] == "normal") & (df_te["y_fail"] == 0) & (df_te["lr_risk"] < risk_thresh * 0.75)]
    c1 = c1_pool.iloc[min(20, len(c1_pool) - 1)]
    picks.append(("CULane", c1["frame_id"], f"Normal · ACCEPT ($s={c1['lr_risk']:.2f}$)", "accept"))
    c2_pool = df_te[(df_te["category"] == "night") & (df_te["y_fail"] == 0) & (df_te["lr_risk"] < risk_thresh)]
    c2 = c2_pool.iloc[min(10, len(c2_pool) - 1)]
    picks.append(("CULane", c2["frame_id"], f"Night · ACCEPT ($s={c2['lr_risk']:.2f}$)", "accept"))
    c3 = df_te[(df_te["category"] == "hlight") & (df_te["y_fail"] == 1) & (df_te["lr_risk"] > 0.70)].iloc[10]
    picks.append(("CULane", c3["frame_id"], f"Glare · ABSTAIN ($s={c3['lr_risk']:.2f}$)", "abstain"))
    c4 = df_te[(df_te["category"] == "noline") & (df_te["y_miss"] == 1) & (df_te["lr_risk"] > 0.80)].iloc[25]
    picks.append(("CULane", c4["frame_id"], f"No-Line · ABSTAIN ($s={c4['lr_risk']:.2f}$)", "abstain"))
    c5 = df_te[(df_te["category"] == "shadow") & (df_te["y_fail"] == 1) & (df_te["lr_risk"] > 0.75)].iloc[15]
    picks.append(("CULane", c5["frame_id"], f"Shadow · ABSTAIN ($s={c5['lr_risk']:.2f}$)", "abstain"))
    c6 = df_vil[(df_vil["y_fail"] == 1) & (df_vil["lr_risk"] > 0.85)].iloc[40]
    picks.append(("VIL100", c6["frame_id"], f"VIL-100 OOD · ABSTAIN ($s={c6['lr_risk']:.2f}$)", "abstain"))

    net = build_ufldv2_res18(EXP_DIR / "phase_b_ufldv2_full_s42/model_final.pth", device="cuda")
    mean_t, std_t = IMAGENET_MEAN.cuda(), IMAGENET_STD.cuda()
    full_h = int(TRAIN_H / CROP_RATIO)

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.05))
    culane_root = PROJECT_ROOT / "datasets/CULane"
    vil_root = PROJECT_ROOT / "datasets/VIL100"

    for ax, (src_name, rel, title, status) in zip(axes.flat, picks):
        if src_name == "CULane":
            bgr = cv2.imread(str(culane_root / rel))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gt_lanes = [
                np.asarray([float(v) for v in ln.split()], dtype=np.float64).reshape(-1, 2)
                for ln in (culane_root / (rel[:-4] + ".lines.txt")).read_text(encoding="utf-8").splitlines()
                if len(ln.split()) >= 4
            ]
        else:
            bgr = cv2.imread(str(vil_root / "JPEGImages" / rel))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            oh, ow = rgb.shape[:2]
            rgb = cv2.resize(rgb, (CULANE_W, CULANE_H))
            jdata = json.loads((vil_root / "Json" / (rel + ".json")).read_text(encoding="utf-8"))
            gt_lanes = []
            for lo in jdata.get("annotations", {}).get("lane", []):
                pts = np.asarray(lo.get("points", []), dtype=np.float64)
                if pts.ndim == 2 and len(pts) >= 2:
                    gt_lanes.append(np.stack([pts[:, 0] * CULANE_W / ow, pts[:, 1] * CULANE_H / oh], axis=1))

        resized = cv2.resize(rgb, (TRAIN_W, full_h), interpolation=cv2.INTER_LINEAR)
        crop = resized[-TRAIN_H:, :, :]
        x = (torch.from_numpy(crop).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).cuda() - mean_t) / std_t
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pred = net(x)
        p_lanes = decode_ufldv2_single(
            pred["loc_row"][0].float().cpu(), pred["exist_row"][0].float().cpu(),
            pred["loc_col"][0].float().cpu(), pred["exist_col"][0].float().cpu(),
            img_w=CULANE_W, img_h=CULANE_H,
        )

        vis = rgb.copy()
        for gl in gt_lanes:
            pts = np.round(gl).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, (34, 197, 94), 6, cv2.LINE_AA)
        pcol = (37, 99, 235) if status == "accept" else (220, 38, 38)
        for pl in p_lanes:
            pts = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, pcol, 5, cv2.LINE_AA)

        ax.imshow(vis)
        ax.set_title(title, fontsize=7.5, fontweight="bold", color="#166534" if status == "accept" else "#991B1B", pad=3.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#16A34A" if status == "accept" else "#DC2626")
            sp.set_linewidth(1.1)

    legend_elems = [
        Line2D([0], [0], color="#22C55E", lw=2.2, label="Ground-Truth Lanes"),
        Line2D([0], [0], color="#2563EB", lw=2.2, label="Accepted Prediction ($s < -\\hat{\\lambda}$ at $\\alpha{=}0.05$)"),
        Line2D([0], [0], color="#DC2626", lw=2.2, label="Abstained Prediction ($s \\geq -\\hat{\\lambda}$ at $\\alpha{=}0.05$)"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.09, wspace=0.04, hspace=0.24)
    save_both(fig, "fig6_qualitative_gallery")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["3", "4", "5", "6"])
    args = ap.parse_args()
    if "3" in args.only:
        make_fig3_cross_arch_and_oof()
    if "4" in args.only:
        make_fig4_crc_and_corridors()
    if "5" in args.only:
        make_fig5_external_stress()
    if "6" in args.only:
        make_fig6_qualitative_gallery()


if __name__ == "__main__":
    main()

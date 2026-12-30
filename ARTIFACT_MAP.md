# LaneTrust Reproducibility Artifact Map

This document maps every manuscript section, table, and figure in `paper/main.tex` to its authoritative data artifact, script, and implementation function in the repository.

| Manuscript Reference | Source Artifact / File Path | Scope / Implementation Identifier |
| :--- | :--- | :--- |
| Sec. 3.1 (Ego rule) | `eval/metrics.py`, `data/stage1_ego_rule_sensitivity.json` | `identify_ego_gt_indices`; `[-0.25W, 1.25W]` vs. `[0.25W, 0.75W]` |
| Sec. 4.1 (Strict OOF) | `data/stage2_strict_oof_audit.json` | Whole-session K=3 fold audit (0 split sessions across 20 sessions) |
| Sec. 4.1 (Full $Y^{\mathrm{fail}}$) | `experiments/phase_b_eval_s42_{cal,test_in}/summary.json` | UFLDv2-R18 seed 42 full-model $Y^{\mathrm{fail}}$ (39.70% / 40.48%) |
| Sec. 4.1 (Full $Y^{\mathrm{fail}}$) | `experiments/stage2_seglane_eval_s42_{cal,test_in}/summary.json` | SegLane-R34 seed 42 full-model $Y^{\mathrm{fail}}$ (39.93% / 41.44%) |
| Sec. 4.1 (Feature parity) | `src/ufldv2_extractor.py`, `src/seglane_detector.py`, `src/image_stats.py` | `extract_detector_stats_and_tokens_tensor`, `extract_seglane_uncertainty_tensor`, `compute_image_stats_np`, `compute_image_stats_tensor` |
| Sec. 5 (F1 parity) | `data/stage1_official_f1_and_iou_audit.json` | Half-res (820×295) vs. full-res (1640×590) +1.39 pp audit |
| Tables 2–4, Figs. 3–4 | `data/stage2_logreg_{ufldv2,seglane}_benchmark.json`, `*_table2.csv` | 3-seed benchmark, 100-split CRC, LTT, corridors, EMA, matched OOF |
| Table 4c (Mask-IoU) | `data/stage2_logreg_mask_iou_sensitivity.json` | Strict-OOF LogReg every-3rd-frame $\tau_{\mathrm{IoU}}\in\{0.3, 0.5, 0.7\}$ audit |
| Table 5 (Latency/VRAM) | `data/stage2_latency_and_parity.json` | RTX 4060 batch size 1 ($n_{\mathrm{iters}}=200$) + 120-frame parity |
| Table 6, Fig. 5 | `data/stage2_logreg_external_stress.json`, `data/stage2_logreg_culane_c_3seed.csv` | 26-condition 3-seed CULane-C (incl. `dirt_s1`) + 3-mode VIL-100 |
| Tables 6a, 7 | `data/stage2_logreg_per_category_cis.json` | Per-category 95% CIs and full-frame 3-state confusion matrices |
| Table 8 (Prevalence sens.) | `data/stage3_prevalence_sensitivity.json`, `experiments/run_stage3_prevalence_sensitivity.py` | Exploratory without-replacement failure thinning ($\pi\in\{0.10..0.40\}$, $B=100$) |
| Table 9 (Pretrained transfer) | `data/stage3_official_pretrained_transfer.json`, `experiments/run_stage3_official_transfer.py` | External empirical frozen-LogReg audit on official pretrained UFLDv2 CULane `test` |
| Sec. 7 (Protocol deviations) | `PROTOCOL_DEVIATIONS.md`, `proposal.md` (v2.2), `eval/PROTOCOL.md` | Pre-registered protocol deviations vs. final implementation (moved from manuscript) |
| Automated check | `experiments/verify_round2_numbers.py`, `data/round2_verification.json` | Table-scoped cell-by-cell verifier (all Tables 2–9 + PDF/BibTeX/hygiene, 0 mismatches) |

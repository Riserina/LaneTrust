# LaneTrust Pre-Registered Protocol Deviations Audit

This document transparently records major deviations between the pre-registered research protocol (`proposal.md` v2.2 / `eval/PROTOCOL.md`) and the final locked implementation evaluated in `paper/main.tex`.

| Protocol Item | Initial Specification | Final Implementation & Audit | Reason / Disclosure |
| :--- | :--- | :--- | :--- |
| **OOF Folding** | Driver-stratified $K=3$ (split $>60$-clip sessions) | **Strict session-disjoint $K=3$ (0 split sessions across all 20 training sessions)** | Eliminated cross-fold session adjacency (`paper/main.tex` Sec. 4.1; `data/stage2_strict_oof_audit.json`). |
| **Operational Head** | 3.7K MLP in initial protocol | **24-param LogReg (#1 on calibration–validation sub-splits, 60% of $\mathcal{D}_{\mathrm{select}}$)** | Aligned operational head with $\mathcal{D}_{\mathrm{select}}$ selection (`paper/main.tex` Sec. 4.1; `data/stage2_logreg_{ufldv2,seglane}_benchmark.json`). |
| **$\mathcal{D}_{\mathrm{test\_in}}$ Status** | One-shot locked test set | **Secondary within-pool holdout (exploratory diagnostics labeled explicitly)** | Post-hoc diagnostics (corridors, EMA, feature-group, Mask-IoU) inspected $\mathcal{D}_{\mathrm{test\_in}}$ (`paper/main.tex` Sec. 3.2). |
| **CRC Inequality** | $c(X) \ge \lambda$ in initial prototype | **Strict right-continuous $c(X) > \lambda$** | Strictly satisfies CRC Theorem 1 càdlàg hypotheses (`paper/main.tex` Sec. 4.2; `eval/metrics.py`). |
| **LTT Grid $\Lambda$** | Quantiles on $\mathcal{D}_{\mathrm{cal}}$ in initial script | **Strictly $\mathcal{D}_{\mathrm{cal}}$-independent ($\mathcal{D}_{\mathrm{select}}$ quantiles & uniform grid)** | Preserves finite-sample FWER; returns 0/3 non-trivial thresholds at $n_{\mathrm{cal}}=118$ (`paper/main.tex` Sec. 4.2). |
| **Gate C (Mondrian)** | Pass if worst-group gap drops $\ge 3$ pp | **FAIL** (+1.40/+2.50/−0.22 pp UFLDv2; +0.93/+2.33/−1.95 pp SegLane) | Pre-registered stopping rule applied; $G=4$ omitted ($n_g < 19$); pivoted to exploratory matched-clip CRC-accepted global CP (`paper/main.tex` Sec. 4.3). |
| **Official F1 Parity** | Reference $75.0 \pm 0.2\%$ | $75.86\%$ vs. $74.47\%$ (+1.39 pp on 1,500-frame controlled audit) | Audited $0.5\times$ mask rasterization offset (full $0.5\times$ F1: $76.19\%$; `paper/main.tex` Sec. 5; `data/stage1_official_f1_and_iou_audit.json`). |
| **CULane-C** | 800 stratified non-crossroad frames | **Locked 0-crossroad manifest (3 seeds, frame-level empirical audit)** | Replaced initial unstratified linspace draw (`paper/main.tex` Sec. 6.4; `SPLIT_MANIFEST_CHECKSUMS.txt`). |

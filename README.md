# LaneTrust

**Official code, deterministic session-disjoint split manifests, locked evaluation harness, and reproducible statistical audit artifacts for:**

> **LaneTrust: Video-level conformal risk control for runtime failure monitoring of 2D lane detectors**

---

## Overview

**LaneTrust** is a hook-free runtime failure-monitoring and video-level conformal abstention framework evaluated across two heterogeneous frozen 2D lane detection paradigms:
1. **Row-anchor ordinal classification**: `UFLDv2-R18` (206.3M params)
2. **Dense FPN semantic segmentation**: `SegLane-R34` (22.36M params)

### Key Highlights
- **CULane Recording Audit & Session-Disjoint Benchmark**: Official CULane `val` has zero clip overlap with `train`, yet is 100% `driver_23` starting immediately (0-min gap) after the last `driver_23` training clip (`05170835_0717.MP4` $\to$ `05170838_0718.MP4`), and CULane mixes 30-frame ($1\,\mathrm{s}$/frame) and 90-frame ($3\,\mathrm{s}$/frame) sampling rates. We re-pool `train+val` into **20 / 5 / 9 strictly session-disjoint drives** ($\mathcal{D}_{\mathrm{train}} / \mathcal{D}_{\mathrm{select}} / \mathcal{D}_{\mathrm{eval\_pool}}$) with **strict session-disjoint $K=3$ out-of-fold (OOF) splits** (`0` split sessions across all 20 training sessions).
- **Parsimonious Cross-Architecture Monitoring**: Mapping both detector paradigms onto a unified 23-dimensional observable interface (14 detector statistics + 9 road-ROI image descriptors), a **24-parameter Strict-OOF Logistic Regression** (`LogReg`) head ranks #1 on `select_cal+select_val` (untouched by early stopping), matches a 15.4K-parameter DeepSets head at test time (`0.9011 / 0.9141` AUPR on UFLDv2 and `0.8945 / 0.8996` on SegLane across $\mathcal{D}_{\mathrm{test\_in}}$ / CULane `test`), and outperforms Row-Anchor Entropy by **+1.6–6.4 pp AUPR** across all 3 seeds (paired clip-bootstrap 95% CIs $> 0$).
- **Video-Level Right-Continuous CRC & Latency**: Under within-pool clip exchangeability over $\mathcal{D}_{\mathrm{eval\_pool}}$, strict right-continuous ($c(X) > \lambda$) clip-level CRC bounds expected clip-weighted accepted-failure mass $\le \alpha$ (mean `0.041 / 0.042` at $\alpha=0.05$ over 100 random 50/50 splits; raising $\alpha$ to `0.10` lifts frame acceptance from `28.6% / 47.8%` to `59.8% / 59.2%`). End-to-end sensor-to-polyline+CRC latency on an RTX 4060 Laptop GPU (FP16, batch size 1) is **13.76 ms** (`72.7 FPS`, UFLDv2) and **7.71 ms** (`129.7 FPS`, SegLane), with `100%` (120/120) online-vs-offline CRC@0.05 decision agreement.
- **Availability Sensitivity & External Audits**: Without-replacement failure-frame thinning ($\pi \in \{0.10, 0.20, 0.30, 0.40\}$) shows recalibrated $\alpha=0.05$ acceptance rises to `64–87%` at $10\text{--}20\%$ failure prevalence, while zero-recalibration frozen transfer to official pretrained UFLDv2 (`76.19%` F1) reveals `+1.19 sigma` logit-energy shift causing over-abstention (`1.58%` acceptance) despite preserved ranking (`0.8912` AUPR), highlighting the necessity of detector-matched recalibration.

---

## Repository Structure

```text
.
├── src/                        # Core detectors, observable feature extractors, and monitor heads
│   ├── image_stats.py          # 9 road-ROI image descriptors (NumPy + aligned PyTorch GPU)
│   ├── ufldv2_extractor.py     # Unified 14-d UFLDv2 observable stats & row tokens
│   ├── seglane_detector.py     # ResNet-34 + FPN dense segmentation detector & unified 14-d extractor
│   ├── monitors.py             # Output+Img MLP, DeepSets, Row-RoPE Transformer, TemperatureScaler
│   ├── train_ufldv2.py         # Strict D_train_dedup / OOF trainer for UFLDv2-R18
│   └── train_seglane.py        # Strict D_train_dedup / OOF trainer for SegLane-R34
├── eval/                       # Immutable evaluation harness & deterministic split manifests
│   ├── PROTOCOL.md             # Formal evaluation definitions (3-mode failure, CRC, CP, bootstrap)
│   ├── metrics.py              # Mask-IoU matching, 3-mode failure, right-continuous CRC, bootstrap CIs
│   ├── audit_culane.py         # CULane timestamp & session-boundary audit
│   ├── build_splits.py         # Deterministic session-disjoint split generator
│   ├── test_metrics.py         # Unit tests for eval/metrics.py
│   └── splits/                 # Locked split manifests (incl. culane_c_stratified800.txt)
├── experiments/                # Reproducible benchmark, parity, sensitivity, and audit scripts
├── data/                       # Authoritative JSON/CSV result artifacts backing all manuscript tables
├── figures/                    # Matplotlib & TikZ figure generation scripts (0 Type 3 fonts)
├── literature/                 # Verified BibTeX database & API metadata verification script/log
├── scripts/                    # Cloud training notebooks & dataset unpacking helper
├── ARTIFACT_MAP.md             # Complete mapping from manuscript sections/tables/figures to artifacts
├── PROTOCOL_DEVIATIONS.md      # Transparent audit of pre-registered protocol deviations
├── SPLIT_MANIFEST_CHECKSUMS.txt# Cryptographic SHA-256 checksums for locked CULane-C & split audits
├── SESSION_ID_MAP.md           # Continuous recording session identifier map
├── requirements.txt            # Python package requirements
└── LICENSE                     # MIT License
```

---

## Quick Start & Self-Tests

### 1. Environment Setup
```bash
conda create -n lanetrust python=3.10 -y
conda activate lanetrust
pip install -r requirements.txt
```

### 2. Run Locked Evaluator Unit Tests
```bash
python eval/test_metrics.py
```

### 3. Inspect Authoritative Artifacts
Every number, table, and figure in the manuscript maps directly to structured JSON/CSV files in `data/`. See:
- [`ARTIFACT_MAP.md`](ARTIFACT_MAP.md) — exact table/figure-to-artifact index
- [`PROTOCOL_DEVIATIONS.md`](PROTOCOL_DEVIATIONS.md) — transparent record of protocol updates
- [`SPLIT_MANIFEST_CHECKSUMS.txt`](SPLIT_MANIFEST_CHECKSUMS.txt) — SHA-256 checksums for the locked 0-crossroad CULane-C manifest (`eval/splits/culane_c_stratified800.txt`)
- [`SESSION_ID_MAP.md`](SESSION_ID_MAP.md) — exact session identifiers for recording-disjoint folds and LOSO audits

---

## Datasets, Third-Party Backbones & Licensing

- **No raw dataset images or proprietary weights are redistributed in this repository.**
- Please obtain the datasets directly from their official sources under their respective academic licenses and place them under `datasets/`:
  - **CULane**: [https://xingangpan.github.io/projects/CULane.html](https://xingangpan.github.io/projects/CULane.html)
  - **VIL-100**: [https://github.com/yujun0-0/MMA-Net](https://github.com/yujun0-0/MMA-Net)
- For UFLDv2-R18 model architecture definitions and official pretrained weights (`ufldv2_culane_res18.pth`), please clone the official [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) repository into `src/third_party/UFLDv2`.

---

## Reproducing Key Audits

Once datasets and trained/evaluated frame prediction parquets are prepared:
```bash
# 1. CULane timestamp & session-disjoint split audit
python eval/audit_culane.py
python eval/build_splits.py

# 2. Primary Stage-2 LogReg + seeded neural benchmark (Tables 2-4, 6a, 7)
python experiments/run_stage2_logreg_ops.py

# 3. External stress audits: 3-seed 0-crossroad CULane-C, 3-mode VIL-100, Mask-IoU (Tables 4c, 6b)
python experiments/run_stage2_logreg_external.py

# 4. Unified RTX 4060 BS=1 latency & 120-frame online/offline parity audit (Table 5)
python experiments/run_stage2_latency_and_parity.py

# 5. Stage-3 availability analyses: prevalence sensitivity & frozen official transfer (Tables 8-9)
python experiments/run_stage3_prevalence_sensitivity.py
python experiments/run_stage3_official_transfer.py

# 6. Regenerate figures & verify BibTeX metadata
python figures/generate_all_figures.py
python literature/verify_bib.py
```

---

## License

All original source code, evaluation scripts, split lists, and result manifests in this repository are released under the [MIT License](LICENSE). Third-party datasets (CULane, VIL-100) and external detector implementations remain subject to their original licenses.

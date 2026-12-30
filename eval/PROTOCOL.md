# Locked Evaluation Protocol (`eval/PROTOCOL.md`) — Draft v1.0 (Pre-Gate A Lock)

> **Status**: DRAFT — Will be **FROZEN / READ-ONLY** once Gate A verifies source-recording counts and baseline F1 reproduction.
> All code in `eval/` MUST implement the exact mathematical definitions below.

---

## 1. Coordinate System & Lane Matching (CULane Primary)

- **CULane native image resolution**: $W = 1640$, $H = 590$ pixels (`x in [0, 1640)`, `y in [0, 590)`).
- **Ground-truth lane slots**: CULane annotations (`*.lines.txt`) contain up to 4 lanes ordered left-to-right (when paired with `list/train_gt.txt` existence flags `[e0, e1, e2, e3]` corresponding to `[far-left, ego-left, ego-right, far-right]`).
  - **Ego-left & Ego-right identification**:
    - For 100% of `D_train / D_select / D_cal / D_test_in` (`CULane train + val`, 98,555 frames), official 4-slot `exist_flags` `[e0, e1, e2, e3]` from `list/train_gt.txt` and `list/val_gt.txt` are used directly (`slot 1` = ego-left, `slot 2` = ego-right; 100% exact).
    - For external sets without 4-slot flags (`CULane test`, `VIL-100`, `LanEvil`), ego lanes are deterministically identified by bottom-anchor x-coordinate at $y = 590$ relative to image center $x_c = W / 2 = 820$ within $[-0.25 W, 1.25 W]$:
      - **Ego-left**: largest bottom-extrapolated $x \in [-0.25 W, x_c)$.
      - **Ego-right**: smallest bottom-extrapolated $x \in [x_c, 1.25 W]$.
    - Verified agreement between this geometric fallback and the 4-slot flags on `CULane train_gt.txt` (Gate A audit, $n = 8{,}888$): **97.69%** (remaining 2.3% are mid-lane-change frames).
- **Prediction-to-GT Matching**:
  - **Primary matching metric**: **Official CULane 30 px binary-mask IoU@0.5** (perpendicular 30 px polyline dilation, Hungarian optimal one-to-one assignment via `scipy.optimize.linear_sum_assignment`; evaluated at 0.5× scale `820x295`, `thickness=15`, verified to match official UFLDv2-R18 F1 = 75.0 within 0.2 pts).
  - **Sensitivity matching metric**: **Angle-aware LaneIoU@0.5** (strip half-width scaled by $15\sqrt{1+(dx/dy)^2}$, CLRerNet WACV 2024 convention).

---

## 2. Operational Frame-Level Failure Definition ($Y_i^{\text{fail}}$)

### 2.1 Frames WITH at least one GT Ego Lane (`has_gt_ego = True`)
Define the binary failure indicator $Y_i^{\text{fail}} \in \{0, 1\}$ as the logical **OR** of three operational modes:

1. **Ego-Lane Miss / Zero-Lane ($Y_i^{\text{miss}}$)**:
   - Any existing GT ego-left or GT ego-right lane is unmatched ($\text{LineIoU} < 0.5$), OR the detector outputs 0 predicted lanes.
2. **Near-Field Lateral Violation ($Y_i^{\text{lat}}$)**:
   - Evaluate over **near-field preview rows**: $y \in \mathcal{Y}_{\text{near}} = \{400, 410, \dots, 580\}$ (bottom ~32% of the $590\text{ px}$ image, corresponding to immediate LKA near-field preview).
   - For each matched GT ego lane, compute lateral error $|x_{i,k} - \hat{x}_{i,k}|$ normalized by the local ego lane width $w_{\text{ego}}(y)$ (when both ego lanes exist at row $y$, $w_{\text{ego}}(y) = x_{\text{right}}(y) - x_{\text{left}}(y)$; when only one ego lane exists, fall back to the dataset median row-wise lane width $\bar{w}_{\text{ego}}(y)$ computed strictly on `D_train`).
   - Primary threshold: $\delta_{\text{lat}} = 0.15$ (15% of local lane width; roughly $\approx 0.52\text{ m}$ for a nominal $3.5\text{ m}$ lane—reported explicitly as normalized lane-width units with approximate-meter mapping under stated flat-road/camera assumptions).
   - Sensitivity grid: $\delta_{\text{lat}} \in \{0.10, 0.15, 0.20\}$ and $\mathcal{Y}_{\text{near}}$ bottom 25% / 32% / 45%.
   - $Y_i^{\text{lat}} = 1$ iff $\max_{k \in \mathcal{Y}_{\text{near}}, \text{matched ego}} \frac{|x_{i,k} - \hat{x}_{i,k}|}{w_{\text{ego}}(y_k)} > \delta_{\text{lat}}$.
3. **Critical Hallucination FP ($Y_i^{\text{fp}}$)**:
   - Any unmatched predicted lane ($\text{LineIoU} < 0.5$ with all GT lanes) whose near-field segment ($y \in \mathcal{Y}_{\text{near}}$) intrudes into the **ego corridor** $[x_{\text{ego-left}}(y) - 0.25 w_{\text{ego}}(y),\; x_{\text{ego-right}}(y) + 0.25 w_{\text{ego}}(y)]$ (or central $[0.25 W, 0.75 W]$ when one ego lane is absent) for at least 3 consecutive preview rows.

$$Y_i^{\text{fail}} = \mathbb{1}\big(Y_i^{\text{miss}} = 1 \;\lor\; Y_i^{\text{lat}} = 1 \;\lor\; Y_i^{\text{fp}} = 1\big).$$

### 2.2 Frames with NO GT Ego Lane (`has_gt_ego = False`, e.g., `crossroad` / blank road)
- **Excluded from $Y_i^{\text{miss}}$** (never silently marked "safe").
- Evaluated separately under:
  - **FP-only crossroad audit** (any predicted lane on a `crossroad` frame is a false positive).
  - **3-State Lane-Availability Endpoint**: `usable` / `benign_no_line` / `hazardous_degradation`.

---

## 3. Source-Recording-Disjoint Splitting & Deduplication Rules

1. **CULane Recording ID Parsing**:
   - Standard CULane relative path format: `driver_<DRV>_<FPS>frame/<MMDDHHMM>_<CLIP>.MP4/<FRAME>.jpg` (e.g., `driver_23_30frame/05151649_0422.MP4/00000.jpg`).
   - Adjacent `.MP4` clips recorded consecutively by the same driver within a continuous drive session (same driver + same date `MMDD` + timestamp gap $\le \Delta t_{\text{session}}$, default **5 minutes**, sensitivity check 15 min / same-hour) are grouped into a single **source recording unit** $v$ so consecutive clips cannot leak across `train / select / cal / test_in`.
   - Exact session-gap statistics and resulting recording counts will be audited and logged in Gate A (`data/culane_recording_audit.json`).
2. **Near-Duplicate Filtering (`D_train` / `select` / `cal`)**:
   - Compute 64-bit perceptual difference hash (`dHash`) on each frame within a recording; drop consecutive frames with Hamming distance $\le 4$ (threshold verified on `D_train` sample in Gate A to remove stationary/red-light duplicates without discarding moving-scene diversity).
   - Official `CULane test` and `CULane val` (`D_test_in`) are **NEVER** modified for official F1 parity comparison; near-duplicate filtering effect is additionally reported as Ablation #10.
3. **Split Freeze Contract**:
   - Every split is serialized to `eval/splits/` as immutable JSON/CSV manifests with SHA-256 checksums recorded in `research-log.md`.

---

## 4. Conformal, CRC & Bootstrap Statistical Definitions

1. **Safety Score & One-Sided CRC**:
   - Monitor risk score $s(X) \in \mathbb{R}$ (higher = riskier).
   - Safety score $c(X) = -s(X)$; accept iff $c(X) \ge \lambda$.
   - Bounded frame loss $L_i(\lambda) = Y_i^{\text{fail}} \cdot \mathbb{1}\{c(X_i) \ge \lambda\} \in \{0, 1\}$, non-increasing in $\lambda$.
   - Video-level loss $L_v(\lambda) = \frac{1}{|v|} \sum_{i \in v} L_i(\lambda) \in [0, 1]$ ($B = 1$).
   - CRC threshold on $n$ calibration videos:
     $$\hat{\lambda} = \inf\left\{\lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{B}{n+1} \le \alpha\right\},\quad \hat{R}_n(\lambda) = \frac{1}{n}\sum_{v=1}^n L_v(\lambda).$$
2. **Video-Level Mondrian CP**:
   - Measurable partitioner $g(X_v) \in \{1, \dots, G\}$ ($G \in \{3, 4\}$) frozen on `select`.
   - Minimum independent calibration units per group: $n_m \ge 19$ at $\alpha = 0.05$ (target $40\text{–}80$).
3. **Video-Level Matched Ego-Lane Corridor**:
   - Over videos containing at least one matched ego-lane frame:
     $$R_v = \max_{i \in v,\; k \in \mathcal{K}_i^{\text{ego, matched}}} \frac{|x_{i,k} - \hat{x}_{i,k}|}{\hat{b}_{i,k}}.$$
   - Videos with zero matched ego-lane frames are excluded from $R_v$ and reported under miss/abstention rate.
4. **Uncertainty Intervals for All Reported Metrics**:
   - **Video-level cluster bootstrap**: $B = 2000$ resamples with replacement over independent source-recording units $v$, yielding percentile 95% CIs and paired difference CIs (`eval/metrics.py`).

---

## 5. Standard Experiment Output Schema (`data/` CSV Contract)

Every experiment run MUST save:
1. Raw per-frame predictions & scores in `experiments/<run_id>/frame_predictions.parquet` (or `.csv.gz`) with columns:
   `frame_id, video_id, split, category, has_gt_ego, y_miss, y_lat, y_fp, y_fail, risk_score, conf_score, pred_group, matched_ego_max_err, latency_ms`
2. Run metadata in `experiments/<run_id>/meta.json` (`git_commit`, `seed`, `model`, `split_manifest_sha256`, `timestamp`, `device`).
3. Aggregated metrics row appended to `data/results_master.csv` by `eval/evaluate.py` ONLY (no manual editing).

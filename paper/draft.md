<!-- Bản nháp v1 (2026-12-21): thêm VisA làm đối chứng âm. Viết bằng tiếng Anh để nộp; ghi chú cho tác giả viết bằng tiếng Việt trong <!-- -->.
     Mọi con số lấy từ results/calib/report_calib.md, results/calib_visa/report_calib.md, results/stage1_v1, results/stage1_visa, results/stage2_{pilot,full}.
     Trích dẫn đã kiểm tra ngày 2026-12-21 (xem paper/citation_check.md). -->

# Theoretical Nulls Do Not Transfer: An Empirical Study of False-Alarm Calibration for Small-Data Industrial Anomaly Detection

**Abstract.**
Industrial anomaly detectors are judged by threshold-free AUROC. Deployment, however, needs a threshold with a controlled false-alarm rate. Recent work calibrates such thresholds with order statistics of normal scores and shows that they break under *synthetic* corruptions or illumination changes, more on MVTec AD than on VisA, for reasons left open. Whether they hold between the *clean* train and test normals of the standard benchmarks has not been measured.
We study this question on MVTec AD (15 categories) and VisA (12 categories), with 10 random splits of the normal training images, using four detectors:
- PatchCore with a WideResNet-50 backbone;
- PatchCore-style nearest-neighbour scoring on DINOv2 patch tokens;
- the norm of raw DINOv2 class tokens;
- a DINOv2 encoder fine-tuned on normal images with PolarReg, a recent JEPA regularizer. PolarReg shapes embedding norms toward a χ_d distribution and claims that out-of-distribution detection then "needs no calibration data".

We report three findings.
1. **The theoretical χ_d null does not transfer to small data.** After fine-tuning on 36–234 normal images, embedding norms match χ_256 on the training images (mean 16.0 ≈ √256). Unseen normal images, however, fall far below it (median ρ ≈ 11). The χ_d threshold flags 93–95% of held-out normal images at nominal α = 5–10%.
2. **Split-conformal calibration on held-out normal training images is valid within the training distribution.** It gives a false-positive rate (FPR) of 0.035–0.044 at α = 0.05 and 0.088–0.095 at α = 0.10 for all four detectors, consistent with its finite-sample Beta law.
3. **The official MVTec AD test/good images are not exchangeable with train/good; VisA's are.** On MVTec AD the same thresholds give FPR 0.12–0.20 at α = 0.10, significant for three of the four detectors (one-sided Wilcoxon over categories, p = 0.0008–0.037). The inflation concentrates in a few categories (up to 0.70 on *leather*). A simple, label-free score-shift statistic predicts it (Spearman ρ = 0.64–0.85). On VisA, the identical pipeline gives FPR 0.087–0.099 on test/good (p ≥ 0.48) and a shift statistic of 0.49–0.52. The inflation is therefore a property of MVTec AD's test normals, not of the calibration procedure or the detectors, and is visible in simple photometric statistics: a linear classifier on 15 image statistics separates MVTec AD test normals from training normals in 12 of 15 categories, and in 0 of 12 VisA categories. It plausibly accounts for much of the MVTec-vs-VisA contrast reported under synthetic corruption: applying that work's few-shot rank rule to our clean scores already yields a 0.07–0.09 FAR gap between the two datasets.

Consistent with prior shift studies, re-calibrating on a disjoint half of test/good restores FPR ≤ α (0.081–0.083 at α = 0.10). Pooling those images with the training calibration set does not. This implies that protocols which pool official test normals into a calibration pool assume an exchangeability that holds on VisA but fails on MVTec AD.
We recommend that small-data anomaly-detection benchmarks report FPR at a fixed α on held-out *and* deployment-condition normals, together with the smallest attainable α.

---

## 1. Introduction

<!-- Ý chính: AUROC bất biến với biến đổi đơn điệu nên không nói gì về ngưỡng. Nhà máy cần "≤ x% báo động nhầm". -->

Unsupervised industrial anomaly detection (AD) has largely saturated its main benchmark: image-level AUROC on MVTec AD [Bergmann et al., 2019; 2021] exceeds 0.99 for memory-bank methods such as PatchCore [Roth et al., 2022].

AUROC is invariant to any monotone transformation of the score, so it says nothing about the operating point. A production line needs a *threshold*, and usually a constraint of the form "at most α of good parts are rejected". This constraint can be met in two ways:
- **(i) a theoretical null:** a known distribution of normal scores. For example, PolarReg [Das & Chaudhari, 2026] trains embedding norms toward χ_d and tests the lower tail;
- **(ii) an empirical null:** scores of held-out normal images, turned into p-values by split-conformal inference [Vovk et al., 2005; Laxhammar & Falkman, 2015; Bates et al., 2023].

Option (i) is attractive because it needs no extra normal images. Option (ii) is guaranteed only under exchangeability between calibration and deployment normals.

We ask:
- **Q1.** Does a regularizer-induced theoretical null hold when the encoder is fine-tuned on only a few hundred normal images?
- **Q2.** Does split-conformal calibration on held-out *training* normals control FPR on the benchmark's *test* normals?
- **Q3.** When it does not, can the failure be detected without labels and repaired cheaply?

**Contributions.**
1. A protocol for measuring FPR at fixed α on MVTec AD, released with code:
   - 10 random fit/calibration/hold splits of train/good per category, paired across detectors;
   - the smallest attainable α reported per category.
2. Negative evidence for transferring PolarReg's χ_d null to small-data fine-tuning (Q1).
   - Also a negative result for PolarReg norms as an anomaly score: AUROC 0.778 vs 0.751 for raw DINOv2 norms (not significant), far below PatchCore's 0.978.
3. Evidence that MVTec AD's train/good and test/good are not exchangeable for three of four detectors, *without any injected corruption*, with a per-category breakdown and a label-free diagnostic (Q2). The MVTec authors cautioned qualitatively that validation and test FPR may differ [Bergmann et al., 2021]; we quantify it.
   - VisA, run through the identical pipeline, serves as a negative control: its test normals are exchangeable with its training normals. This rules out the pipeline as the cause and localizes the effect to MVTec AD.
   - The MVTec-vs-VisA contrast itself was first reported, under synthetic corruption, by Thai & Nguyen [2026]; our contribution is to show it on clean data and to localize it to the train/test normal split.
4. A check, in line with prior shift studies [Choi, 2026; Thai & Nguyen, 2026], that a small set of deployment-condition normals (6–30 images) restores FPR control, and that pooling them with training normals does not (Q3).

## 2. Related work

<!-- Giữ ngắn, khoảng 0.5 trang. Kiểm tra lại mọi trích dẫn. -->

- **Memory-bank and foundation-feature AD.**
  - PatchCore [Roth et al., 2022] scores patches by nearest-neighbour distance to a coreset of normal patch features.
  - AnomalyDINO [Damm et al., 2025] applies the same idea to DINOv2 [Oquab et al., 2024] patch tokens in the few-shot regime.
  - Benchmarks: MVTec AD [Bergmann et al., 2019; 2021], VisA [Zou et al., 2022], MVTec LOCO [Bergmann et al., 2022].
  - These works report threshold-free metrics.
- **JEPA regularizers.**
  - LeJEPA [Balestriero & LeCun, 2025] regularizes embeddings toward an isotropic Gaussian (SIGReg).
  - PolarReg [Das & Chaudhari, 2026] argues for a non-isotropic target. It matches the norm marginal to χ_d and the pairwise-direction marginal to the inner-product law of uniform directions. It shows that a lower-tail χ_d test detects OOD inputs "without calibration data".
  - Its evidence comes from ImageNet-scale pretraining; we test the small-data, fine-tuning regime.
- **Conformal anomaly detection.**
  - Split-conformal p-values give finite-sample marginal FPR control under exchangeability [Vovk et al., 2005; Laxhammar & Falkman, 2015; Bates et al., 2023].
  - Conditional on the calibration set, FPR follows a Beta law [Vovk, 2012; Angelopoulos & Bates, 2021].
  - Under covariate shift, validity can be restored by likelihood-ratio weighting [Tibshirani et al., 2019; applied to anomaly scores in Araz & Spannowsky, 2026]. We use the simpler remedy of recalibrating on target normals.
- **Threshold and false-alarm calibration in industrial AD.** This is the closest line of work.
  - Bergmann et al. [2021] select thresholds on anomaly-free validation images and note that validation and test FPR may differ.
  - MVTec AD 2 [Heckler-Kram et al., 2026] shows that threshold choice does not track threshold-free metrics under lighting changes.
  - Deng [2026] fits a one-sided order-statistic tolerance limit to target-domain normal scores and pairs it with a chance-corrected spatial test. Experiments use ISP-AD and Magnetic Tile Defect, not MVTec AD or VisA. With 150 normals, a 95%-confidence claim is possible only for FAR ≥ 1.98%; a 1% target needs ≥ 299 normals. He notes that the guarantee does not cover later distribution shift.
  - Thai & Nguyen [2026] are closest to us. With a frozen DINOv2 PCA-residual scorer and k ∈ {1, 2, 4, 8} support images per category, they show that leave-one-out target-only calibration is resolution-limited (rank floor 1/(k+1)) and fragile under four synthetic corruptions: FAR 0.341 at nominal 0.20 on Gaussian-noised MVTec AD at k = 4. They derive how many i.i.d. categories a distribution-free certificate needs (≥ 14, 29, 59 at α = 0.20, 0.10, 0.05).
    - They also observe that MVTec AD is anti-conservative under every corruption, including mild blur and brightness changes (FAR 0.21–0.22 at k = 4), whereas VisA stays conservative (0.13–0.15). They state that the analysis "does not address the underlying reasons" for this difference.
    - Their clean, uncorrupted condition on MVTec AD already gives FAR 0.212 at nominal 0.20 (0.257 after fold matching).
  - Choi [2026] recalibrates thresholds online from unlabeled score streams (Compensated Tail Anchoring). The threshold follows a low quantile of the stream, corrected for the estimated defect fraction. The method was developed on MVTec AD and VisA and confirmed on other datasets under synthetic shifts and real illumination change (M2AD).
    - Incidentally, his tables show that a threshold set on held-out *training* normals already exceeds its nominal 5% FPR on the *test* stream before any change: 8.7% on M2AD and 13.3% on AeBAD-S. On MPDD he notes that "the low tail of the test images lies above that of the calibration images". He does not analyse this offset.
  - Zhang et al. [2026, CertDefect] share one normal reference across products, with a finite-sample bound on false alarms per shift.
  - Zhang et al. [2026, review] argue that alarm metrics must be reported separately from ranking metrics and that rank-based thresholds need exchangeable normals.
  - **Difference.** These works study synthetic or illumination shift, or sample-size limits. None measures whether the *clean* official test normals are exchangeable with the training normals against a same-distribution held-out control (Choi's no-change FPRs hint at such an offset on other datasets but are not analysed), and none tests a regularizer-induced theoretical null.
    - Our §4.3–4.3b give a candidate explanation for the MVTec-vs-VisA contrast of Thai & Nguyen [2026]: MVTec AD's test normals are already shifted before any corruption is applied. We have not re-run their protocol, so this link is a hypothesis [likely].
  <!-- Đã đọc toàn văn Thai & Nguyen, Deng, Choi (2026-12-21). -->

## 3. Setup

**Data and splits.**
- MVTec AD, 15 categories, images resized to 224×224 without cropping.
- VisA [Zou et al., 2022], 12 categories, official one-class split (the `1cls` split of the released `split_csv`), same resizing. Masks are binarized at > 0.
  - Train/good has 450–905 images and test/good 50–101 images per category, so calib has 90–181 images.
  - VisA images are wide (about 1.5k × 1k pixels) and are squashed to 224×224; small defects lose detail. <!-- Kiểm tra lại kích thước gốc theo category. -->
- For each category, train/good is split 10 times at random (seed 1000·s + k) into:
  - fit (60%, 36–234 images): used to build memory banks or fine-tune;
  - calib (20%, 12–78 images): used for the conformal null;
  - hold (20%): held-out normals from the same distribution.
- The MVTec test set (12–60 good and 30–141 defective images per category; VisA: 50–101 good, 100 defective) is never used for fitting or threshold selection, except in the recalibration experiment of §4.4, where it is split into disjoint parts.

**Detectors.** All scores are oriented so that higher means more anomalous.

| Id | Detector | Features | Score |
|---|---|---|---|
| P1 | PatchCore-WRN50 | layer2+3, 1024-d; 10% greedy coreset on MVTec AD, full memory bank on VisA | max patch NN distance |
| P2 | PatchCore-DINOv2 | ViT-S/14 post-LN patch tokens | max patch cosine NN distance |
| A | Raw DINOv2 norm | ‖CLS₁₀ ⊕ CLS₁₁‖ (pre-norm) | negative norm (lower tail) |
| B | PolarReg fine-tune | projector output, d = 256 | −ρ = −‖u‖ (lower tail) |

B was run on MVTec AD only. On VisA we evaluate P1, P2 and A, which suffices for the exchangeability question.

**Fine-tuning for B.**
- Backbone: the last 4 blocks + final LayerNorm of DINOv2 ViT-S/14 are trainable.
- Projector as in PolarReg: the class tokens of the last two blocks are concatenated as input, followed by an MLP 2048–2048–256 with BN + GELU.
- Loss: alignment + Ω_PolarReg with η_ρ = 3, η_û = 2, the paper's defaults. PolarReg has no public code; our reimplementation passes unit tests on χ_d target quantiles and convergence on toy data (code released).
- Training data: 32 images × 4 views from the fit split, with RandomResizedCrop [0.5, 1], horizontal flip, and brightness/contrast jitter 0.2.
- Optimizer: AdamW (backbone 2e-5, projector 1e-3, weight decay 0.05), 50-step warmup, cosine schedule over 1000 steps, fp16.
- Training length: chosen on split 0 (steps 100/300/1000), then **fixed at 300 steps** for confirmatory splits 1–2.

**Thresholds.**
- *Theoretical* (B only): reject if ρ < F⁻¹_{χ_256}(α).
- *Conformal*: p = (1 + #{s_cal ≥ s}) / (n_cal + 1); reject if p ≤ α. The smallest attainable α is 1/(n_cal + 1): 0.013–0.077 on MVTec AD, where **α = 0.01 is unattainable in every category**, and 0.0055–0.011 on VisA, where it is attainable in 8 of 12 categories. We report α ∈ {0.05, 0.10} on both.

**Metrics.**
- FPR on hold and on test/good; TPR on test/defect; image AUROC.
- Category-level paired tests are Wilcoxon signed-rank on per-category means over splits. The 10 splits share one test set, so they are not independent replicates.

## 4. Results

### 4.1 Detection accuracy (context)

| Detector | Object (10) | Texture (5) | All (15) |
|---|---|---|---|
| P1 PatchCore-WRN50 | 0.971 | 0.994 | **0.978** |
| P2 PatchCore-DINOv2 | 0.957 | 0.996 | 0.970 |
| A raw DINOv2 norm | 0.680 | 0.891 | 0.751 |
| B PolarReg −ρ (300 steps, splits 1–2) | 0.769 | 0.794 | 0.778 |

- B vs A, paired over categories: +0.027, 8/15 categories improved, p = 0.60.
  - On objects: +0.089 (7/10 improved, p = 0.11).
  - On textures: −0.097 (1/5 improved).
- The pre-registered gate (≥ 0.78 overall) was **not met**.
- Norm-based global scores are therefore not competitive detectors in this regime. We use them below only as calibration subjects.

On VisA (12 categories, 10 splits), image AUROC is 0.894 for P1, 0.895 for P2 and 0.615 for A. Mean pixel AUROC on split 0 is 0.976 (P1) and 0.947 (P2). Image AUROC is below the 0.924 reported for PatchCore-WRN50 on the VisA 1-class protocol by Zou et al. [2022, Table 6], most likely because the wide images are squashed to 224 px. Since FPR depends only on normal images, this does not affect the calibration question.

<!-- Bảng AUROC theo category đưa vào phụ lục: results/stage2_full/report2.md -->

### 4.2 Q1: The χ_d null does not transfer

![Fig. 2](../results/calib/fig2_rho_vs_chi.png)

*Fig. 2. Norm of the PolarReg projector output after 300 steps, pooled over categories and three splits. Training (fit) images sit at the χ_256 target (mean 16.0). Unseen normal images do not.*

| α | χ_256 FPR (hold) | χ_256 FPR (test/good) | conformal FPR (hold) | conformal FPR (test/good) | conformal TPR |
|---|---|---|---|---|---|
| 0.05 | 0.929 | 0.953 | 0.035 | 0.108 | 0.463 |
| 0.10 | 0.945 | 0.965 | 0.088 | 0.181 | 0.590 |

- The regularizer does what it is asked: the KS distance to χ_256 on fit images is 0.28.
- It does so *on the training images*. On held-out normal images the KS distance is 0.92, and the median norm is ≈ 11 (fit ≈ 16, test/defect ≈ 8).
- The behaviour is the same in the pilot run with 100 and 1000 steps (χ FPR 0.84–0.96).
- Interpretation [likely]: with a few hundred images, each seen ≈ 40–270 times (median ≈ 65) in 300 steps of 32 images, the norm constraint is met by memorization rather than by a representation-level property.
- The "calibration-free" claim therefore depends on the training set being large enough that test normals behave like training normals. This is exactly what small-data AD lacks.

### 4.3 Q2: Conformal is valid in-distribution but not on MVTec test/good

![Fig. 1](../results/calib/fig1_fpr_hold_vs_test.png)

*Fig. 1. Per-category FPR at α = 0.10, mean over splits. Points above the dashed diagonal are inflated on test/good.*

| Detector | FPR hold @.05 | FPR test @.05 | FPR hold @.10 | FPR test @.10 | Δ@.10 | #cat ↑ | p (one-sided) |
|---|---|---|---|---|---|---|---|
| P1 PatchCore-WRN50 | 0.042 | 0.092 | 0.093 | 0.195 | +0.102 | 11/15 | 0.013 |
| P2 PatchCore-DINOv2 | 0.042 | 0.073 | 0.095 | 0.157 | +0.061 | 11/15 | 0.037 |
| A raw DINOv2 norm | 0.044 | 0.061 | 0.094 | 0.119 | +0.025 | 6/15 | 0.42 |
| B PolarReg −ρ | 0.035 | 0.108 | 0.088 | 0.181 | +0.093 | 12/15 | 0.0008 |

**Validity in-distribution.**
- On hold, the mean FPR is at or below nominal for every detector.
- Conditional on a calibration set of size n, conformal FPR is Beta(l, n+1−l) with l = ⌊(n+1)α⌋. For 114/116 attainable (detector, category, α) cells (98%), the mean hold FPR lies inside the 90% Beta interval. For test/good the share is 62%, and 29% lie above the upper bound.

**Where the inflation is.** Worst cells at α = 0.10:
- *leather*: 0.70 (P1);
- *wood*: 0.36–0.54 (all four detectors);
- *carpet*: 0.39 (B) and 0.31 (P1);
- *grid*: 0.36 (P2);
- *toothbrush*: 0.26–0.28 (P1, P2).

*Wood* is the only category inflated for every detector. This points to a property of the data rather than of a model.

**A label-free diagnostic.**
- The statistic is the AUROC separating calibration scores from test/good scores, using the detector's own score.
- Control: calib vs hold gives 0.50–0.51 for all detectors.
- Calib vs test/good gives 0.58 (P1), 0.61 (P2), 0.61 (B) and 0.51 (A).
- Across categories, this shift AUROC predicts FPR inflation (Spearman 0.82, 0.67, 0.64, 0.85).
- It needs only unlabeled normal images from deployment, which are cheap to collect at line start-up.
- Cross-detector agreement of the per-category shift is moderate (Spearman 0.06–0.62). The shift is partly in the data (wood, leather) and partly in what each feature space is sensitive to.

### 4.3b Negative control: VisA

![Fig. 4](../results/calib/fig4_mvtec_vs_visa.png)

*Fig. 4. Per-category FPR at α = 0.10 (mean over 10 splits), MVTec AD vs VisA, same pipeline and split protocol.*

| Detector | FPR hold @.05 | FPR test @.05 | FPR hold @.10 | FPR test @.10 | Δ@.10 | #cat ↑ | p (one-sided) | shift AUROC |
|---|---|---|---|---|---|---|---|---|
| P1 PatchCore-WRN50 | 0.045 | 0.044 | 0.098 | 0.098 | −0.001 | 5/12 | 0.48 | 0.52 |
| P2 PatchCore-DINOv2 | 0.047 | 0.048 | 0.103 | 0.099 | −0.004 | 5/12 | 0.69 | 0.52 |
| A raw DINOv2 norm | 0.047 | 0.040 | 0.102 | 0.087 | −0.016 | 4/12 | 0.88 | 0.49 |

- On VisA, FPR on test/good matches FPR on hold for every detector. No (detector, category) cell reaches FPR 0.20 at α = 0.10; the maximum is 0.168. On MVTec AD, 3–5 categories per detector exceed 0.20.
- The hold control again behaves as theory predicts: 100% of attainable cells lie in the 90% Beta interval. For test/good the share is 71%, with 11% above the upper bound, against 62% and 29% on MVTec AD.
- Shift AUROC per category ranges 0.41–0.61. The highest values (pcb1, macaroni2, pipe_fryum: 0.55–0.60) coincide with the mildest FPR excesses (0.15–0.17). Cross-detector agreement is weak (Spearman 0.34–0.56), so we read these as sampling noise rather than a data shift [likely].
- Recalibration (§4.4 protocol) changes nothing on VisA: FPR at α = 0.10 on E is 0.085–0.109 with the training calibration set and 0.090–0.092 with R.

**Interpretation.**
- The pipeline, the split protocol and the detectors are shared between the two datasets. The inflation on MVTec AD therefore cannot be blamed on our code or on conformal calibration itself.
- **Low-level image statistics locate the cause in acquisition.** We computed 15 model-free statistics per normal image (`image_stats.py`, `analyze_imgstats.py`): luminance mean, std and 1st/99th percentiles; mean R, G, B; saturation; Laplacian sharpness; median-filter noise; gradient magnitude; gradient centroid; and border luminance. Image size and colour mode are identical between train and test in every category.
  - A cross-validated logistic classifier on these statistics separates test/good from train/good in **12 of 15 MVTec AD categories** (permutation p ≤ 0.02, median CV AUROC 0.87; carpet 1.00, leather 1.00, screw 1.00, metal_nut 0.98, hazelnut 0.96). It separates them in **0 of 12 VisA categories** (median 0.51).
  - Univariately, 52% of (category, statistic) pairs differ on MVTec AD after Benjamini–Hochberg correction, against 0% on VisA.
  - The differences are global photometric shifts. Leather test normals are more saturated (+3.2 train IQR). Carpet, hazelnut and metal_nut test normals have brighter dark regions and background (+1.7 to +2.7 IQR). Screw test normals are darker (−1.5 to −1.7 IQR).
  - This is consistent with MVTec AD's test normals having been captured under different illumination or camera settings, while VisA's 1-class protocol assigns 90% of each category's normal images to train and 10% to test from one pool [Zou et al., 2022, §4]. The data show the shift but not its physical source [likely].
  - The MVTec AD paper states: "The images were acquired under highly controlled illumination conditions. For some object classes, however, the illumination was altered intentionally to increase variability" [Bergmann et al., 2019, §3]. It does not say which classes, nor whether the variation differs between the training and test sets. It also does not describe how the defect-free test images were acquired relative to the training images.
    - Two observations argue against this deliberate variation as the full explanation. First, we find strong train/test separation in texture categories (carpet, leather, tile, wood), which the quoted sentence does not cover. Second, variation applied to the whole pool should affect train and test alike.
    - We found no report of a systematic photometric difference between the train/good and test/good images of the original MVTec AD. Benchmarks that study illumination shift do so by design: MVTec AD 2 adds brighter and darker test splits, and ShiftBench [Nouri et al., 2026] applies synthetic shifts to MVTec AD test images.
- Image-level separability does **not** predict which MVTec AD categories inflate FPR (Spearman −0.15 to 0.19 across categories, all n.s.). Screw, for example, is perfectly separable by brightness, yet PatchCore's FPR there is not among the worst.
  - The photometric shift is nearly universal on MVTec AD. Whether it inflates FPR depends on how sensitive each detector's features are to it. This matches the moderate cross-detector agreement in §4.3 [likely].
  - It also suggests a practical check that needs no detector at all: compare simple image statistics between calibration and deployment normals.
- Thai & Nguyen [2026] report the same dataset contrast under synthetic corruptions, with a different scorer and few-shot calibration, and leave it unexplained. Our results reproduce the contrast on *clean* images with three further detectors, and the hold control shows it is not a calibration artefact.
- To connect the two results directly, we applied their thresholding rule to our clean scores (`sim_loio.py`). For each split we drew k ∈ {4, 8} support images from calib, 200 times, and alarmed when p = (1 + #{support ≥ s})/(k + 1) ≤ 0.20. Under exchangeability, the expected FAR is 0.200 (k = 4) and 0.111 (k = 8).

  | Detector | MVTec AD hold (k=4/8) | MVTec AD test/good | VisA hold | VisA test/good |
  |---|---|---|---|---|
  | P1 PatchCore-WRN50 | 0.205 / 0.115 | **0.305 / 0.209** (p = 0.011) | 0.201 / 0.111 | 0.212 / 0.115 |
  | P2 PatchCore-DINOv2 | 0.211 / 0.118 | **0.303 / 0.188** (p = 0.004–0.005) | 0.204 / 0.115 | 0.211 / 0.117 |
  | A raw DINOv2 norm | 0.206 / 0.116 | 0.219 / 0.133 (n.s.) | 0.198 / 0.111 | 0.183 / 0.098 |

  - Clean images alone produce an MVTec−VisA gap of 0.07–0.09 for the PatchCore detectors. Thai & Nguyen report a gap of 0.11–0.14 averaged over corruptions.
  - The clean shift therefore plausibly accounts for a large part of their contrast, with corruption adding the rest [likely].
  - This is not a reproduction. Our scores come from memory banks built on the fit split rather than from a k-shot PCA-residual scorer, and they do not report clean VisA FAR, so the two gaps cannot be decomposed exactly.
- Choi [2026] reports fixed-threshold FPRs above nominal before any induced change on M2AD (8.7% at 5%) and AeBAD-S (13.3%). The train/test normal offset may therefore not be unique to MVTec AD among industrial benchmarks; VisA is the exception we can confirm, not necessarily the rule [speculative].
- The practical consequence is that exchangeability has to be checked per dataset. Pooling test normals into calibration, or tuning thresholds on test normals, is harmless on VisA but biased on MVTec AD.

### 4.4 Q3: Recalibration on deployment-condition normals

![Fig. 3](../results/calib/fig3_recalibration.png)

*Fig. 3. FPR at α = 0.10 on E (a random half of test/good), with 200 random R/E partitions per category, using split 0's calibration set. R is the other half (6–30 images).*

| Detector | calib = train/good | calib = train/good ∪ R | calib = R |
|---|---|---|---|
| P1 | 0.212 | 0.146 | **0.082** |
| P2 | 0.154 | 0.143 | **0.083** |
| A | 0.104 | 0.106 | **0.083** |
| B | 0.173 | 0.143 | **0.081** |

- Calibrating on deployment-condition normals restores validity for every detector.
- Pooling them with the larger training calibration set dilutes them and does not.

Cost:
- With |R| = 6–30, α = 0.10 is attainable in 93% of categories, but α = 0.05 only in 27%.
- TPR at α = 0.10 drops slightly with the R-only threshold (e.g. P1: 0.968 → 0.903), because the smaller calibration set gives a coarser, more conservative quantile.

## 5. Discussion and recommendations

1. **Do not rely on regularizer-induced theoretical nulls when the encoder is trained on few images.** Check them on held-out normals; in our setting they fail by an order of magnitude.
2. **Report FPR at fixed α on held-out normals and on deployment-condition normals, plus the smallest attainable α.** With MVTec's 12–78 calibration images per category, α = 1% cannot be certified at all.
3. **Treat the calib-vs-deployment shift AUROC as a start-up check.** If it is clearly above 0.5, recalibrate on deployment normals instead of pooling them with training normals.
4. PatchCore, the strongest detector, is also among the most affected by the train/test normal shift on MVTec AD. High AUROC does not imply a transferable threshold.
5. **Do not generalize from one benchmark.** The same check gives opposite answers on MVTec AD and VisA. Whether test normals are exchangeable with training normals is a property of each dataset's collection, and it should be tested rather than assumed.

**Limitations.**
- Two datasets and one ViT size. B (PolarReg) was run on MVTec AD only.
- P1 uses a 10% coreset on MVTec AD and the full memory bank on VisA. This changes absolute scores, not the hold-vs-test comparison, which is paired within each dataset.
- B was trained for one configuration, without hyperparameter search. A larger or differently regularized fine-tune might generalize its norms better [speculative].
- Test/good has only 12–60 images per category, so per-category FPR is noisy. The 10 splits share one test set.
- §4.4 uses half of test/good for calibration, so FPR there is estimated on 6–30 images.
- We did not try covariate-shift weighted conformal [Tibshirani et al., 2019].
- Image statistics show that MVTec AD's test normals differ photometrically from its training normals, but not why (lighting, session, camera settings); only the dataset authors could confirm. MVTec LOCO and MVTec AD 2 would show whether the shift recurs in other MVTec acquisitions.

## 6. Reproducibility

Code: `run_stage1.py` (P1, P2, A; `--dataset visa` for VisA), `sim_loio.py` (§4.3b few-shot rule), `image_stats.py` + `analyze_imgstats.py` (§4.3b image statistics), `run_stage2.py` + `polarreg.py` (B), `analyze_calib.py` (§4.2–4.4), `make_figs.py`.

Compute (one Kaggle T4):
- stage 1: 3.0 h for 10 splits;
- B: 1.7 h (pilot, split 0, 1000 steps) + 1.0 h (splits 1–2, 300 steps);
- VisA stage 1: 1.7 h for 10 splits (full memory bank);
- image statistics: 0.5 h CPU for 13,717 normal images.

## References

- Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.
- Araz, J. Y., & Spannowsky, M. (2026). Conformal calibration and look-elsewhere effect in anomaly detection for new-physics searches. arXiv:2606.13780.
- Balestriero, R., & LeCun, Y. (2025). LeJEPA: Provable and scalable self-supervised learning without the heuristics. arXiv:2511.08544.
- Bates, S., Candès, E., Lei, L., Romano, Y., & Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1), 149–178.
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2021). The MVTec anomaly detection dataset. *IJCV*.
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2022). Beyond dents and scratches: Logical constraints in unsupervised anomaly detection and localization. *IJCV*.
- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD — a comprehensive real-world dataset for unsupervised anomaly detection. *CVPR*.
- Choi, J. (2026). Adapt to the light, not to the defects: Anchored threshold recalibration for visual anomaly detection. arXiv:2612.09701.
- Damm, S., Laszkiewicz, M., Lederer, J., & Fischer, A. (2025). AnomalyDINO: Boosting patch-based few-shot anomaly detection with DINOv2. *WACV*. arXiv:2405.14529.
- Das, R., & Chaudhari, P. (2026). LeJEPA features are not isotropic, and should not be. arXiv:2611.31216.
- Deng, J. (2026). Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection. arXiv:2608.15090.
- Heckler-Kram, L., Neudeck, J.-H., Scheler, U., König, R., & Steger, C. (2026). The MVTec AD 2 dataset: Advanced scenarios for unsupervised anomaly detection. *IJCV*, 134, 175. doi:10.1007/s11263-026-02743-0. arXiv:2503.21622.
- Laxhammar, R., & Falkman, G. (2015). Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories. *Annals of Mathematics and Artificial Intelligence*, 74(1–2), 67–94.
- Nouri, F., Talemi, N. A., Afghah, F., Camp, J., & Kashiani, H. (2026). ShiftBench: A robustness benchmark for industrial visual anomaly detection under distribution shift. arXiv:2612.00491.
- Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. *TMLR*.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall in industrial anomaly detection. *CVPR*.
- Thai, G. H., & Nguyen, T. A. (2026). How many categories are enough? Distribution-free certification limits for few-shot anomaly thresholds. arXiv:2610.00236.
- Tibshirani, R. J., Foygel Barber, R., Candès, E., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*, PMLR 25, 475–490.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Zhang, J., Wen, X., & Chen, Y. (2026). CertDefect: Sharing normal images for reliable industrial inspection. arXiv:2612.08863.
- Zhang, J., Zhang, W., Low, F. W., Mun, H. K., Tan, P., & Hum, Y. C. (2026). Data-usage protocols in industrial anomaly detection: A critical review. arXiv:2612.03819.
- Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). SPot-the-difference self-supervised pre-training for anomaly detection and segmentation. *ECCV*.

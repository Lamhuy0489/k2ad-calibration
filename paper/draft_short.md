<!-- Bản rút gọn v1 (2026-12-21) từ paper/draft.md, nhắm khoảng 8 trang LNCS. Bản đầy đủ giữ làm phụ lục hoặc bản mở rộng.
     Đổi so với bản đầy đủ: câu chuyện xoay quanh Q2 (lệch train/test); Q1 (PolarReg) thành phát hiện phụ; viết văn xuôi; bỏ Fig. 1 và Fig. 3 (đã có trong bảng); gộp bảng MVTec và VisA.
     Mọi con số giữ nguyên như bản đầy đủ. -->

# Calibrated on Train, Inflated on Test: Non-Exchangeable Normals in Industrial Anomaly Detection Benchmarks

**Abstract.** Industrial anomaly detectors are ranked by threshold-free AUROC, but a production line needs a threshold with a controlled false-alarm rate. The standard tool, split-conformal calibration on held-out normal images, is valid only if calibration and deployment normals are exchangeable. We test this assumption on the clean official splits of MVTec AD (15 categories), VisA (12) and MPDD (6), using 10 random splits of the training normals and three detectors: PatchCore with WideResNet-50 or DINOv2 features, and the class-token norm of DINOv2.

On held-out training normals, conformal thresholds are valid on both datasets (FPR 0.093–0.103 at α = 0.10). On MVTec AD's official test normals, the same thresholds give FPR up to 0.195 (one-sided Wilcoxon over categories, p = 0.013 for PatchCore-WRN50), and up to 0.70 in single categories. On VisA they remain valid (0.087–0.099, p ≥ 0.48). MPDD is intermediate: a smaller excess (+0.03 to +0.05) concentrated in two of six categories. A logistic classifier on 15 simple photometric statistics separates MVTec AD test normals from training normals in 12 of 15 categories, MPDD's in 3 of 6, and VisA's in none, which locates the shift in image acquisition rather than in the models. Applying the few-shot rule of a recent study to our clean scores reproduces most of the MVTec-vs-VisA gap that study reported under synthetic corruption. Recalibrating on 6–30 deployment-condition normals restores validity; pooling them with training normals does not.

As a secondary result, the χ_d null of the JEPA regularizer PolarReg, claimed to need no calibration data, fails after fine-tuning on 36–234 normal images: it flags 93–95% of held-out normals at nominal α = 0.05–0.10. We recommend that benchmarks report FPR at fixed α on held-out and deployment-condition normals, and test exchangeability per dataset.

## 1. Introduction

Image-level AUROC of memory-bank methods such as PatchCore [Roth et al., 2022] exceeds 0.97 on MVTec AD [Bergmann et al., 2019; 2021]. AUROC, however, is invariant to monotone transformations of the score and says nothing about the operating point. A production line needs a threshold that rejects at most a fraction α of good parts.

Two routes lead to such a threshold. A *theoretical null* specifies the distribution of normal scores in advance; PolarReg [Das & Chaudhari, 2026], for example, trains embedding norms toward a χ_d law and tests its lower tail "without calibration data". An *empirical null* uses scores of held-out normal images, turned into p-values by split-conformal inference [Vovk et al., 2005; Bates et al., 2023]. The empirical route is guaranteed only when calibration and deployment normals are exchangeable.

Recent work shows that false-alarm control breaks under synthetic corruption and illumination change [Thai & Nguyen, 2026; Choi, 2026; Heckler-Kram et al., 2026]. Thai & Nguyen [2026] further observe that MVTec AD is anti-conservative under every corruption they apply, while VisA is conservative, and leave the reason open. No study has asked whether the *clean* official test normals of these benchmarks are exchangeable with their training normals. This is the default assumption of any protocol that calibrates on training normals and evaluates on test normals, or pools the two.

**Contributions.**
1. A paired protocol that measures FPR at fixed α on held-out training normals (a same-distribution control) and on official test normals, over 10 splits and three detectors.
2. Evidence that MVTec AD's clean test normals are not exchangeable with its training normals, while VisA's are. Simple image statistics separate the two in 12 of 15 MVTec AD categories and none of VisA's. This offers a candidate explanation for the dataset contrast of Thai & Nguyen [2026], which we support with a simulation of their rule.
3. A label-free score-shift diagnostic that predicts per-category FPR inflation, and a confirmation that recalibrating on a few deployment normals restores validity.
4. Negative evidence that a regularizer-induced χ_d null transfers to small-data fine-tuning.

## 2. Related Work

**Conformal anomaly detection.** Split-conformal p-values control the marginal FPR under exchangeability [Vovk et al., 2005; Laxhammar & Falkman, 2015; Bates et al., 2023]. Conditional on the calibration set, the FPR follows a Beta law [Vovk, 2012]. Under covariate shift, validity can be restored by likelihood-ratio weighting [Tibshirani et al., 2019].

**False-alarm calibration in industrial AD.** Bergmann et al. [2021] select thresholds on anomaly-free validation images and caution that validation and test FPR may differ. Deng [2026] derives tolerance-limit sample sizes: 150 normals certify only FAR ≥ 1.98% at 95% confidence. Thai & Nguyen [2026] show that few-shot target-only calibration is resolution-limited and fragile under synthetic corruption, and bound the number of categories needed for certification. Choi [2026] recalibrates thresholds online from unlabeled score streams; his no-change conditions already exceed nominal FPR on M2AD (8.7% at 5%) and AeBAD-S (13.3%), an offset he does not analyse. MVTec AD 2 [Heckler-Kram et al., 2026] and ShiftBench [Nouri et al., 2026] introduce illumination and synthetic shifts *by design*. Our study differs in measuring the clean official splits against a same-distribution control.

**JEPA regularizers.** LeJEPA [Balestriero & LeCun, 2025] regularizes embeddings toward an isotropic Gaussian. PolarReg [Das & Chaudhari, 2026] instead matches the norm to χ_d and the directions to a uniform law, and reports calibration-free OOD detection at ImageNet scale.

## 3. Setup

**Data.** MVTec AD (15 categories), VisA (12 categories, official 1-class split [Zou et al., 2022]) and MPDD (6 categories [Jezek et al., 2021]). Images are resized to 224×224 without cropping. For each category, train/good is split 10 times at random into *fit* (60%), *calib* (20%) and *hold* (20%). Calib sizes are 12–78 (MVTec AD), 90–181 (VisA) and 11–58 (MPDD). Test/good has 12–60, 50–101 and 26–32 images per category, respectively.

**Detectors.** P1 is PatchCore with WideResNet-50 layer2+3 features (10% coreset on MVTec AD, full bank on VisA and MPDD) and max patch nearest-neighbour distance. P2 applies the same scoring to DINOv2 ViT-S/14 patch tokens with cosine distance. A is the negative norm of the concatenated class tokens of DINOv2 blocks 10 and 11. Banks are built on fit. Image AUROC is 0.978 / 0.970 / 0.751 (P1/P2/A) on MVTec AD and 0.894 / 0.895 / 0.615 on VisA and 0.875 / 0.914 / 0.514 on MPDD (Zou et al. [2022] report 0.924 for P1 on VisA; our lower value is likely due to squashing wide images to 224 px).

**Thresholds and tests.** The conformal p-value is p = (1 + #{s_cal ≥ s})/(n_cal + 1); an image is flagged if p ≤ α. The smallest attainable α is 1/(n_cal + 1), so α = 0.01 is unattainable in every MVTec AD category; we report α ∈ {0.05, 0.10}. Paired tests are one-sided Wilcoxon signed-rank on per-category means over splits; the splits share one test set and are not independent replicates.

## 4. Results

### 4.1 Valid on held-out normals, inflated on MVTec AD test normals

**Table 1.** Conformal FPR at α = 0.10 (mean over categories and splits). Δ = test − hold; p: one-sided Wilcoxon over categories; shift: AUROC(calib vs test/good) using the detector's own score.

| | MVTec AD hold | MVTec AD test | Δ | p | shift | VisA hold | VisA test | Δ | p | shift |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 PatchCore-WRN50 | 0.093 | **0.195** | +0.102 | 0.013 | 0.58 | 0.098 | 0.098 | −0.001 | 0.48 | 0.52 |
| P2 PatchCore-DINOv2 | 0.095 | **0.157** | +0.061 | 0.037 | 0.61 | 0.103 | 0.099 | −0.004 | 0.69 | 0.52 |
| A DINOv2 norm | 0.094 | 0.119 | +0.025 | 0.42 | 0.51 | 0.102 | 0.087 | −0.016 | 0.88 | 0.49 |

![Fig. 1](../results/calib/fig4_mvtec_vs_visa.png)

*Fig. 1. Per-category FPR at α = 0.10, MVTec AD (blue), VisA (orange) and MPDD (green), same pipeline and splits.*

**MPDD.** With the same pipeline, FPR at α = 0.10 rises from 0.074 (hold) to 0.124 on test normals for P1 (4/6 categories up, p = 0.22) and from 0.068 to 0.100 for P2 (4/6, p = 0.078); A is unchanged (0.082 vs 0.084). Shift AUROC is 0.575 (P1) and 0.560 (P2), against 0.50–0.51 for hold. The excess concentrates in *tubes* (P1: 0.33, shift AUROC 0.85) and, for P2, *metal_plate* (0.16). With six categories the smallest attainable one-sided Wilcoxon p is 1/64, so MPDD cannot settle the question on its own; it sits between MVTec AD and VisA. MPDD was collected under "complex conditions" with varying part position and orientation [Jezek et al., 2021], and a later study describes its test set as varying in viewpoint, lighting and background; whether this variation differs between its train and test splits by design is not stated in the dataset's README. <!-- [CHECK] Đọc bài Jezek et al. 2021 (IEEE) để biết test có được chụp khác train có chủ đích không. -->

On held-out training normals the thresholds are valid on both datasets. The finite-sample check agrees: for 98% (MVTec AD) and 100% (VisA) of attainable (detector, category, α) cells, the mean hold FPR lies within the 90% interval of the conformal Beta law. On MVTec AD's test normals the same thresholds over-reject for both PatchCore variants. The excess concentrates in a few categories: leather (0.70, P1), wood (0.36–0.54 for all detectors), carpet (0.31, P1), grid (0.36, P2) and toothbrush (0.26–0.28). No VisA cell exceeds 0.17.

The calib-vs-test shift AUROC is 0.50–0.51 for the calib-vs-hold control and predicts per-category inflation on MVTec AD (Spearman 0.82, 0.67, 0.85 for P1, P2, A). It requires only unlabeled deployment normals and can serve as a start-up check.

### 4.2 The shift is visible in image statistics

We computed 15 model-free statistics per normal image: luminance mean, standard deviation and 1st/99th percentiles; mean R, G, B; saturation; Laplacian sharpness; median-filter noise; gradient magnitude and centroid; and border luminance. Image size and colour mode are identical between train and test in every category. A logistic classifier, cross-validated 5×5 and compared with 50 label permutations, separates test/good from train/good in **12 of 15 MVTec AD categories** (p ≤ 0.02; median AUROC 0.87; carpet, leather and screw ≈ 1.00), in **3 of 6 MPDD categories** (metal_plate 0.96, tubes 0.90, bracket_black 0.68) and in **0 of 12 VisA categories** (median 0.51). After Benjamini–Hochberg correction, 52% of MVTec AD (category, statistic) pairs differ, against 0% for VisA.

The differences are global photometric shifts: leather test normals are more saturated (+3.2 training IQR), carpet, hazelnut and metal_nut have brighter dark regions and backgrounds (+1.7 to +2.7 IQR), and screw is darker (−1.5 IQR). On MPDD, *tubes* test normals are shifted in position (gradient centroid −1.2 IQR), the category where P1's FPR is most inflated; this agrees with Choi's [2026] remark that MPDD test scores sit above calibration scores. The MVTec AD paper states that illumination was "altered intentionally to increase variability" for some object classes [Bergmann et al., 2019, §3], without naming them. Deliberate variation applied to the whole pool should affect train and test alike, and the strongest separation here is in texture categories, so this statement does not explain our finding. VisA's 1-class protocol assigns 90%/10% of a single pool of normals to train and test [Zou et al., 2022].

Image-level separability does not predict which MVTec AD categories inflate FPR (Spearman −0.15 to 0.19, n.s.): screw is perfectly separable yet not among the worst cases. The photometric shift is nearly universal on MVTec AD; whether it inflates FPR depends on how sensitive a detector's features are to it.

**Link to synthetic-corruption results.** We applied the few-shot rule of Thai & Nguyen [2026] to our clean scores: k ∈ {4, 8} support images drawn from calib (200 draws per split) and a flag when (1 + #{support ≥ s})/(k + 1) ≤ 0.20. The expected FPR under exchangeability is 0.200 and 0.111.

**Table 2.** FPR of the few-shot rank rule on clean images (k = 4 / k = 8).

| | MVTec AD hold | MVTec AD test | VisA hold | VisA test |
|---|---|---|---|---|
| P1 | 0.205 / 0.115 | **0.305 / 0.209** | 0.201 / 0.111 | 0.212 / 0.115 |
| P2 | 0.211 / 0.118 | **0.303 / 0.188** | 0.204 / 0.115 | 0.211 / 0.117 |
| A | 0.206 / 0.116 | 0.219 / 0.133 | 0.198 / 0.111 | 0.183 / 0.098 |

On MPDD the same rule gives 0.258 / 0.157 (P1) and 0.235 / 0.137 (P2) on test normals against 0.19 / 0.10 on hold, again between the two other datasets. Clean images alone produce an MVTec−VisA gap of 0.07–0.09 for PatchCore (p ≤ 0.011 for test > hold on MVTec AD), compared with 0.11–0.14 reported under corruption. The clean shift plausibly accounts for much of that contrast. This is not a reproduction: our scorers and their PCA-residual scorer differ, and they do not report clean VisA FPR.

### 4.3 Recalibration on deployment normals

We split MVTec AD test/good into two random halves, R (6–30 images) and E, 200 times per category, and measured FPR on E at α = 0.10.

**Table 3.** FPR on E at α = 0.10 by calibration set (MVTec AD; B is the PolarReg detector of §4.4).

| Calibration set | P1 | P2 | A | B |
|---|---|---|---|---|
| train/good | 0.212 | 0.154 | 0.104 | 0.173 |
| train/good ∪ R | 0.146 | 0.143 | 0.106 | 0.143 |
| R only | **0.082** | **0.083** | **0.083** | **0.081** |

Calibrating on deployment-condition normals restores validity; pooling them with the larger training set dilutes them and does not. The cost is resolution: α = 0.05 is attainable in only 27% of categories with |R|, and P1's TPR at α = 0.10 falls from 0.968 to 0.903. On VisA, recalibration changes nothing (0.085–0.109 vs 0.090–0.092), as expected for exchangeable data.

### 4.4 A theoretical null that does not transfer

We fine-tuned DINOv2 ViT-S/14 (last four blocks) with PolarReg (η_ρ = 3, η_û = 2; our reimplementation, as no code is public) on the fit split of each MVTec AD category, for 300 steps chosen on a pilot split and fixed for two confirmatory splits. Score B is the negative norm ρ of the 256-d projector output.

![Fig. 2](../results/calib/fig2_rho_vs_chi.png)

*Fig. 2. Projector norm after 300 steps. Fit images match the χ_256 target (mean 16.0); unseen normals do not (median ≈ 11).*

The regularizer reaches its target on the training images (KS distance 0.28 to χ_256), but not on held-out normals (KS 0.92). The χ_256 threshold flags 92.9% and 94.5% of hold images at α = 0.05 and 0.10, and the pilot with 100 and 1000 steps behaves the same (0.84–0.96). With each image seen about 65 times, the norm constraint appears to be met by memorization rather than as a property of the representation. Conformal calibration of the same score is valid on hold (0.035 / 0.088) and inflated on MVTec AD test normals (0.108 / 0.181, p = 0.0008). As a detector, B reaches AUROC 0.778, not significantly above A (0.751, p = 0.60).

## 5. Discussion

The clean official splits of three benchmarks behave differently: VisA's test normals are exchangeable with its training normals, MVTec AD's are not, and MPDD's are partly shifted in two categories. Protocols that calibrate on training normals and report test FPR, or that pool test normals into calibration, therefore inherit a dataset-specific bias. Choi's no-change results on M2AD and AeBAD-S suggest that MVTec AD may not be alone. PatchCore, the most accurate detector, is also among the most affected, so high AUROC does not imply a transferable threshold.

We recommend that small-data AD studies (i) report FPR at fixed α on held-out and on deployment-condition normals together with the smallest attainable α; (ii) check exchangeability per dataset, using a score-shift AUROC or simple image statistics; (iii) recalibrate on deployment normals rather than pool them; and (iv) validate any theoretical null on held-out normals before relying on it.

**Limitations.** Three datasets (MPDD with only six categories) and one ViT size; PolarReg was run on MVTec AD only, in one configuration. P1 uses a coreset on MVTec AD and a full bank on VisA; comparisons are paired within each dataset. Test/good is small (12–60 images per MVTec AD category) and shared across splits. Image statistics show that the MVTec AD test normals differ, but not why; only the dataset authors can confirm the acquisition history. We did not evaluate weighted conformal prediction [Tibshirani et al., 2019] or other benchmarks such as M2AD, AeBAD and MVTec AD 2. A pre-registered attempt at label-free recalibration by weighted conformal prediction on image statistics restored FPR on MVTec AD (0.108) but halved TPR, because heavily shifted test images receive weights too large to be flagged and image statistics partly encode defects (`paper/prereg_wconf.md`).

**Code and data.** All code, per-image scores and analysis scripts: https://github.com/Lamhuy0489/k2ad-calibration. <!-- Ẩn danh hóa nếu hội nghị chấm mù hai chiều. -->

## References

- Balestriero, R., & LeCun, Y. (2025). LeJEPA: Provable and scalable self-supervised learning without the heuristics. arXiv:2511.08544.
- Bates, S., Candès, E., Lei, L., Romano, Y., & Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1), 149–178.
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2021). The MVTec anomaly detection dataset. *IJCV*.
- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD — a comprehensive real-world dataset for unsupervised anomaly detection. *CVPR*.
- Choi, J. (2026). Adapt to the light, not to the defects: Anchored threshold recalibration for visual anomaly detection. arXiv:2612.09701.
- Das, R., & Chaudhari, P. (2026). LeJEPA features are not isotropic, and should not be. arXiv:2611.31216.
- Deng, J. (2026). Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection. arXiv:2608.15090.
- Heckler-Kram, L., Neudeck, J.-H., Scheler, U., König, R., & Steger, C. (2026). The MVTec AD 2 dataset: Advanced scenarios for unsupervised anomaly detection. *IJCV*, 134, 175.
- Jezek, S., Jonak, M., Burget, R., Dvorak, P., & Skotak, M. (2021). Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions. *ICUMT*, 66–71. doi:10.1109/ICUMT54235.2021.9631567.
- Laxhammar, R., & Falkman, G. (2015). Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories. *Annals of Mathematics and Artificial Intelligence*, 74(1–2), 67–94.
- Nouri, F., Talemi, N. A., Afghah, F., Camp, J., & Kashiani, H. (2026). ShiftBench: A robustness benchmark for industrial visual anomaly detection under distribution shift. arXiv:2612.00491.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall in industrial anomaly detection. *CVPR*.
- Thai, G. H., & Nguyen, T. A. (2026). How many categories are enough? Distribution-free certification limits for few-shot anomaly thresholds. arXiv:2610.00236.
- Tibshirani, R. J., Foygel Barber, R., Candès, E., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*, PMLR 25, 475–490.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). SPot-the-difference self-supervised pre-training for anomaly detection and segmentation. *ECCV*.

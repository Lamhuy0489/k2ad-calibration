# Phân tích hiệu chuẩn (hướng bài viết)

Detector: P1_wrn_max = PatchCore-WRN, P2_dino_top1 = PatchCore-DINO, A_clscat_neg = A: |CLS| DINOv2, B_proj_neg = B: -rho PolarReg
Lần chia: P1/P2/A 10 lần chia; B 3 lần chia (bước 300).

## E1. FPR conformal: hold (cùng miền với calib) vs test/good chính thức

| det          |   fpr_hold@0.05 |   fpr_test@0.05 |   tpr@0.05 |   fpr_hold@0.1 |   fpr_test@0.1 |   tpr@0.1 |
|:-------------|----------------:|----------------:|-----------:|---------------:|---------------:|----------:|
| A_clscat_neg |           0.044 |           0.061 |      0.376 |          0.094 |          0.119 |     0.494 |
| B_proj_neg   |           0.035 |           0.108 |      0.463 |          0.088 |          0.181 |     0.590 |
| P1_wrn_max   |           0.042 |           0.092 |      0.870 |          0.093 |          0.195 |     0.966 |
| P2_dino_top1 |           0.042 |           0.073 |      0.846 |          0.095 |          0.157 |     0.942 |

Kiểm định theo cặp trên category (trung bình qua lần chia), FPR_test > FPR_hold:

- A: |CLS| DINOv2: Δ = +0.025, 6/15 category tăng, p = 0.4235
- B: -rho PolarReg: Δ = +0.093, 12/15 category tăng, p = 0.0008
- PatchCore-WRN: Δ = +0.102, 11/15 category tăng, p = 0.0128
- PatchCore-DINO: Δ = +0.061, 11/15 category tăng, p = 0.0365

FPR test/good ở α = 0.10 theo category:

| cat        |   A_clscat_neg |   B_proj_neg |   P1_wrn_max |   P2_dino_top1 |
|:-----------|---------------:|-------------:|-------------:|---------------:|
| bottle     |          0.205 |        0.083 |        0.035 |          0.045 |
| cable      |          0.122 |        0.126 |        0.093 |          0.116 |
| capsule    |          0.109 |        0.087 |        0.091 |          0.091 |
| carpet     |          0.004 |        0.393 |        0.314 |          0.114 |
| grid       |          0.086 |        0.111 |        0.138 |          0.357 |
| hazelnut   |          0.015 |        0.142 |        0.048 |          0.107 |
| leather    |          0.178 |        0.365 |        0.703 |          0.253 |
| metal_nut  |          0.109 |        0.030 |        0.145 |          0.023 |
| pill       |          0.069 |        0.128 |        0.115 |          0.085 |
| screw      |          0.107 |        0.041 |        0.205 |          0.141 |
| tile       |          0.030 |        0.141 |        0.042 |          0.048 |
| toothbrush |          0.108 |        0.111 |        0.283 |          0.258 |
| transistor |          0.242 |        0.133 |        0.102 |          0.157 |
| wood       |          0.363 |        0.544 |        0.442 |          0.453 |
| zipper     |          0.031 |        0.281 |        0.172 |          0.103 |

## E2. Vi phạm exchangeability: AUROC(calib vs test/good) bằng chính điểm số

0.5 = exchangeable; > 0.5 = test/good có điểm cao hơn calib (bị đẩy về phía bất thường). Đối chứng: AUROC(calib vs hold) nên ≈ 0.5.

| det          |   hold_auroc |   shift_auroc |
|:-------------|-------------:|--------------:|
| A_clscat_neg |        0.504 |         0.514 |
| B_proj_neg   |        0.506 |         0.608 |
| P1_wrn_max   |        0.506 |         0.580 |
| P2_dino_top1 |        0.513 |         0.612 |

- A: |CLS| DINOv2: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.85 (p = 0.000)
- B: -rho PolarReg: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.64 (p = 0.010)
- PatchCore-WRN: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.82 (p = 0.000)
- PatchCore-DINO: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.67 (p = 0.006)

Shift AUROC theo category:

| cat        |   A_clscat_neg |   B_proj_neg |   P1_wrn_max |   P2_dino_top1 |
|:-----------|---------------:|-------------:|-------------:|---------------:|
| bottle     |          0.631 |        0.539 |        0.620 |          0.530 |
| cable      |          0.493 |        0.542 |        0.465 |          0.525 |
| capsule    |          0.532 |        0.485 |        0.506 |          0.571 |
| carpet     |          0.361 |        0.772 |        0.672 |          0.672 |
| grid       |          0.493 |        0.486 |        0.532 |          0.745 |
| hazelnut   |          0.370 |        0.645 |        0.356 |          0.501 |
| leather    |          0.621 |        0.697 |        0.931 |          0.801 |
| metal_nut  |          0.536 |        0.489 |        0.528 |          0.555 |
| pill       |          0.530 |        0.484 |        0.550 |          0.492 |
| screw      |          0.493 |        0.488 |        0.629 |          0.610 |
| tile       |          0.431 |        0.481 |        0.455 |          0.530 |
| toothbrush |          0.558 |        0.699 |        0.558 |          0.734 |
| transistor |          0.652 |        0.602 |        0.573 |          0.621 |
| wood       |          0.648 |        0.898 |        0.674 |          0.756 |
| zipper     |          0.361 |        0.819 |        0.645 |          0.541 |

Tương quan Spearman của shift AUROC giữa các detector (cao = shift do dữ liệu, không do mô hình):

| det          |   A_clscat_neg |   B_proj_neg |   P1_wrn_max |   P2_dino_top1 |
|:-------------|---------------:|-------------:|-------------:|---------------:|
| A_clscat_neg |          1.000 |        0.064 |        0.268 |          0.386 |
| B_proj_neg   |          0.064 |        1.000 |        0.607 |          0.421 |
| P1_wrn_max   |          0.268 |        0.607 |        1.000 |          0.621 |
| P2_dino_top1 |          0.386 |        0.421 |        0.621 |          1.000 |

## E3. Phương sai hữu hạn mẫu trên hold so với lý thuyết Beta của conformal

- Cặp (detector, category, α) đạt được: 116/120 (còn lại n_cal quá nhỏ cho α).
- FPR hold trung bình nằm trong khoảng 90% Beta: 0.98. FPR test/good: trong khoảng 0.62, vượt trên q95 0.29.
- Lưu ý: emp_mean là trung bình 10 (B: 3) lần chia nên hẹp hơn khoảng Beta của một lần; đây là kiểm tra lỏng (bảo thủ theo hướng chấp nhận).

| det          |   theo_mean |   emp_mean_hold |   emp_sd_hold |   emp_mean_test |
|:-------------|------------:|----------------:|--------------:|----------------:|
| A_clscat_neg |       0.066 |           0.071 |         0.051 |           0.093 |
| B_proj_neg   |       0.066 |           0.064 |         0.040 |           0.149 |
| P1_wrn_max   |       0.066 |           0.070 |         0.052 |           0.149 |
| P2_dino_top1 |       0.066 |           0.071 |         0.050 |           0.119 |

## E4. Hiệu chỉnh lại bằng ảnh normal miền đích (một nửa test/good, 200 lần chia R/E)

R ∩ E = ∅; FPR đo trên E, TPR trên mọi ảnh lỗi. Chỉ tính khi α đạt được với n_cal.

|                                 |   ('fpr', 0.05) |   ('fpr', 0.1) |   ('tpr', 0.05) |   ('tpr', 0.1) |
|:--------------------------------|----------------:|---------------:|----------------:|---------------:|
| ('A_clscat_neg', 'target_R')    |           0.035 |          0.083 |           0.220 |          0.442 |
| ('A_clscat_neg', 'train+R')     |           0.063 |          0.106 |           0.381 |          0.491 |
| ('A_clscat_neg', 'train_calib') |           0.079 |          0.104 |           0.391 |          0.489 |
| ('B_proj_neg', 'target_R')      |           0.041 |          0.081 |           0.315 |          0.465 |
| ('B_proj_neg', 'train+R')       |           0.074 |          0.143 |           0.466 |          0.559 |
| ('B_proj_neg', 'train_calib')   |           0.110 |          0.173 |           0.503 |          0.591 |
| ('P1_wrn_max', 'target_R')      |           0.038 |          0.082 |           0.842 |          0.903 |
| ('P1_wrn_max', 'train+R')       |           0.075 |          0.146 |           0.934 |          0.946 |
| ('P1_wrn_max', 'train_calib')   |           0.102 |          0.212 |           0.943 |          0.968 |
| ('P2_dino_top1', 'target_R')    |           0.040 |          0.083 |           0.642 |          0.887 |
| ('P2_dino_top1', 'train+R')     |           0.073 |          0.143 |           0.899 |          0.918 |
| ('P2_dino_top1', 'train_calib') |           0.087 |          0.154 |           0.920 |          0.946 |

Tỉ lệ (detector, category) đạt được α (target_R thường quá nhỏ cho α = 0.05):

| variant     |   0.05 |   0.1 |
|:------------|-------:|------:|
| target_R    |  0.267 | 0.933 |
| train+R     |  0.933 | 1.000 |
| train_calib |  0.933 | 1.000 |

## E5. Null lý thuyết chi_256 (PolarReg) vs conformal cho B (3 lần chia, bước 300)

|   alpha |   chi_fpr_hold |   chi_fpr_test |   chi_tpr |   conf_fpr_hold |   conf_fpr_test |   conf_tpr |   rho_med_calib |   rho_med_testgood |
|--------:|---------------:|---------------:|----------:|----------------:|----------------:|-----------:|----------------:|-------------------:|
|   0.050 |          0.929 |          0.953 |     0.975 |           0.035 |           0.108 |      0.463 |          11.086 |             10.549 |
|   0.100 |          0.945 |          0.965 |     0.980 |           0.088 |           0.181 |      0.590 |          11.086 |             10.549 |

√256 = 16; chi_256 q0.05 = 14.83, q0.10 = 15.08.

# Phân tích hiệu chuẩn (hướng bài viết)

Detector: P1_wrn_max = PatchCore-WRN, P2_dino_top1 = PatchCore-DINO, A_clscat_neg = A: |CLS| DINOv2, B_proj_neg = B: -rho PolarReg
Lần chia: P1/P2/A 10 lần chia; B 0 lần chia (bước 300).

## E1. FPR conformal: hold (cùng miền với calib) vs test/good chính thức

| det          |   fpr_hold@0.05 |   fpr_test@0.05 |   tpr@0.05 |   fpr_hold@0.1 |   fpr_test@0.1 |   tpr@0.1 |
|:-------------|----------------:|----------------:|-----------:|---------------:|---------------:|----------:|
| A_clscat_neg |           0.030 |           0.021 |      0.053 |          0.082 |          0.084 |     0.162 |
| P1_wrn_max   |           0.034 |           0.069 |      0.472 |          0.074 |          0.124 |     0.742 |
| P2_dino_top1 |           0.028 |           0.032 |      0.421 |          0.068 |          0.100 |     0.717 |

Kiểm định theo cặp trên category (trung bình qua lần chia), FPR_test > FPR_hold:

- A: |CLS| DINOv2: Δ = +0.002, 3/6 category tăng, p = 0.4219
- PatchCore-WRN: Δ = +0.050, 4/6 category tăng, p = 0.2188
- PatchCore-DINO: Δ = +0.032, 4/6 category tăng, p = 0.0781

FPR test/good ở α = 0.10 theo category:

| cat           |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:--------------|---------------:|-------------:|---------------:|
| bracket_black |          0.094 |        0.034 |          0.134 |
| bracket_brown |          0.104 |        0.173 |          0.100 |
| bracket_white |          0.023 |        0.107 |          0.083 |
| connector     |          0.130 |        0.067 |          0.070 |
| metal_plate   |          0.104 |        0.031 |          0.162 |
| tubes         |          0.047 |        0.331 |          0.050 |

## E2. Vi phạm exchangeability: AUROC(calib vs test/good) bằng chính điểm số

0.5 = exchangeable; > 0.5 = test/good có điểm cao hơn calib (bị đẩy về phía bất thường). Đối chứng: AUROC(calib vs hold) nên ≈ 0.5.

| det          |   hold_auroc |   shift_auroc |
|:-------------|-------------:|--------------:|
| A_clscat_neg |        0.499 |         0.546 |
| P1_wrn_max   |        0.505 |         0.575 |
| P2_dino_top1 |        0.506 |         0.560 |

- A: |CLS| DINOv2: Spearman(shift_auroc, FPR_test − FPR_hold) = -0.66 (p = 0.156)
- PatchCore-WRN: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.71 (p = 0.111)
- PatchCore-DINO: Spearman(shift_auroc, FPR_test − FPR_hold) = -0.26 (p = 0.623)

Shift AUROC theo category:

| cat           |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:--------------|---------------:|-------------:|---------------:|
| bracket_black |          0.509 |        0.507 |          0.568 |
| bracket_brown |          0.498 |        0.540 |          0.464 |
| bracket_white |          0.449 |        0.565 |          0.500 |
| connector     |          0.498 |        0.503 |          0.497 |
| metal_plate   |          0.644 |        0.484 |          0.649 |
| tubes         |          0.677 |        0.852 |          0.679 |

Tương quan Spearman của shift AUROC giữa các detector (cao = shift do dữ liệu, không do mô hình):

| det          |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:-------------|---------------:|-------------:|---------------:|
| A_clscat_neg |          1.000 |        0.029 |          0.771 |
| P1_wrn_max   |          0.029 |        1.000 |          0.143 |
| P2_dino_top1 |          0.771 |        0.143 |          1.000 |

## E3. Phương sai hữu hạn mẫu trên hold so với lý thuyết Beta của conformal

- Cặp (detector, category, α) đạt được: 33/36 (còn lại n_cal quá nhỏ cho α).
- FPR hold trung bình nằm trong khoảng 90% Beta: 1.00. FPR test/good: trong khoảng 0.85, vượt trên q95 0.12.
- Lưu ý: emp_mean là trung bình 10 (B: 3) lần chia nên hẹp hơn khoảng Beta của một lần; đây là kiểm tra lỏng (bảo thủ theo hướng chấp nhận).

| det          |   theo_mean |   emp_mean_hold |   emp_sd_hold |   emp_mean_test |
|:-------------|------------:|----------------:|--------------:|----------------:|
| A_clscat_neg |       0.061 |           0.061 |         0.057 |           0.057 |
| P1_wrn_max   |       0.061 |           0.059 |         0.060 |           0.105 |
| P2_dino_top1 |       0.061 |           0.052 |         0.049 |           0.072 |

## E4. Hiệu chỉnh lại bằng ảnh normal miền đích (một nửa test/good, 200 lần chia R/E)

R ∩ E = ∅; FPR đo trên E, TPR trên mọi ảnh lỗi. Chỉ tính khi α đạt được với n_cal.

|                                 |   ('fpr', 0.05) |   ('fpr', 0.1) |   ('tpr', 0.05) |   ('tpr', 0.1) |
|:--------------------------------|----------------:|---------------:|----------------:|---------------:|
| ('A_clscat_neg', 'target_R')    |         nan     |          0.063 |         nan     |          0.155 |
| ('A_clscat_neg', 'train+R')     |           0.027 |          0.073 |           0.125 |          0.150 |
| ('A_clscat_neg', 'train_calib') |           0.008 |          0.051 |           0.039 |          0.136 |
| ('P1_wrn_max', 'target_R')      |         nan     |          0.066 |         nan     |          0.583 |
| ('P1_wrn_max', 'train+R')       |           0.057 |          0.111 |           0.661 |          0.743 |
| ('P1_wrn_max', 'train_calib')   |           0.058 |          0.123 |           0.648 |          0.768 |
| ('P2_dino_top1', 'target_R')    |         nan     |          0.069 |         nan     |          0.639 |
| ('P2_dino_top1', 'train+R')     |           0.047 |          0.094 |           0.620 |          0.703 |
| ('P2_dino_top1', 'train_calib') |           0.032 |          0.082 |           0.431 |          0.673 |

Tỉ lệ (detector, category) đạt được α (target_R thường quá nhỏ cho α = 0.05):

| variant     |   0.05 |   0.1 |
|:------------|-------:|------:|
| target_R    |  0.000 | 1.000 |
| train+R     |  1.000 | 1.000 |
| train_calib |  0.833 | 1.000 |

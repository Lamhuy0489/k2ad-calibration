# Phân tích hiệu chuẩn (hướng bài viết)

Detector: P1_wrn_max = PatchCore-WRN, P2_dino_top1 = PatchCore-DINO, A_clscat_neg = A: |CLS| DINOv2, B_proj_neg = B: -rho PolarReg
Lần chia: P1/P2/A 10 lần chia; B 0 lần chia (bước 300).

## E1. FPR conformal: hold (cùng miền với calib) vs test/good chính thức

| det          |   fpr_hold@0.05 |   fpr_test@0.05 |   tpr@0.05 |   fpr_hold@0.1 |   fpr_test@0.1 |   tpr@0.1 |
|:-------------|----------------:|----------------:|-----------:|---------------:|---------------:|----------:|
| A_clscat_neg |           0.047 |           0.040 |      0.146 |          0.102 |          0.087 |     0.238 |
| P1_wrn_max   |           0.045 |           0.044 |      0.664 |          0.098 |          0.098 |     0.750 |
| P2_dino_top1 |           0.047 |           0.048 |      0.633 |          0.103 |          0.099 |     0.730 |

Kiểm định theo cặp trên category (trung bình qua lần chia), FPR_test > FPR_hold:

- A: |CLS| DINOv2: Δ = -0.016, 4/12 category tăng, p = 0.8833
- PatchCore-WRN: Δ = -0.001, 5/12 category tăng, p = 0.4849
- PatchCore-DINO: Δ = -0.004, 5/12 category tăng, p = 0.6890

FPR test/good ở α = 0.10 theo category:

| cat        |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:-----------|---------------:|-------------:|---------------:|
| candle     |          0.076 |        0.132 |          0.093 |
| capsules   |          0.038 |        0.087 |          0.070 |
| cashew     |          0.108 |        0.056 |          0.032 |
| chewinggum |          0.032 |        0.006 |          0.116 |
| fryum      |          0.090 |        0.092 |          0.074 |
| macaroni1  |          0.063 |        0.084 |          0.084 |
| macaroni2  |          0.168 |        0.126 |          0.148 |
| pcb1       |          0.061 |        0.153 |          0.151 |
| pcb2       |          0.057 |        0.117 |          0.130 |
| pcb3       |          0.105 |        0.113 |          0.081 |
| pcb4       |          0.077 |        0.120 |          0.120 |
| pipe_fryum |          0.164 |        0.088 |          0.086 |

## E2. Vi phạm exchangeability: AUROC(calib vs test/good) bằng chính điểm số

0.5 = exchangeable; > 0.5 = test/good có điểm cao hơn calib (bị đẩy về phía bất thường). Đối chứng: AUROC(calib vs hold) nên ≈ 0.5.

| det          |   hold_auroc |   shift_auroc |
|:-------------|-------------:|--------------:|
| A_clscat_neg |        0.495 |         0.486 |
| P1_wrn_max   |        0.503 |         0.522 |
| P2_dino_top1 |        0.505 |         0.515 |

- A: |CLS| DINOv2: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.68 (p = 0.015)
- PatchCore-WRN: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.71 (p = 0.010)
- PatchCore-DINO: Spearman(shift_auroc, FPR_test − FPR_hold) = 0.33 (p = 0.297)

Shift AUROC theo category:

| cat        |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:-----------|---------------:|-------------:|---------------:|
| candle     |          0.483 |        0.476 |          0.486 |
| capsules   |          0.414 |        0.475 |          0.451 |
| cashew     |          0.451 |        0.451 |          0.497 |
| chewinggum |          0.463 |        0.453 |          0.550 |
| fryum      |          0.522 |        0.539 |          0.518 |
| macaroni1  |          0.451 |        0.550 |          0.530 |
| macaroni2  |          0.566 |        0.558 |          0.571 |
| pcb1       |          0.447 |        0.605 |          0.559 |
| pcb2       |          0.469 |        0.551 |          0.476 |
| pcb3       |          0.499 |        0.527 |          0.499 |
| pcb4       |          0.516 |        0.495 |          0.491 |
| pipe_fryum |          0.547 |        0.589 |          0.552 |

Tương quan Spearman của shift AUROC giữa các detector (cao = shift do dữ liệu, không do mô hình):

| det          |   A_clscat_neg |   P1_wrn_max |   P2_dino_top1 |
|:-------------|---------------:|-------------:|---------------:|
| A_clscat_neg |          1.000 |        0.357 |          0.343 |
| P1_wrn_max   |          0.357 |        1.000 |          0.559 |
| P2_dino_top1 |          0.343 |        0.559 |          1.000 |

## E3. Phương sai hữu hạn mẫu trên hold so với lý thuyết Beta của conformal

- Cặp (detector, category, α) đạt được: 72/72 (còn lại n_cal quá nhỏ cho α).
- FPR hold trung bình nằm trong khoảng 90% Beta: 1.00. FPR test/good: trong khoảng 0.71, vượt trên q95 0.11.
- Lưu ý: emp_mean là trung bình 10 (B: 3) lần chia nên hẹp hơn khoảng Beta của một lần; đây là kiểm tra lỏng (bảo thủ theo hướng chấp nhận).

| det          |   theo_mean |   emp_mean_hold |   emp_sd_hold |   emp_mean_test |
|:-------------|------------:|----------------:|--------------:|----------------:|
| A_clscat_neg |       0.073 |           0.075 |         0.030 |           0.064 |
| P1_wrn_max   |       0.073 |           0.072 |         0.028 |           0.071 |
| P2_dino_top1 |       0.073 |           0.075 |         0.030 |           0.073 |

## E4. Hiệu chỉnh lại bằng ảnh normal miền đích (một nửa test/good, 200 lần chia R/E)

R ∩ E = ∅; FPR đo trên E, TPR trên mọi ảnh lỗi. Chỉ tính khi α đạt được với n_cal.

|                                 |   ('fpr', 0.05) |   ('fpr', 0.1) |   ('tpr', 0.05) |   ('tpr', 0.1) |
|:--------------------------------|----------------:|---------------:|----------------:|---------------:|
| ('A_clscat_neg', 'target_R')    |           0.039 |          0.090 |           0.144 |          0.249 |
| ('A_clscat_neg', 'train+R')     |           0.037 |          0.094 |           0.150 |          0.249 |
| ('A_clscat_neg', 'train_calib') |           0.038 |          0.096 |           0.154 |          0.249 |
| ('P1_wrn_max', 'target_R')      |           0.037 |          0.090 |           0.604 |          0.730 |
| ('P1_wrn_max', 'train+R')       |           0.042 |          0.087 |           0.660 |          0.742 |
| ('P1_wrn_max', 'train_calib')   |           0.042 |          0.085 |           0.658 |          0.739 |
| ('P2_dino_top1', 'target_R')    |           0.039 |          0.092 |           0.560 |          0.706 |
| ('P2_dino_top1', 'train+R')     |           0.049 |          0.103 |           0.623 |          0.725 |
| ('P2_dino_top1', 'train_calib') |           0.055 |          0.109 |           0.631 |          0.724 |

Tỉ lệ (detector, category) đạt được α (target_R thường quá nhỏ cho α = 0.05):

| variant     |   0.05 |   0.1 |
|:------------|-------:|------:|
| target_R    |  1.000 | 1.000 |
| train+R     |  1.000 | 1.000 |
| train_calib |  1.000 | 1.000 |

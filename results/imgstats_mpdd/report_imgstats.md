# Thống kê ảnh: train/good vs test/good

Số ảnh: 1064 ({('mpdd', 'test'): 176, ('mpdd', 'train'): 888})

## 0. Kích thước và chế độ màu (số ảnh theo cặp giá trị)

Category có phân bố kích thước/chế độ màu khác nhau giữa train và test:

_không có_

## 1. Đơn biến: AUROC(test/good vs train/good); 0.5 = không khác

Tỉ lệ cặp (category, thống kê) có q < 0.05 (BH trong mỗi bộ dữ liệu):

| ds   |   frac_q05 |   med_sep |   max_sep |
|:-----|-----------:|----------:|----------:|
| mpdd |      0.233 |     0.554 |     0.925 |

Thống kê tách rõ nhất theo category (max |AUROC − 0.5|):

Dạng: thống kê AUROC (dịch trung vị test so với train, theo IQR của train).

|                           | top1                 | top2                 | top3                   |
|:--------------------------|:---------------------|:---------------------|:-----------------------|
| ('mpdd', 'bracket_black') | cy 0.29 (-0.4)       | border_L 0.30 (-0.6) | sat 0.68 (+0.5)        |
| ('mpdd', 'bracket_brown') | B 0.39 (-0.2)        | R 0.39 (-0.2)        | sat 0.61 (+0.3)        |
| ('mpdd', 'bracket_white') | grad 0.57 (+0.1)     | sharp 0.57 (+0.3)    | L_p99 0.56 (+0.1)      |
| ('mpdd', 'connector')     | L_p01 0.55 (+0.2)    | border_L 0.55 (+0.1) | border_std 0.45 (-0.1) |
| ('mpdd', 'metal_plate')   | border_L 0.93 (+2.0) | L_p99 0.91 (+1.0)    | B 0.90 (+1.2)          |
| ('mpdd', 'tubes')         | cx 0.13 (-1.2)       | sharp 0.79 (+1.1)    | L_std 0.79 (+0.7)      |

Trung vị |AUROC − 0.5| + 0.5 theo thống kê:

| feat       |   mpdd |
|:-----------|-------:|
| B          |  0.593 |
| G          |  0.558 |
| L_mean     |  0.557 |
| L_p01      |  0.545 |
| L_p99      |  0.552 |
| L_std      |  0.528 |
| R          |  0.575 |
| border_L   |  0.578 |
| border_std |  0.615 |
| cx         |  0.553 |
| cy         |  0.586 |
| grad       |  0.562 |
| noise      |  0.529 |
| sat        |  0.641 |
| sharp      |  0.538 |

## 2. Đa biến: logistic trên 15 thống kê, CV 5×5; null = 50 hoán vị nhãn (p_perm nhỏ nhất có thể = 1/51 ≈ 0.02)

|                           |   n_train |   n_test |   cv_auroc |   null_mean |   null_q95 |   p_perm |
|:--------------------------|----------:|---------:|-----------:|------------:|-----------:|---------:|
| ('mpdd', 'bracket_black') |   289.000 |   32.000 |      0.678 |       0.506 |      0.618 |    0.020 |
| ('mpdd', 'bracket_brown') |   185.000 |   26.000 |      0.470 |       0.479 |      0.602 |    0.490 |
| ('mpdd', 'bracket_white') |   110.000 |   30.000 |      0.474 |       0.493 |      0.610 |    0.608 |
| ('mpdd', 'connector')     |   128.000 |   30.000 |      0.384 |       0.506 |      0.630 |    0.922 |
| ('mpdd', 'metal_plate')   |    54.000 |   26.000 |      0.955 |       0.497 |      0.654 |    0.020 |
| ('mpdd', 'tubes')         |   122.000 |   32.000 |      0.904 |       0.493 |      0.596 |    0.020 |

Tóm tắt: số category tách được (p_perm < 0.05) và trung vị CV AUROC:

| ds   |   n_sig |     n |   med_cv |
|:-----|--------:|------:|---------:|
| mpdd |   3.000 | 6.000 |    0.576 |

## 3. Liên hệ với độ thổi FPR và shift AUROC của detector (Spearman qua category)

- mpdd P1_wrn_max: ρ(CV AUROC ảnh, ΔFPR) = 0.14 (p = 0.787); ρ(CV AUROC ảnh, shift AUROC) = -0.03 (p = 0.957)
- mpdd P2_dino_top1: ρ(CV AUROC ảnh, ΔFPR) = 0.20 (p = 0.704); ρ(CV AUROC ảnh, shift AUROC) = 0.89 (p = 0.019)
- mpdd A_clscat_neg: ρ(CV AUROC ảnh, ΔFPR) = -0.89 (p = 0.019); ρ(CV AUROC ảnh, shift AUROC) = 0.77 (p = 0.072)

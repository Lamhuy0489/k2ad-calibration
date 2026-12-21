# Thống kê ảnh: train/good vs test/good

Số ảnh: 13717 ({('mvtec', 'test'): 467, ('mvtec', 'train'): 3629, ('visa', 'test'): 962, ('visa', 'train'): 8659})

## 0. Kích thước và chế độ màu (số ảnh theo cặp giá trị)

Category có phân bố kích thước/chế độ màu khác nhau giữa train và test:

_không có_

## 1. Đơn biến: AUROC(test/good vs train/good); 0.5 = không khác

Tỉ lệ cặp (category, thống kê) có q < 0.05 (BH trong mỗi bộ dữ liệu):

| ds    |   frac_q05 |   med_sep |   max_sep |
|:------|-----------:|----------:|----------:|
| mvtec |      0.518 |     0.634 |     1.000 |
| visa  |      0.000 |     0.522 |     0.583 |

Thống kê tách rõ nhất theo category (max |AUROC − 0.5|):

Dạng: thống kê AUROC (dịch trung vị test so với train, theo IQR của train).

|                         | top1                   | top2                   | top3                   |
|:------------------------|:-----------------------|:-----------------------|:-----------------------|
| ('mvtec', 'bottle')     | sat 0.20 (-0.8)        | L_p01 0.78 (+1.1)      | G 0.78 (+0.8)          |
| ('mvtec', 'cable')      | sat 0.29 (-0.6)        | cx 0.31 (-0.4)         | grad 0.32 (-0.4)       |
| ('mvtec', 'capsule')    | L_mean 0.36 (-0.4)     | G 0.37 (-0.4)          | R 0.37 (-0.4)          |
| ('mvtec', 'carpet')     | L_p01 1.00 (+1.8)      | sat 0.99 (+2.2)        | R 0.98 (+2.1)          |
| ('mvtec', 'grid')       | grad 0.19 (-0.9)       | L_mean 0.20 (-0.8)     | R 0.20 (-0.8)          |
| ('mvtec', 'hazelnut')   | B 0.96 (+1.9)          | border_L 0.96 (+2.7)   | L_p01 0.96 (+2.1)      |
| ('mvtec', 'leather')    | sat 1.00 (+3.2)        | grad 0.99 (+3.2)       | R 0.98 (+2.6)          |
| ('mvtec', 'metal_nut')  | L_p01 0.99 (+1.7)      | border_L 0.99 (+1.7)   | border_std 0.91 (+1.2) |
| ('mvtec', 'pill')       | grad 0.46 (-0.1)       | G 0.46 (-0.1)          | noise 0.46 (-0.2)      |
| ('mvtec', 'screw')      | L_p99 0.00 (-1.5)      | border_L 0.00 (-1.7)   | L_mean 0.01 (-1.7)     |
| ('mvtec', 'tile')       | grad 0.18 (-0.7)       | L_std 0.24 (-0.5)      | sharp 0.27 (-0.5)      |
| ('mvtec', 'toothbrush') | noise 0.67 (+0.4)      | sharp 0.66 (+0.6)      | grad 0.59 (+0.1)       |
| ('mvtec', 'transistor') | sat 0.85 (+1.5)        | cy 0.31 (-0.5)         | L_std 0.66 (+0.4)      |
| ('mvtec', 'wood')       | L_std 0.22 (-0.6)      | border_std 0.22 (-0.7) | L_p99 0.25 (-0.7)      |
| ('mvtec', 'zipper')     | border_std 0.70 (+0.6) | noise 0.33 (-0.3)      | L_std 0.66 (+0.4)      |
| ('visa', 'candle')      | sat 0.57 (+0.2)        | grad 0.45 (-0.1)       | L_std 0.45 (-0.1)      |
| ('visa', 'capsules')    | L_p01 0.58 (+0.3)      | L_std 0.44 (-0.1)      | cy 0.46 (-0.1)         |
| ('visa', 'cashew')      | cy 0.44 (-0.2)         | border_std 0.52 (+0.1) | sat 0.52 (+0.0)        |
| ('visa', 'chewinggum')  | L_p99 0.53 (+0.0)      | border_L 0.53 (+0.1)   | cy 0.48 (-0.1)         |
| ('visa', 'fryum')       | sat 0.56 (+0.1)        | grad 0.44 (-0.2)       | L_p99 0.44 (-0.1)      |
| ('visa', 'macaroni1')   | sat 0.58 (+0.3)        | L_p99 0.55 (+0.1)      | grad 0.46 (-0.1)       |
| ('visa', 'macaroni2')   | L_p99 0.58 (+0.3)      | cy 0.57 (+0.1)         | R 0.56 (+0.2)          |
| ('visa', 'pcb1')        | L_std 0.42 (-0.2)      | border_std 0.44 (-0.2) | cy 0.55 (+0.2)         |
| ('visa', 'pcb2')        | L_p01 0.43 (-0.1)      | B 0.44 (-0.2)          | G 0.44 (-0.2)          |
| ('visa', 'pcb3')        | cx 0.54 (+0.1)         | B 0.53 (+0.1)          | noise 0.52 (+0.1)      |
| ('visa', 'pcb4')        | grad 0.46 (-0.1)       | sat 0.54 (+0.1)        | cx 0.52 (+0.1)         |
| ('visa', 'pipe_fryum')  | L_p99 0.46 (-0.1)      | L_std 0.46 (-0.2)      | cy 0.54 (+0.2)         |

Trung vị |AUROC − 0.5| + 0.5 theo thống kê:

| feat       |   mvtec |   visa |
|:-----------|--------:|-------:|
| B          |   0.652 |  0.521 |
| G          |   0.634 |  0.515 |
| L_mean     |   0.636 |  0.517 |
| L_p01      |   0.595 |  0.521 |
| L_p99      |   0.658 |  0.539 |
| L_std      |   0.652 |  0.525 |
| R          |   0.643 |  0.520 |
| border_L   |   0.635 |  0.510 |
| border_std |   0.702 |  0.527 |
| cx         |   0.568 |  0.524 |
| cy         |   0.562 |  0.523 |
| grad       |   0.642 |  0.526 |
| noise      |   0.632 |  0.517 |
| sat        |   0.711 |  0.533 |
| sharp      |   0.591 |  0.517 |

## 2. Đa biến: logistic trên 15 thống kê, CV 5×5; null = 50 hoán vị nhãn (p_perm nhỏ nhất có thể = 1/51 ≈ 0.02)

|                         |   n_train |   n_test |   cv_auroc |   null_mean |   null_q95 |   p_perm |
|:------------------------|----------:|---------:|-----------:|------------:|-----------:|---------:|
| ('mvtec', 'bottle')     |   209.000 |   20.000 |      0.870 |       0.474 |      0.640 |    0.020 |
| ('mvtec', 'cable')      |   224.000 |   58.000 |      0.875 |       0.489 |      0.577 |    0.020 |
| ('mvtec', 'capsule')    |   219.000 |   23.000 |      0.448 |       0.500 |      0.634 |    0.765 |
| ('mvtec', 'carpet')     |   280.000 |   28.000 |      1.000 |       0.494 |      0.600 |    0.020 |
| ('mvtec', 'grid')       |   264.000 |   21.000 |      0.818 |       0.496 |      0.612 |    0.020 |
| ('mvtec', 'hazelnut')   |   391.000 |   40.000 |      0.959 |       0.516 |      0.609 |    0.020 |
| ('mvtec', 'leather')    |   245.000 |   32.000 |      0.998 |       0.488 |      0.611 |    0.020 |
| ('mvtec', 'metal_nut')  |   220.000 |   22.000 |      0.983 |       0.484 |      0.602 |    0.020 |
| ('mvtec', 'pill')       |   267.000 |   26.000 |      0.425 |       0.525 |      0.646 |    0.882 |
| ('mvtec', 'screw')      |   320.000 |   41.000 |      0.997 |       0.520 |      0.620 |    0.020 |
| ('mvtec', 'tile')       |   230.000 |   33.000 |      0.922 |       0.475 |      0.574 |    0.020 |
| ('mvtec', 'toothbrush') |    60.000 |   12.000 |      0.462 |       0.497 |      0.690 |    0.667 |
| ('mvtec', 'transistor') |   213.000 |   60.000 |      0.859 |       0.480 |      0.580 |    0.020 |
| ('mvtec', 'wood')       |   247.000 |   19.000 |      0.825 |       0.477 |      0.639 |    0.020 |
| ('mvtec', 'zipper')     |   240.000 |   32.000 |      0.840 |       0.516 |      0.630 |    0.020 |
| ('visa', 'candle')      |   900.000 |  100.000 |      0.466 |       0.515 |      0.580 |    0.863 |
| ('visa', 'capsules')    |   542.000 |   60.000 |      0.474 |       0.494 |      0.592 |    0.667 |
| ('visa', 'cashew')      |   450.000 |   50.000 |      0.501 |       0.508 |      0.602 |    0.647 |
| ('visa', 'chewinggum')  |   453.000 |   50.000 |      0.467 |       0.499 |      0.591 |    0.765 |
| ('visa', 'fryum')       |   450.000 |   50.000 |      0.517 |       0.495 |      0.581 |    0.373 |
| ('visa', 'macaroni1')   |   900.000 |  100.000 |      0.528 |       0.501 |      0.576 |    0.275 |
| ('visa', 'macaroni2')   |   900.000 |  100.000 |      0.570 |       0.508 |      0.562 |    0.059 |
| ('visa', 'pcb1')        |   904.000 |  100.000 |      0.530 |       0.499 |      0.566 |    0.216 |
| ('visa', 'pcb2')        |   901.000 |  100.000 |      0.549 |       0.503 |      0.565 |    0.196 |
| ('visa', 'pcb3')        |   905.000 |  101.000 |      0.446 |       0.501 |      0.573 |    0.882 |
| ('visa', 'pcb4')        |   904.000 |  101.000 |      0.512 |       0.503 |      0.561 |    0.490 |
| ('visa', 'pipe_fryum')  |   450.000 |   50.000 |      0.466 |       0.496 |      0.597 |    0.627 |

Tóm tắt: số category tách được (p_perm < 0.05) và trung vị CV AUROC:

| ds    |   n_sig |      n |   med_cv |
|:------|--------:|-------:|---------:|
| mvtec |  12.000 | 15.000 |    0.870 |
| visa  |   0.000 | 12.000 |    0.506 |

## 3. Liên hệ với độ thổi FPR và shift AUROC của detector (Spearman qua category)

- mvtec P1_wrn_max: ρ(CV AUROC ảnh, ΔFPR) = 0.19 (p = 0.491); ρ(CV AUROC ảnh, shift AUROC) = 0.19 (p = 0.491)
- mvtec P2_dino_top1: ρ(CV AUROC ảnh, ΔFPR) = -0.15 (p = 0.594); ρ(CV AUROC ảnh, shift AUROC) = 0.10 (p = 0.723)
- mvtec A_clscat_neg: ρ(CV AUROC ảnh, ΔFPR) = -0.13 (p = 0.639); ρ(CV AUROC ảnh, shift AUROC) = -0.28 (p = 0.315)
- visa P1_wrn_max: ρ(CV AUROC ảnh, ΔFPR) = 0.38 (p = 0.226); ρ(CV AUROC ảnh, shift AUROC) = 0.50 (p = 0.101)
- visa P2_dino_top1: ρ(CV AUROC ảnh, ΔFPR) = 0.50 (p = 0.095); ρ(CV AUROC ảnh, shift AUROC) = 0.27 (p = 0.404)
- visa A_clscat_neg: ρ(CV AUROC ảnh, ΔFPR) = -0.08 (p = 0.812); ρ(CV AUROC ảnh, shift AUROC) = 0.00 (p = 1.000)

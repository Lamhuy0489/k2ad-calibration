# Giai đoạn 1 — phát hiện chính (MVTec AD, 15 category, 10 lần chia, Kaggle T4, 3h01m)

## 0. Kiểm tra baseline
PatchCore-WRN50 (coreset 10%, không reweighting, resize 224 không crop): image-AUROC **0.980**, pixel-AUROC ~0.98, PRO ~0.91.
Bài gốc báo cáo khoảng 0.991 — chênh khoảng 1 điểm, khớp với các khác biệt đã biết. → Pipeline đáng tin.

## 1. Magnitude của DINOv2 thô (đối chứng A) — đây là mức sàn mà PolarReg (B) phải vượt
| Điểm | All | Texture | Object |
|---|---|---|---|
| ‖CLS₁₀⊕CLS₁₁‖, đuôi dưới (`A_clscat_neg`) | **0.751** | **0.891** | 0.680 |
| cùng chuẩn đó, đuôi trên | 0.249 | 0.109 | 0.320 |
| patch, đuôi dưới (`A_patch_maxlowz`) | 0.710 | 0.733 | 0.698 |
| PatchCore-WRN50 | 0.980 | 0.993 | 0.974 |

- **Hướng đuôi dưới đã có sẵn trong DINOv2 khi chưa có PolarReg**: neg > pos ở mọi biến thể. Đuôi dưới đúng như lập luận của bài PolarReg, nhưng hiện tượng này **không phải của riêng PolarReg**.
- **H1 bị bác bỏ, ít nhất là với đối chứng A**: magnitude tốt hơn ở *texture* (0.89) chứ không phải ở object/structural (0.68). Ví dụ leather 0.998, tile 0.957, carpet 0.941; transistor 0.370 (dưới mức ngẫu nhiên), pill 0.601.
- Cổng quyết định cho B (đặt trước khi chạy): B phải đạt ≥ 0.78 trên trung bình 15 category (A + 3 điểm), hoặc +3 điểm trên một nhóm.

## 2. Hiệu chuẩn conformal (Q2)
- α nhỏ nhất đạt được = 1/(n_calib+1) ∈ [0.013, 0.077]. Do đó **α = 1% không thể đạt được ở cả 15 category** (0 lần bác bỏ). Với toothbrush (n_calib = 12), ngay cả α = 5% cũng không đạt được.
- Trên normal held-out lấy từ train: FPR ≈ α danh nghĩa (0.04 tại 5%, 0.09–0.10 tại 10%) với mọi điểm. Conformal hoạt động đúng thiết kế.
- **Trên test/good chính thức: FPR của PatchCore bị thổi phồng**. Tại α = 10%, FPR trung bình là 0.195 (WRN) và 0.157 (DINO). Có 11/15 category mà FPR_test > FPR_hold (Wilcoxon p = 0.026 với WRN, p = 0.065 với DINO).
  - Nặng nhất: leather **0.70**, wood 0.44, carpet 0.31, toothbrush 0.28 (WRN); wood 0.45, grid 0.36 (DINO).
  - Giải thích có khả năng: ảnh normal của train và test trong MVTec không đổi chỗ được cho nhau, tức là có dịch chuyển nhỏ lúc chụp. PatchCore nhạy với dịch chuyển đó.
- Magnitude toàn cục **không** bị thổi phồng (6/15, p = 0.85), nhưng TPR thấp (0.49 tại α = 10%).

→ Hệ quả cho bài báo: đặt ngưỡng bằng ảnh normal *train* để kiểm soát báo động nhầm là **không an toàn** ở một số category texture, kể cả với baseline mạnh nhất. Đây là phát hiện thực dụng và độc lập với PolarReg.

## Lưu ý
- Mỗi category chỉ có 12–60 ảnh test/good, nên FPR theo từng category còn nhiễu. 10 lần chia dùng chung một bộ test, nên các lần chia không độc lập.
- Mới có 1 backbone (ViT-S/14) và 1 bộ dữ liệu.

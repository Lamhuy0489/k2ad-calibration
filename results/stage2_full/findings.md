# Giai đoạn 2, lượt xác nhận (15 category × lần chia 1–2, bước 300 cố định trước), 3588 s trên T4

## Kết quả kiểm định theo kế hoạch (B_proj_neg@300 vs A_clscat_neg)
- Tổng: 0.778 vs 0.751, Δ = +0.027, thắng 8/15, Wilcoxon p = 0.60. **Hụt cổng 0.78 tổng.**
- Object: 0.769 vs 0.680, Δ = +0.089, thắng 7/10, p = 0.105. Đạt điều kiện "+3 điểm một nhóm" về độ lớn, nhưng không có ý nghĩa thống kê.
- Texture: 0.794 vs 0.891, Δ = −0.097, thắng 1/5.
- B_clscat_neg@300 (CLS backbone sau fine-tune) đạt 0.788, nhưng không phải điểm chính đã định trước.
- Kết quả lặp lại pilot (0.792): ổn định qua các lần chia.

## Hiệu chuẩn (lặp lại pilot)
- χ_256 lý thuyết: FPR hold 0.91 / 0.93 / 0.95 ở α = 1 / 5 / 10%. Không dùng được.
- ρ_fit ≈ 16.0 ≈ √d, nhưng KS trên calib = 0.92: magnitude chỉ khớp χ trên ảnh train.
- Conformal: FPR hold 0.034 / 0.086 (α = 5 / 10%). FPR test_good 0.11 / 0.18 (bị thổi lên). TPR 0.46 / 0.59.

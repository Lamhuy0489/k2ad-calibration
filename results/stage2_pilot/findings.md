# Giai đoạn 2, pilot (15 category × lần chia 0, bước 100/300/1000), 6028 s trên T4

## Phát hiện chính: ngưỡng χ_d "không cần calibration" thất bại
- ρ trung vị (eval, ảnh sạch): fit ≈ 16.8 (≈ √256), calib/hold ≈ 10.2, test_good 9.3, test_defect 7.9 (bước 1000).
- Projector chỉ ép đúng χ_d trên ảnh đã thấy lúc train; ảnh bình thường mới rơi vào đuôi dưới.
- Ngưỡng χ_256 đuôi dưới cho FPR trên hold 0.84–0.96 ở α = 1–10%. Không dùng được.
- Conformal (calib 20%) giữ FPR hold ≈ danh nghĩa (0.09 ở α=10%), nhưng test_good bị thổi lên 0.16–0.24.

## AUROC (−ρ), trung bình 15 category
- A_clscat_neg (DINOv2 thô): 0.751 (object 0.680, texture 0.891).
- B bước 100/300/1000: 0.736 / 0.792 / 0.770; object 0.71/0.775/0.771; texture 0.79/0.83/0.77.
- Wilcoxon B vs A: p = 0.98 / 0.42 / 0.76. Không có ý nghĩa.
- Bước 300 vượt cổng 0.78 nhưng bước được chọn sau khi xem test, nên chưa tính.
  Lượt đầy đủ cố định bước 300 cho lần chia 1, 2.
- Mẫu hình: B giúp object (bottle, transistor, wood, pill) và làm hại texture (carpet, grid).

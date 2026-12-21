# Đăng ký trước: MPDD (2026-12-21, trước khi chạy)

**Dữ liệu:** Kaggle `alirezasalehy/mpdd-ad`. Bản gốc định dạng MVTec, 6 category. Train/good có 289, 185, 110, 128, 54, 122 ảnh; test/good có 32, 26, 30, 30, 26, 32 ảnh.

**Giao thức:** giống hệt MVTec AD và VisA.
- `run_stage1.py --dataset mpdd --K 10`, bank PatchCore đầy đủ.
- `analyze_calib.py`, chạy không có B.
- Thống kê ảnh: `image_stats.py` (chế độ MPDD) và `analyze_imgstats.py`.

**Dự đoán** [Ước đoán, dựa trên ghi chú của Choi 2026 rằng đuôi thấp của test MPDD nằm trên đuôi của calibration]:
- FPR trên test/good ở α = 0.10 cao hơn trên hold với PatchCore (Δ > 0).
- Shift AUROC > 0.55.

**Cách đọc kết quả:**
- Với 6 category, kiểm định Wilcoxon một phía chỉ đạt p nhỏ nhất là 1/64 ≈ 0.016, nên lực kiểm định thấp. Báo cáo Δ, số category tăng và shift AUROC; không dựa riêng vào p.
- Nếu lệch: MPDD là bộ thứ hai giống MVTec, và kết luận "kiểm tra theo từng bộ dữ liệu" mạnh hơn.
- Nếu không lệch: MPDD là đối chứng âm thứ hai, giống VisA.
- Mọi phân tích ngoài danh sách trên sẽ được ghi là post hoc.

---

## Kết quả (thêm sau khi chạy, 2026-12-21; không sửa phần trên)

| | P1 | P2 | A |
|---|---|---|---|
| FPR hold → test @α = 0.10 | 0.074 → 0.124 (Δ +0.050, 4/6, p = 0.22) | 0.068 → 0.100 (Δ +0.032, 4/6, p = 0.078) | 0.082 → 0.084 |
| Shift AUROC (hold 0.50–0.51) | 0.575 | 0.560 | 0.546 |

- **Dự đoán Δ > 0 với PatchCore: đúng hướng, nhưng không có ý nghĩa thống kê.** Phần thổi tập trung ở tubes (P1 0.33, shift AUROC 0.85) và metal_plate (P2 0.16).
- **Dự đoán shift AUROC > 0.55: đúng** với P1 và P2.
- **Thống kê ảnh:** tách được 3/6 category (metal_plate 0.96, tubes 0.90, bracket_black 0.68; trung vị 0.58). Tubes lệch vị trí (trọng tâm gradient −1.2 IQR).
- **Mô phỏng luật k-shot** (`results/loio/loio_mpdd.csv`): test 0.258 / 0.157 (P1, k = 4/8) so với hold 0.191 / 0.103.
- **Kết luận:** MPDD nằm giữa MVTec AD và VisA; lệch chỉ có ở một phần category.
- **Lưu ý từ tài liệu (chưa đọc bài gốc):** một bài sau (arXiv 2406.08810) mô tả tập test của MPDD khó hơn do góc nhìn, ánh sáng và nền thay đổi. Nếu đúng, lệch ở MPDD có thể là thiết kế có chủ đích chứ không phải ngẫu nhiên. Cần đọc Jezek et al. (2021) để xác nhận trước khi viết.

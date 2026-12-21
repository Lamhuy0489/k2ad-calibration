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

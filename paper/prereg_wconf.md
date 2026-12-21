# Đăng ký trước: pilot hiệu chỉnh ngưỡng không nhãn bằng thống kê ảnh (2026-12-21)

Viết **trước khi** chạy bất kỳ kết quả nào của pilot. Commit lên repo trước khi chạy để có dấu thời gian.

## Giả thuyết

Lệch train/test của MVTec AD là lệch quang học toàn cục; lỗi chủ yếu là cục bộ. Ước lượng tỉ lệ mật độ trong không gian 15 thống kê ảnh, giữa ảnh train/good và luồng ảnh test **chưa gán nhãn** (có lẫn ảnh lỗi), rồi dùng weighted conformal [Tibshirani et al., 2019]. Cách này sẽ đưa FPR về gần α mà không cần nhãn, và ít bị tỉ lệ lỗi trong luồng làm sai.

## Giao thức (cố định)

- **Dữ liệu:** MVTec AD (15 category), VisA (12). Điểm số từ `results/stage1_*/scores.csv`. Thống kê ảnh từ `results/imgstats/`, bổ sung ảnh lỗi.
- **Detector:** P1 = `P1_wrn_max`, P2 = `P2_dino_top1`, A = `A_clscat_neg`.
- **Lặp:** với mỗi category, mỗi split k = 0..9 và 10 lần lặp:
  - chia tập test ngẫu nhiên, phân tầng theo nhãn, thành U (luồng không nhãn, 50%) và E (đánh giá, 50%);
  - đánh giá FPR trên ảnh normal của E, TPR trên ảnh lỗi của E.
- **Tỉ lệ lỗi trong U:**
  - tự nhiên (giữ nguyên nửa test);
  - thấp (π ≈ 0.05): bỏ bớt ảnh lỗi;
  - cao (π ≈ 0.6): giữ mọi ảnh lỗi của nửa U và bỏ bớt ảnh normal của U, giữ ít nhất 5 ảnh normal.
  - Tỉ lệ thực tế được ghi lại.
- **Phương pháp so sánh:**
  - **B0 `train`:** conformal thường trên calib (train/good).
  - **B1 `tail`:** neo đuôi thấp (bản đơn giản không bù tỉ lệ lỗi của Choi, 2026). Ngưỡng được dịch thêm q_0.10(điểm U) − q_0.10(điểm calib).
  - **B2 `oracle`:** conformal trên các ảnh normal của U, **dùng nhãn**. Đây là giới hạn trên tham khảo, không phải đối thủ.
  - **W `wimg`, phương pháp đề xuất:**
    - logistic (chuẩn hóa, C = 1, class_weight balanced) trên 15 thống kê ảnh; lớp 0 = ảnh fit của split, lớp 1 = U;
    - trọng số w(x) = p/(1−p), chuẩn hóa để trung bình trên calib bằng 1, cắt ở [0, 20];
    - p-value có trọng số p(x) = (Σ_i w_i·1{s_i ≥ s(x)} + w(x)) / (Σ_i w_i + w(x)); gắn cờ nếu p ≤ α.
  - **Ablation `wscore`:** như W nhưng bộ phân loại chỉ dùng điểm số của detector (1 chiều). Mục đích là kiểm tra xem không gian thống kê ảnh có thực sự cần không.
- **α:** 0.10 là chính, 0.05 là phụ.
- **Báo cáo thêm:** cỡ mẫu hiệu dụng của trọng số calib, ESS = (Σw)² / Σw².

## Tiêu chí thành công (P1 và P2, trung bình theo category, U với π tự nhiên)

1. **MVTec:** FPR(W) ở α = 0.10 nằm trong [0.08, 0.12]. Tham chiếu: B0 hiện là 0.195 (P1) và 0.157 (P2).
2. **MVTec:** TPR(W) ≥ TPR(B0) − 0.05.
3. **VisA:** |FPR(W) − FPR(B0)| ≤ 0.02 và TPR(W) ≥ TPR(B0) − 0.05. Không làm hỏng dữ liệu vốn đã hoán đổi được.
4. **Độ bền:** trên MVTec, |FPR(W, π cao) − FPR(W, π thấp)| ≤ 0.03, và nhỏ hơn mức thay đổi tương ứng của B1.
5. **Đóng góp của thống kê ảnh:** trên MVTec, FPR(W) gần α hơn FPR(`wscore`) ở π cao.

**Kết luận:**
- Đạt 1–3: hướng này đáng phát triển thành bài.
- Đạt 1–3 nhưng trượt 4 hoặc 5: có ích nhưng không hơn rõ ràng so với cách đơn giản.
- Trượt 1 hoặc 2: kết quả âm. Ghi vào bài hiện tại như một hạn chế.

**Không đổi** giao thức hay tiêu chí sau khi thấy kết quả. Mọi phân tích thêm sẽ được ghi rõ là "post hoc".

---

## Kết quả (thêm sau khi chạy, 2026-12-21; không sửa phần trên)

Chi tiết trong `results/wconf/report_wconf.md`. Số liệu bên dưới cho P1 / P2, α = 0.10, U tự nhiên.

| Tiêu chí | Kết quả |
|---|---|
| 1. MVTec FPR(wimg) ∈ [0.08, 0.12] | **ĐẠT**: 0.108 / 0.110 (train 0.197 / 0.159) |
| 2. MVTec TPR không giảm quá 0.05 | **TRƯỢT**: 0.469 / 0.465 (train 0.966 / 0.941) |
| 3. VisA không bị làm hỏng | **TRƯỢT**: FPR ổn (0.084 / 0.095), nhưng TPR 0.511 / 0.499 (train 0.749 / 0.731) |
| 4. Bền với tỉ lệ lỗi | **ĐẠT**: wimg 0.009 / 0.005 so với tail 0.066 / 0.046 |
| 5. Thống kê ảnh tốt hơn điểm số | **ĐẠT** |

**Phán quyết theo quy tắc đã đăng ký: trượt tiêu chí 2, nên đây là kết quả âm.**

**Chẩn đoán cơ chế (post hoc, chỉ split 0, P1):**
- Trong weighted conformal, p(x) ≥ w(x) / (Σw_cal + w(x)). Ảnh có trọng số lớn **không thể bị gắn cờ**. Trên MVTec, mọi ảnh test đều lệch nên trọng số lớn (trung vị 4.8–7.5; ESS của calib chỉ khoảng 14). Kết quả là 32–50% ảnh lỗi không thể bị gắn cờ.
- **Giả định "thống kê ảnh mù với lỗi" sai một phần.** Trên VisA với U tự nhiên (57% lỗi), trọng số trung vị của ảnh lỗi là 7.6, so với 0.67 của ảnh normal. Bộ phân loại đã học được "tính lỗi" từ thống kê ảnh. Khi π thấp (5%), hiện tượng này gần như biến mất và TPR trên VisA trở về mức baseline (0.724 so với 0.749).
- **Theo category:** carpet, leather, tile tách gần hoàn hảo, nên trọng số cực đoan: FPR về 0 nhưng TPR chỉ còn 0.07–0.16. Wood và toothbrush gần như không được sửa.

**Quan sát phụ (post hoc):** neo đuôi thấp đơn giản (bản không bù của Choi) trên MVTec với π tự nhiên cho FPR 0.074 / 0.061 và TPR 0.917 / 0.892, tốt hơn nhiều so với wimg. Nhưng nó trôi theo tỉ lệ lỗi: FPR lên 0.139 / 0.106 khi π thấp. Phù hợp với phân tích của Choi.

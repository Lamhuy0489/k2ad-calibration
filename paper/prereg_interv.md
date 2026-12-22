# Đăng ký trước: can thiệp quang trắc, bank đầy đủ, và hai bộ dữ liệu mới (2026-12-22, trước khi chạy)

**Câu hỏi.** Lệch màu/độ sáng giữa train/good và test/good có *gây ra* phần thổi FPR trên MVTec AD không, hay chỉ đi kèm?

**Đã biết trước khi viết bản này:** toàn bộ kết quả coreset 10% trên MVTec AD, VisA, MPDD; thống kê ảnh tách được 12/15 category MVTec nhưng không dự đoán category nào bị thổi. Vì vậy kết quả âm là hoàn toàn có thể.

**Code:** `interv.py` (các nhánh raw, dom, aff, rev, plac, inorm; định nghĩa ở đầu file), `analyze_interv.py`. PatchCore bank đầy đủ ở mọi bộ. 10 lần chia trùng với giai đoạn 1.

**Phân tích chính:** MVTec AD, P1, α = 0.10, đơn vị là category (n = 15), Wilcoxon một phía. P2 và α = 0.05 là phụ và luôn được báo cáo kèm.

1. **Độ bền theo coreset.** FPR test > hold vẫn đúng với bank đầy đủ (p < 0.05).
2. **Tính cần (dom).** Ánh xạ test về train làm giảm FPR test/good. Tỷ lệ phần thổi được loại bỏ = (raw − dom)/(raw − hold).
   - *Ủng hộ nguyên nhân quang trắc:* loại ≥ 50% và p < 0.05.
   - *Bác bỏ vai trò chính:* loại < 25%.
   - Ở giữa, hoặc ≥ 50% nhưng p ≥ 0.05: không kết luận.
3. **Tính đủ (rev).** Ánh xạ hold sang màu của test làm tăng FPR hold (p < 0.05). Báo cáo thêm tương quan theo category giữa phần tăng này và phần thổi thật.
4. **Giả dược (plac).** Không làm FPR hold thay đổi quá 0.02. Nếu thay đổi quá 0.02 thì mục 2 và 3 không diễn giải được.
5. **Cách khắc phục không cần dữ liệu đích (inorm).** Thành công nếu phần thổi giảm ≥ 50% và TPR giảm ≤ 0.05 so với raw.

**Bộ dữ liệu mới:** MVTec LOCO (5 category), BTAD (3). Dự đoán: không đặt hướng. Báo cáo hold, test, và val/good chính thức của LOCO. Với 5 và 3 category, kiểm định từng bộ gần như không có lực (p nhỏ nhất 1/32 và 1/8), nên chỉ báo cáo mô tả và từng category.

**Giới hạn biết trước:** ánh xạ chỉ sửa phân phối pixel gộp theo kênh, không sửa hình học, độ nét, nhiễu, hay độ sáng không đều trong ảnh. Kết quả âm chỉ loại trừ phần quang trắc toàn cục. Mọi phân tích ngoài danh sách này ghi là post hoc.

---

## Kết quả (thêm sau khi chạy, 2026-12-22; không sửa phần trên)

Đã chạy: MVTec AD, MVTec LOCO, BTAD. **Chưa chạy: nhánh can thiệp trên MPDD và VisA** (hết hạn mức GPU tuần).

MVTec AD, P1, α = 0.10 (P2 trong ngoặc):

| Mục | Kết quả | Theo tiêu chí |
|---|---|---|
| 1. Bank đầy đủ | hold 0.094 → test 0.199, p = 0.011 (0.096 → 0.157, p = 0.036) | Đạt |
| 2. dom | test 0.199 → 0.244, loại −43% (0.157 → 0.233, −124%) | **Bác bỏ vai trò chính** (< 25%) |
| 2b. aff | 0.199 → 0.196, loại 3% (−7%) | Cũng < 25% |
| 3. rev | hold 0.094 → 0.126, p = 0.011 (0.096 → 0.117, p = 0.048); tương quan với phần thổi thật 0.09 (0.02) | Đạt về p, nhưng không khớp category |
| 4. plac | +0.010 (+0.004) | Đạt (≤ 0.02) |
| 5. inorm | test 0.182, hold 0.094; phần thổi giảm 16%, TPR +0.001 | **Không đạt** |

Ở α = 0.05, phần thổi không có ý nghĩa: P1 0.041 → 0.087 (p = 0.062), P2 0.042 → 0.073 (p = 0.18).

**Bộ mới (mô tả).** LOCO: P1 0.087 → 0.094, P2 0.085 → 0.158; phần P2 gần như chỉ ở pushpins (test 0.43, validation chính thức 0.51). BTAD: P1 0.088 → 0.055, P2 0.092 → 0.143.

**Post hoc.** Ánh xạ quantile làm hỏng ảnh grid và screw (screw P1 0.17 → 0.59), nên con số âm của dom một phần là do ánh xạ; aff không bị vậy và vẫn chỉ loại 3%. Chỉ leather giảm rõ (P1 0.72 → 0.52 với aff, 0.43 với inorm); wood không giảm.

**Kết luận.** Lệch màu/độ sáng toàn cục có thật và có thể tăng nhẹ FPR, nhưng không giải thích phần thổi trên MVTec AD. Nguyên nhân còn để ngỏ (hình học, kết cấu, độ nét, khác mẫu vật).

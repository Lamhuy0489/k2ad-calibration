# Đăng ký trước: phân rã nguyên nhân, lần thử cuối (2026-12-29, trước khi chạy)

**Đã loại trước đó:** lệch màu/độ sáng toàn cục (`prereg_interv.md`), cụm mẫu vật theo tên file (`prereg_blocks.md`).

**Đã xem (khám phá):** ảnh mẫu của wood, leather, carpet, grid, toothbrush. Leather test có vẻ được chiếu sáng khác và nếp nhăn rõ hơn; grid có góc xoay và độ nét khác; wood có vân khác. Ba nhóm dưới đây được chọn từ quan sát này.

**Ba nhóm nguyên nhân và một nhánh gộp** (`factors.py`, định nghĩa ở đầu file):
- **G** độ nét/tương phản theo dải tần; **L** ánh sáng không đều; **R** góc, lật, tỷ lệ; **all** cả ba.

**Phân tích chính:** MVTec AD, P1, α = 0.10, 15 category, 10 lần chia. Phần thổi của một nhánh = FPR test(nhánh) − FPR hold(nhánh); với G, hold và calib là của raw. Tỷ lệ loại bỏ = 1 − trung bình phần thổi(nhánh) / trung bình phần thổi(raw).
- Một nhóm được gọi là **nguyên nhân chính** nếu loại ≥ 50% và Wilcoxon một phía (phần thổi raw > phần thổi nhánh) có p < 0.05 sau hiệu chỉnh Holm cho 4 nhánh.
- **25–50%** và p Holm < 0.05: đóng góp một phần. Còn lại: không ủng hộ.
- Giả dược Gplac không được đổi FPR hold quá 0.02, nếu không G và all không diễn giải được.
- TPR của mỗi nhánh luôn được báo cáo. Nhánh L hoặc R loại ≥ 50% với TPR giảm ≤ 0.05 là **cách khắc phục không cần ảnh đích** (G và all cần test/good nên không tính).

**Phụ:** P2; α = 0.05; LOCO và MPDD (mô tả); kết quả từng category.

**Mô tả, không kiểm định:** phần thổi là toàn ảnh hay cục bộ: shift AUROC của khoảng cách patch trung vị so với patch lớn nhất.

**Quy tắc dừng.** Nếu không nhánh nào đạt mức nguyên nhân chính, dừng tìm nguyên nhân và báo cáo rằng nguyên nhân chưa xác định được. Không thêm nhánh thứ năm trên MVTec AD.

**Giới hạn.** Các can thiệp chỉ gần đúng; kết quả âm loại trừ phiên bản đã thử của từng nhóm, không loại trừ mọi dạng. Nội dung mới (vật liệu, mẫu vật khác) không can thiệp được bằng xử lý ảnh, nên chỉ có thể suy ra gián tiếp.

---
# Kết quả (2026-12-29, thêm sau khi chạy; phần trên giữ nguyên)

MVTec AD, P1, α = 0.10, 15 category. Raw: hold 0.094, test 0.199, phần thổi 0.105.

| Nhánh | Phần thổi | Loại bỏ | p | p Holm | TPR | Kết luận theo tiêu chí |
|---|---|---|---|---|---|---|
| G | 0.083 | 21% | 0.216 | 0.865 | 0.968 | không ủng hộ |
| L | 0.110 | −4% | 0.773 | 0.958 | 0.967 | không ủng hộ |
| R | 0.096 | 9% | 0.467 | 0.958 | 0.972 | không ủng hộ |
| all | 0.067 | 36% | 0.319 | 0.958 | 0.976 | không ủng hộ (≥ 25% nhưng không có ý nghĩa thống kê) |

- Giả dược hợp lệ: FPR hold 0.094 → 0.094 (P1), 0.095 → 0.108 (P2), đều dưới ngưỡng 0.02.
- P2, α = 0.10: G −54%, L 0%, R −28%, all −13%; mọi p Holm = 1.
- P1, α = 0.05: G 18%, L −21%, R −1%, all 19%; mọi p Holm = 1.
- MPDD P1 (mô tả): R 42%, p Holm 0.875. LOCO P1 gần như không có phần thổi; LOCO P2 không nhánh nào giảm đáng kể.
- **Quy tắc dừng được kích hoạt:** nguyên nhân chung chưa xác định được. Không thêm nhánh trên MVTec AD.

**Quan sát hậu nghiệm, không phải bằng chứng xác nhận.** Phần thổi P1 theo category: leather 0.59 → 0.19 với G; carpet 0.21 → 0.00 với R; wood (0.36) và toothbrush (0.23) hầu như không đổi ở mọi nhánh. Phần giảm trung bình của "all" chủ yếu đến từ leather và carpet, còn grid tăng (0.05 → 0.17). Với P2, leather lại tăng khi dùng G (0.13 → 0.28), nên G không phải lời giải thích nhất quán ngay cả cho leather.

**Toàn ảnh hay cục bộ (mô tả).** Với P1, shift AUROC của patch trung vị cao hơn patch lớn nhất ở 13/15 category, gợi ý sự lệch trải khắp ảnh hơn là do vài patch cá biệt.

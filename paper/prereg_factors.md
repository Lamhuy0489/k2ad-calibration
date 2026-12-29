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

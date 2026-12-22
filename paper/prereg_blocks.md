# Đăng ký trước: cụm mẫu vật là nguyên nhân thổi FPR? (2026-12-22, trước khi chạy)

**Giả thuyết.** Train/good gồm nhiều ảnh chụp từ ít mẫu vật (hoặc ít đợt chụp). Chia ngẫu nhiên khiến calib và hold có chung mẫu vật với fit, nên điểm của chúng thấp giả tạo. Test/good đến từ mẫu vật mới nên bị báo động sai.

**Đã xem trước khi viết bản này (khám phá, không phải bằng chứng xác nhận):**
- Tương quan điểm theo thứ tự tên file trong train: mạnh nhất ở wood và grid, có ở zipper, metal_nut, hazelnut; không rõ ở leather, bottle, tile, toothbrush. VisA cũng có ở một số category (pcb1, macaroni).
- Ảnh mẫu của wood, leather, carpet, grid, toothbrush. Toothbrush: train xếp theo nhóm màu. Wood: ảnh test bị báo sai có vẻ cùng một tấm gỗ.
- Mọi kết quả FPR trước đó.

**Code:** `blocks.py`; 20 lần lặp. P1 và P2 trên MVTec AD và MPDD; P2 trên VisA, LOCO, BTAD (P1 quá nặng cho CPU). Đơn vị phân tích là category, lấy trung bình qua các lần lặp.

**Phân tích chính: MVTec AD, P1, α = 0.10, Wilcoxon một phía. P2 và α = 0.05 là phụ, luôn báo cáo kèm.**

1. **Cụm có tồn tại.** FPR hold(block) − FPR hold(rand) > 0, p < 0.05.
2. **Cụm giải thích category nào bị thổi.** Spearman giữa mức tăng ở mục 1 và phần thổi thật (FPR test − FPR hold, split rand) ≥ 0.5 và p < 0.05.
3. **Hiệu chỉnh theo khối sửa được mà không cần ảnh đích.** So với CV+ phần ngẫu nhiên, CV+ phần theo khối (block) loại ≥ 50% phần vượt trên α và TPR giảm ≤ 0.05.
4. **CV+ theo cụm k-means (clust).** Cùng tiêu chí như mục 3. Lưu ý: giả lập cho thấy chia theo k-means làm tăng FPR hold ngay cả khi không có lệch, nên clust *không* được dùng làm bằng chứng cho mục 1 và 2.
5. **Đối chứng VisA (P2).** Báo cáo mức tăng ở mục 1 trên VisA và so với MVTec AD P2 (Mann–Whitney một phía). Nếu VisA tăng ngang MVTec thì cụm không giải thích được khác biệt giữa hai bộ.

**Diễn giải.** Giả thuyết được ủng hộ nếu đạt cả mục 1 và 2. Chỉ đạt mục 1: cụm có thật nhưng không phải nguyên nhân chính. Không đạt mục 1: không kết luận được, vì tên file có thể đã bị xáo trộn.

**Giới hạn biết trước.** Tên file chỉ là đại diện gián tiếp cho mẫu vật. Bộ dữ liệu không công bố mã mẫu vật.

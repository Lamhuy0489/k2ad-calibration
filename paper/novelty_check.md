# Tra cứu tính mới (2026-12-20; cập nhật 2026-12-21 sau khi chạy VisA)

Phạm vi: tìm kiếm web và tóm tắt arXiv. **Đã đọc toàn văn Thai & Nguyen, Deng và Choi (2026-12-21)**; các bài còn lại mới đọc tóm tắt.

## Các bài gần nhất

| Bài | Làm gì | Trùng với ta ở đâu |
|---|---|---|
| Deng, arXiv:2608.15090 (8/2026) | Tolerance limit phi tham số cho FAR; tính số ảnh normal cần có (150 ảnh → FAR ≥ 1.98%; 1% cần 299 ảnh) | Ý "α nhỏ nhất đạt được". Không xét shift |
| Thai & Nguyen, arXiv:2610.00236 (9/2026) | Few-shot DINOv2 trên MVTec + VisA; FAR bị thổi phồng dưới **corruption tổng hợp**; cần bao nhiêu category để chứng nhận ngưỡng | Rất gần (cùng bộ dữ liệu, cùng câu hỏi FAR). Có thể là tác giả Việt Nam, tức có thể là reviewer ở hội nghị trong nước |
| Choi, arXiv:2612.09701 (12/2026) | Hiệu chỉnh ngưỡng không nhãn dưới thay đổi ánh sáng, bền với tỉ lệ lỗi | Gần với Q3 của ta |
| Zhang–Wen–Chen, CertDefect, arXiv:2612.08863 | Chia sẻ tập normal giữa các sản phẩm, có cận hữu hạn mẫu cho số báo động nhầm | Cùng mảng, khác câu hỏi |
| Zhang et al., review, arXiv:2612.03819 | Giao thức dùng dữ liệu; tách alarm metric khỏi ranking metric; ngưỡng rank cần normal exchangeable | Ủng hộ động cơ bài của ta |
| Bergmann et al., IJCV 2021 (MVTec AD) | Chọn ngưỡng trên validation không lỗi; nói định tính rằng FPR validation có thể khác test | **Tiền lệ định tính cho phát hiện Q2**. Phải trích và nói rõ ta là người định lượng |
| MVTec AD 2, arXiv:2503.21622 | Shift ánh sáng; chọn ngưỡng không tương quan với AUROC | Shift có chủ đích, không phải train/test sạch |
| GitHub shayansalehi1381/anomaly-calibration | Conformal + tolerance limit trên VisA, shift tổng hợp, có hiệu chỉnh lại | Gần như trùng phần thực nghiệm Q2/Q3 (bản không peer-review). **Họ gộp test/good chính thức vào pool calibration**, tức đã ngầm giả định điều mà ta chỉ ra là sai trên MVTec |
| PolarReg (Das & Chaudhari, arXiv:2611.31216) | Ngưỡng χ_d "không cần calibration" trên ImageNet | Không tìm thấy bài nào thử lại trên dữ liệu ít hoặc dữ liệu công nghiệp |

## Đánh giá tính mới theo từng đóng góp

1. **Conformal/tolerance để kiểm soát FAR trong industrial AD:** không mới. [Chắc chắn] Phải bỏ khỏi danh sách đóng góp, chỉ dùng như công cụ.
2. **FAR bị thổi phồng dưới shift tổng hợp hoặc ánh sáng:** không mới. [Chắc chắn]
3. **Hiệu chỉnh lại bằng ảnh normal miền đích:** không mới. [Chắc chắn] Chỉ là kết quả xác nhận.
4. **Test/good *sạch* của MVTec không exchangeable với train/good:**
   - Định lượng theo category, kiểm định theo cặp qua 4 detector, kèm chẩn đoán không nhãn.
   - Chưa thấy ai làm. [Có khả năng cao]
   - Bergmann et al. đã nói định tính, nên đây là **định lượng một cảnh báo đã có**, không phải phát hiện hoàn toàn mới.
   - Có hệ quả thực tế: các giao thức gộp test/good vào calibration có thể sai **trên MVTec AD**.
   - **Cập nhật sau VisA:** trên VisA, cùng pipeline cho ra kết quả hoán đổi được (FPR test/good 0.087–0.099 ở α = 0.10, p ≥ 0.48; shift AUROC 0.49–0.52). [Chắc chắn, trong phạm vi 2 bộ dữ liệu]
     - Mạnh hơn: loại được khả năng lỗi do pipeline; VisA là đối chứng âm.
     - Hẹp hơn: đây là đặc tính của MVTec AD, không phải hiện tượng chung của dữ liệu công nghiệp.
     - Repo anomaly-calibration làm trên VisA nên việc họ gộp test/good **không sai** trên VisA. Không được dùng repo này làm ví dụ "giao thức sai"; chỉ nói rằng giả định đó phải kiểm tra theo từng bộ dữ liệu.
5. **Ngưỡng χ_d của PolarReg thất bại khi fine-tune trên dữ liệu ít:** mới. [Có khả năng cao] Nhưng hẹp: bài PolarReg mới ra khoảng 11/2026 và chưa phổ biến.

## Hệ quả

- **Với hội nghị trong nước** (FAIR hoặc tạp chí): đóng góp 4 (định vị lại thành giải thích và định lượng, sau Thai & Nguyen) và 5 đủ cho một bài nhỏ, nếu viết khiêm tốn và trích đủ các bài trên. [Có khả năng cao]
- **Với hội nghị quốc tế:** vẫn chưa đủ. [Ước đoán] VisA đã chạy và cho thấy hiện tượng 4 **là** đặc thù MVTec AD. Một bài quốc tế cần thêm ít nhất: nguyên nhân vật lý của shift (ánh sáng, đợt chụp) hoặc MVTec LOCO / AD 2 để xem hiện tượng có lặp lại ở các lần thu thập khác của MVTec không.
- **Thai & Nguyen (2610.00236) là bài gần nhất.** Phải đọc toàn văn trước khi nộp và phân biệt rõ: họ dùng shift tổng hợp và chứng nhận xuyên category; ta dùng shift tự nhiên giữa train/test sạch và null lý thuyết. Nếu họ báo FAR trên test/good sạch của MVTec mà không thấy thổi phồng, phải giải thích sự khác biệt (cỡ calib, detector).
- **Rủi ro chưa loại trừ:** có thể đã có bài về train/test shift của MVTec mà tìm kiếm của tôi không thấy, ví dụ trong workshop VAND hoặc bài về "hard normal". Mức tin cậy cho đóng góp 4 vì vậy chỉ là [Có khả năng cao].

## Nguồn

- https://arxiv.org/abs/2608.15090
- https://arxiv.org/abs/2610.00236
- https://arxiv.org/abs/2612.09701
- https://arxiv.org/abs/2612.08863
- https://arxiv.org/abs/2612.03819
- https://arxiv.org/abs/2606.13780
- https://arxiv.org/abs/2503.21622
- https://github.com/shayansalehi1381/anomaly-calibration
- https://d-nb.info/1226611842/34 (MVTec AD, IJCV 2021)

## Đọc toàn văn Thai & Nguyen, arXiv:2610.00236 (2026-12-21)

**Tác giả:** Gia Huy Thai (ĐH Khoa học Tự nhiên, ĐHQG-HCM) và Nguyễn Thái Anh (ĐH Văn Lang). Bản preprint gửi một tạp chí Elsevier. Khả năng cao họ là reviewer hoặc người nghe ở hội nghị trong nước.

**Họ làm gì:**
- Scorer: DINOv2 đóng băng + phần dư PCA64 (kế thừa SubspaceAD), không fine-tune.
- Calibration: chỉ k ∈ {1, 2, 4, 8} ảnh support lấy từ train/good, theo kiểu leave-one-image-out (LOIO). Rank có sàn 1/(k+1), nên α < 0.2 (k = 4) hoặc < 0.111 (k = 8) không đạt được.
- Đánh giá trên toàn bộ test của 15 category MVTec và 12 category VisA, với 4 loại corruption tổng hợp: nhiễu Gaussian, blur, độ sáng/tương phản, JPEG.
- Phần chính của bài: CRESS, giao thức chứng nhận ngưỡng xuyên category, và phép tính số category tối thiểu (≥ 14/29/59).

**Điểm trùng với ta (quan trọng):**
- Họ đã thấy **MVTec anti-conservative, VisA conservative** dưới mọi corruption. Kể cả blur và độ sáng, MVTec có FAR 0.21–0.22 so với VisA 0.13–0.15 ở k = 4 và nominal 0.20.
- Họ ghi rõ là **không giải thích nguyên nhân**.
- Điều kiện sạch trên MVTec của họ đã cho FAR 0.212 (0.257 khi fold-matched) ở nominal 0.20. Đây là dấu hiệu nhỏ của đúng hiện tượng ta đo, nhưng họ không tách riêng.
- Vì vậy "tương phản MVTec vs VisA" **không mới** về mặt quan sát. [Chắc chắn]

**Cái ta thêm (vẫn mới):** [Có khả năng cao]
- Đo trên ảnh sạch, không corruption, với đối chứng hold cùng phân phối. Điều này tách được "lệch train/test" khỏi "lỗi của calibration".
- n_cal lớn hơn (12–181 so với k ≤ 8), nên α = 0.05–0.10 đạt được và không bị sàn rank che.
- Dùng 4 detector (họ dùng 1), có Wilcoxon theo cặp, chẩn đoán shift AUROC không nhãn, và kiểm tra luật Beta.
- Đưa ra lời giải thích ứng viên cho tương phản họ để ngỏ: test/good của MVTec đã lệch so với train/good từ trước khi thêm corruption. Đây vẫn là **giả thuyết**, vì ta chưa chạy lại giao thức của họ.
- Ngưỡng χ_d của PolarReg: họ không đụng tới.

**Cách viết trong bài:**
- Trích họ là người đầu tiên báo cáo tương phản MVTec/VisA.
- Định vị bài của ta là "giải thích và định lượng trên dữ liệu sạch", không phải "phát hiện".
- Không nói họ sai: protocol của họ hợp lệ cho câu hỏi của họ.

**Kiểm chứng nhanh có thể làm thêm** [Ước đoán, khoảng 1 giờ CPU từ dữ liệu sẵn có]: lấy điểm số của ta, mô phỏng calibration k = 4/8 kiểu LOIO trên train/good và đo FAR trên test/good sạch. Nếu MVTec ra khoảng 0.21–0.28 và VisA khoảng 0.14, giả thuyết giải thích được củng cố trực tiếp.

## Kết quả mô phỏng (2026-12-21, `sim_loio.py`, `results/loio/`)

Áp dụng luật ngưỡng rank với k = 4/8 ảnh của Thai & Nguyen lên điểm số **sạch** của ta. Kết quả là FAR ở nominal 0.20; kỳ vọng dưới exchangeability là 0.200 / 0.111.

- **MVTec, PatchCore:** test/good 0.30 / 0.19–0.21, so với hold 0.21 / 0.12 (p ≤ 0.011).
- **VisA:** test/good 0.21 / 0.12, so với hold 0.20 / 0.11 (không ý nghĩa).
- **Chênh lệch MVTec−VisA chỉ từ ảnh sạch:** 0.07–0.09. Họ báo 0.11–0.14 khi có corruption.
- **Kết luận:** lệch sạch của MVTec có khả năng giải thích phần lớn tương phản họ thấy. [Có khả năng cao]
- **Không phải tái lập:** scorer khác (ta dùng bank dựng từ fit, họ dùng PCA k-shot), và họ không báo FAR sạch trên VisA nên không tách được chính xác.
- **Cách viết trong bài:** "consistent with / plausibly accounts for a large part". Không viết "explains".

## Thống kê ảnh (2026-12-21, `results/imgstats/report_imgstats.md`)

- **MVTec:** chỉ với 15 thống kê ảnh đơn giản (độ sáng, màu, độ bão hòa, độ nét...), logistic đã tách được test/good khỏi train/good ở 12/15 category; trung vị CV AUROC 0.87, carpet/leather/screw ≈ 1.0. **VisA:** 0/12 category (trung vị 0.51). [Chắc chắn]
- **Bản chất là lệch quang học toàn cục.** Leather: test bão hòa màu hơn. Carpet, hazelnut, metal_nut: test sáng hơn ở vùng tối và nền. Screw: test tối hơn. Phù hợp với việc ảnh test được chụp ở điều kiện ánh sáng hoặc cài đặt camera khác. [Có khả năng cao]
- **Mức tách được không dự đoán được category nào bị thổi FPR** (ρ ≈ 0). Lệch quang học có gần như khắp MVTec; nó có làm hỏng ngưỡng hay không tùy độ nhạy của detector.
- **Tính mới:** chưa thấy bài nào báo rằng test/good của MVTec AD tách được khỏi train/good bằng thống kê ảnh đơn giản. [Có khả năng cao, theo phạm vi tìm kiếm đã làm] Đây là bổ sung mạnh nhất cho đóng góp 3, và cũng trả lời trực tiếp câu hỏi Thai & Nguyen để ngỏ.
- **Rủi ro cần kiểm tra:** có thể đã có bài về "dataset bias" hoặc "shortcut" của MVTec AD báo điều tương tự. Nên tìm thêm với các từ khóa này trước khi nộp.
- **Tra cứu nhanh 2026-12-21:** không thấy nguồn nào báo lệch quang học giữa train/good và test/good của MVTec AD gốc.
  - Bài MVTec AD (CVPR 2019) nói ảnh được chụp dưới ánh sáng kiểm soát chặt, và với một số lớp vật thể thì ánh sáng được thay đổi có chủ đích. Cần đọc lại để biết lớp nào và có áp dụng riêng cho test không.
  - Các bài về shift như MVTec AD 2, ShiftBench (arXiv 2612.00491) và SPARC (arXiv 2608.18585) đều dùng shift được thiết kế hoặc tổng hợp.
  - Nguồn: https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf, https://arxiv.org/pdf/2612.00491, https://arxiv.org/pdf/2608.18585

## Đọc toàn văn Deng và Choi (2026-12-21)

**Deng, arXiv:2608.15090 (ĐH Đồng Tế):**
- Dùng tolerance limit thứ tự một phía cho FPR, kèm phép kiểm định không gian "paired-minus-crossed".
- Dữ liệu: ISP-AD và Magnetic Tile. **Không dùng MVTec hay VisA.** Calibration làm trên normal của miền đích.
- Không đo lệch train/test. Chỉ nói rằng khi có shift thì phải theo dõi và calibrate lại.
- **Trùng với ta: thấp.** [Chắc chắn] Chỉ dùng để trích ý "α nhỏ nhất đạt được" (150 ảnh → FAR ≥ 1.98%).

**Choi, arXiv:2612.09701:**
- Phương pháp CTA: hiệu chỉnh ngưỡng online, không cần nhãn, bền với tỉ lệ lỗi tăng. Phát triển trên MVTec và VisA, xác nhận trên các bộ khác với shift tổng hợp và trên M2AD với ánh sáng thật.
- Giao thức gần ta: calibration là 40% train/good, test chia thành stream và audit.
- **Phát hiện phụ đáng chú ý:** với điều kiện "không đổi", ngưỡng cố định đã vượt nominal 5%: M2AD 8.7%, AeBAD-S 13.3%. Với MPDD, Choi ghi rằng "the low tail of the test images lies above that of the calibration images". Tức là lệch train/test kiểu của ta có thể có ở các bộ khác. Choi không phân tích điều này.
- Tôi chưa tìm thấy số FPR của điều kiện "không đổi" trên MVTec trong bài; phần này chỉ có WBE (lỗi cân bằng xấu nhất).
- **Trùng với ta:** trung bình ở Q3, vì hiệu chỉnh lại là việc Choi làm tốt hơn và không cần nhãn. Thấp ở Q2: Choi không đo exchangeability trên ảnh sạch. [Có khả năng cao]
- **Hệ quả cho bài:**
  1. Trích Choi như bằng chứng gián tiếp rằng hiện tượng có thể không riêng MVTec (M2AD, AeBAD-S).
  2. Phần giới hạn nên nói rằng recalibration của ta (dùng ảnh có nhãn normal) là phương án đơn giản hơn CTA.
  3. Nếu muốn mở rộng, MPDD, AeBAD-S và M2AD là các bộ tiếp theo đáng thử bằng đúng pipeline (stage 1 + image stats).

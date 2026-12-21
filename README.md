# K2' — Tín hiệu độ lớn embedding JEPA cho phát hiện bất thường công nghiệp dữ liệu nhỏ

## Tệp
| Tệp | Vai trò |
|---|---|
| `run_stage1.py` | Giai đoạn 1: đối chứng A (chuẩn đặc trưng DINOv2 ViT-S/14, không fine-tune), PatchCore-WRN50 (P1), PatchCore-DINOv2 (P2), hiệu chuẩn conformal. Chạy trên Kaggle (`dovuong05/k2ad-stage1`, riêng tư). `--mock` để thử trên CPU. |
| `polarreg.py` | Cài lại PolarReg từ arXiv:2611.31216 (Eq. 1, 8–10, Sec. B.5.1). Chưa có mã gốc công khai. |
| `test_polarreg.py` | 6 kiểm tra tính chất (phân vị χ_d/C_d, bước hướng giữ độ lớn, giảm W2 góc, toy training hội tụ về χ_d). |
| `analyze.py` | Phân tích offline: AUROC theo nhóm/loại lỗi, CI bootstrap, đường FPR–α. |

## Giao thức (cố định trước khi có kết quả)
- Mỗi category: train/good chia ngẫu nhiên **K = 10** lần thành fit 60% / calib 20% / hold 20%.
  (Khác bản kế hoạch 70/30: thêm tập hold để đo FPR trên normal đổi chỗ được với calib.)
- fit: memory bank PatchCore, thống kê chuẩn hoá điểm magnitude. calib: ngưỡng conformal. hold + test/good: FPR thực tế.
- Ảnh 224×224, resize thẳng (không center-crop, để không cắt mất lỗi ở rìa).
- Điểm: càng lớn càng bất thường. `_neg` = đuôi dưới (như bài PolarReg), `_pos` = đuôi trên, `_abs` = hai phía (robust z theo fit).
- PatchCore tự cài (không dùng anomalib): WRN50 layer2+3, coreset tham lam 10%, điểm ảnh = max patch, không reweighting.
  P2 = kNN cosine trên patch DINOv2 sau LN (kiểu AnomalyDINO), bank đầy đủ.

## Những điểm đã biết từ bài PolarReg (đọc toàn văn)
- Độ lớn đo trên **đầu ra projector** (MLP 2 lớp ẩn 2048, BN, GELU; đầu vào = CLS 2 block cuối ghép lại; d = 256).
- Kiểm định OOD: **một phía, đuôi dưới**, ngưỡng là phân vị χ_d, "không cần dữ liệu calibration".
- Miss blur σ=1 và contrast 0.5 (AUROC 0.50) — vì augmentation làm encoder bất biến với các biến đổi này.
- η_û = 2, η_ρ = 3 cho mọi thí nghiệm.

## Hạn chế đã biết
- Với conformal, α nhỏ nhất đạt được là 1/(n_calib+1). Nhiều category có n_calib < 99 → **không thể kiểm soát α = 1%**. Đây là một phát hiện cần báo cáo, không phải lỗi.

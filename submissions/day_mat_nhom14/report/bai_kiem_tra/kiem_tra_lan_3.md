# Bài kiểm tra lần 3 — nhom14 — day_mat

- Fork: https://github.com/nnttrang05-design/hmyt-project · Nhánh: `gd6-evaluation-xai`
- Thành viên (MSSV) và vai trò: 20233777 (huấn luyện, đánh giá); 20233817 (tiền xử lý, XAI)

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết
| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Người lớn mắc ĐTĐ cần tầm soát; X = ảnh đáy mắt; Y = DR 0–4 | Giữ X, Y. Quần thể thực tế là ảnh BRSET, chưa chứng minh chỉ gồm người ĐTĐ cần tầm soát | `report/kiem_tra_lan_1.pdf`; KT2 A2 #13 |
| Metric chính + lý do FP/FN | KT1 Phần I | QWK; FN nguy hiểm hơn FP | **Đã đổi sang Macro F1**: BRSET mất cân bằng cực đoan → Macro F1 công bằng hơn QWK | `slides/`; `src/train_baseline.py` |
| Gap G1 | KT1 II.2 / KT2 A3 | KT1: rò rỉ dữ liệu và độ tin cậy XAI. KT2 G1: CNN nhẹ + XAI, 5 lớp ICDR trên BRSET | Phát biểu G1 khác nhau giữa KT1 và KT2. G1 của KT2 đã làm (3 CNN + Grad-CAM); XAI chưa kiểm chứng định lượng | KT2 A3; `src/xai_gradcam.py` |
| Baseline | KT1 II.2 | ResNet-18 hoặc ResNet-50 | Đạt: ResNet-18 | `src/train_baseline.py` |
| Cách chia tập / leakage | KT1 Phần IV | Chia theo bệnh nhân; augmentation, trọng số lớp chỉ dựa trên Train | Dùng split có sẵn từ Kaggle; **không có code chia**; đã có `assert` kiểm tra không trùng `patient_id` trong `src/eda.py` | `src/eda.py`; commit `d8eab31` |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Ghi hạn chế external validation; giữ tiền xử lý; phân tích FN; theo dõi phân tích | Đã ghi hạn chế và phân tích FN. KT2 ghi đã "Masking" nhưng **code không có circular masking** | `src/preprocess.py` |

### 0.2. Sổ thay đổi và đính chính
| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Dữ liệu: EyePACS + APTOS + Messidor (~92.501 ảnh) → BRSET (16.266 ảnh, 8.524 BN) | KT1 III | BRSET có split patient-level sẵn, đa dạng nhân khẩu học, phù hợp mục tiêu tầm soát | KT2 C1; `data/link_tai_du_lieu.txt` |
| 2 | Metric chính QWK → Macro F1 | KT1 I | Dữ liệu mất cân bằng cực đoan; Macro F1 công bằng hơn cho 5 lớp | `slides/`; `src/train_baseline.py`; KT3 E1 tính bù QWK |
| 3 | Kích thước 224×224 → 384×384 | KT1 IV | Giữ chi tiết vi tổn thương tốt hơn cho ảnh võng mạc | `src/preprocess.py` |
| 4 | Class weight "căn bậc 2" → `balanced` (không lấy căn) | KT1 I | `compute_class_weight("balanced")` là mặc định sklearn, ổn định hơn | `src/train_baseline.py` |
| 5 | Toàn bộ số liệu kết quả đã đổi (bảng A3) | KT2 B1 | Đổi pipeline, cách chia, tiêu chí chọn checkpoint (Val Macro F1) | `report/classification_report_*.csv` |
| 6 | Đính chính: KT2 C2 ghi Grad-CAM giải thích nhãn **thực tế**; code giải thích nhãn **dự đoán** | KT2 C2, A4 | Mô tả sai | `src/xai_gradcam.py` |
| 7 | Đính chính: không có circular masking | KT2 C2, C3 | Mới là hướng phát triển | `src/preprocess.py` |
| 8 | Đính chính: báo cáo ghi early stopping theo validation loss; code theo Val Macro F1 | Báo cáo, Phương pháp | Mô tả sai | `src/train_densenet.py`; đã sửa báo cáo tại commit `abc1234` `[NHÓM ĐIỀN SHA]` |
| 9 | Đính chính: VG-RETFound 96,39% là Accuracy, không phải F1-Macro (F1 = 95,84%) | Báo cáo, Giới thiệu | Ghi nhầm chỉ số | `review paper/Review paper.xlsx` #11 |
| 10 | Đính chính: báo cáo viết DenseNet-121 tối ưu giảm bỏ sót ca nặng; thực tế Sensitivity lớp 4 thấp nhất (67,31%) | Báo cáo, Kết luận | Kết luận trái số liệu | `report/classification_report_densenet.csv` |
| 11 | Bỏ bài #15 khỏi ma trận (trùng DOI với #5), sửa sau khi đã nộp KT2 | KT2 A2 | Trùng DOI. Mục tài liệu tham khảo cuối KT2 vẫn còn bài 15 | commit `28ec9ca` |


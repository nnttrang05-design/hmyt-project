# Nhật ký Khai báo Sử dụng Trí tuệ Nhân tạo (ai_disclosure_log.md)

- **Học phần:** Học máy trong Y tế (ET4248)
- **Đề tài:** 2.2 — Phân loại mức độ bệnh võng mạc đái tháo đường (Diabetic Retinopathy) từ ảnh đáy mắt (BRSET)
- **Nhóm:** nhom14
- **Thành viên (MSSV):** 20233777 (huấn luyện, đánh giá), 20233817 (tiền xử lý, XAI)
- **Ngày lập:** 2026-12-27
- **Phạm vi:** toàn bộ quá trình KT1 → KT3 (EDA, tiền xử lý, huấn luyện 3 mô hình, đánh giá, XAI, soạn báo cáo/slide)

## Nguyên tắc bắt buộc

Tuyệt đối không đưa dữ liệu bệnh nhân BRSET thô vào công cụ AI trực tuyến:
- Không dán ảnh đáy mắt, không dán CSV có `patient_id`, `image_id`, không dán log có định danh.
- Chỉ được dùng: mã nguồn, tên biến, thống kê tổng hợp (số lớp, số bệnh nhân), mô tả phương pháp.
- Mọi gợi ý của AI đều phải được nhóm kiểm chứng lại bằng file/CSV/commit trong repo trước khi đưa vào báo cáo.

## 1. Nhật ký theo mốc thực hiện

| Mốc | Công cụ AI | Mục đích & phạm vi hỗ trợ | Đầu vào có chứa dữ liệu BRSET thô? | Cách nhóm tự kiểm chứng độc lập |
|---|---|---|---|---|
| KT1 | Gemini | Gợi ý, tóm tắt bài toán lâm sàng | Không | Rà soát theo các bài báo công khai |
| KT2 (`078bee10cadad589225260a3d216b50a8aebcf97`) | ChatGPT / Gemini | Gợi ý cấu trúc code, sửa lỗi logic, gợi ý phân tích FP/FN (theo KT2 mục D) | Không | Tự chạy lại trên Kaggle, đối chiếu output (theo KT2 mục D). Khi rà soát KT3 mới phát hiện KT2 lệch CSV (§2 #1) |
| Huấn luyện ResNet-18, DenseNet-121, EfficientNet-B0 | ChatGPT / Gemini | Gợi ý cấu trúc `train_baseline.py`, `train_densenet.py`, `train_efficientnet.py`; gợi ý dùng Weighted Cross-Entropy, AMP, CosineAnnealingLR, early stopping theo Val Macro F1 | Không | Chạy lại trên Kaggle; đối chiếu `classification_report_*.csv`, `fp_fn_analysis_*.csv`, `auc_scores_*.csv` |
| Đánh giá + 95% CI Bootstrap | ChatGPT / Gemini | Gợi ý hàm `calc_bootstrap_ci`; cách vẽ ROC có Macro/Micro và inset zoom | Không | Macro F1 khớp `classification_report_*.csv`. CI chỉ có trong báo cáo/README; file `ci_bootstrap_*.txt` chưa commit |
| XAI Grad-CAM | ChatGPT / Gemini | Gợi ý dùng `ClassifierOutputTarget(pred_class)`; cách chồng heatmap đúng tọa độ 384×384 | Có đưa ảnh Grad-CAM vào công cụ AI | Đọc lại `src/xai_gradcam.py`; chạy lại, kiểm tra tiêu đề đúng/sai và heatmap |
| KT3 (2026-12-27) | ChatGPT / Gemini / Claude | Rà soát KT3, đối chiếu KT1–KT2, phát hiện sai lệch số liệu; Claude soạn nháp KT3 và rà soát nhật ký này | Claude tải toàn bộ repo (trong đó có ảnh đáy mắt), đọc mã, CSV chỉ số, chữ trong PDF và mở 3 ảnh ma trận nhầm lẫn. | `validate_submission.py`: PASSED trên `gd5` tại `a696a9e` |

## 2. Sai sót phát hiện khi rà soát

| # | Sai sót | Bằng chứng | Trạng thái | Cách khắc phục / kế hoạch |
|---|---|---|---|---|
| 1 | Số liệu KT2 không khớp CSV hiện tại (ResNet 93,08/53,86; DenseNet 94,19/54,81; EfficientNet 94,69/59,31) | `report/classification_report_*.csv`. Lịch sử CSV không có đúng ba cặp số này (gần nhất: DenseNet 94,19/56,99) | **Số hiện tại đã đúng theo CSV; giải trình chưa commit** | Dùng ResNet 88,88/47,44; DenseNet 95,43/60,34; EfficientNet 93,70/54,91. Giải trình ở KT3 §0.2 #5 |
| 2 | DOI trùng giữa bài #5 và #15 trong ma trận KT2 (`10.1186/s12886-026-04897-4`) | `report/kiem_tra_lan_2.md` A2 | Đã bỏ #15 khỏi ma trận (`28ec9ca`) | Xóa mục 15; kiểm DOI trên doi.org |
| 3 | KT2 khẳng định đã dùng Circular Masking | `src/preprocess.py:34-51` chỉ có crop + CLAHE; resize ở dòng 133 | **Chưa sửa trong `kiem_tra_lan_2.md`; đính chính trong nháp KT3, chưa commit** | Ghi là hướng phát triển (KT3 §0.2 #7) |
| 4 | KT2 khẳng định có `assert` chống trùng bệnh nhân | Trước `d8eab31`, `src/eda.py` chỉ `print` | **Đã bổ sung** (`d8eab31`, `src/eda.py:43-45`) | Chạy lại và lưu log |
| 5 | KT2 ghi Grad-CAM giải thích nhãn **thực tế**; code giải thích nhãn **dự đoán** | `src/xai_gradcam.py:97-98`; `kiem_tra_lan_2.md` C2 | **Chưa sửa trong KT2; đính chính trong nháp KT3, chưa commit** | KT3 §0.2 #6 |
| 6 | Báo cáo kết luận DenseNet-121 tối ưu giảm bỏ sót ca nặng | Sensitivity lớp 4: DenseNet 67,31% < ResNet 75,00% < EfficientNet 82,69% | **Chưa sửa trong báo cáo** | Sửa kết luận báo cáo và kiểm lại slide |
| 7 | BRSET bị mô tả là dữ liệu công khai tự do | PhysioNet: Credentialed Access; DUA cấm chia sẻ dữ liệu | **Đã phát hiện; đang xử lý** | Báo giảng viên |
| 8 | Slide vượt 10 MB | Bản cũ 10,9 MB; bản hiện tại 1,03 MB | **Đã khắc phục** (`e3b7309`); `validate_submission.py`  | Không |
| 9 | Từng tồn tại thư mục `slide/` bên cạnh `slides/` | `git ls-files` hiện chỉ còn `slides/` | **Đã khắc phục** (`2690301`) | Không |
| 10 | README ghi “có test tự động”; thực tế là `assert` chỉ chạy khi chạy `eda.py` | `README.md` mục 1 | **Đã khắc phục** | Đổi thành “có `assert` kiểm tra không trùng `patient_id` trong `src/eda.py`” |

Ghi chú: trạng thái theo nhánh `gd5-proposed-model` tại `a696a9e` (2026-12-27). “Nháp KT3” là file chưa commit.

## 3. Phần nhóm tự thực hiện

- Sử dụng bộ dữ liệu BRSET 1.0.1; ghi link, checksum (`data/link_tai_du_lieu.txt`).
- Quyết định pipeline: crop bounding box vùng võng mạc → CLAHE kênh L (LAB, clipLimit=2.0, tileGridSize=8×8) → resize 384×384.
- Chạy các script trong `src/` trên Kaggle (cấu trúc code có AI gợi ý, xem §1).
- Chạy 3 mô hình, đọc kết quả, phân tích FP/FN, Grad-CAM, tự viết nhận xét.
- Đối chiếu số liệu giữa CSV, README, báo cáo, slide (có AI hỗ trợ phát hiện sai lệch).
- Tự chịu trách nhiệm cuối cùng về nội dung nộp.

## 4. Khai báo công cụ AI đã dùng

| Công cụ | Dùng cho phần nào | Đã kiểm chứng lại bằng |
|---|---|---|
| ChatGPT (OpenAI) | Gợi ý cấu trúc code, sửa lỗi logic, gợi ý phân tích FP/FN (KT2 D) | Tự chạy lại trên Kaggle, đối chiếu output |
| Gemini (Google) | Gợi ý cấu trúc KT3, rà soát số liệu | Đọc lại file, chạy validate |
| Claude (Anthropic) | Soạn nháp KT3 từ repo; rà soát sai lệch số liệu và nhật ký này; hướng dẫn chép `gd5` sang `gd6` | Không |
| OpenCode (VSCode) | Tạo cấu trúc thư mục, docstring (KT2 D) | Review code |

## 5. Xác nhận

Nhóm xác nhận các nội dung trên là đúng theo hiểu biết của nhóm; việc chưa khắc phục được ghi rõ trạng thái tại §2. Nhóm chịu trách nhiệm cuối cùng về toàn bộ nội dung bài nộp.

- 20233777
- 20233817
- Ngày: 2026-12-27

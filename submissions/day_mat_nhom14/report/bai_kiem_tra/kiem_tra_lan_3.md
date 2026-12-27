# Bài kiểm tra lần 3 — nhom14 — day_mat

- Fork: https://github.com/nnttrang05-design/hmyt-project · Nhánh: `gd6-evaluation-xai`
- Thành viên (MSSV) và vai trò: 20233777 (huấn luyện, đánh giá); 20233817 (tiền xử lý, XAI)

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết
| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Người lớn mắc ĐTĐ cần tầm soát; X = ảnh đáy mắt; Y = DR 0–4 | Giữ X, Y. Quần thể thực tế là ảnh BRSET, chưa chứng minh chỉ gồm người ĐTĐ cần tầm soát | `report/kiem_tra_lan_1.pdf`; KT2 A2 #13 |
| Metric chính + lý do FP/FN | KT1 Phần I | QWK; FN nguy hiểm hơn FP | **Đã đổi sang Macro F1**: BRSET mất cân bằng cực đoan → Macro F1 công bằng hơn QWK | `slides/`; `src/04_train_baseline.py` |
| Gap G1 | KT1 II.2 / KT2 A3 | KT1: rò rỉ dữ liệu và độ tin cậy XAI. KT2 G1: CNN nhẹ + XAI, 5 lớp ICDR trên BRSET | Phát biểu G1 khác nhau giữa KT1 và KT2. G1 của KT2 đã làm (3 CNN + Grad-CAM); XAI chưa kiểm chứng định lượng | KT2 A3; `src/07_07_xai_gradcam.py` |
| Baseline | KT1 II.2 | ResNet-18 hoặc ResNet-50 | Đạt: ResNet-18 | `src/04_train_baseline.py` |
| Cách chia tập / leakage | KT1 Phần IV | Chia theo bệnh nhân; augmentation, trọng số lớp chỉ dựa trên Train | Dùng split có sẵn từ Kaggle; **không có code chia**; đã có `assert` kiểm tra không trùng `patient_id` trong `src/01_eda.py` | `src/01_eda.py`; commit `d8eab31` |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Ghi hạn chế external validation; giữ tiền xử lý; phân tích FN; theo dõi phân tích | Đã ghi hạn chế và phân tích FN. KT2 ghi đã "Masking" nhưng **code không có circular masking** | `src/03_preprocess.py` |

### 0.2. Sổ thay đổi và đính chính
| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Dữ liệu: EyePACS + APTOS + Messidor (~92.501 ảnh) → BRSET (16.266 ảnh, 8.524 BN) | KT1 III | BRSET có split patient-level sẵn, đa dạng nhân khẩu học, phù hợp mục tiêu tầm soát | KT2 C1; `data/link_tai_du_lieu.txt` |
| 2 | Metric chính QWK → Macro F1 | KT1 I | Dữ liệu mất cân bằng cực đoan; Macro F1 công bằng hơn cho 5 lớp | `slides/`; `src/04_train_baseline.py`; KT3 E1 tính bù QWK |
| 3 | Kích thước 224×224 → 384×384 | KT1 IV | Giữ chi tiết vi tổn thương tốt hơn cho ảnh võng mạc | `src/03_preprocess.py` |
| 4 | Class weight "căn bậc 2" → `balanced` (không lấy căn) | KT1 I | `compute_class_weight("balanced")` là mặc định sklearn, ổn định hơn | `src/04_train_baseline.py` |
| 5 | Toàn bộ số liệu kết quả đã đổi (bảng A3) | KT2 B1 | Đổi pipeline, cách chia, tiêu chí chọn checkpoint (Val Macro F1) | `report/classification_report_*.csv` |
| 6 | Đính chính: KT2 C2 ghi Grad-CAM giải thích nhãn **thực tế**; code giải thích nhãn **dự đoán** | KT2 C2, A4 | Mô tả sai | `src/07_07_xai_gradcam.py` |
| 7 | Đính chính: không có circular masking | KT2 C2, C3 | Mới là hướng phát triển | `src/03_preprocess.py` |
| 8 | Đính chính: báo cáo ghi early stopping theo validation loss; code theo Val Macro F1 | Báo cáo, Phương pháp | Mô tả sai | `src/05_train_densenet.py`; đã sửa báo cáo tại commit `abc1234` `[NHÓM ĐIỀN SHA]` |
| 9 | Đính chính: VG-RETFound 96,39% là Accuracy, không phải F1-Macro (F1 = 95,84%) | Báo cáo, Giới thiệu | Ghi nhầm chỉ số | `review paper/Review paper.xlsx` #11 |
| 10 | Đính chính: báo cáo viết DenseNet-121 tối ưu giảm bỏ sót ca nặng; thực tế Sensitivity lớp 4 thấp nhất (67,31%) | Báo cáo, Kết luận | Kết luận trái số liệu | `report/classification_report_densenet.csv` |
| 11 | Bỏ bài #15 khỏi ma trận (trùng DOI với #5), sửa sau khi đã nộp KT2 | KT2 A2 | Trùng DOI. Mục tài liệu tham khảo cuối KT2 vẫn còn bài 15 | commit `28ec9ca` |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  K["Kaggle: split train/val/test có sẵn"] --> E["01_eda.py: assert không trùng bệnh nhân"]
  K --> P["03_preprocess.py: crop, CLAHE, 384x384"]
  P --> T["train_*.py: Train fit, Val chọn checkpoint"]
  T --> V["02_evaluate.py: Test, CSV và hình, 95% CI"]
  T --> X["07_07_xai_gradcam.py: Grad-CAM"]
  V --> R["Báo cáo và slide"]
  X --> R
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| EDA + assert | `src/01_01_eda.py` | 3 file CSV | `phan_bo_nhan.png` | gd6 | 20233817 |
| Tiền xử lý | `src/03_preprocess.py` | ảnh gốc | `/kaggle/working/processed` (không commit) | gd6 | 20233817 |
| Huấn luyện ×3 | `src/04_train_baseline.py`, `05_train_densenet.py`, `06_train_efficientnet.py` | Train, Val | `mo_hinh_*_tot_nhat.pth` (không commit, chưa có checksum) | gd6 | 20233777 |
| Đánh giá | `src/02_evaluate.py` | Test, `.pth` | `classification_report_*.csv`, `auc_scores_*.csv`, `fp_fn_analysis_*.csv`, `ci_bootstrap_*.txt` | gd6 | 20233777 |
| XAI | `src/07_07_xai_gradcam.py` | Test, `.pth` | `gradcam_*.png` | gd6 | 20233817 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Class weights | Train | `src/04_train_baseline.py:104-107`, `05_train_densenet.py:104-107`, `06_train_efficientnet.py:103-106` |
| Augmentation | Chỉ áp dụng Train | `src/04_train_baseline.py:77-83`, `src/05_train_densenet.py:79-84`, `src/06_train_efficientnet.py:78-83` |
| Chọn checkpoint, early stopping | Val (Macro F1) | `src/04_train_baseline.py:189-212`, `src/05_train_densenet.py:191-214`, `src/06_train_efficientnet.py:190-213` |
| CLAHE, crop, chuẩn hóa ImageNet | Tham số cố định, không fit | `src/03_preprocess.py:27, 34-51, 126-132` |

- **assert không trùng ID (file:dòng):** `src/01_eda.py` (commit `d8eab31`); đã chạy và xác nhận không có bệnh nhân trùng.
- **T0 và các biến có tại T0:** T0 = lúc chụp ảnh; mô hình chỉ dùng điểm ảnh của một ảnh. `DR_ICDR` là nhãn, không làm đầu vào.
- **Ngưỡng quyết định:** không chọn ngưỡng; dùng argmax 5 lớp (`src/02_evaluate.py`).
- **Lưu ý:** việc chọn "mô hình tốt nhất" trong 3 kiến trúc dựa trên kết quả Test, nên con số của mô hình được chọn có thể lạc quan.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập** (chạy trên Kaggle, sau khi gắn dataset):

  ```bash
  python src/01_eda.py && python src/03_preprocess.py && python src/04_train_baseline.py && python src/05_train_densenet.py && python src/06_train_efficientnet.py && python src/02_evaluate.py && python src/07_07_xai_gradcam.py
  ```

  Chưa được kiểm chứng từ clone sạch; `03_preprocess.py` dùng đường dẫn cố định.

- **Môi trường:** Python 3.10+; `requirements.txt` (torch/torchvision dùng `>=` để tương thích Kaggle, các thư viện khác ghim `==`); seed 42; thời gian chạy **[NHÓM ĐIỀN]**.

| Chỉ số (Test, n=1619) | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| ResNet-18 Acc / Macro F1 | 93,08 / 53,86 | 88,88 / 47,44 | — | −4,20 / −6,42 điểm %; lý do: đổi tiêu chí chọn checkpoint từ Accuracy sang Macro F1, tối ưu lại số epoch và early stopping |
| ResNet-18 Sens / Spec lớp 4 | 80,77 / 98,28 | 75,00 / 97,89 | — | −5,77 / −0,39 |
| DenseNet-121 Acc / Macro F1 | 94,19 / 54,81 | 95,43 / 60,34 | — | +1,24 / +5,53 |
| DenseNet-121 Sens / Spec lớp 4 | 82,69 / 98,12 | 67,31 / 99,43 | — | −15,38 / +1,31 |
| EfficientNet-B0 Acc / Macro F1 | 94,69 / 59,31 | 93,70 / 54,91 | — | −0,99 / −4,40 |
| EfficientNet-B0 Sens / Spec lớp 4 | 78,85 / 98,91 | 82,69 / 98,09 | — | +3,84 / −0,82 |

Đã đối chiếu (27/12): số hiện tại khớp với CSV và ma trận nhầm lẫn đã commit. Đây không phải chạy lại mô hình.

---

## B. Review

### B1. Review tự động

- **SHA được review:** `924490fffae9ff46b92dc61890c2e5c336af222a` (commit mới nhất trên `gd6-evaluation-xai`)
- **Ngày chạy:** 27/12/2026
- **Lệnh:** `python3 scripts/review_project.py submissions/day_mat_nhom14 --online`
- **Tổng:** 29 đạt, 10 cảnh báo, 1 chưa đạt, 6 chờ GV, 6 không áp dụng. DOI chưa xác minh được do môi trường chặn Crossref.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M1 bài toán, y văn, EDA | 🟢 | Git và báo cáo tuần: GV đánh giá |
| M2 zero-leakage | 🟡 | Không có code chia tập; đã có assert |
| M2 tiền xử lý, baseline | 🟢 | |
| M3 ablation, tracking | 🟡 | Chưa có ablation, dashboard |
| M3 regularization | 🟢 | |
| M4 đa độ đo | 🟡 | Thiếu calibration; PR-AUC chưa có trong code |
| M4 XAI, phân tích lỗi | 🟢 | XAI theo ca chưa đủ số lượng (B4) |
| FINAL bài báo | 🔴 | Thiếu AI Disclosure trong báo cáo (đã có file log) |
| FINAL tái lập / slide | 🟡 / 🟢 | |

### B2. Xử lý phát hiện

| Mã check | Mức | file:dòng | Lỗi thật / dương tính giả | Hành động | Người xử lý | Review lại |
|---|---|---|---|---|---|---|
| F.AI_DISCLOSURE | ❌ | báo cáo; `docs/ai_disclosure_log.md` | Thật | Đã thêm file log; cần thêm mục vào báo cáo | 20233817 | Chưa |
| M2.SPLIT_PATIENT | ⚠️ | `src/` | Thật | Đã thêm assert; cần dẫn nguồn split | 20233777 | Chưa |
| M3.ABLATION | ⚠️ | — | Thật | Chưa làm; để Final | 20233777 | Chưa |
| M3.TRACKING | ⚠️ | `src/train_*.py` | Thật | Chưa có log theo epoch | 20233777 | Chưa |
| M4.CALIBRATION | ⚠️ | `src/02_evaluate.py` | Thật | Chưa có Brier/calibration curve | 20233777 | Chưa |
| F.PAPER_STRUCTURE | ⚠️ | báo cáo PDF | Có thể dương tính giả (PDF 2 cột) | Giải trình | 20233817 | Chưa |
| F.CREDIT | ⚠️ | báo cáo | Thật | Chưa có bảng CRediT | 20233777 | Chưa |
| F.README_RUN | ⚠️ | `README.md` | Thật | Đã sửa mô tả assert; cần thêm `run_all.sh` | 20233817 | Chưa |
| F.ABS_PATH | ⚠️ | `src/01_eda.py` và các script khác | Thật | Chưa đưa đường dẫn thành tham số | 20233817 | Chưa |
| I.CITATION_INTEGRITY | ⚠️ | — | Chưa kết luận (lỗi mạng) | Chạy lại `--online`; thêm `.bib` | 20233777 | Chưa |
| I.RESULT_TRACE | ⚠️ | `src/02_evaluate.py` | Đúng một phần: CSV có, file CI chưa commit | Commit `ci_bootstrap_*.txt` | 20233777 | Chưa |

### B3. Review nội bộ qua PR

| PR (link) | Tác giả | Reviewer | Nội dung | Commit sửa | Bài học |
|---|---|---|---|---|---|
| **[NHÓM ĐIỀN link PR nếu có; nếu không có ghi "Không có PR"]** | | | | | |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Chưa | BRSET gốc dùng PhysioNet Credentialed Health Data License, cấm chia sẻ quyền truy cập dữ liệu; repo công khai có ảnh đáy mắt | Hỏi GV ngay; đăng ký quyền PhysioNet; gỡ ảnh khỏi repo nếu không được phép |
| Chia theo bệnh nhân + assert | Đạt một phần | `src/01_eda.py` (commit `d8eab31`) | Lưu log chạy assert |
| Scaler/Imputer/SMOTE chỉ fit trên Train | Không áp dụng — không dùng; class weights chỉ từ Train | A2 | |
| Cố định random seed | Đạt | `set_seed(42)` trong `train_*.py` | |
| requirements cố định; README có lệnh tái lập | Chưa | torch `>=` (có comment giải thích); README đã sửa | Ghim `==` nếu chạy local ổn định; thêm `run_all.sh` |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Chưa | Thiếu PR-AUC; CI chỉ cho Macro F1 | Bổ sung PR-AUC và CI theo bệnh nhân |
| XAI + phân tích lỗi | Đạt một phần | 1 ảnh mỗi lớp mỗi mô hình | ≥3 TP và ≥2 FP/FN mỗi mô hình |
| Số liệu truy vết được tới output | Đạt một phần | CSV; CI thiếu file | Commit output CI |
| Trích dẫn có trong .bib, DOI đã xác minh | Chưa | Không có `.bib` | Tạo `.bib`, kiểm DOI |
| AI Disclosure + docs/ai_disclosure_log.md | Chưa | Đã có `docs/ai_disclosure_log.md`; báo cáo chưa có mục | Thêm mục vào báo cáo |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2:** KT1 không nộp kèm danh sách bài, nên chưa đối chiếu được. Sau KT2 bỏ #15 (trùng DOI). `Review paper.xlsx` có sheet thứ hai liệt kê RobustDRNet, không có trong ma trận KT2. **[NHÓM ĐIỀN lý do]**
- KT1 yêu cầu PDF toàn văn trong `05 Reference papers` và ghi trang/bảng cạnh số liệu: cả hai chưa có.

| # bài | Số liệu trong ma trận | Vị trí trong PDF/toàn văn gốc | Khớp? |
|---|---|---|---|
| 2 | EyePACS 82,9%; IDRiD 49,5% | Bảng 5 (0,8287; 0,4951) | Khớp |
| 10 | Acc 92,4%; F1 0,91; Kappa 0,89 | Bảng 3 tr.69; mục IV.F tr.72 | Khớp |
| 11 | Nội bộ 96,39%; BRSET 94,81% | Chưa tìm được toàn văn | Chưa kiểm |

- **Cách chọn:** `random.seed(14); random.sample([1..12, 14], 3)` → 2, 10, 11.
- **Kết quả kiểm DOI (--online):** chưa hoàn tất (Crossref bị chặn). **[NHÓM CHẠY LẠI]**. Lưu ý BRSET: KT2 dùng DOI PLOS, file Excel dùng DOI bản preprint medRxiv.
- **So sánh với y văn, các điểm không công bằng:** khác bộ dữ liệu (APTOS/EyePACS so với BRSET); khác số lớp (bài #7 gộp Severe với PDR; bài #12 gộp còn 2–3 lớp); lớp 0 chiếm khoảng 93% nên Accuracy không so được; nhóm chưa có external validation; test lớp 3 chỉ 6 ảnh. Vì vậy không kết luận hơn/kém.

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| ResNet-18 | 20233777 | M3 | 07/11 | 16/11 | `04_train_baseline.py` | +9; **[NHÓM ĐIỀN]** |
| DenseNet-121 | 20233777 | M3 | 08/11 | 30/11 | commit `2be91e5` | +22; **[NHÓM ĐIỀN]** |
| EfficientNet-B0 | 20233817 | M3 | 09/11 | 30/11 | commit `6665c62` | +21; **[NHÓM ĐIỀN]** |
| Grad-CAM | 20233817 | M4 | 10/11 | 30/11 | commit `aefadaa` | +20; **[NHÓM ĐIỀN]** |
| Báo cáo và repo | Cả 2 | Final | 15/11 | 27/12 | git log | ≥ +42; **[NHÓM ĐIỀN]** |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| main | Có | **[NHÓM ĐIỀN]** |
| gd5-proposed-model | Có | `d8eab31acef10e4febb157e8530ba1c89d4cbdeb` |
| gd6-evaluation-xai | Có | `924490fffae9ff46b92dc61890c2e5c336af222a` |

- **Issue báo cáo tuần:** **[NHÓM ĐIỀN]** / **[NHÓM ĐIỀN]** tuần
- **Commit đúng quy ước:** 0% (0/181). Lệnh đếm: `git log --no-merges --format='%an|%s' | grep -E '^(Dtkll0102|nnttrang05)' | grep -cE '\|(feat|fix|docs|style|refactor|test|chore|data|exp|perf|ci|build)([)]*)?!?: '`
- **Commit theo thành viên:** 20233777 — 111; 20233817 — 70

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Software, Investigation | 20233777 | Huấn luyện 3 mô hình | `src/train_*.py` | KT1 không phân vai: **[XÁC NHẬN]** |
| Validation, Formal analysis | 20233777 | Đánh giá, CI | `src/02_evaluate.py` | |
| Data curation, Software | 20233817 | Tiền xử lý | `src/03_preprocess.py` | |
| Visualization | 20233817 | Grad-CAM | `src/07_07_xai_gradcam.py` | |
| Writing | Cả 2 | Báo cáo, slide | `report/`, `slides/` | |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Lớp 3 quá ít (78 ảnh), Macro F1 thấp | F1 lớp 3 = 0,14–0,27; test chỉ 6 ảnh | Weighted CE; chưa thử phương án khác | CSV |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 27/12/2026 | Dùng BRSET | EyePACS/APTOS/Messidor (KT1) | Split patient-level sẵn; đa dạng nhân khẩu học | KT2 C1 |
| 27/12/2026 | Chọn checkpoint theo Val Macro F1 | QWK, Accuracy, val loss | Mất cân bằng lớp | `04_train_baseline.py` |
| ≤ 30/11 | So sánh thêm DenseNet-121, EfficientNet-B0 | chỉ ResNet-18 | So sánh kiến trúc chuyên sâu cho ảnh y tế | commit `2be91e5`, `6665c62` |

Rủi ro còn lại đến Final: giấy phép dữ liệu; không tái lập được split; mất file trọng số; kết luận trong báo cáo/slide trái số liệu; chưa external validation.

---

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Phụ lục FAIR/TRIPOD+AI/PROBAST+AI | `report/PHỤ LỤC…pdf` | DMP chính thức (bản D2 mới lập) |
| 2. Thu thập | Tải BRSET bản chia theo bệnh nhân từ Kaggle | `data/link_tai_du_lieu.txt` | Quyền sử dụng, ngày tải |
| 3. Xử lý, làm sạch | Crop ROI, CLAHE, resize; ghi ảnh lỗi | `03_preprocess.py` | Không lưu log số ảnh lỗi |
| 4. Chuẩn hóa | Nhãn ICDR 0–4; chuẩn hóa ImageNet | `train_*.py` | Từ điển dữ liệu |
| 5. Phân tích, tái lập | Seed, CSV, hình | `02_evaluate.py` | Log, trọng số, xác suất dự đoán |
| 6. FAIR, chia sẻ | Code công khai; checksum CSV | GitHub, `data/` | License repo/dữ liệu; repo có ảnh |
| 7. Lưu trữ, hủy | `.gitignore` chặn ảnh xử lý, trọng số | `.gitignore` | Thời hạn, cách hủy |
| Quản trị | Phân vai 2 người | KT2 | Người duyệt |
| Bảo mật, riêng tư | Dữ liệu ẩn danh bằng `patient_id` | KT2 C1 | Kiểm soát bản sao trên Kaggle |
| Pháp lý, đạo đức | Ghi "giấy phép phi thương mại" | KT2 C1 | Sai/thiếu so với license PhysioNet (B4) |
| Data Steward | Chưa chỉ định | — | **[NHÓM ĐIỀN MSSV]** |

### D2. DMP rút gọn

1. **Loại dữ liệu:** ảnh đáy mắt BRSET; nhãn `DR_ICDR`, `patient_id`; dữ liệu phái sinh: ảnh 384×384, trọng số, dự đoán, chỉ số, Grad-CAM.
2. **Công cụ, mã nguồn:** Python, PyTorch, torchvision, scikit-learn, OpenCV, albumentations, grad-cam; mã trên GitHub; chạy trên Kaggle.
3. **Chuẩn dữ liệu:** JPG; CSV UTF-8; thang ICDR 0–4; báo cáo theo TRIPOD+AI.
4. **Bảo tồn (đề xuất):** giữ code, CSV chỉ số, checksum trên GitHub; trọng số ở kho riêng tư; thời hạn đến khi công bố điểm cuối môn + 12 tháng, sau đó xóa bản sao ảnh. **[NHÓM DUYỆT]**
5. **Truy cập, quyền riêng tư:** chỉ người có quyền PhysioNet được giữ ảnh; không đưa ảnh, CSV nhãn lên kho công khai; không tái định danh.
6. **Giám sát:** Data Steward **[NHÓM ĐIỀN]**, rà soát tại mỗi mốc bằng checklist B4.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu |
|---|---|
| Protocol | `report/kiem_tra_lan_1.pdf`, `report/PHỤ LỤC…pdf` |
| DMP | Mục D2 của bài này |
| CRF / bảng biến | Bảng dưới; 102 cột gốc BRSET chưa được mô tả |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| image_id | Mã ảnh | chuỗi | — | tên file | Có | CSV | **[NHÓM ĐIỀN]** |
| patient_id | Mã bệnh nhân ẩn danh | định danh giả | — | — | Có (không làm đầu vào) | CSV | **[NHÓM ĐIỀN]** |
| exam_eye | Mắt được chụp | phân loại | — | **[NHÓM ĐIỀN mã hóa]** | Có (không dùng) | CSV | **[NHÓM ĐIỀN]** |
| DR_ICDR | Mức độ DR | thứ bậc | — | 0–4 | Không (nhãn đích) | CSV | 0% (theo Phụ lục) |
| ảnh | Ảnh đáy mắt | RGB | pixel | 384×384 sau xử lý | Có | file JPG | **[NHÓM ĐIỀN]** |

### D4. Truy vết nguồn gốc

Checksum SHA-256 của CSV (`data/link_tai_du_lieu.txt`): train `05b90b0b…d2fdb`, val `ecb2b501…fa04f`, test `35bd3bfc…55dbe`. Chưa có checksum cho ảnh. Phiên bản: BRSET 1.0.1; bản Kaggle **[NHÓM ĐIỀN phiên bản, ngày tải]**.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Cắt viền đen (ngưỡng 10) | Áp dụng mọi ảnh đọc được | `03_preprocess.py` | Bỏ nền |
| CLAHE kênh L | Mọi ảnh | `03_preprocess.py` | Tăng tương phản |
| Bỏ qua ảnh thiếu file / lỗi | **[NHÓM ĐIỀN từ log]** (tổng 3 split vẫn là 16.266) | `03_preprocess.py` | Không đọc được |

### D5. Lỗi thượng nguồn

- **Lỗi:** dùng bản đăng lại trên Kaggle của dữ liệu cần cấp quyền, rồi đưa ảnh minh họa lên repo công khai.
- **Phát hiện:** khi rà soát KT3, 27/12/2026.
- **Gốc ở giai đoạn:** 1–2 (lập kế hoạch, thu thập).
- **Chi phí sửa (ước đoán):** xin quyền PhysioNet, gỡ ảnh khỏi file và lịch sử Git; có thể phải kiểm tra lại split và huấn luyện lại.
- **Mục DMP lẽ ra đã chặn:** mục 5 (truy cập, tái sử dụng, quyền riêng tư).

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả trên Test (95% CI) | Hạn chế |
|---|---|---|---|---|
| Phân độ DR 5 mức, hạn chế bỏ sót ca nặng | CNN + XAI trên BRSET | DenseNet-121 | QWK 0,848 (0,789–0,897); Macro F1 0,603 (0,517–0,682); Sens lớp 4 0,673 (0,539–0,797) | Bỏ sót 17/52 ca PDR |
| | | EfficientNet-B0 | QWK 0,756 (0,684–0,817); Macro F1 0,549 (0,479–0,621); Sens lớp 4 0,827 (0,717–0,923) | Nhiều báo động giả lớp 4 |
| | | ResNet-18 | QWK 0,687 (0,610–0,752); Macro F1 0,474 (0,414–0,541); Sens lớp 4 0,750 (0,625–0,860) | Baseline |

- **Phân tích bổ sung, gộp "DR từ mức 2 trở lên" (không định trước):** độ nhạy / độ đặc hiệu — DenseNet 0,769 / 0,992; EfficientNet 0,824 / 0,972; ResNet 0,750 / 0,964. Số ca mức 4 bị đoán thành 0: DenseNet 2, EfficientNet 1, ResNet 2.
- **Cách tính:** CI của Macro F1 lấy từ báo cáo; QWK, Sens và phân tích gộp được tính lại từ ma trận nhầm lẫn đã commit (bootstrap 2.000 lần, seed 42, theo ảnh, chưa theo bệnh nhân nên CI có thể quá hẹp).
- **Kết quả có trả lời câu hỏi lâm sàng không:** mới một phần. Mô hình phân biệt được nhiều ca, nhưng vẫn bỏ sót 9–17 trong 52 ca PDR (theo lớp chính xác), lớp 3 chỉ đúng 1–2/6, chưa kiểm định ngoài. Chưa đủ cơ sở dùng tầm soát.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia, nguồn dữ liệu | Trung bình | Cao | Một nguồn, split lấy từ bên thứ ba, chưa kiểm định ngoài | B4, D5 |
| Biến dự báo | Thấp | Trung bình | Grad-CAM cho thấy chú ý vào viền/đốm sáng; không có masking | Báo cáo |
| Kết cục | Trung bình | Trung bình | Không đổi; lớp 3 rất hiếm | CSV |
| Phân tích | Thấp | Cao | Test lớp 3 = 6 ảnh; chọn mô hình theo Test; kết quả đổi giữa các lần chạy; thiếu calibration | A2, A3 |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Quyền dùng dữ liệu và nguồn gốc split chưa bảo đảm | License PhysioNet; không có code chia | Có thể không được công bố; không kiểm toán được leakage | Có — làm đầu tiên |
| 2 | Phát hiện ca nặng kém và không chắc chắn | 17/52 PDR bị bỏ sót (DenseNet); lớp 3 n=6 | Không hỗ trợ khẳng định an toàn cho tầm soát | Sửa một phần: nêu rõ, bootstrap theo bệnh nhân |
| 3 | Diễn giải trong báo cáo/slide mâu thuẫn số liệu và nhau | Slide nói Grad-CAM bám rất chính xác; báo cáo nói mô hình chú ý vào viền tối, bỏ qua vùng xơ hóa | Người đọc không biết kết luận XAI nào đúng | Có |

---

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| ChatGPT / Gemini | Gợi ý cấu trúc code, sửa lỗi logic, gợi ý phân tích FP/FN (theo KT2 D) | Tự chạy lại trên Kaggle, đối chiếu output (theo KT2 D) |
| OpenCode | Tạo cấu trúc thư mục, docstring | Review code (theo KT2 D) |
| Claude | Soạn nháp KT3 từ repo; rà soát sai lệch số liệu; hướng dẫn chép gd5 sang gd6 | **[NHÓM ĐIỀN: đã mở file:dòng nào, đối chiếu CSV nào]** |

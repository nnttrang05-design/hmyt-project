# Đề tài 2.2: Phân loại mức độ bệnh võng mạc đái tháo đường (BRSET)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Dataset-BRSET-2E8B57" alt="BRSET">
  <img src="https://img.shields.io/badge/Task-5--class%20DR%20grading-blue" alt="Task">
  <img src="https://img.shields.io/badge/XAI-Grad--CAM-orange" alt="XAI">
</p>

Đề tài phân loại **5 mức độ bệnh võng mạc đái tháo đường** (Diabetic Retinopathy) trên bộ dữ liệu **BRSET** (16.266 ảnh fundus, 8.524 bệnh nhân), so sánh ba kiến trúc **ResNet18 – DenseNet121 – EfficientNet-B0**, kèm **Grad-CAM** để giải thích quyết định của mô hình.

---

## 1. Mục tiêu

| # | Mục tiêu | Cách thực hiện |
|---|----------|----------------|
| 1 | Tiền xử lý ảnh y khoa đúng chuẩn | Cắt viền đen (ROI) + CLAHE trên không gian LAB + Resize 384×384 |
| 2 | Chống rò rỉ dữ liệu | Chia tập **theo bệnh nhân** (patient-level); có `assert` kiểm tra không trùng `patient_id` giữa Train/Val/Test trong `src/01_eda.py` |
| 3 | Xử lý mất cân bằng lớp | Weighted Cross-Entropy (trọng số `balanced`) |
| 4 | So sánh kiến trúc | ResNet18 / DenseNet121 / EfficientNet-B0, cùng recipe huấn luyện |
| 5 | Đánh giá toàn diện | Accuracy, F1-macro (kèm 95% CI Bootstrap), Macro AUC, Sensitivity, Specificity, Confusion Matrix |
| 6 | Giải thích mô hình | Grad-CAM + sanity check, phân tích FP/FN theo từng mức độ |

## 2. Bảng kết quả đánh giá trên tập Test (BRSET)

| Mô hình | Params | Accuracy | F1-macro | 95% CI (Macro F1) | Macro AUC | Sensitivity (Nhãn 4) | Specificity (Nhãn 4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ResNet-18 (Baseline) | 11.2M | 88.88% | 47.44% | 41.35% – 54.11% | 0.933 | 75.00% | 97.89% |
| DenseNet-121 | 8.0M | **95.43%** | **60.34%** | **51.71% – 68.23%** | **0.961** | 67.31% | **99.43%** |
| EfficientNet-B0 | **5.3M** | 93.70% | 54.91% | 47.94% – 62.06% | 0.944 | **82.69%** | 98.09% |

*Ghi chú:* Khoảng tin cậy 95% (95% CI) của Macro F1 được ước lượng bằng phương pháp Bootstrap (1.000 lần lặp, seed = 42). Khoảng CI khá rộng do tập Test có số mẫu rất nhỏ ở Nhãn 1 (23 ảnh) và Nhãn 3 (6 ảnh).

*(Ghi chú: DenseNet-121 là mô hình tốt nhất tổng thể, trong khi EfficientNet-B0 là mô hình nhẹ nhất nhưng bắt bệnh nặng (Nhãn 4) tốt nhất).*

## 3. Cấu trúc dự án

```text
day_mat_nhom14/
├── data/
│   └── link_tai_du_lieu.txt                  # Link tải Kaggle và mã checksum SHA-256
├── docs/
│   └── ai_disclosure_log.md                  # Nhật ký công bố sử dụng AI
├── report/                                   # Báo cáo, hình minh họa và kết quả đánh giá
│   ├── bai_kiem_tra/                         # Bài kiểm tra theo từng lần
│   │   ├── Readme.md                         # Lịch sử nộp bài kiểm tra
│   │   ├── kiem_tra_lan_1.pdf
│   │   ├── kiem_tra_lan_2.md
│   │   └── kiem_tra_lan_3.md
│   ├── Report_N14_20233817_20233777.pdf      # Báo cáo chính
│   ├── PHỤ LỤC — FAIR, TRIPOD+AI VÀ PROBAST+AI ÁP DỤNG CHO ĐỀ TÀI PHÂN LOẠI MỨC ĐỘ BỆNH VÕNG MẠC ĐÁI THÁO ĐƯỜNG (DR) TỪ ẢNH ĐÁY MẮT (2).pdf
│   ├── phan_bo_nhan.png                      # Biểu đồ phân bố nhãn (EDA)
│   ├── anh_mau_theo_muc_do.png               # Ảnh mẫu theo mức độ bệnh
│   ├── bieu_do_clahe.png                     # Minh họa hiệu quả CLAHE
│   ├── truoc_sau_tien_xu_ly.png              # Minh họa trước/sau tiền xử lý
│   ├── confusion_matrix_*.png                # Ma trận nhầm lẫn (ResNet18/DenseNet/EfficientNet)
│   ├── roc_curve_*.png                       # Đường cong ROC/AUC
│   ├── fp_fn_chart_*.png                     # Biểu đồ FP/FN
│   ├── gradcam_*.png                         # Trực quan Grad-CAM
│   ├── classification_report_*.csv           # Báo cáo phân loại
│   ├── auc_scores_*.csv                      # Điểm AUC
│   └── fp_fn_analysis_*.csv                  # Phân tích FP/FN
│   └── N14_Poster                            # Poster 
├── review paper/
│   └── Review paper.xlsx                     # Tổng hợp bài báo tham khảo
├── slides/
│   └── N14_20233817_20233777.pdf             # Slide thuyết trình
├── src/                                      # Mã nguồn chính
│   ├── 01_eda.py                             # Phân tích khám phá dữ liệu (EDA)
│   ├── 02_evaluate.py                        # Đánh giá mô hình (report, CM, ROC/AUC, FP/FN, 95% CI)
│   ├── 03_preprocess.py                      # Tiền xử lý ảnh (Crop ROI, CLAHE, Resize)
│   ├── 04_train_baseline.py                  # Huấn luyện ResNet-18 (baseline)
│   ├── 05_train_densenet.py                  # Huấn luyện DenseNet-121
│   ├── 06_train_efficientnet.py              # Huấn luyện EfficientNet-B0
│   └── 07_xai_gradcam.py                     # Tạo Grad-CAM giải thích mô hình
├── README.md                                 # Tài liệu tổng quan dự án
├── requirements.txt                          # Danh sách thư viện
└── submission.json                           # Metadata nộp bài
```
## 4. Pipeline
```text
BRSET raw (.jpg, ảnh gốc + CSV nhãn)
        │
        ▼
[1] EDA            → phân bố nhãn, số mắt/bệnh nhân, kiểm tra dữ liệu thiếu
        │
        ▼
[2] Split          → patient-level 80/10/10 (chống leakage)
        │
        ▼
[3] Preprocess     → crop viền đen → CLAHE (LAB) → Resize 384×384
        │
        ▼
[4] Train          → AdamW, Weighted CE, AMP, CosineAnnealingLR, Early Stopping (tối đa 30 epochs)
        │
        ▼
[5] Evaluate       → F1-macro, Macro AUC, Sensitivity, Specificity, Confusion Matrix, FP/FN
        │
        ▼
[6] Explain        → Grad-CAM + Sanity check (Đánh giá AI nhìn đúng vùng bệnh hay bị "học vẹt")
```
## 5. Cách chạy
| File script | Nội dung |
| :--- | :--- |
| `src/01_eda.py` | Phân tích khám phá dữ liệu (EDA): phân bố nhãn, kiểm tra rò rỉ bệnh nhân, chia tập |
| `src/03_preprocess.py` | Xử lý hàng loạt ảnh (Crop ROI, CLAHE, Resize 384x384) và lưu ra thư mục kết quả |
| `src/04_train_baseline.py` | Train mô hình ResNet-18 (Baseline) |
| `src/05_train_densenet.py` | Train mô hình DenseNet-121 |
| `src/06_train_efficientnet.py` | Train mô hình EfficientNet-B0 |
| `src/02_evaluate.py` | Đánh giá mô hình trên tập Test (báo cáo, ROC/AUC, FP/FN, 95% CI Bootstrap) |
| `src/07_xai_gradcam.py` | Tạo Grad-CAM để trực quan hóa vùng mô hình chú ý |

```bash
# Ví dụ chạy tiền xử lý
python src/03_preprocess.py --input_dir /kaggle/input/.../dataset_split --output_dir /kaggle/working/processed
```
## 6. Lưu ý
- Không commit ảnh bệnh nhân, file CSV split hay trọng số `.pth` (dữ liệu lớn và nhạy cảm).
- Kết quả chỉ mang tính nghiên cứu/học thuật, không dùng để chẩn đoán lâm sàng.

## 7. Trích dẫn
Dữ liệu được sử dụng trong project: Nakayama et al. (2024). BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. [Link Kaggle](https://www.kaggle.com/datasets/tanzinabdul/fundus-patientwise-split)

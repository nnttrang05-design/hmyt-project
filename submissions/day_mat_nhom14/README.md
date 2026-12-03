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
| 2 | Chống rò rỉ dữ liệu | Chia tập **theo bệnh nhân** (patient-level), có test tự động |
| 3 | Xử lý mất cân bằng lớp | Weighted Cross-Entropy (trọng số `balanced`) |
| 4 | So sánh kiến trúc | ResNet18 / DenseNet121 / EfficientNet-B0, cùng recipe huấn luyện |
| 5 | Đánh giá toàn diện | Accuracy, F1-macro, F1-weighted, Sensitivity, Specificity, Confusion Matrix |
| 6 | Giải thích mô hình | Grad-CAM + sanity check, phân tích FP/FN theo từng mức độ |

## Bảng 2. Kết quả

| Model | Params | Accuracy | F1-macro | Sensitivity (Nhãn 4) | Specificity (Nhãn 4) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ResNet18 | 11.2M | 92.90% | 53.71% | 69.23% | 98.92% |
| DenseNet121 | 8.0M | 93.89% | 58.70% | 69.23% | 99.17% |
| EfficientNet-B0 | 5.3M | 91.66% | 52.35% | 78.85% | 98.40% |

## 3. Cấu trúc dự án

```text
day_mat_nhom14/
├── data/                    # Thư mục chứa metadata của dữ liệu
│   └── link_tai_du_lieu.txt # Link tải Kaggle và mã Checksum SHA-256 của tập dữ liệu
├── report/                  # Thư mục chứa báo cáo (PDF, DOCX...)
├── review paper/            # Bài báo review (bài báo khoa học tham khảo)
├── slide/                   # Slide thuyết trình (PPTX, PDF...)
├── src/                     # Toàn bộ mã nguồn chính của dự án
│   ├── eda.py               # Script Phân tích Khám phá Dữ liệu (EDA)
│   ├── preprocess.py        # Script Tiền xử lý ảnh (Crop ROI, CLAHE, Resize) - Dùng CLI
│   ├── train_baseline.py    # Script huấn luyện mô hình Baseline (ResNet18)
│   ├── train_densenet.py    # Script huấn luyện mô hình DenseNet121
│   ├── train_efficientnet.py# Script huấn luyện mô hình EfficientNet-B0
│   ├── evaluate.py          # Script đánh giá mô hình trên tập Test (Confusion Matrix, FP/FN)
│   ├── evaluate_ci.py       # Script tính 95% CI (Bootstrap), ROC-AUC, PR-AUC, Calibration
│   └── xai_gradcam.py       # Script tạo Grad-CAM để giải thích mô hình
├── .gitignore               # Bỏ qua các file rác, ảnh processed và model weights
├── README.md                # Tệp giới thiệu tổng quan dự án
├── requirements.txt         # Ghim phiên bản các thư viện (numpy, torch, opencv...)
└── submission.json          # Tệp metadata nộp bài (chứa thông tin nhóm, mô tả)
```
## 4. Pipeline
```text
BRSET raw (.jpg, ảnh gốc + CSV nhãn)
        │
        ▼
[1] EDA            → phân bố nhãn, số mắt/bệnh nhân, kích thước ảnh
        │
        ▼
[2] Split          → patient-level 70/15/15  (chống leakage)
        │
        ▼
[3] Preprocess     → crop viền đen → CLAHE (LAB) → 384×384
        │
        ▼
[4] Train          → AdamW 1e-4, batch 32, weighted CE, AMP, early stopping (patience 5)
        │
        ▼
[5] Evaluate       → F1-macro, Sensitivity, Specificity, Confusion Matrix, FP/FN
        │
        ▼
[6] Explain        → Grad-CAM + sanity check
```
## 5. Dữ liệu
```text
Tải BRSET (xem hướng dẫn trong docs/BRSET_DATASET_DOCUMENTATION.md).
Giải nén vào data/raw/ — không commit ảnh (đã có .gitignore).
Tạo file CSV split (data/splits/train.csv, val.csv, test.csv) bằng notebooks/01_eda.py hoặc lấy từ bản split có sẵn của BRSET.
```
## 6. Cách chạy
| File script | Nội dung |
| :--- | :--- |
|src/eda.py|	Phân tích khám phá dữ liệu (EDA): Phân bố nhãn, kiểm tra 2 mắt/bệnh nhân, chia tập|
|src/preprocess.py|	Xử lý hàng loạt ảnh (Crop ROI, CLAHE, Resize 384x384) và lưu ra thư mục kết quả|
|src/train_baseline.py|	Train mô hình ResNet-18 (Baseline)|
|src/train_densenet.py|	Train mô hình DenseNet-121|
|src/train_efficientnet.py|Train mô hình EfficientNet-B0|
|src/evaluate.py|	Đánh giá mô hình trên tập Test (Confusion Matrix, báo cáo FP/FN)|
|src/xai_gradcam.py|	Tạo Grad-CAM để trực quan hóa vùng mô hình chú ý|

## 7. Lưu ý
Không commit ảnh bệnh nhân, file CSV split hay trọng số .pth — .gitignore đã chặn.
Kết quả chỉ mang tính nghiên cứu/đồ án, không dùng để chẩn đoán.

## 8. Trích dẫn
Dữ liệu được sử dụng trong đồ án: Nakayama et al. (2024). BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. [Link Kaggle](https://www.kaggle.com/datasets/tanzinabdul/fundus-patientwise-split)

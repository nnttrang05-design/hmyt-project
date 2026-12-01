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

## 2. Kết quả

> Bảng dưới đây được điền tự động từ `results/metrics/` sau khi chạy các script huấn luyện.

| Model | Params | Accuracy | F1-macro | Sensitivity (Nhãn 4) | Specificity (Nhãn 4) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ResNet18 | 11.2M | 93.08% | 53.86% | 80.77% | 98.28% |
| DenseNet121 | 8.0M | 94.19% | 54.81% | 82.69% | 98.12% |
| EfficientNet-B0 | 5.3M | 94.69% | 59.31% | 78.85% | 98.91% |

Hình ảnh minh hoạ nằm trong `results/figures/`

## 3. Cấu trúc dự án

```text
day_mat_nhom14/
├── main.py                           # Pipeline điều khiển toàn bộ quá trình (Train/Evaluate) 
├── configs/                          # Chứa các file cấu hình YAML
├── data/                             # Chứa file link tải dữ liệu BRSET
├── docs/                             # Tài liệu dự án
├── notebooks/                        # Script huấn luyện (01_eda.py, 02_preprocessing.py, 03_1_train_resnet18.py, v.v.)
├── results/
│   ├── figures/                      # Chứa ảnh kết quả (Confusion Matrix, Grad-CAM)
│   ├── metrics/                      # Chứa file báo cáo kết quả (classification_report, fp_fn_analysis)
│   └── models/                       # Lưu trọng số mô hình (.pth)
├── src/
│   ├── __init__.py
│   ├── data/                         
│   │   ├── __init__.py
│   │   ├── dataset.py                # Xử lý dữ liệu
│   │   └── splitters.py              # Chia tập Patient-level, kiểm tra rò rỉ
│   ├── preprocessing/                
│   │   ├── __init__.py
│   │   ├── batch_process.py
│   │   ├── circular_mask.py          # Tạo mặt nạ tròn (Hướng phát triển)
│   │   ├── enhancement.py            # CLAHE
│   │   ├── roi_cropper.py            # Auto-Crop ROI
│   │   └── transforms.py             # Data Augmentation
│   ├── models/                       
│   │   ├── __init__.py
│   │   ├── architectures.py          # Khởi tạo 3 mô hình
│   │   ├── losses.py                 # Weighted Cross-Entropy
│   │   ├── optimizer.py              # AdamW
│   │   ├── scheduler.py              # CosineAnnealingLR
│   │   └── trainer.py                # Vòng lặp huấn luyện
│   ├── evaluation/                   
│   │   ├── __init__.py
│   │   ├── error_analysis.py         # Phân tích FP/FN
│   │   ├── evaluator.py              # Xuất kết quả ra file
│   │   └── metrics.py                # Tính toán chỉ số
│   ├── xai/                          
│   │   ├── __init__.py
│   │   └── gradcam.py                # Trực quan hóa vùng AI chú ý
│   └── utils/                        
│       ├── __init__.py
│       ├── checkpoint.py             
│       ├── config.py                 
│       ├── early_stopping.py         
│       ├── logger.py                 
│       └── seed.py                   
├── tests/                            # Kiểm thử tự động (Pytest)
├── .gitattributes
├── .gitignore
├── pyproject.toml                    
├── requirements.txt
└── README.md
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
|01_eda.py|	Phân bố nhãn, kiểm tra 2 mắt/bệnh nhân, chia tập |
|02_preprocessing.py|	Xử lý hàng loạt ảnh ra data/processed/|
|03_1_model_training_resnet18.py|	Train ResNet-18, đánh giá, Grad-CAM|
|03_2_model_training_DenseNet.py|	Train DenseNet-121, đánh giá, Grad-CAM|
|03_3_model_training_efficientnet.py|	Train EfficientNet-B0, đánh giá, Grad-CAM|

## 7. Lưu ý
Không commit ảnh bệnh nhân, file CSV split hay trọng số .pth — .gitignore đã chặn.
Kết quả chỉ mang tính nghiên cứu/đồ án, không dùng để chẩn đoán.

## 8. Trích dẫn
Dữ liệu được sử dụng trong đồ án: Nakayama et al. (2024). BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos. [Link Kaggle](https://www.kaggle.com/datasets/tanzinabdul/fundus-patientwise-split)

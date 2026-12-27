# =====================================================================
# FILE: evaluate.py
# CHỨC NĂNG: Đánh giá toàn diện mô hình (Report, Confusion Matrix,
#            FP/FN, ROC/AUC, 95% CI Bootstrap cho Macro F1)
# HỖ TRỢ: ResNet-18, DenseNet-121, EfficientNet-B0
# Tác giả: Nhóm N14
# =====================================================================

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import pandas as pd
import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, multilabel_confusion_matrix,
    roc_curve, auc, f1_score
)
from sklearn.preprocessing import label_binarize
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

cv2.setNumThreads(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==================== HÀM TÍNH 95% CI BOOTSTRAP ====================
def calc_bootstrap_ci(y_true, y_pred, n_bootstraps=1000, seed=42):
    """
    Tính 95% Confidence Interval cho Macro F1 bằng Bootstrap.
    Trả về (ci_lower, ci_upper).
    """
    rng = np.random.RandomState(seed)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    scores = []

    for _ in range(n_bootstraps):
        idx = rng.randint(0, len(y_true_arr), len(y_true_arr))
        # Bỏ qua mẫu không đủ 2 lớp (tránh chia cho 0 khi tính F1)
        if len(np.unique(y_true_arr[idx])) < 2:
            continue
        scores.append(f1_score(y_true_arr[idx], y_pred_arr[idx],
                               average='macro', zero_division=0))

    scores = np.sort(np.array(scores))
    return scores[int(0.025 * len(scores))], scores[int(0.975 * len(scores))]


# ==================== HÀM ĐÁNH GIÁ CHÍNH ====================
def evaluate_model(model_name, model_path, save_dir="/kaggle/working/results"):
    """
    Hàm đánh giá mô hình.
    model_name: 'resnet18', 'densenet121', hoặc 'efficientnet_b0'
    model_path: Đường dẫn tới file .pth
    save_dir: Thư mục lưu kết quả (biểu đồ, csv)
    """
    print(f"\n{'='*60}")
    print(f"BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH: {model_name.upper()}")
    print(f"{'='*60}")

    # 1. TẠO THƯ MỤC LƯU KẾT QUẢ
    os.makedirs(f"{save_dir}/figures", exist_ok=True)
    os.makedirs(f"{save_dir}/metrics", exist_ok=True)

    # 2. TÌM ĐƯỜNG DẪN DỮ LIỆU
    train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    valid_paths = [p for p in train_csv_paths if "dataset_split" in p]
    if not valid_paths:
        raise FileNotFoundError("Không tìm thấy dữ liệu!")
    BASE = os.path.dirname(os.path.dirname(valid_paths[0]))
    PROC = "/kaggle/working/processed"

    # Tự động tìm file model nếu đường dẫn không tồn tại
    if not os.path.exists(model_path):
        alt = glob.glob(f"/kaggle/input/**/{os.path.basename(model_path)}*", recursive=True)
        if alt:
            model_path = alt[0]
            print(f"⚠️  Đã tự động tìm thấy model tại: {model_path}")
        else:
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {model_path}")

    # 3. CHUẨN BỊ DATALOADER
    class DRDataset(Dataset):
        def __init__(self, df, img_dir, transform=None):
            self.df = df
            self.img_dir = img_dir
            self.transform = transform
        def __len__(self): return len(self.df)
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = f"{self.img_dir}/{row['image_id']}.jpg"
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            label = int(row["DR_ICDR"])
            if self.transform:
                img = self.transform(image=img)["image"]
            return img, label

    val_transform = A.Compose([
        A.Resize(384, 384),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    df_test = pd.read_csv(f"{BASE}/test/test.csv")
    test_dataset = DRDataset(df_test, f"{PROC}/test", val_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                             num_workers=4, pin_memory=True)

    # 4. KHỞI TẠO VÀ LOAD MODEL
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 5)
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 5)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    else:
        raise ValueError("model_name phải là 'resnet18', 'densenet121', hoặc 'efficientnet_b0'")

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # 5. DỰ ĐOÁN (LẤY CẢ NHÃN VÀ XÁC SUẤT)
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Đang dự đoán Test"):
            imgs = imgs.to(device)
            outputs = model(imgs)

            preds = outputs.argmax(1).cpu().numpy()
            probs = torch.softmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

    all_probs = np.array(all_probs)
    class_names = ["0 Khong co", "1 Nhe", "2 Trung binh", "3 Nang", "4 Tang sinh"]
    class_names_vi = ['0 - Không bệnh', '1 - Nhẹ', '2 - Trung bình', '3 - Nặng', '4 - Tăng sinh']

    # 6. BÁO CÁO PHÂN LOẠI (CLASSIFICATION REPORT)
    report_dict = classification_report(all_labels, all_preds,
                                        target_names=class_names,
                                        zero_division=0, digits=4,
                                        output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names,
                                zero_division=0, digits=4))

    # Lưu CSV
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(f"{save_dir}/metrics/classification_report_{model_name}.csv")

    # ==================== 6.5. TÍNH 95% CI BOOTSTRAP CHO MACRO F1 ====================
    print("\nĐang tính 95% CI Bootstrap cho Macro F1 (1000 lần lặp)...")
    ci_lower, ci_upper = calc_bootstrap_ci(all_labels, all_preds)
    macro_f1_val = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    print(f"-> MACRO F1-SCORE: {macro_f1_val:.4f} "
          f"(95% CI: {ci_lower:.4f} - {ci_upper:.4f})")

    # 7. TÍNH TOÁN SPECIFICITY, FP, FN
    mcm = multilabel_confusion_matrix(all_labels, all_preds)
    data_fp_fn = []
    for i in range(5):
        tn, fp, fn, tp = mcm[i].ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        data_fp_fn.append({
            "Muc do benh": class_names[i],
            "True Positive": tp,
            "False Positive (FP)": fp,
            "False Negative (FN)": fn,
            "True Negative": tn,
            "Specificity": f"{spec:.4f}"
        })
    df_fp_fn = pd.DataFrame(data_fp_fn)
    df_fp_fn.to_csv(f"{save_dir}/metrics/fp_fn_analysis_{model_name}.csv", index=False)

    # 8. VẼ CONFUSION MATRIX
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["0", "1", "2", "3", "4"],
                yticklabels=["0", "1", "2", "3", "4"])
    plt.title(f"Confusion Matrix {model_name} - Test Set", fontweight="bold")
    plt.xlabel("Du doan (Predicted)")
    plt.ylabel("Thuc te (True)")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/figures/confusion_matrix_{model_name}.png",
                dpi=150, bbox_inches="tight")
    plt.close('all')

    # 9. VẼ BIỂU ĐỒ FP/FN
    ax = df_fp_fn.plot(x="Muc do benh",
                       y=["False Positive (FP)", "False Negative (FN)"],
                       kind="bar", figsize=(10, 5),
                       color=["#ff9999", "#66b3ff"])
    plt.title(f"So sanh so ca Bao dong gia (FP) va Bo sot benh (FN) - {model_name}",
              fontweight="bold")
    plt.ylabel("So luong ca")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    fig = ax.get_figure()
    fig.savefig(f"{save_dir}/figures/fp_fn_chart_{model_name}.png",
                dpi=150, bbox_inches="tight")
    plt.close('all')

    # 10. VẼ BIỂU ĐỒ ROC / AUC (CÓ MACRO VÀ INSET ZOOM)
    classes = [0, 1, 2, 3, 4]
    y_true_bin = label_binarize(all_labels, classes=classes)

    fig, ax = plt.subplots(figsize=(10, 8))
    auc_scores = {}
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fpr_dict, tpr_dict = {}, {}

    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], all_probs[:, i])
        fpr_dict[c], tpr_dict[c] = fpr, tpr
        auc_scores[c] = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                label=f"{class_names_vi[i]} (AUC = {auc_scores[c]:.3f})")

    # Micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), all_probs.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, linestyle="--", color="black",
            linewidth=2.5, label=f"Micro-average (AUC = {auc_micro:.3f})")

    # Macro-average
    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(5)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(5):
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
    mean_tpr /= 5
    fpr_macro, tpr_macro = all_fpr, mean_tpr
    auc_macro = auc(fpr_macro, tpr_macro)
    ax.plot(fpr_macro, tpr_macro, linestyle=":", color="navy",
            linewidth=3, label=f"Macro-average (AUC = {auc_macro:.3f})")

    # Trang trí
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Tỷ lệ Dương tính giả (1 - Specificity)", fontsize=12)
    ax.set_ylabel("Tỷ lệ Dương tính thật (Sensitivity)", fontsize=12)
    ax.set_title(f"Đường cong ROC - {model_name} (Tập Test)",
                 fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11, framealpha=0.9)
    ax.grid(alpha=0.3)

    # Inset Zoom
    axins = inset_axes(ax, width="100%", height="100%", loc='lower left',
                       bbox_to_anchor=(0.22, 0.34, 0.35, 0.35),
                       bbox_transform=ax.transAxes)
    for i, c in enumerate(classes):
        axins.plot(fpr_dict[c], tpr_dict[c], color=colors[i], linewidth=2)
    axins.plot(fpr_micro, tpr_micro, linestyle="--", color="black", linewidth=2)
    axins.plot(fpr_macro, tpr_macro, linestyle=":", color="navy", linewidth=2)
    axins.set_xlim(0.0, 0.25)
    axins.set_ylim(0.75, 1.01)
    axins.grid(alpha=0.3)
    axins.tick_params(axis='both', which='major', labelsize=9)
    mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.5", linestyle="--")

    plt.savefig(f"{save_dir}/figures/roc_curve_{model_name}.png",
                dpi=200, bbox_inches='tight')
    plt.close('all')

    # 11. LƯU FILE CSV ĐIỂM AUC
    df_auc = pd.DataFrame({
        'Muc do benh': class_names_vi + ['Micro-average', 'Macro-average'],
        'AUC Score': [auc_scores[c] for c in classes] + [auc_micro, auc_macro]
    })
    df_auc.to_csv(f"{save_dir}/metrics/auc_scores_{model_name}.csv", index=False)

    # 12. LƯU KẾT QUẢ 95% CI VÀO FILE TEXT
    with open(f"{save_dir}/metrics/ci_bootstrap_{model_name}.txt",
              "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Macro F1-Score: {macro_f1_val:.4f}\n")
        f.write(f"95% CI Bootstrap (1000 lần lặp): "
                f"[{ci_lower:.4f}, {ci_upper:.4f}]\n")
        f.write(f"Macro AUC: {auc_macro:.4f}\n")
        f.write(f"Micro AUC: {auc_micro:.4f}\n")

    print(f"\n=> HOÀN TẤT ĐÁNH GIÁ {model_name.upper()}!")
    print(f"=> Kết quả đã được lưu tại: {save_dir}")


# ==================== CHẠY ĐÁNH GIÁ CHO CẢ 3 MÔ HÌNH ====================
if __name__ == "__main__":
    # Bạn có thể comment/uncomment các dòng dưới để chọn mô hình muốn đánh giá.
    # Đường dẫn model tự động fallback sang /kaggle/input/ nếu không có
    # trong /kaggle/working/.

    # 1. Đánh giá ResNet-18
    evaluate_model(
        model_name='resnet18',
        model_path='/kaggle/working/mo_hinh_resnet18_tot_nhat.pth'
    )

    # 2. Đánh giá DenseNet-121
    evaluate_model(
        model_name='densenet121',
        model_path='/kaggle/working/mo_hinh_densenet_tot_nhat.pth'
    )

    # 3. Đánh giá EfficientNet-B0
    evaluate_model(
        model_name='efficientnet_b0',
        model_path='/kaggle/working/mo_hinh_efficientnet_tot_nhat.pth'
    )

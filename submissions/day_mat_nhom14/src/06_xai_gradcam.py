# =====================================================================
# FILE: xai_gradcam.py
# CHỨC NĂNG: Sinh bản đồ nhiệt Grad-CAM và Sanity Check cho 3 mô hình
# HỖ TRỢ: ResNet-18, DenseNet-121, EfficientNet-B0
# =====================================================================

import os
try:
    import pytorch_grad_cam
except ImportError:
    os.system('pip install grad-cam -q')

import torch
import torch.nn as nn
from torchvision import models
import pandas as pd
import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

cv2.setNumThreads(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Danh sách tên lớp y khoa
class_names = ['Không bệnh', 'Nhẹ', 'Trung bình', 'Nặng', 'Tăng sinh']

# Transform (Không có Resize vì ta sẽ resize bằng OpenCV để đồng nhất tọa độ)
val_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), 
    ToTensorV2()
])

def generate_gradcam(model_name, model_path, save_path):
    print(f"\nĐang tạo Grad-CAM cho mô hình: {model_name.upper()}...")
    
    # 1. LOAD MODEL
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 5)
        target_layers = [model.layer4[-1]]
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 5)
        target_layers = [model.features[-1]]
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
        target_layers = [model.features[-1]]
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # 2. KHỞI TẠO GRAD-CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    # 3. TÌM DỮ LIỆU TEST
    train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    valid_paths = [p for p in train_csv_paths if "dataset_split" in p]
    BASE = os.path.dirname(os.path.dirname(valid_paths[0]))
    PROC = "/kaggle/working/processed"
    df_test = pd.read_csv(f"{BASE}/test/test.csv")

    fig, axes = plt.subplots(5, 2, figsize=(12, 22))
    for ax in axes.flatten():
        ax.axis("off")

    # 4. DUYỆT QUA 5 LỚP BỆNH
    for i in range(5):
        df_muc = df_test[df_test["DR_ICDR"] == i]
        if len(df_muc) == 0: continue
        
        row = df_muc.sample(1, random_state=42).iloc[0]
        img_path = f"{PROC}/test/{row['image_id']}.jpg"
        img_bgr = cv2.imread(img_path)
        
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb_resized = cv2.resize(img_rgb, (384, 384))
            img_float = img_rgb_resized.astype(np.float32) / 255.0
            
            input_tensor = val_transform(image=img_rgb_resized)["image"].unsqueeze(0).to(device)
            
            # Dự đoán nhãn và độ tự tin
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
                pred_conf = probs[0][pred_class].item() * 100
                
            # Grad-CAM giải thích cho nhãn dự đoán
            targets = [ClassifierOutputTarget(pred_class)]
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
            visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
            
            # Hiển thị
            title_color = "green" if pred_class == i else "red"
            pred_text = f"Dự đoán: {class_names[pred_class]} ({pred_conf:.1f}%)"
            
            axes[i, 0].imshow(img_rgb_resized)
            axes[i, 0].set_title(f"Thực tế: {class_names[i]}", fontweight="bold", fontsize=12)
            
            axes[i, 1].imshow(visualization)
            axes[i, 1].set_title(pred_text, fontweight="bold", fontsize=12, color=title_color)

            del input_tensor, outputs, probs, grayscale_cam
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    plt.suptitle(f"Phân tích Grad-CAM - {model_name.upper()} (Sanity Check)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"-> Đã lưu ảnh tại: {save_path}")

# ==================== HÀM MAIN ====================
if __name__ == "__main__":
    os.makedirs("/kaggle/working/results/figures", exist_ok=True)
    
    # Chạy cho ResNet-18
    generate_gradcam(
        model_name='resnet18',
        model_path='/kaggle/working/mo_hinh_resnet18_tot_nhat.pth',
        save_path='/kaggle/working/results/figures/gradcam_resnet18.png'
    )
    
    # Chạy cho DenseNet-121
    generate_gradcam(
        model_name='densenet121',
        model_path='/kaggle/working/mo_hinh_densenet_tot_nhat.pth',
        save_path='/kaggle/working/results/figures/gradcam_densenet121.png'
    )
    
    # Chạy cho EfficientNet-B0
    generate_gradcam(
        model_name='efficientnet_b0',
        model_path='/kaggle/working/mo_hinh_efficientnet_tot_nhat.pth',
        save_path='/kaggle/working/results/figures/gradcam_efficientnet.png'
    )

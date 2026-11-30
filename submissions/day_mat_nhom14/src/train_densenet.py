import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet121, DenseNet121_Weights
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pandas as pd
import cv2
import numpy as np
import random
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Cố định seed
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)

cv2.setNumThreads(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tự động tìm BASE (Giả định cấu trúc thư mục hoặc chạy trên Kaggle)
train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
if not train_csv_paths:
    # Nếu chạy local, trỏ về thư mục data của dự án
    train_csv_paths = glob.glob("../../data/splits/train.csv", recursive=True)

if not train_csv_paths:
    raise FileNotFoundError("Không tìm thấy dữ liệu!")
BASE = os.path.dirname(os.path.dirname(train_csv_paths[0]))
PROC = os.path.join(BASE, "processed") # Thay đổi nếu cần

CHECKPOINT_PATH = "checkpoint_densenet.pth"
BEST_MODEL_PATH = "mo_hinh_densenet_tot_nhat.pth"

class DRDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df; self.img_dir = img_dir; self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = f"{self.img_dir}/{row['image_id']}.jpg"
        img = cv2.imread(img_path)
        if img is None: raise FileNotFoundError(f"Lỗi đọc ảnh: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = int(row["DR_ICDR"])
        if self.transform: img = self.transform(image=img)["image"]
        return img, label

def main():
    df_train = pd.read_csv(f"{BASE}/train/train.csv")
    df_val   = pd.read_csv(f"{BASE}/val/val.csv")
    df_test  = pd.read_csv(f"{BASE}/test/test.csv")

    train_tf = A.Compose([
        A.Resize(384, 384), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.3), A.RandomRotate90(p=0.3),
        A.Affine(scale=(0.9, 1.1), translate_percent=0.05, rotate=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()
    ])
    val_tf = A.Compose([A.Resize(384, 384), A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()])

    train_dataset = DRDataset(df_train, f"{PROC}/train", train_tf)
    val_dataset   = DRDataset(df_val, f"{PROC}/val", val_tf)
    
    # DenseNet cần batch_size nhỏ hơn để tránh tràn RAM
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    weights = compute_class_weight("balanced", classes=np.array([0,1,2,3,4]), y=df_train["DR_ICDR"].values)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, 5)
    model = model.to(device)

    EPOCHS = 30
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4) # DenseNet dùng lr nhỏ hơn
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda')

    best_acc, patience, patience_counter = 0.0, 5, 0

    print("Bắt đầu train DenseNet-121...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for imgs, labels in tqdm(train_loader, desc=f"Train Ep {epoch}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(1)
                correct += (preds == labels).sum().item(); total += labels.size(0)
        
        val_acc = correct / total
        scheduler.step()
        print(f"Epoch {epoch}/{EPOCHS} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc; patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping!"); break

    # ================= ĐÁNH GIÁ TRÊN TẬP TEST =================
    print("\nĐánh giá trên tập Test...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    test_loader = DataLoader(DRDataset(df_test, f"{PROC}/test", val_tf), batch_size=16, shuffle=False)
    
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader):
            preds = model(imgs.to(device)).argmax(1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels.numpy())

    class_names = ["0 Khong co", "1 Nhe", "2 Trung binh", "3 Nang", "4 Tang sinh"]
    report_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    mcm = multilabel_confusion_matrix(all_labels, all_preds)
    data_fp_fn = []
    for i in range(5):
        tn, fp, fn, tp = mcm[i].ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        data_fp_fn.append({"Muc do": class_names[i], "TP": tp, "FP": fp, "FN": fn, "TN": tn, "Specificity": f"{spec:.4f}"})
    
    df_fp_fn = pd.DataFrame(data_fp_fn)
    print("\nBảng phân tích lỗi FP/FN:\n", df_fp_fn.to_string(index=False))

    # Lưu file CSV
    pd.DataFrame(report_dict).transpose().to_csv("classification_report_densenet.csv")
    df_fp_fn.to_csv("fp_fn_analysis_densenet.csv", index=False)

if __name__ == "__main__":
    main()

# =====================================================================
# FILE: train_densenet.py
# CHỨC NĂNG: Huấn luyện mô hình DenseNet-121
# =====================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet121, DenseNet121_Weights
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pandas as pd
import cv2
import numpy as np
import random
import os
import glob
from tqdm import tqdm

cv2.setNumThreads(0)

# Hàm set seed và worker_init_fn để tái lập kết quả 100%
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Thiết bị đang dùng:", device)

# ==================== 1. TỰ ĐỘNG TÌM ĐƯỜNG DẪN ====================
train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
if not train_csv_paths:
    # Fallback cho môi trường Local nếu cần
    train_csv_paths = glob.glob("../../data/splits/train.csv", recursive=True)

if not train_csv_paths:
    raise FileNotFoundError("Không tìm thấy dữ liệu!")
BASE = os.path.dirname(os.path.dirname(train_csv_paths[0]))
PROC = "/kaggle/working/processed" if "kaggle" in BASE else os.path.join(BASE, "processed")

CHECKPOINT_PATH = "/kaggle/working/checkpoint_densenet.pth"
BEST_MODEL_PATH = "/kaggle/working/mo_hinh_densenet_tot_nhat.pth"

# ⚠️ LƯU Ý: Nếu đây là lần đầu chạy với Macro F1, hãy xóa checkpoint cũ bằng lệnh:
# if os.path.exists(CHECKPOINT_PATH): os.remove(CHECKPOINT_PATH)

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

    train_tf = A.Compose([
        A.Resize(384, 384), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.3), A.RandomRotate90(p=0.3),
        A.Affine(scale=(0.9, 1.1), translate_percent=0.05, rotate=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()
    ])
    val_tf = A.Compose([
        A.Resize(384, 384), 
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()
    ])

    train_dataset = DRDataset(df_train, f"{PROC}/train", train_tf)
    val_dataset   = DRDataset(df_val, f"{PROC}/val", val_tf)
    
    # Tối ưu num_workers cho Kaggle
    num_workers = min(4, os.cpu_count() or 2)
    BATCH_SIZE = 16 # DenseNet nặng, giữ batch size 16 để tránh OOM

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=num_workers, pin_memory=True, drop_last=True,
                              worker_init_fn=seed_worker, generator=g, persistent_workers=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                              num_workers=num_workers, pin_memory=True,
                              worker_init_fn=seed_worker, generator=g, persistent_workers=True)

    # Xử lý mất cân bằng dữ liệu
    weights = compute_class_weight("balanced", classes=np.array([0,1,2,3,4]), y=df_train["DR_ICDR"].values)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Khởi tạo mô hình
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, 5)
    model = model.to(device)

    EPOCHS = 30
    # DenseNet nhạy cảm với LR lớn, dùng 5e-5
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4) 
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda')

    start_epoch = 1
    best_f1 = 0.0 
    patience, patience_counter = 5, 0

    # ==================== 2. KHÔI PHỤC CHECKPOINT ====================
    if os.path.exists(CHECKPOINT_PATH):
        print(f"\nTìm thấy checkpoint tại {CHECKPOINT_PATH}. Đang khôi phục...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        start_epoch = checkpoint.get('epoch', 1) + 1
        best_f1 = checkpoint.get('best_f1', 0.0)
        patience_counter = checkpoint.get('patience_counter', 0)
        
        # Sửa lỗi nhịp giảm LR khi resume
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, last_epoch=start_epoch-1)
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scheduler.T_max = EPOCHS 
        
        print(f"Khôi phục thành công! Tiếp tục train từ Epoch {start_epoch}. (Best F1: {best_f1:.4f})\n")
    else:
        print("\nKhông tìm thấy checkpoint. Bắt đầu train từ đầu.\n")

    # ==================== 3. HUẤN LUYỆN ====================
    def train_one_epoch(model, loader, criterion, optimizer):
        model.train()
        total_loss = 0
        for imgs, labels in tqdm(loader, desc="Train", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * imgs.size(0)
        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def evaluate(model, loader, criterion):
        model.eval()
        total_loss = 0
        all_preds, all_labels = [], []
        
        for imgs, labels in tqdm(loader, desc="Eval", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        return total_loss / len(loader.dataset), macro_f1

    print("Bắt đầu train DenseNet-121...")
    for epoch in range(start_epoch, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        tl = train_one_epoch(model, train_loader, criterion, optimizer)
        vl, val_f1 = evaluate(model, val_loader, criterion)
        
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        print(f"LR: {current_lr:.6f} | Train Loss: {tl:.4f} | Val Loss: {vl:.4f} | Val Macro F1: {val_f1:.4f}")

        # Đánh giá và lưu theo Macro F1
        if val_f1 > best_f1:
            best_f1 = val_f1; patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f" -> Đã lưu mô hình tốt nhất (Val Macro F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            print(f" -> Không cải thiện F1 (Patience: {patience_counter}/{patience})")

        # Lưu Checkpoint sau mỗi epoch
        checkpoint = {
            'epoch': epoch, 
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(), 
            'best_f1': best_f1, 
            'patience_counter': patience_counter
        }
        torch.save(checkpoint, CHECKPOINT_PATH)

        if patience_counter >= patience:
            print(f"\nEarly stopping tại epoch {epoch}")
            break

    print(f"\nHoàn tất! Val Macro F1 tốt nhất: {best_f1:.4f}")
    print(f"Mô hình đã được lưu tại: {BEST_MODEL_PATH}")

if __name__ == "__main__":
    main()

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Đảm bảo vẽ biểu đồ không cần giao diện (dành cho server/Kaggle)
import matplotlib.pyplot as plt
import threading
import multiprocessing
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

# ==================== CẤU HÌNH ĐƯỜNG DẪN ====================
# Đường dẫn chuẩn trên Kaggle cho dataset của bạn
BASE = Path("/kaggle/input/fundus-patientwise-split/dataset_split")
OUT_DIR = Path("/kaggle/working/processed")
SIZE = 384

# Nếu chạy Local (máy cá nhân), bạn comment 2 dòng trên và mở comment 2 dòng dưới:
# BASE = Path(__file__).resolve().parent.parent.parent / "fundus-patientwise-split" / "dataset_split"
# OUT_DIR = Path(__file__).resolve().parent.parent / "processed"

# ==================== CÁC HÀM TIỆN ÍCH ====================
def crop_black_border(img, tol=10):
    """Cắt bỏ viền đen xung quanh ảnh võng mạc."""
    if img is None: return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if mask.any():
        coords = np.argwhere(mask)
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        return img[y0:y1, x0:x1]
    return img

def apply_clahe(img):
    """Áp dụng CLAHE để tăng cường độ tương phản."""
    if img is None: return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

# ==================== 1. MINH HỌA QUÁ TRÌNH ====================
def illustrate_preprocessing(base_dir, out_dir):
    """Minh họa pipeline tiền xử lý trên 1 ảnh mẫu."""
    print("\n--- Đang tạo ảnh minh họa tiền xử lý ---")
    train_csv = base_dir / "train" / "train.csv"
    
    if not train_csv.exists():
        print(f" Không tìm thấy {train_csv} để chạy minh họa. Bỏ qua.")
        return
        
    df = pd.read_csv(train_csv)
    
    # Lấy ngẫu nhiên 1 ảnh từ dataframe
    ten_anh_minh_hoa = df.sample(1, random_state=1).iloc[0]["image_id"] + ".jpg"
    duong_dan_goc = None

    # Tìm ảnh trong các tập
    for split in ["train", "val", "test"]:
        for p in [base_dir / split / "images" / ten_anh_minh_hoa, base_dir / split / ten_anh_minh_hoa]:
            if p.exists():
                duong_dan_goc = p
                break
        if duong_dan_goc: break

    if not duong_dan_goc:
        print(f" Không tìm thấy file ảnh mẫu {ten_anh_minh_hoa} trong thư mục. Bỏ qua minh họa.")
        return

    anh_goc = cv2.imread(str(duong_dan_goc))
    if anh_goc is None: 
        print(" Lỗi đọc file ảnh mẫu.")
        return

    # Thực hiện pipeline
    anh_roi = crop_black_border(anh_goc)
    anh_clahe = apply_clahe(anh_roi)
    anh_resize = cv2.resize(anh_clahe, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    # Vẽ biểu đồ
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    titles = ["1. Ảnh gốc", "2. Cắt viền đen (ROI)", "3. Sau CLAHE", f"4. Resize {SIZE}x{SIZE}"]
    images = [anh_goc, anh_roi, anh_clahe, anh_resize]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle(f"Quá trình tiền xử lý ảnh minh họa: {ten_anh_minh_hoa}", fontsize=15, fontweight="bold")
    plt.tight_layout()
    
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "truoc_sau_tien_xu_ly.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f" Đã lưu ảnh minh họa tại: {save_path}")

# ==================== 2. TIỀN XỬ LÝ HÀNG LOẠT ====================
lock = threading.Lock()
failed_images = []

def xu_ly_mot_anh(args):
    """Hàm xử lý 1 ảnh (dùng cho đa luồng)."""
    img_path, save_path = args
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            with lock: failed_images.append((img_path, "imread=None"))
            return False
            
        img = crop_black_border(img)
        if img is None or img.size == 0:
            with lock: failed_images.append((img_path, "crop_failed"))
            return False
            
        img = apply_clahe(img)
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        
        if not cv2.imwrite(str(save_path), img):
            with lock: failed_images.append((img_path, "imwrite_failed"))
            return False
        return True
    except Exception as e:
        with lock: failed_images.append((img_path, f"{type(e).__name__}: {e}"))
        return False

def process_split(split_name, base_dir, out_dir):
    """Xử lý hàng loạt ảnh cho 1 tập (train/val/test)."""
    csv_path = base_dir / split_name / f"{split_name}.csv"
    if not csv_path.exists():
        print(f" Không tìm thấy file {csv_path}. Bỏ qua.")
        return

    # Tự động dò thư mục ảnh (có hoặc không có thư mục con /images/)
    img_dir_1 = base_dir / split_name / "images"
    img_dir = img_dir_1 if img_dir_1.exists() else base_dir / split_name
    
    df_split = pd.read_csv(csv_path)
    out_split_dir = out_dir / split_name
    out_split_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for _, row in df_split.iterrows():
        img_name = f"{row['image_id']}.jpg"
        src = img_dir / img_name
        dst = out_split_dir / img_name
        if not dst.exists(): # Chỉ xử lý những ảnh chưa có trong thư mục OUT
            tasks.append((src, dst))
    
    print(f"Đang xử lý {split_name}: {len(tasks)} ảnh...")
    if tasks:
        with ThreadPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
            results = list(tqdm(executor.map(xu_ly_mot_anh, tasks), total=len(tasks)))
        print(f"  -> Thành công: {sum(results)}/{len(tasks)}")
    else:
        print("  -> Tất cả ảnh đã được xử lý từ trước.")

# ==================== 3. KIỂM TRA SAU XỬ LÝ ====================
def verify_images(out_dir):
    """In thông tin kiểm tra 3 ảnh đầu tiên của mỗi tập."""
    print("\n" + "=" * 60)
    print("KIỂM TRA ẢNH SAU TIỀN XỬ LÝ")
    print("=" * 60)
    for split in ["train", "val", "test"]:
        folder = out_dir / split
        if not folder.exists(): continue
        files = list(folder.glob("*.jpg"))
        print(f"\n=== {split.upper()} ({len(files)} ảnh) ===")
        for f in files[:3]: # Chỉ in 3 ảnh đầu
            img = Image.open(f)
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name:<25} | Kích thước: {img.size} | Dung lượng: {size_kb:.1f} KB | Mode: {img.mode}")

# ==================== HÀM MAIN ====================
if __name__ == "__main__":
    # Đảm bảo thư mục output tồn tại
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Chạy minh họa
    illustrate_preprocessing(BASE, OUT_DIR)

    # 2. Chạy tiền xử lý hàng loạt
    print("\nBắt đầu tiền xử lý ảnh hàng loạt...")
    for split in ["train", "val", "test"]:
        process_split(split, BASE, OUT_DIR)

    # 3. In báo cáo lỗi (nếu có)
    if failed_images:
        err_file = OUT_DIR / "failed_images.txt"
        with open(err_file, "w", encoding="utf-8") as f:
            for p, reason in failed_images:
                f.write(f"{p}\t{reason}\n")
        print(f"\n Có {len(failed_images)} ảnh lỗi -> xem tại {err_file}")
    else:
        print("\n Không có ảnh lỗi nào!")

    # 4. Kiểm tra ảnh thành phẩm
    verify_images(OUT_DIR)

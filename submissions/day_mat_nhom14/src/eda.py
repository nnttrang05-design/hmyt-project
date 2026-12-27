# =====================================================================
# FILE: eda.py
# CHỨC NĂNG: Phân tích Khám phá Dữ liệu (EDA) cho BRSET
# =====================================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import glob

def run_eda():
    # 1. TỰ ĐỘNG TÌM ĐƯỜNG DẪN CHỨA FILE TRAIN.CSV
    print("Đang tự động tìm kiếm dữ liệu...")
    train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    valid_paths = [p for p in train_csv_paths if "dataset_split" in p]

    if not valid_paths:
        raise FileNotFoundError("Không tìm thấy dữ liệu! Hãy chắc chắn bạn đã bấm 'Add Input' và thêm dataset.")

    BASE = os.path.dirname(os.path.dirname(valid_paths[0]))
    print(f"-> Đã tìm thấy đường dẫn dữ liệu: {BASE}\n")

    # 2. ĐỌC DỮ LIỆU
    df_train = pd.read_csv(f"{BASE}/train/train.csv")
    df_val   = pd.read_csv(f"{BASE}/val/val.csv")
    df_test  = pd.read_csv(f"{BASE}/test/test.csv")
    df = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # 3. IN THÔNG TIN KÍCH THƯỚC & KIỂM TRA RÒ RỈ (DATA LEAKAGE)
    print("=" * 60)
    print("KÍCH THƯỚC TẬP DỮ LIỆU - BRSET")
    print("=" * 60)
    print(f"Train : {len(df_train):>6,} ảnh  |  {df_train['patient_id'].nunique():>5,} bệnh nhân")
    print(f"Val   : {len(df_val):>6,} ảnh  |  {df_val['patient_id'].nunique():>5,} bệnh nhân")
    print(f"Test  : {len(df_test):>6,} ảnh  |  {df_test['patient_id'].nunique():>5,} bệnh nhân")

    p_tr = set(df_train.patient_id.astype(str))
    p_va = set(df_val.patient_id.astype(str))
    p_te = set(df_test.patient_id.astype(str))

    assert len(p_tr & p_va) == 0, f"LEAK Train-Val: {len(p_tr & p_va)} bệnh nhân trùng"
    assert len(p_tr & p_te) == 0, f"LEAK Train-Test: {len(p_tr & p_te)} bệnh nhân trùng"
    assert len(p_va & p_te) == 0, f"LEAK Val-Test: {len(p_va & p_te)} bệnh nhân trùng"
    print("✅ Không có bệnh nhân trùng giữa 3 tập (assert passed)")

    # 4. TÍNH TOÁN SỐ LIỆU PHÂN BỐ
    ten_nhan = {0: "Không có", 1: "Nhẹ", 2: "Trung bình", 3: "Nặng", 4: "Tăng sinh"}
    ten_nhan_full = {0: "0 - Không có", 1: "1 - Nhẹ", 2: "2 - Trung bình", 3: "3 - Nặng", 4: "4 - Tăng sinh"}

    count_train = df_train["DR_ICDR"].value_counts().sort_index()
    count_val   = df_val["DR_ICDR"].value_counts().sort_index()
    count_test  = df_test["DR_ICDR"].value_counts().sort_index()

    # ==================== VẼ BIỂU ĐỒ ====================
    print("\nĐang vẽ biểu đồ phân bố nhãn...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- BIỂU ĐỒ 1: PHÂN BỐ TỔNG THỂ ---
    sns.countplot(data=df, x="DR_ICDR", hue="DR_ICDR", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Phân bố tổng mức độ DR_ICDR (Toàn bộ 16.266 ảnh)", fontweight="bold")
    axes[0].set_xlabel("Mức độ bệnh (DR_ICDR)")
    axes[0].set_ylabel("Số lượng ảnh")
    
    # Tăng giới hạn trục Y để chữ không chạm viền
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.15)

    # Ghi % lên đầu mỗi cột
    total_samples = len(df)
    for p in axes[0].patches:
        height = p.get_height()
        if height > 0:
            percent = (height / total_samples) * 100
            axes[0].annotate(f'{percent:.1f}%', (p.get_x() + p.get_width() / 2., height), 
                             ha='center', va='bottom', fontsize=11, fontweight='bold')

    # --- BIỂU ĐỒ 2: CỘT CHỒNG THỂ HIỆN SỐ LƯỢNG THỰC TẾ ---
    df_counts = pd.DataFrame({
        "Train (80%)": count_train,
        "Validation (10%)": count_val,
        "Test (10%)": count_test
    }).fillna(0)

    # Đổi tên nhãn để Legend hiển thị đẹp hơn
    df_counts = df_counts.rename(index=ten_nhan_full)

    df_counts.T.plot(kind="bar", stacked=True, ax=axes[1], colormap="viridis", width=0.6)
    axes[1].set_title("Số lượng ảnh thực tế của từng nhãn trong các Tập", fontweight="bold")
    axes[1].set_xlabel("Tập dữ liệu")
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].tick_params(axis='x', rotation=0)
    axes[1].legend(title="Mức độ bệnh", bbox_to_anchor=(1.05, 1), loc='upper left')

    totals_per_split = df_counts.T.sum(axis=1) 
    axes[1].set_ylim(0, totals_per_split.max() * 1.15)

    for i, split_name in enumerate(df_counts.T.index):
        cumulative_height = 0
        split_data = df_counts.T.iloc[i]
        
        # Ghi % bên trong mỗi khối màu
        for j, label in enumerate(split_data.index):
            value = split_data[label]
            if value > 0:
                percent = (value / totals_per_split.iloc[i]) * 100
                y_pos = cumulative_height + (value / 2)
                text_color = 'white' if j < 4 else 'black'
                
                if percent > 1.5: 
                    axes[1].text(i, y_pos, f'{percent:.1f}%', ha='center', va='center', 
                                 fontsize=9, fontweight='bold', color=text_color)
                cumulative_height += value
                
        # Ghi % tổng ở trên đỉnh cột
        overall_percent = (totals_per_split.iloc[i] / total_samples) * 100
        axes[1].text(i, cumulative_height + (totals_per_split.max() * 0.02), 
                     f'Tổng: {overall_percent:.1f}%', ha='center', va='bottom', 
                     fontsize=11, fontweight='bold', color='black')

    plt.tight_layout()
    os.makedirs("/kaggle/working/figures", exist_ok=True)
    save_path = "/kaggle/working/figures/phan_bo_nhan.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"-> Đã lưu biểu đồ tại: {save_path}")

    # ==================== IN BẢNG SỐ LIỆU CHI TIẾT ====================
    print("\n" + "="*80)
    print("BẢNG SỐ LIỆU CHI TIẾT: SỐ LƯỢNG ẢNH VÀ TỶ LỆ ĐÓNG GÓP VÀO TỔNG THỂ")
    print("="*80)

    for nhan in range(5):
        so_anh_train = count_train.get(nhan, 0)
        so_anh_val = count_val.get(nhan, 0)
        so_anh_test = count_test.get(nhan, 0)
        tong_nhan = so_anh_train + so_anh_val + so_anh_test
        
        print(f"\nNhãn {nhan} ({ten_nhan[nhan]}): Tổng cộng {tong_nhan:,} ảnh (Chiếm {tong_nhan/len(df)*100:.2f}% toàn bộ dataset)")
        print(f"  - Trong tập Train: {so_anh_train:,} ảnh (Chiếm {so_anh_train/len(df_train)*100:.2f}% của Train)")
        print(f"  - Trong tập Val  : {so_anh_val:,} ảnh (Chiếm {so_anh_val/len(df_val)*100:.2f}% của Val)")
        print(f"  - Trong tập Test : {so_anh_test:,} ảnh (Chiếm {so_anh_test/len(df_test)*100:.2f}% của Test)")

    print("\n" + "="*80)

if __name__ == "__main__":
    run_eda()

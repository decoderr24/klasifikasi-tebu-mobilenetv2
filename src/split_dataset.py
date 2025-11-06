import os
import shutil
import random

# Path dataset asal (ganti sesuai path kamu)
SOURCE_DATASET = r"dataset/Sugarcane-Leaf-Disease-Dataset"
OUTPUT_DATASET = r"dataset/split"

# Persentase split
train_split = 0.7
val_split = 0.2
test_split = 0.1

# Buat folder output
for subset in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DATASET, subset), exist_ok=True)

# Iterasi per kelas
for class_name in os.listdir(SOURCE_DATASET):
    class_path = os.path.join(SOURCE_DATASET, class_name)
    if not os.path.isdir(class_path):
        continue

    # Ambil semua file gambar
    images = os.listdir(class_path)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    n_test = n_total - n_train - n_val

    train_files = images[:n_train]
    val_files = images[n_train:n_train + n_val]
    test_files = images[n_train + n_val:]

    # Fungsi copy file
    def copy_files(file_list, subset):
        subset_class_dir = os.path.join(OUTPUT_DATASET, subset, class_name)
        os.makedirs(subset_class_dir, exist_ok=True)
        for img in file_list:
            src = os.path.join(class_path, img)
            dst = os.path.join(subset_class_dir, img)
            shutil.copy(src, dst)

    copy_files(train_files, "train")
    copy_files(val_files, "val")
    copy_files(test_files, "test")

    print(f"{class_name} -> Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

print(f"\n✅ Dataset berhasil dipisah ke folder: {OUTPUT_DATASET}")

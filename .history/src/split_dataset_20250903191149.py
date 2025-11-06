import os
import shutil
import random

# Path dataset asal
DATASET_PATH = r"dataset/Sugarcane-Leaf-Disease-Dataset"

# Path tujuan
OUTPUT_PATH = r"dataset/split"
TRAIN_PATH = os.path.join(OUTPUT_PATH, "train")
VAL_PATH = os.path.join(OUTPUT_PATH, "val")
TEST_PATH = os.path.join(OUTPUT_PATH, "test")

# Persentase split
train_split = 0.7
val_split = 0.2
test_split = 0.1

# Buat folder output
for path in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
    os.makedirs(path, exist_ok=True)

# Iterasi tiap kelas
for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    n_test = n_total - n_train - n_val

    train_files = images[:n_train]
    val_files = images[n_train:n_train + n_val]
    test_files = images[n_train + n_val:]

    # Copy ke folder baru
    for file, subset in [
        (train_files, TRAIN_PATH),
        (val_files, VAL_PATH),
        (test_files, TEST_PATH),
    ]:
        subset_class_dir = os.path.join(subset, class_name)
        os.makedirs(subset_class_dir, exist_ok=True)

        for img in file:
            src = os.path.join(class_path, img)
            dst = os.path.join(subset_class_dir, img)
            shutil.copy(src, dst)

    print(f"{class_name}: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

print("Dataset berhasil dipisah ke:", OUTPUT_PATH)

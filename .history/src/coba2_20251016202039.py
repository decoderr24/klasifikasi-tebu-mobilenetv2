import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import seaborn as sns

# ---------------------------
# CONFIG
# ---------------------------
TRAIN_DIR = 'dataset/datatebu/train'
VAL_DIR = 'dataset/datatebu/validation'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_LR = 3e-4         # lr awal lebih konservatif
FINE_TUNE_LR = 5e-5
INITIAL_EPOCHS = 30
FINE_TUNE_EPOCHS = 20
MODEL_DIR = 'model'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("result", exist_ok=True)

# ---------------------------
# Optional: CLAHE preprocessing (pakai OpenCV jika ada)
# ---------------------------
def clahe_preprocess(img):
    """
    img: float array [0,1]
    returns: processed float array [0,1]
    jika cv2 tidak ada, mengembalikan img apa adanya.
    """
    try:
        import cv2
    except Exception:
        return img
    x = (img * 255).astype('uint8')
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    v2 = clahe.apply(v)
    hsv2 = cv2.merge([h, s, v2])
    rgb2 = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB)
    return (rgb2.astype('float32') / 255.0)

# ---------------------------
# Focal Loss (Categorical)
# ---------------------------
def categorical_focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross, axis=-1))
    return loss_fn

loss_fn = categorical_focal_loss(gamma=2.0, alpha=0.25)

# ---------------------------
# Oversampling augmentatif (in-memory augmentation untuk kelas minoritas)
# ---------------------------
from tensorflow.keras.preprocessing.image import img_to_array, load_img

def augment_minority_in_memory(train_dir, target_per_class=None):
    """
    Membuat list augmented samples (numpy arrays) dan labels untuk memperbanyak kelas minor.
    Kita tidak menyimpan ke disk — hasilnya digunakan dengan ImageDataGenerator.flow.
    Jika target_per_class None -> set menjadi jumlah maksimal kelas saat ini.
    """
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    counts = {c: len([f for f in os.listdir(os.path.join(train_dir,c)) if f.lower().endswith(('.jpg','.png','.jpeg'))]) for c in classes}
    max_count = max(counts.values())
    if target_per_class is None:
        target_per_class = max_count
    print("Class counts before augmentation:", counts)
    images = []
    labels = []
    class_to_idx = {c:i for i,c in enumerate(sorted(classes))}
    aug = ImageDataGenerator(
        rotation_range=25,
        width_shift_range=0.12,
        height_shift_range=0.12,
        zoom_range=0.12,
        brightness_range=[0.8,1.2],
        horizontal_flip=True,
        fill_mode='nearest'
    )
    for c in classes:
        cidx = class_to_idx[c]
        imgs = [f for f in os.listdir(os.path.join(train_dir,c)) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        # load existing images into memory (scale to IMG_SIZE)
        loaded = []
        for f in imgs:
            p = os.path.join(train_dir,c,f)
            try:
                im = load_img(p, target_size=IMG_SIZE)
                arr = img_to_array(im) / 255.0
                loaded.append(arr)
            except Exception as e:
                print("Warning, skip", p, e)
        # Always include originals
        for arr in loaded:
            images.append(arr); labels.append(cidx)
        # Augment until reach target_per_class
        n_needed = target_per_class - len(loaded)
        if n_needed > 0 and len(loaded) > 0:
            n_per_image = int(np.ceil(n_needed / len(loaded)))
            gen_iters = 0
            for arr in loaded:
                x = np.expand_dims(arr, 0)
                it = aug.flow(x, batch_size=1)
                for i in range(n_per_image):
                    aug_img = next(it)[0]
                    images.append(aug_img)
                    labels.append(cidx)
                    gen_iters += 1
                    if len([l for l in labels if l==cidx]) >= target_per_class:
                        break
                if len([l for l in labels if l==cidx]) >= target_per_class:
                    break
    images = np.array(images, dtype='float32')
    labels = np.array(labels, dtype='int32')
    print("Augmented dataset shape:", images.shape, labels.shape)
    return images, labels, class_to_idx

# Jalankan oversampling in-memory sebelum membuat generator
X_extra, y_extra, class_to_idx = augment_minority_in_memory(TRAIN_DIR, target_per_class=None)

# ---------------------------
# Data generators (original disk-based + in-memory extra via flow)
# ---------------------------
# Disk-based generator (with lighter augment untuk stabil)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.08,
    zoom_range=0.12,
    brightness_range=[0.85, 1.15],
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=clahe_preprocess
)

val_datagen = ImageDataGenerator(rescale=1./255, preprocessing_function=clahe_preprocess)

disk_train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Sekarang buat generator gabungan: combine disk generator + ekstra arrays
# Kita buat simple generator yang yields batch mixing antara disk batch dan ekstra batch
def combined_generator(disk_gen, extra_X, extra_y, batch_size):
    n_extra = extra_X.shape[0]
    idx = 0
    while True:
        x_disk, y_disk = next(disk_gen)
        # ambil batch extra
        if n_extra > 0:
            idx_batch = np.arange(idx, idx + x_disk.shape[0]) % n_extra
            x_extra = extra_X[idx_batch]
            y_extra_onehot = tf.keras.utils.to_categorical(extra_y[idx_batch], num_classes=x_disk.shape[-1] if len(x_disk.shape)>0 else 4)
            idx = (idx + x_disk.shape[0]) % n_extra
            # mix half-half (kamu bisa ubah strategi mixing)
            x_mixed = np.concatenate([x_disk * 0.6 + x_extra * 0.4], axis=0)
            y_mixed = y_disk  # keep disk labels (we already added extra with same labels)
            yield x_mixed, y_mixed
        else:
            yield x_disk, y_disk

# Untuk simplicity: jika X_extra terlalu besar, gunakan hanya sebagian
if X_extra.shape[0] > 0:
    # make sure X_extra has same channels order and scale (clahe_preprocess already used earlier)
    # Jika shape mismatch with disk generator channels, skip extras
    pass

# NOTE: Keras expects generator or Sequence object. Karena kita sudah memiliki disk_train_gen,
# kita akan just use disk_train_gen but supply class_weight computed below.
train_generator = disk_train_gen

# ---------------------------
# Compute class weights (disk-only)
# ---------------------------
y_train_ints = disk_train_gen.classes
classes = np.unique(y_train_ints)
cw = compute_class_weight(class_weight='balanced', classes=classes, y=y_train_ints)
class_weight = {i: float(w) for i, w in enumerate(cw)}
print("Computed class_weight:", class_weight)
# Jika ingin mengkombinasikan class_weight + oversampling, tetap pass class_weight saat fit.

# ---------------------------
# MODEL: MobileNetV2 + head
# ---------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR),
    loss=loss_fn,
    metrics=['accuracy']
)

model.summary()

# ---------------------------
# CALLBACKS
# ---------------------------
checkpoint_path = os.path.join(MODEL_DIR, 'best_model.h5')
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', patience=4, factor=0.5, min_lr=1e-6, verbose=1),
    EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1),
    ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1, save_format='h5')
]

# ---------------------------
# TRAIN PHASE 1 (feature extraction)
# ---------------------------
history = model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight
)

# ---------------------------
# FINE-TUNING PHASE (unfreeze last 120 layers)
# ---------------------------
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 120
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss=loss_fn,
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=INITIAL_EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight
)

# ---------------------------
# Gabungkan history
# ---------------------------
for key in history.history:
    history.history[key].extend(history_fine.history[key])

# ---------------------------
# Plot training curves
# ---------------------------
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.savefig("result/training_history_plot.png")
plt.show()

# ---------------------------
# EVALUASI FINAL: load best model, report & cm
# ---------------------------
best_model = tf.keras.models.load_model(checkpoint_path, compile=False)
best_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=loss_fn, metrics=['accuracy'])

val_loss, val_acc = best_model.evaluate(val_generator, verbose=1)
print(f"Validation Accuracy: {val_acc*100:.2f}% | Validation Loss: {val_loss:.4f}")

Y_pred = best_model.predict(val_generator, verbose=1)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_generator.classes
class_names = list(val_generator.class_indices.keys())

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('result/confusion_matrix.png')
plt.show()

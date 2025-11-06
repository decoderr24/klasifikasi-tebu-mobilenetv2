import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# ==============================================================================
# 1. PERSIAPAN DATA & AUGMENTASI (Tidak ada perubahan)
# ==============================================================================

DATASET_PATH = 'dataset/Sugarcane-Leaf-Disease-Dataset'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val_generator = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class Weights: {class_weight_dict}")

# ==============================================================================
# 2. PEMBUATAN MODEL (Tidak ada perubahan)
# ==============================================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(5, activation='softmax')
])

initial_learning_rate = 0.001
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=initial_learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================================================================
# 3. PERSIAPAN CALLBACKS (Patience disesuaikan)
# ==============================================================================

os.makedirs("model", exist_ok=True)
os.makedirs("result", exist_ok=True)

callbacks = [
    ReduceLROnPlateau(monitor='val_loss', patience=3, verbose=1, factor=0.2, min_lr=1e-7),
    # PERBAIKAN: Menambah patience untuk memberi waktu model pulih
    EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True),
    ModelCheckpoint('model/best_model_mobilenetv2.keras', monitor='val_loss', save_best_only=True, verbose=1)
]

# ==============================================================================
# 4. TAHAP TRAINING PERTAMA (Tidak ada perubahan)
# ==============================================================================
print("\n--- MEMULAI TAHAP FEATURE EXTRACTION ---")
initial_epochs = 30

history = model.fit(
    train_generator,
    epochs=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# ==============================================================================
# 5. TAHAP TRAINING KEDUA (FINE-TUNING DENGAN PENDEKATAN BARU)
# ==============================================================================
print("\n--- MEMULAI TAHAP FINE-TUNING (PENDEKATAN ULTRA-KONSERVATIF) ---")

# Tetap muat bobot terbaik dari tahap pertama
print("Memuat bobot model terbaik dari tahap sebelumnya...")
model.load_weights('model/best_model_mobilenetv2.keras')

# Aktifkan base model untuk training
base_model.trainable = True

# PERBAIKAN UTAMA 1: Buka HANYA SEDIKIT layer di bagian akhir.
# MobileNetV2 memiliki ~154 layers. Kita coba buka dari layer ke-140.
fine_tune_at = 140
print(f"Membekukan semua layer sebelum layer ke-{fine_tune_at}...")
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# PERBAIKAN UTAMA 2: GUNAKAN LEARNING RATE YANG SANGAT KECIL.
print("Mengkompilasi ulang model dengan learning rate yang lebih rendah lagi...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=2e-6), # Diturunkan dari 5e-6 ke 2e-6
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Lanjutkan training
fine_tune_epochs = 25
total_epochs = initial_epochs + fine_tune_epochs

history_fine = model.fit(
    train_generator,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1] + 1,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# ==============================================================================
# 6. EVALUASI DAN VISUALISASI MODEL (Tidak ada perubahan)
# ==============================================================================

# Gabungkan history
acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']
loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']

# Plot Akurasi dan Loss
plt.figure(figsize=(15, 6))

plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.axvline(x=history.epoch[-1], color='r', linestyle='--', label='Start Fine-Tuning')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy (MobileNetV2)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.axvline(x=history.epoch[-1], color='r', linestyle='--', label='Start Fine-Tuning')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss (MobileNetV2)')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.savefig("result/training_history_plot_mobilenetv2_fixed.png")
plt.show()

# Buat Confusion Matrix
print("\n--- MEMBUAT CONFUSION MATRIX ---")
# Model terbaik sudah otomatis di-restore oleh EarlyStopping(restore_best_weights=True)
# atau bisa di-load manual untuk kepastian
# model.load_weights('model/best_model_mobilenetv2.keras')

Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_generator.classes
class_names = list(val_generator.class_indices.keys())

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix (MobileNetV2)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('result/confusion_matrix_mobilenetv2_fixed.png')
plt.show()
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
    rotation_range=40,           # Tingkatkan rotasi
    width_shift_range=0.3,       # Tingkatkan shift
    height_shift_range=0.3,
    shear_range=0.3,            # Tingkatkan shear
    zoom_range=0.4,             # Tingkatkan zoom
    brightness_range=[0.6, 1.4], # Perluas range brightness
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest',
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

print("\nDistribusi Kelas Training:")
for class_name, count in zip(train_generator.class_indices.keys(), 
                           np.bincount(train_generator.classes)):
    print(f"{class_name}: {count} gambar")

print("\nDistribusi Kelas Validation:")
for class_name, count in zip(val_generator.class_indices.keys(), 
                           np.bincount(val_generator.classes)):
    print(f"{class_name}: {count} gambar")

# ==============================================================================
# 2. PEMBUATAN MODEL (Tidak ada perubahan)
# ==============================================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Tingkatkan kompleksitas model
model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(5, activation='softmax')
])

# Turunkan learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),  # Naikkan learning rate awal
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
    ReduceLROnPlateau(
        monitor='val_accuracy',  # Ubah ke accuracy
        patience=5,
        verbose=1, 
        factor=0.5,   # Lebih agresif
        min_lr=1e-7
    ),
    EarlyStopping(
        monitor='val_accuracy',  # Ubah ke accuracy
        patience=15,            # Tambah patience
        verbose=1,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        'model/best_model_mobilenetv2.keras',
        monitor='val_accuracy',  # Ubah ke accuracy
        save_best_only=True,
        verbose=1
    )
]

# ==============================================================================
# 4. TAHAP TRAINING PERTAMA
# ==============================================================================
initial_epochs = 30  # Kurangi dari 50 ke 30

# Ubah learning rate schedule
callbacks = [
    ReduceLROnPlateau(
        monitor='val_accuracy',
        patience=3,            # Kurangi patience
        verbose=1, 
        factor=0.2,           # Lebih agresif
        min_lr=1e-6
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=8,           # Kurangi patience
        verbose=1,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        'model/best_model_mobilenetv2.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

history = model.fit(
    train_generator,
    epochs=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# ==============================================================================
# 5. FINE TUNING
# ==============================================================================
# Setelah training awal selesai
print("\n--- MEMULAI FINE TUNING ---")
base_model.trainable = True

# Bekukan beberapa layer awal
for layer in base_model.layers[:-100]:  # Fine-tune lebih banyak layer
    layer.trainable = False

# Learning rate yang lebih tepat untuk fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 15  # Kurangi dari 20 ke 15
total_epochs = initial_epochs + fine_tune_epochs

# Training lanjutan
fine_tune_history = model.fit(
    train_generator,
    initial_epoch=initial_epochs,  # Tambahkan ini
    epochs=total_epochs,          # Ganti ke total_epochs
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# ==============================================================================
# 6. EVALUASI DAN VISUALISASI MODEL (Tidak ada perubahan)
# ==============================================================================

# Gabungkan history
acc = history.history['accuracy'] + fine_tune_history.history['accuracy']
val_acc = history.history['val_accuracy'] + fine_tune_history.history['val_accuracy']
loss = history.history['loss'] + fine_tune_history.history['loss']
val_loss = history.history['val_loss'] + fine_tune_history.history['val_loss']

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

import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import seaborn as sns

# PREPROCESSING AUGMENTASI & DATASET
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    brightness_range=[0.6, 1.4],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

batch_size = 32

train_generator = train_datagen.flow_from_directory(
    'dataset/datatebu/train',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    'dataset/datatebu/validation',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# MODEL CNN - MobileNetV2 + Regularisasi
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
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(4, activation='softmax')
])

# ## <<< PERUBAHAN 1: MENGGUNAKAN LABEL SMOOTHING
# Mencegah model terlalu percaya diri pada kelas yang mirip (misal: rust vs redrot)
# Nilai 0.1 adalah nilai standar yang baik untuk memulai.
loss_function = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

# ## <<< PERUBAHAN 2: MENGGUNAKAN OPTIMIZER AdamW DAN LEARNING RATE LEBIH KECIL
# AdamW seringkali lebih stabil. LR 1e-4 lebih aman untuk tahap awal.
optimizer_initial = tf.keras.optimizers.AdamW(learning_rate=1e-4) # Dari Adam 0.001 -> AdamW 1e-4

model.compile(
    optimizer=optimizer_initial,
    loss=loss_function, ## <<< MENGGUNAKAN FUNGSI LOSS BARU
    metrics=['accuracy']
)

model.summary()

# CALLBACK (Tetap sama, sudah bagus)
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', patience=5, verbose=1, factor=0.5, min_lr=1e-6), # min_lr bisa diturunkan
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint(
        filepath='model/best_model_v2.h5', # Simpan ke file baru
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# TRAINING PHASE 1 (Feature Extraction)
# ## <<< PERUBAHAN 3: MENYESUAIKAN EPOCH
initial_epochs = 35  # Beri sedikit lebih banyak waktu
fine_tune_epochs = 25  # Beri lebih banyak waktu untuk fine-tuning
total_epochs = initial_epochs + fine_tune_epochs

history = model.fit(
    train_generator,
    epochs=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks
)

# FINE-TUNING PHASE 2 (Unfreeze 100 layer terakhir)
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# ## <<< PERUBAHAN 4: LEARNING RATE SANGAT KECIL UNTUK FINE-TUNING
optimizer_finetune = tf.keras.optimizers.AdamW(learning_rate=1e-5) # Dari 5e-5 -> 1e-5

model.compile(
    optimizer=optimizer_finetune,
    loss=loss_function, ## <<< GUNAKAN FUNGSI LOSS YANG SAMA
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1] + 1, # Lanjutkan dari epoch terakhir
    validation_data=val_generator,
    callbacks=callbacks
)

# Gabungkan history (logika Anda sudah benar, dipertahankan)
acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']
loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']
epochs_range = range(len(acc))

# PLOT & EVALUASI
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

os.makedirs("result", exist_ok=True)
plt.savefig("result/training_history_plot_v2.png")
plt.show()

# CONFUSION MATRIX
# Model terbaik sudah otomatis di-load oleh EarlyStopping(restore_best_weights=True)
Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_generator.classes

cm = confusion_matrix(y_true, y_pred)
class_names = list(val_generator.class_indices.keys())

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('result/confusion_matrix_v2.png')
plt.show()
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
BATCH_SIZE = 64

train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,           # Kurangi rotasi
    width_shift_range=0.1,       # Kurangi shift
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.9, 1.1], # Kurangi range brightness
    horizontal_flip=True,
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
    # Kurangi kompleksitas model
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),  # Tingkatkan dropout
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),  # Tingkatkan dropout
    tf.keras.layers.Dense(5, activation='softmax', kernel_regularizer=tf.keras.regularizers.l2(1e-4))
])

# Ubah initial learning rate
initial_learning_rate = 0.0005  # Turunkan dari 0.001

# Turunkan learning rate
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
    ReduceLROnPlateau(
        monitor='val_loss',      # Ubah ke val_loss
        patience=3,              # Kurangi patience
        verbose=1, 
        factor=0.2,             # Lebih agresif
        min_lr=1e-7
    ),
    EarlyStopping(
        monitor='val_loss',      # Ubah ke val_loss
        patience=8,              # Kurangi patience
        verbose=1,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        'model/best_model_mobilenetv2.keras',
        monitor='val_loss',      # Ubah ke val_loss
        save_best_only=True,
        verbose=1
    )
]

# ==============================================================================
# 4. TAHAP TRAINING PERTAMA
# ==============================================================================
initial_epochs = 30  # Kurangi dari 50 ke 30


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

# Bekukan lebih banyak layer
for layer in base_model.layers[:-20]:  # Kurangi jumlah layer yang di-fine-tune
    layer.trainable = False

# Gunakan learning rate yang lebih kecil dengan decay
fine_tune_lr = 1e-5  # Turunkan learning rate
optimizer = tf.keras.optimizers.Adam(
    learning_rate=tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=fine_tune_lr,
        decay_steps=100,
        decay_rate=0.9
    )
)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 10  # Kurangi dari 15
total_epochs = initial_epochs + fine_tune_epochs

# Setelah definisi callbacks sebelumnya
fine_tune_callbacks = [
    ReduceLROnPlateau(
        monitor='val_loss',
        patience=2,              # Lebih sensitif
        verbose=1, 
        factor=0.1,             # Penurunan lebih besar
        min_lr=1e-7
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=5,              # Lebih cepat berhenti
        verbose=1,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        'model/best_model_mobilenetv2_finetuned.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# Ubah fine-tuning fit
fine_tune_history = model.fit(
    train_generator,
    initial_epoch=initial_epochs,
    epochs=total_epochs,
    validation_data=val_generator,
    callbacks=fine_tune_callbacks,  # Gunakan callbacks yang baru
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

plt.savefig('result/confusion_matrix_mobilenetv2_fixed.png')
plt.show()




















plt.ylabel('True Label')plt.xlabel('Predicted Label')plt.title('Confusion Matrix (MobileNetV2)')            xticklabels=class_names, yticklabels=class_names)sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',plt.figure(figsize=(10, 8))cm = confusion_matrix(y_true, y_pred)class_names = list(val_generator.class_indices.keys())y_true = val_generator.classesy_pred = np.argmax(Y_pred, axis=1)Y_pred = model.predict(val_generator)# model.load_weights('model/best_model_mobilenetv2.keras')# atau bisa di-load manual untuk kepastian# Model terbaik sudah otomatis di-restore oleh EarlyStopping(restore_best_weights=True)print("\n--- MEMBUAT CONFUSION MATRIX ---")# Buat Confusion Matrixplt.show()plt.savefig("result/training_history_plot_mobilenetv2_fixed.png")plt.savefig('result/confusion_matrix_mobilenetv2_fixed.png')
plt.show()

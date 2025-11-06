# ============================================================
# 📦 SETUP ENVIRONMENT
# ============================================================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# 📁 PATH DATASET
# ============================================================
train_dir = 'dataset/datatebu/train'   # ganti sesuai path dataset kamu
val_dir   = 'dataset/datatebu/test'

# ============================================================
# ⚙️ DATA AUGMENTATION
# ============================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# ============================================================
# 🧠 BANGUN MODEL MOBILENETV2
# ============================================================
base_model = tf.keras.applications.MobileNetV2(
    include_top=False, weights='imagenet', input_shape=(224,224,3)
)
base_model.trainable = False  # Tahap 1: Bekukan backbone

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# 🏋️ TRAINING TAHAP 1: HANYA CLASSIFIER
# ============================================================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint('best_model_stage1.h5', save_best_only=True, save_format='h5')
]

history_stage1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=50,
    callbacks=callbacks
)

# ============================================================
# 🔓 UNFREEZE SEBAGIAN LAYER UNTUK FINE-TUNING
# ============================================================
for layer in base_model.layers[-60:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Bobot kelas untuk redrot & rust
class_weights = {0:1.0, 1:1.0, 2:1.5, 3:1.5}

callbacks_ft = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ModelCheckpoint('best_model_finetuned.h5', save_best_only=True, save_format='h5')
]

# ============================================================
# 🧩 TRAINING TAHAP 2: FINE-TUNING
# ============================================================
history_stage2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    class_weight=class_weights,
    callbacks=callbacks_ft
)

# ============================================================
# 📊 EVALUASI AKHIR
# ============================================================
loss, acc = model.evaluate(val_generator)
print(f"\n✅ Final Validation Accuracy: {acc*100:.2f}% | Loss: {loss:.4f}")

# ============================================================
# 🔍 CONFUSION MATRIX & REPORT
# ============================================================
Y_pred = model.predict(val_generator)
y_pred = np.argmax(Y_pred, axis=1)

cm = confusion_matrix(val_generator.classes, y_pred)
target_names = list(val_generator.class_indices.keys())

plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

print("\nClassification Report:")
print(classification_report(val_generator.classes, y_pred, target_names=target_names))

# ============================================================
# 📈 PLOT TRAINING HISTORY
# ============================================================
def plot_history(history, title):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f'{title} - Accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{title} - Loss')
    plt.legend()
    plt.show()

plot_history(history_stage1, "Stage 1 (Classifier Only)")
plot_history(history_stage2, "Stage 2 (Fine-Tuning)")

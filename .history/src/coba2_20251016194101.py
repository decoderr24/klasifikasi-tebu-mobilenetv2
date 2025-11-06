"""
Full script: MobileNetV2 training with improvements for class 'rust' vs 'redrot'
- Pastikan struktur folder dataset:
  dataset/
    datatebu/
      train/
        healthy/ ...
        redrot/
        rust/
        yellow/
      validation/
        healthy/ ...
        redrot/
        rust/
        yellow/
- Requirements: tensorflow, numpy, matplotlib, seaborn, scikit-learn, opencv-python (opsional, untuk CLAHE)
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# ------------------------------
# Config
# ------------------------------
DATA_DIR = 'dataset/datatebu'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_LR = 3e-4
FINE_TUNE_LR = 5e-5
INITIAL_EPOCHS = 30
FINE_TUNE_EPOCHS = 20
MODEL_DIR = 'model'
os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------------
# Optional: CLAHE preprocessing to emphasize texture
# ------------------------------
def clahe_preprocess(img):
    """
    img: numpy array with values in [0,1], shape (H,W,3)
    returns: processed image in [0,1]
    If cv2 not installed, returns original image unchanged.
    """
    try:
        import cv2
    except Exception:
        return img  # fallback: no CLAHE

    # Convert to uint8 for OpenCV operations
    x = (img * 255).astype('uint8')
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    v2 = clahe.apply(v)
    hsv2 = cv2.merge([h, s, v2])
    rgb2 = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB)
    return (rgb2.astype('float32') / 255.0)

# ------------------------------
# Focal Loss (Categorical)
# ------------------------------
def categorical_focal_loss(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross, axis=-1))
    return loss_fn

# ------------------------------
# Data generators
# ------------------------------
# Training augmentations: moderate (avoid too aggressive transforms)
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.08,
    zoom_range=0.12,
    brightness_range=[0.85, 1.15],
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=clahe_preprocess  # comment out if opencv missing or you don't want CLAHE
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    preprocessing_function=clahe_preprocess  # keep same preproc for val for consistency
)

train_generator = train_datagen.flow_from_directory(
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

print("Classes found:", train_generator.class_indices)

# ------------------------------
# Compute class weights to reduce bias
# ------------------------------
y_train = train_generator.classes  # integers
classes = np.unique(y_train)
cw = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight = {i: float(cw_val) for i, cw_val in enumerate(cw)}
print("Computed class weights:", class_weight)

# ------------------------------
# Build model: MobileNetV2 + head
# ------------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # freeze for initial phase

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(train_generator.num_classes, activation='softmax')
])

loss_fn = categorical_focal_loss(gamma=2.0, alpha=0.25)
optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR)

model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
model.summary()

# ------------------------------
# Callbacks
# ------------------------------
checkpoint_path = os.path.join(MODEL_DIR, 'best_model.keras')
checkpoint_path = os.path.join(MODEL_DIR, 'best_model.h5')

checkpoint = ModelCheckpoint(
    filepath=checkpoint_path,
    monitor='val_loss',
    save_best_only=True,
    verbose=1,
    save_format='h5'  # ⬅️ tambahkan ini agar formatnya HDF5
)

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)
earlystop = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1)
callbacks = [checkpoint, reduce_lr, earlystop]

# ------------------------------
# TRAIN: Phase 1 (Feature extraction)
# ------------------------------
history_1 = model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight
)

# ------------------------------
# Fine-tuning: Unfreeze last N layers of base
# ------------------------------
base_model.trainable = True
# choose how many layers to unfreeze (experiment: 80-140)
UNFREEZE_LAST_N = 120
fine_tune_at = len(base_model.layers) - UNFREEZE_LAST_N
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# recompile with lower LR
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss=loss_fn,
    metrics=['accuracy']
)

history_2 = model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=INITIAL_EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight
)

# ------------------------------
# Merge history for plotting
# ------------------------------
history = {}
for k in history_1.history:
    history[k] = history_1.history[k] + history_2.history.get(k, [])

# ------------------------------
# Save final model
# ------------------------------
final_model_path = os.path.join(MODEL_DIR, 'final_model.keras')
model.save(final_model_path)
print(f"Final model saved to: {final_model_path}")

# ------------------------------
# Plot training curves
# ------------------------------
acc = history['accuracy']
val_acc = history['val_accuracy']
loss = history['loss']
val_loss = history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1,2,2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.tight_layout()
plt.savefig('result/training_history_plot.png')
plt.show()

# ------------------------------
# Evaluation: load best model, classification report, confusion matrix
# ------------------------------
best_model = tf.keras.models.load_model(checkpoint_path, compile=False)
best_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                   loss=loss_fn,
                   metrics=['accuracy'])

val_loss, val_acc = best_model.evaluate(val_generator, verbose=1)
print(f"=== Evaluasi Akhir ===\nValidation Accuracy: {val_acc*100:.2f}%\nValidation Loss: {val_loss:.4f}")

# Predictions
Y_pred = best_model.predict(val_generator, verbose=1)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_generator.classes
class_names = list(val_generator.class_indices.keys())

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.savefig('result/confusion_matrix.png')
plt.show()
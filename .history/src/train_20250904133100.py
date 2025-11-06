import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# ==============================================================================
# 1. PERSIAPAN DATA
# ==============================================================================
DATASET_PATH = "dataset/split"
train_dir = os.path.join(DATASET_PATH, "train")
val_dir = os.path.join(DATASET_PATH, "val")
test_dir = os.path.join(DATASET_PATH, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    color_mode="rgb"   # <---- Tambahkan ini
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    color_mode="rgb"   # <---- Tambahkan ini
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
    color_mode="rgb"   # <---- Tambahkan ini
)


class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Hitung class weights
labels = np.concatenate([y.numpy() for x, y in train_ds], axis=0)
labels = np.argmax(labels, axis=1)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print("Class Weights:", class_weight_dict)

# ==============================================================================
# 2. DATA AUGMENTATION GPU
# ==============================================================================
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.3),
    tf.keras.layers.RandomContrast(0.2),
])

# ==============================================================================
# 3. MODEL (EfficientNetB0)
# ==============================================================================
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

model = tf.keras.Sequential([
    data_augmentation,
    tf.keras.layers.Rescaling(1./255),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# Learning rate schedule
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-4,
    decay_steps=1000,
    alpha=1e-6
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

model.summary()

# ==============================================================================
# 4. CALLBACKS
# ==============================================================================
os.makedirs("model", exist_ok=True)
os.makedirs("result", exist_ok=True)

callbacks = [
    ReduceLROnPlateau(monitor="val_loss", patience=3, verbose=1, factor=0.2, min_lr=1e-7),
    EarlyStopping(monitor="val_loss", patience=10, verbose=1, restore_best_weights=True),
    ModelCheckpoint("model/best_model_efficientnetb0.keras", monitor="val_loss", save_best_only=True, verbose=1)
]

# ==============================================================================
# 5. TRAINING (Tahap 1 - Freeze Base Model)
# ==============================================================================
initial_epochs = 30
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=initial_epochs,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# ==============================================================================
# 6. FINE TUNING
# ==============================================================================
print("\n--- MEMULAI FINE TUNING ---")
base_model.trainable = True

# Freeze hanya layer awal, fine-tune 100 terakhir
for layer in base_model.layers[:-100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

fine_tune_epochs = 20
fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=fine_tune_epochs,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# ==============================================================================
# 7. EVALUASI & VISUALISASI
# ==============================================================================
acc = history.history["accuracy"] + fine_tune_history.history["accuracy"]
val_acc = history.history["val_accuracy"] + fine_tune_history.history["val_accuracy"]
loss = history.history["loss"] + fine_tune_history.history["loss"]
val_loss = history.history["val_loss"] + fine_tune_history.history["val_loss"]

plt.figure(figsize=(15, 6))

plt.subplot(1, 2, 1)
plt.plot(acc, label="Training Accuracy")
plt.plot(val_acc, label="Validation Accuracy")
plt.axvline(x=history.epoch[-1], color="r", linestyle="--", label="Start Fine-Tuning")
plt.legend(loc="lower right")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")
plt.axvline(x=history.epoch[-1], color="r", linestyle="--", label="Start Fine-Tuning")
plt.legend(loc="upper right")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.savefig("result/training_history_plot_efficientnetb0.png")
plt.show()

# ==============================================================================
# 8. CONFUSION MATRIX & CLASSIFICATION REPORT
# ==============================================================================
print("\n--- CONFUSION MATRIX & REPORT ---")
Y_pred = model.predict(test_ds)
y_pred = np.argmax(Y_pred, axis=1)

y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)
y_true = np.argmax(y_true, axis=1)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix (EfficientNetB0)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.savefig("result/confusion_matrix_efficientnetb0.png")
plt.show()

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

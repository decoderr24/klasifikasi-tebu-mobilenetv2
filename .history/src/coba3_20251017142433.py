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
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

batch_size = 32

# Tambahkan augmentasi khusus Rust dan Redrot
def augment_rust_redrot(image, label):
    if label == 2:  # Rust
        if np.random.random() < 0.5:
            image = tf.image.random_contrast(image, lower=0.7, upper=1.3)
        if np.random.random() < 0.5:
            image = tf.image.random_brightness(image, max_delta=0.2)
    elif label == 1:  # Redrot
        if np.random.random() < 0.5:
            image = tf.image.random_hue(image, max_delta=0.1)
        if np.random.random() < 0.5:
            image = tf.image.random_saturation(image, lower=0.7, upper=1.3)
    return image, label

def process_image(image, label):
    image, label = tf.py_function(augment_rust_redrot, [image, label], [tf.float32, tf.int32])
    image.set_shape([224, 224, 3])
    label.set_shape([])
    return image, tf.one_hot(label, depth=4)

# Modifikasi train_generator
train_generator = train_datagen.flow_from_directory(
    'dataset/datatebu/train',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',  # Ubah dari 'sparse' ke 'categorical'
    seed=42
)

# Tambahkan setelah definisi train_generator
val_generator = val_datagen.flow_from_directory(
    'dataset/datatebu/validation',  # Path ke folder validasi
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False  # Jangan shuffle untuk evaluasi
)

# Buat tf.data.Dataset
train_ds = tf.data.Dataset.from_generator(
    lambda: ((image, label) for (image, label) in train_generator),
    output_signature=(
        tf.TensorSpec(shape=(224, 224, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32)
    )
)

train_ds = train_ds.map(process_image).batch(batch_size).prefetch(tf.data.AUTOTUNE)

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

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# CALLBACK
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', patience=5, verbose=1, factor=0.5, min_lr=1e-5),
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(  # Ubah ini
        filepath='model/best_model.h5',  # Ubah ini
        monitor='val_loss',
        save_best_only=True,
        save_format='h5',  # Tambahkan ini
        verbose=1
    )
]

# TRAINING PHASE 1 (Feature Extraction)
initial_epochs = 30
fine_tune_epochs = 20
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

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=total_epochs,
    initial_epoch=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks
)

# Gabungkan history
for key in history.history:
    history.history[key].extend(history_fine.history[key])

# PLOT & EVALUASI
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

os.makedirs("result", exist_ok=True)
plt.savefig("result/training_history_plot.png")
plt.show()

# CONFUSION MATRIX
model = tf.keras.models.load_model('model/best_model.h5')  # Ubah ini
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
plt.savefig('result/confusion_matrix.png')
plt.show()

# Evaluasi model
loss, accuracy = model.evaluate(val_generator, verbose=0)
print('Validation Loss: {}'.format(loss))
print('Validation Accuracy: {}'.format(accuracy))

# Tambahkan setelah gabungan history
avg_train_acc = np.mean(acc)
avg_val_acc = np.mean(val_acc)
avg_train_loss = np.mean(loss)
avg_val_loss = np.mean(val_loss)

print("\n=== Rata-rata Hasil Training ===")
print(f"Rata-rata Training Accuracy: {avg_train_acc:.4f}")
print(f"Rata-rata Validation Accuracy: {avg_val_acc:.4f}")
print(f"Rata-rata Training Loss: {avg_train_loss:.4f}")
print(f"Rata-rata Validation Loss: {avg_val_loss:.4f}")
### MODEL TANPA SMOOTHING
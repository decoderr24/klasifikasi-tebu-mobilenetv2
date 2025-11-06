import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight

# PREPROCESSING AUGMENTASI & DATASET
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.95, 1.05],
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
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

# 1. Hapus preprocessing_function dari ImageDataGenerator
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.95, 1.05],
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

# 1. Buat generator awal
train_generator_initial = train_datagen.flow_from_directory(
    'dataset/datatebu/train',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=False  # Penting: set shuffle=False
)

# 2. Ambil label kelas
y_true = train_generator_initial.classes

# 3. Buat generator khusus
def custom_generator(generator):
    while True:
        data = next(generator)
        images, labels = data

        # Terapkan augmentasi khusus Rust
        for i in range(images.shape[0]):
            if np.argmax(labels[i]) == 2:  # Asumsikan Rust adalah kelas ke-2
                if np.random.random() < 0.5:
                    images[i] = tf.image.random_contrast(images[i], lower=0.8, upper=1.2)
                if np.random.random() < 0.5:
                    images[i] = tf.image.random_brightness(images[i], max_delta=0.1)

        yield images, labels

# 4. Gunakan generator khusus
train_generator = custom_generator(train_generator_initial)

# 5. Hitung class weight
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_true),  # Gunakan y_true
    y=y_true  # Gunakan y_true
)
class_weight_dict = dict(enumerate(class_weights))

# MODEL CNN - MobileNetV2 + Regularisasi
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Ubah jumlah output pada dense layer terakhir
model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),  # Tingkatkan dropout
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),  # Tingkatkan dropout
    tf.keras.layers.Dense(4, activation='softmax', kernel_regularizer=l2(1e-4))  # Ubah ke 4
])

# 2. Turunkan Learning Rate Awal
initial_learning_rate = 0.0001  # Turunkan dari 0.0005

# 3. Tambahkan Learning Rate Decay
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate,
    decay_steps=10000,
    decay_rate=0.9,
    staircase=False)

optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

model.compile(
    optimizer=optimizer,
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

# Hitung steps per epoch
train_steps_per_epoch = train_generator_initial.samples // batch_size
val_steps_per_epoch = val_generator.samples // batch_size

# TRAINING PHASE 1 (Feature Extraction)
initial_epochs = 30
fine_tune_epochs = 20
total_epochs = initial_epochs + fine_tune_epochs

history = model.fit(
    train_generator,
    steps_per_epoch=train_steps_per_epoch,  # Tambahkan ini
    epochs=initial_epochs,
    validation_data=val_generator,
    validation_steps=val_steps_per_epoch,  # Tambahkan ini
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
    steps_per_epoch=train_steps_per_epoch,  # Tambahkan ini
    epochs=total_epochs,
    initial_epoch=initial_epochs,
    validation_data=val_generator,
    validation_steps=val_steps_per_epoch,  # Tambahkan ini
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
### MODEL TANPA SMOOTHING
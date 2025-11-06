import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight

# Definisikan hyperparameters
batch_size = 16  # Kurangi batch size

# AUGMENTASI & PREPROCESSING
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,            # Kurangi rotasi
    width_shift_range=0.2,        # Kurangi shift
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],  # Kurangi range brightness
    horizontal_flip=True,
    vertical_flip=False,          # Hapus vertical flip
    fill_mode='nearest',
    validation_split=0.2
)

# Generator untuk training data
train_generator = train_datagen.flow_from_directory(
    'dataset/Sugarcane-Leaf-Disease-Dataset',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'  # Tentukan subset training
)

# Generator untuk validation data
val_generator = train_datagen.flow_from_directory(
    'dataset/Sugarcane-Leaf-Disease-Dataset',
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',  # Tentukan subset validation
    shuffle=False
)

# Hitung class weights setelah membuat generator
labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))

# MODELLING CNN - MobileNetV2 + Regularisasi
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Ubah jumlah output neuron menjadi 5
model = tf.keras.models.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-5)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2(1e-5)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(5, activation='softmax')  # Ubah ke 5 kelas
])

# Modifikasi optimizer dan learning rate
initial_learning_rate = 0.001
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=initial_learning_rate),
    loss='categorical_crossentropy',  # Hapus label smoothing
    metrics=['accuracy']
)

model.summary()

# CALLBACK
callbacks = [
    ReduceLROnPlateau(
        monitor='val_accuracy',    # Ubah ke accuracy
        patience=5,               # Kurangi patience
        verbose=1,
        factor=0.5,              # Ubah factor
        min_lr=1e-7
    ),
    EarlyStopping(
        monitor='val_accuracy',    # Ubah ke accuracy
        patience=10,              # Kurangi patience
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'model/best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Tambah epochs
initial_epochs = 50
fine_tune_epochs = 30
total_epochs = initial_epochs + fine_tune_epochs

# Modifikasi training phase 1
history = model.fit(
    train_generator,
    epochs=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict  # Tambahkan class weights
)

# Fine-tuning phase dengan learning rate lebih kecil
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),  # Learning rate lebih kecil
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=total_epochs,
    initial_epoch=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict  # Tambahkan class weights
)

# Gabungkan history
for key in history.history:
    history.history[key].extend(history_fine.history[key])

# & EVALUASI MODEL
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
model = tf.keras.models.load_model('model/best_model.keras')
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

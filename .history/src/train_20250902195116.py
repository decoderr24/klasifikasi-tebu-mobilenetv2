import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight

# Modifikasi hyperparameters dan augmentasi
batch_size = 32  # Tingkatkan batch size

train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,            
    width_shift_range=0.3,        
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    brightness_range=[0.7, 1.3],  
    horizontal_flip=True,
    vertical_flip=True,           # Aktifkan vertical flip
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
    tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),  # Tingkatkan dropout
    tf.keras.layers.Dense(5, activation='softmax')  # Ubah ke 5 kelas
])

# Modifikasi optimizer dan learning rate
initial_learning_rate = 0.0005  # Turunkan learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=initial_learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# CALLBACK
callbacks = [
    ReduceLROnPlateau(
        monitor='val_loss',    # Ubah ke loss
        patience=3,            # Kurangi patience
        verbose=1,
        factor=0.2,           # Ubah factor
        min_lr=1e-6
    ),
    EarlyStopping(
        monitor='val_loss',    # Ubah ke loss
        patience=8,            # Kurangi patience
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'model/best_model.keras',
        monitor='val_loss',    # Ubah ke loss
        save_best_only=True,
        verbose=1
    )
]

# Training awal
initial_epochs = 30  # Kurangi initial epochs

history = model.fit(
    train_generator,
    epochs=initial_epochs,
    validation_data=val_generator,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# Fine-tuning dengan lebih sedikit layer
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30  # Kurangi jumlah layer yang di-fine-tune
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 15  # Kurangi fine-tune epochs
total_epochs = initial_epochs + fine_tune_epochs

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

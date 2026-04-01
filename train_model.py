"""
train_model.py — FER2013 CNN Training Script
Run this ONCE to train and save the emotion model.

Dataset: https://www.kaggle.com/datasets/msambare/fer2013
Place fer2013.csv in the same directory, then run:
    python train_model.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, Dense, Dropout,
        Flatten, BatchNormalization, GlobalAveragePooling2D
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import (
        ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
    )
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.utils import to_categorical
    print(f"✅ TensorFlow {tf.__version__} ready")
except ImportError:
    print("❌ TensorFlow not found. Run: pip install tensorflow")
    exit(1)

# ─────────────────────────────────────────────
EMOTIONS    = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
IMG_SIZE    = 48
BATCH_SIZE  = 32
EPOCHS      = 20

CSV_PATH    = 'fer2013.csv'
MODEL_PATH  = 'emotion_model.h5'

# ─────────────────────────────────────────────
# Load FER2013 dataset
# ─────────────────────────────────────────────
def load_fer2013(csv_path):
    print("📂 Loading FER2013 dataset...")
    df = pd.read_csv(csv_path)
    X, y = [], []
    for _, row in df.iterrows():
        pixels = np.array(row['pixels'].split(), dtype='float32')
        img    = pixels.reshape(IMG_SIZE, IMG_SIZE, 1) / 255.0
        X.append(img)
        y.append(int(row['emotion']))
    X = np.array(X)
    y = to_categorical(np.array(y), num_classes=7)
    print(f"✅ Loaded {len(X)} samples")
    return X, y

# ─────────────────────────────────────────────
# CNN Architecture
# ─────────────────────────────────────────────
def build_model():
    model = Sequential([
        # Block 1
        Conv2D(64, (3,3), activation='relu', padding='same',
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 2
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 3
        Conv2D(256, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 4
        Conv2D(512, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.3),

        # Classifier
        Flatten(),
        Dense(1024, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(512, activation='relu'),
        Dropout(0.4),
        Dense(7, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ─────────────────────────────────────────────
# Data Augmentation
# ─────────────────────────────────────────────
def get_generators(X_train, y_train, X_val, y_val):
    aug = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    train_gen = aug.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_gen   = ImageDataGenerator().flow(X_val, y_val, batch_size=BATCH_SIZE)
    return train_gen, val_gen

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
def train():
    if not os.path.exists(CSV_PATH):
        print(f"❌ '{CSV_PATH}' not found!")
        print("   Download FER2013 from Kaggle:")
        print("   https://www.kaggle.com/datasets/msambare/fer2013")
        return

    X, y = load_fer2013(CSV_PATH)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train)} | Val: {len(X_val)}")

    model = build_model()
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True,
                        monitor='val_accuracy', mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor='val_loss', patience=12,
                      restore_best_weights=True, verbose=1)
    ]

    train_gen, val_gen = get_generators(X_train, y_train, X_val, y_val)

    print("\n🚀 Training started...")
    history = model.fit(
        train_gen,
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=val_gen,
        validation_steps=len(X_val) // BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['accuracy'], label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Model Accuracy'); axes[0].legend()
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss'); axes[1].legend()
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print(f"\n✅ Model saved to '{MODEL_PATH}'")
    print("   Now run: python app.py")

if __name__ == '__main__':
    train()
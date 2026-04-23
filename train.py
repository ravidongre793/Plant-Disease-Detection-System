"""
train.py — Train a CNN model to detect plant leaf diseases
============================================================
Steps:
  1. Load images from dataset/ folder (Healthy/ and Diseased/ subfolders)
  2. Preprocess: resize to 128x128, normalize pixel values
  3. Build a CNN model from scratch
  4. Train the model for 20 epochs
  5. Save model and plot training graphs
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# --- Settings ---
DATASET_DIR = "dataset"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20


def load_data():
    """Load and preprocess images from the dataset folder."""

    # ImageDataGenerator rescales pixels from [0,255] to [0,1]
    # and applies data augmentation (rotation, flip, zoom) to improve accuracy
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
    )

    # Load training images (80% of data)
    train_data = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )

    # Load validation images (20% of data)
    val_data = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    # Save class names (e.g., ["Diseased", "Healthy"]) to a JSON file
    class_names = list(train_data.class_indices.keys())
    with open("class_names.json", "w") as f:
        json.dump(class_names, f)
    print(f"[INFO] Classes found: {class_names}")

    return train_data, val_data, len(class_names)


def build_model(num_classes):
    """
    Build a simple CNN model.

    CNN Architecture:
      Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
      → Flatten → Dense(256) → Dropout(0.5) → Dense(num_classes, softmax)
    """
    model = Sequential([
        # Block 1: Detect basic features (edges, colors)
        Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(2, 2),

        # Block 2: Detect patterns (spots, textures)
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),

        # Block 3: Detect complex features (disease signs)
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),

        # Classification layers
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),                          # Prevents overfitting
        Dense(num_classes, activation="softmax")  # Output probabilities
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    return model


def plot_history(history):
    """Plot training vs validation accuracy and loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title("Loss")
    ax2.legend()

    plt.savefig("training_history.png", dpi=150)
    print("[INFO] Plot saved to 'training_history.png'")
    plt.close()


# --- Main ---
if __name__ == "__main__":
    print("=" * 50)
    print("  Plant Disease Detection - Training")
    print("=" * 50)

    train_data, val_data, num_classes = load_data()
    model = build_model(num_classes)

    history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

    model.save("plant_disease_model.h5")
    print("[INFO] Model saved to 'plant_disease_model.h5'")

    plot_history(history)

    print(f"\nTraining Accuracy:   {history.history['accuracy'][-1] * 100:.2f}%")
    print(f"Validation Accuracy: {history.history['val_accuracy'][-1] * 100:.2f}%")
    print("[DONE]")

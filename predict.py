"""
predict.py — Predict if a plant leaf is Healthy or Diseased
=============================================================
Usage: python predict.py --image path/to/leaf.jpg
"""

import json
import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = 128


def predict(image_path):
    """Load model and predict disease from a leaf image."""

    # Load trained model and class names
    model = load_model("plant_disease_model.h5")
    with open("class_names.json") as f:
        class_names = json.load(f)

    # Preprocess image: resize to 128x128, normalize to [0,1]
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict
    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = predictions[0][predicted_index]

    return predicted_class, confidence


# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to leaf image")
    args = parser.parse_args()

    predicted_class, confidence = predict(args.image)

    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")

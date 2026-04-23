"""
app.py — Streamlit Web Interface for Plant Disease Detection
==============================================================
Features:
  - Upload a leaf image
  - Predict: Healthy or Diseased (using CNN + Segmentation)
  - Show segmented output highlighting diseased regions

Usage: streamlit run app.py
"""

import os
import json
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from segmentation import segment_diseased_region

# --- Page Config ---
st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide")

IMG_SIZE = 128


@st.cache_resource
def load_trained_model():
    """Load the trained CNN model (cached — loads only once)."""
    return load_model("plant_disease_model.h5")


@st.cache_data
def get_class_names():
    """Load class names from JSON file."""
    with open("class_names.json") as f:
        return json.load(f)


def predict_from_image(model, class_names, image):
    """Preprocess image and predict using the CNN model."""
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])

    return class_names[predicted_index], float(predictions[0][predicted_index])


def run_segmentation(image):
    """Run segmentation on uploaded image and return results."""
    temp_path = "_temp_upload.jpg"
    image.save(temp_path)
    original, mask, highlighted = segment_diseased_region(temp_path)
    os.remove(temp_path)

    # Calculate diseased area percentage
    total = mask.shape[0] * mask.shape[1]
    diseased = np.sum(mask > 0)
    percentage = (diseased / total) * 100

    return original, mask, highlighted, percentage


# ====================
# MAIN APP
# ====================
def main():
    st.title("🌿 Plant Disease Detection System")
    st.markdown("Upload a plant leaf image to check if it is **Healthy** or **Diseased**.")
    st.markdown("---")

    # Check if model exists
    if not os.path.exists("plant_disease_model.h5"):
        st.error("Model not found! Run `python train.py` first.")
        st.stop()

    model = load_trained_model()
    class_names = get_class_names()
    st.success(f"Model loaded! Classes: {class_names}")

    # --- File Upload ---
    uploaded = st.sidebar.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.sidebar.image(image, caption="Uploaded Image", use_container_width=True)

        # --- Run CNN prediction and Segmentation ---
        with st.spinner("Analyzing..."):
            predicted_class, confidence = predict_from_image(model, class_names, image)
            original, mask, highlighted, diseased_pct = run_segmentation(image)

        # --- Smart Decision: Combine CNN + Segmentation ---
        # CNN can be wrong on unseen images, so we also check segmentation
        # If leaf is mostly green (<5% damage), it's healthy
        # If leaf has significant damage (>20%), it's diseased
        cnn_says_healthy = "healthy" in predicted_class.lower()

        if diseased_pct < 5:
            is_healthy = True
        elif diseased_pct > 20:
            is_healthy = False
        else:
            is_healthy = cnn_says_healthy

        # --- Display Results ---
        col1, col2 = st.columns(2)

        with col1:
            st.header("🔍 Prediction")
            if is_healthy:
                st.markdown("## ✅ Leaf is **HEALTHY**")
                st.success("No disease detected.")
            else:
                st.markdown("## ⚠️ Leaf is **DISEASED**")
                st.error("Disease detected!")

            st.markdown(f"**CNN Prediction:** {predicted_class} ({confidence * 100:.1f}%)")
            st.markdown(f"**Diseased Area:** {diseased_pct:.1f}%")

        with col2:
            st.header("🔬 Segmentation")
            tab1, tab2, tab3 = st.tabs(["Original", "Disease Mask", "Highlighted"])
            with tab1:
                st.image(original, caption="Original", use_container_width=True)
            with tab2:
                st.image(mask, caption="Disease Mask", use_container_width=True)
            with tab3:
                st.image(highlighted, caption="Diseased Regions", use_container_width=True)

        # --- Summary ---
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "Healthy" if is_healthy else "Diseased")
        c2.metric("CNN Confidence", f"{confidence * 100:.1f}%")
        c3.metric("Diseased Area", f"{diseased_pct:.1f}%")

    else:
        st.info("👈 Upload a leaf image from the sidebar to get started.")


if __name__ == "__main__":
    main()

# 🌿 Plant Disease Detection System

Detects if a plant leaf is **Healthy** or **Diseased** using CNN (Deep Learning) and OpenCV (Image Processing).

## 📂 Project Structure

```
Plant_Disease_detection/
├── dataset/              ← Healthy/ and Diseased/ leaf images
├── train.py              ← Train the CNN model
├── predict.py            ← Predict from command line
├── segmentation.py       ← Highlight diseased regions (OpenCV)
├── app.py                ← Streamlit web interface
├── requirements.txt      ← Dependencies
└── README.md
```

## 🛠️ Setup

```bash
pip install -r requirements.txt
```

## 🚀 How to Run

### 1. Train the model
```bash
python train.py
```

### 2. Predict from command line
```bash
python predict.py --image path/to/leaf.jpg
```

### 3. Run segmentation
```bash
python segmentation.py --image path/to/leaf.jpg
```

### 4. Launch web app
```bash
streamlit run app.py
```

## 🧠 How It Works

- **CNN Model**: 3-layer Convolutional Neural Network classifies leaves as Healthy/Diseased
- **Segmentation**: OpenCV converts image to HSV, detects green (healthy) areas, marks non-green areas as diseased
- **Smart Decision**: Combines both CNN prediction and segmentation for accurate results

## 📦 Technologies

- Python, TensorFlow/Keras, OpenCV, Streamlit, Matplotlib

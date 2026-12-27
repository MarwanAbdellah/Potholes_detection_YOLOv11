# 🕳️ Pothole Detection with YOLOv11

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3-orange.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-red.svg)]()
[![Roboflow](https://img.shields.io/badge/Roboflow-1.1-purple.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Pothole Detection with YOLOv11** is a computer vision project that trains **YOLOv11 Medium and Large** models to detect potholes in road images. Using a custom Roboflow dataset exported in YOLO format and the Ultralytics training pipeline, it exposes two live inference endpoints via **FastAPI** for real-time pothole detection on images and videos.

---

## ✨ Key Features

### 🎯 1. Single-Class Object Detection
- Detects a single class - `pothole` - from road surface imagery.
- Bounding-box annotated results rendered as RGB PIL images.

### ⚡ 2. Two YOLOv11 Variants
- **YOLOv11m** (Medium): trained for 64 epochs at 640px (`runs/detect/train11`).
- **YOLOv11l** (Large): trained for 64 epochs at 640px (`runs/detect/train15`).

### 🔍 3. Roboflow Dataset Pipeline
- Dataset labeled and exported via **Roboflow** in YOLO format.
- Programmatic dataset download directly from the notebook using the Roboflow API.

### 📊 4. FastAPI Inference API
- `POST /predict_medium/` - YOLOv11m inference endpoint.
- `POST /predict_large/` - YOLOv11l inference endpoint.
- Both accept an uploaded image and return an annotated JPEG.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Roboflow Pothole Dataset] --> B[YOLOv11 Medium Training]
    A --> C[YOLOv11 Large Training]
    B --> D[best.pt train11]
    C --> E[best.pt train15]
    D --> F[FastAPI /predict_medium]
    E --> G[FastAPI /predict_large]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Deep Learning**: Ultralytics 8.3.145 (YOLOv11m / YOLOv11l), PyTorch 2.7.0 + CUDA 11.8
- **Computer Vision**: OpenCV, Pillow
- **Dataset Preparation**: Roboflow 1.1.64

### API / Interface
- **Web API**: FastAPI 0.115.12 + Uvicorn 0.34.2
- **Notebooks**: Jupyter (`main.ipynb` training workflow)

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.x**
- **Roboflow API key** in an environment variable named `ROBOFLOW_API_KEY`, for downloading the pothole dataset
- **CUDA-compatible GPU** (recommended)

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Potholes_detection_YOLOv11.git
cd Potholes_detection_YOLOv11
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
```
- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Download the Dataset & Train
Open `main.ipynb` and run the cells - it downloads the dataset from Roboflow, then trains both YOLOv11 Medium (64 epochs, 640px) and YOLOv11 Large (64 epochs, 640px).

### 5. Running Inference
```python
from ultralytics import YOLO
from PIL import Image

# YOLOv11 Medium
model = YOLO("runs/detect/train11/weights/best.pt")
results = model("path/to/image.jpg")

img = Image.fromarray(results[0].plot())
img.show()
img.save("predicted.jpg")
```
Or via the provided scripts:
```bash
python medium_inference.py
python large_inference.py
```

### 6. FastAPI Inference
```bash
uvicorn app:app --reload
```
Open your browser at **http://127.0.0.1:8000/docs** and POST an image to `/predict_medium/` or `/predict_large/`.

---

## 📈 Results

Scores on the 285 validation images (851 labelled objects), both models trained for 64 epochs at 640 px:

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| YOLOv11l (`train15`) | 0.653 | 0.455 | 0.677 | 0.601 |
| YOLOv11m (`train11`) | 0.631 | 0.447 | 0.673 | 0.585 |

- These are the best-epoch scores. The same images were used to choose that epoch, so expect a lower score on new images. The test split has not been scored yet.
- The Roboflow export has messy labels: 74 class names, most of them not potholes. The validation images use two of them (`0` with 769 objects and `Potholes` with 82), and the scores are the average of the two. Cleaning up the classes and retraining is the next step.
- The trained weights are not in this repository.

---

## 🧪 Testing & Verification

No automated test suite is included; verify the pipeline as follows:

- **Training**: confirm both models finish training and weights exist under `runs/detect/train11` and `runs/detect/train15`.
- **Inference**: run the inference snippets and visually confirm pothole bounding boxes are drawn correctly.
- **API**: call `/predict_medium/` and `/predict_large/` via the FastAPI docs UI and confirm annotated JPEGs are returned.

---

## 📁 Project Structure

```text
Potholes_detection_YOLOv11/
├── app.py                    # FastAPI inference server (two endpoints)
├── medium_inference.py       # YOLOv11m inference helper (train11)
├── large_inference.py        # YOLOv11l inference helper (train15)
├── main.ipynb                # Dataset download + training notebook
├── requirements.txt
├── .gitignore                # Ignores runs/, dataset/, *.pt, *.jpg
└── README.md
```

> Note: `dataset/` and `runs/` are gitignored - recreated by running `main.ipynb`.

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

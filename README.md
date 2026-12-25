# wound-seg-edge

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/Model-YOLO11n--seg-0f766e)
![ONNX](https://img.shields.io/badge/Laptop-ONNX%20Runtime-5c2d91)
![LiteRT](https://img.shields.io/badge/Mobile-INT8%20TFLite%20(3.3%20MB)-orange)
![License](https://img.shields.io/badge/Code%20License-MIT-green)
![Model License](https://img.shields.io/badge/Model%20License-AGPL--3.0-red)

Real-time **wound segmentation & tissue proxy analysis** packaged with pre-trained **ONNX (laptop)** and **INT8 LiteRT/TFLite (3.3 MB mobile)** models. Clone, install dependencies, and run immediately — no setup or training required.

<p align="center">
  <img src="assets/sample_prediction.jpg" alt="Sample wound segmentation prediction" width="380">
  <br>
  <em>Sample ONNX CPU prediction on an unseen test image (confidence: 0.75, latency: 95.5 ms)</em>
</p>

---

## Included Pre-Trained Models (`models/`)

| File | Format | Target | Size | Speed |
| :--- | :--- | :--- | :---: | :--- |
| **`models/best.onnx`** | ONNX (simplified) | **Laptop / Desktop** (CPU/GPU) | `11.1 MB` | **95.5 ms** (CPU, ONNX Runtime) |
| **`models/best_int8.tflite`** | LiteRT / TFLite (INT8) | **Mobile** (Android / iOS) | **`3.3 MB`** | **3.4× smaller** than FP32 |
| **`models/best.pt`** | PyTorch | Python / Ultralytics | `5.8 MB` | **2.5 ms** (Tesla T4 GPU) |

### Evaluation Benchmarks (`552` val images, `644` wound instances)

| Task | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Bounding Box** | `0.911` | `0.879` | **`0.940`** | `0.705` |
| **Segmentation Mask** | **`0.914`** | **`0.874`** | **`0.940`** | **`0.680`** |

---

## Features

- **Zero-Dependency Web UI (`app.py`):** Built-in `ThreadingHTTPServer` app with drag-and-drop image upload, live webcam/phone camera (`getUserMedia`), confidence threshold slider, wound area %, and automatic light/dark mode.
- **Tissue Proxy Analysis (`tissue_analysis.py`):** Fast HSV + CIE-LAB color analysis inside the detected wound mask estimating **granulation (red)**, **slough (yellow)**, **necrosis (dark/black)**, and **other** percentages with a visual severity proxy label.
- **CLI Inference (`predict.py`):** Run segmentation on images, folders, videos, or a live webcam in one command.
- **Mobile Ready:** Drop `models/best_int8.tflite` directly into any Android/iOS/Flutter app using LiteRT / TensorFlow Lite.

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Pritampy/wound-seg-edge.git
cd wound-seg-edge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Web UI (Upload + Live Camera)

`app.py` automatically loads `models/best.onnx`:

```bash
python app.py
```

Open **`http://localhost:8000`** on your laptop (or `http://<your-laptop-ip>:8000` on your phone on the same Wi-Fi network).

### 3. CLI Inference

```bash
# Single image
python predict.py --source path/to/image.jpg

# Live webcam
python predict.py --source 0 --show

# Use PyTorch weights instead of ONNX
python predict.py --weights models/best.pt --source path/to/image.jpg
```

---

## Project Structure

```text
wound-seg-edge/
├── models/
│   ├── best.onnx                 # Laptop inference model (ONNX Runtime)
│   ├── best_int8.tflite          # Mobile inference model (INT8 LiteRT/TFLite, 3.3 MB)
│   └── best.pt                   # PyTorch checkpoint
├── assets/
│   └── sample_prediction.jpg     # Sample prediction output
├── app.py                        # Zero-dependency web UI (upload + live camera)
├── predict.py                    # CLI inference script
├── tissue_analysis.py            # HSV + CIE-LAB wound tissue proxy analyzer
├── requirements.txt
└── LICENSE
```

---

## Disclaimer

This project is provided for **research, educational, and prototyping purposes only**. It is **not** a certified medical device and must not be used for clinical diagnosis or treatment decisions. Tissue composition percentages are heuristic color estimates rather than clinical measurements.

## License & Attribution

- **Application Code** (`app.py`, `predict.py`, `tissue_analysis.py`): Released under the [MIT License](LICENSE).
- **Pre-Trained Model Weights (`models/`) & Ultralytics Dependency:** Built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and licensed under **AGPL-3.0** (commercial/closed-source use requires an Ultralytics Enterprise License).
- **Training Dataset Attribution:** Fine-tuned on [`leoscode/wound-segmentation-images`](https://www.kaggle.com/datasets/leoscode/wound-segmentation-images), which compiles samples from **Medetec**, **FUSeg** (Foot Ulcer Segmentation Challenge), and **WSNet**.

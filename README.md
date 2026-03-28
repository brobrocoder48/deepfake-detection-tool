# 🛡️ Deepfake / AI-Generated Image Detector

A machine-learning powered tool that detects whether an image is **real** or **AI-generated**.

## How It Works

The detector combines **three independent analysis signals** for robust results:

| Signal | Weight | Technique |
|---|---|---|
| **ViT Classifier** | 70% | A Vision Transformer fine-tuned on real vs. AI-generated images (Hugging Face) |
| **DCT Frequency Analysis** | 15% | Analyses high-frequency energy in DCT blocks – real photos have more sensor noise |
| **EXIF Metadata Heuristic** | 15% | Checks for camera metadata that genuine photos usually carry |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will download the ViT model (~350 MB). Subsequent runs use the cached model.

### 2A. Web Interface (recommended)

```bash
python app.py
```

Open the URL printed in the terminal (usually `http://127.0.0.1:7860`), drag and drop an image, and see instant results.

### 2B. Command Line

```bash
python detector.py path/to/image.jpg
```

## Project Structure

```
deepfake-detector/
├── detector.py        # Core detection engine (ViT + DCT + EXIF)
├── app.py             # Gradio web interface
├── requirements.txt   # Python dependencies
└── README.md
```

## Requirements

- Python 3.9+
- ~350 MB disk space for the ViT model (downloaded automatically)

"""
Deepfake / AI-Generated Image Detector
=======================================
Uses a fine-tuned Vision Transformer (ViT) model from Hugging Face to classify
whether an image is real or AI-generated.

Key techniques:
  - Transfer learning via a ViT model pre-trained on ImageNet and fine-tuned on
    real vs. AI-generated image datasets.
  - Frequency-domain analysis (DCT) as an auxiliary signal – AI-generated images
    often lack high-frequency noise patterns found in real camera sensor output.
  - Metadata heuristic checks (EXIF) – genuine photographs usually carry camera
    metadata that synthetic images lack.

The final verdict combines all three signals with configurable weights.
"""

import os
import sys
import math
import struct
from io import BytesIO
from typing import Dict, Tuple

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


# ---------------------------------------------------------------------------
# 1. Vision Transformer classifier
# ---------------------------------------------------------------------------

MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

_processor = None
_model = None


def _load_model():
    """Lazy-load the ViT model and processor (downloads on first run)."""
    global _processor, _model
    if _processor is None or _model is None:
        print(f"[*] Loading model {MODEL_NAME} (this may take a moment on first run) ...")
        _processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        _model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
        _model.eval()
    return _processor, _model


def vit_classify(image: Image.Image) -> Dict[str, float]:
    """
    Run the ViT classifier and return label -> probability mapping.

    Returns e.g. {"artificial": 0.92, "human": 0.08}
    """
    processor, model = _load_model()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    labels = model.config.id2label
    return {labels[i]: round(probs[i].item(), 4) for i in range(len(probs))}


# ---------------------------------------------------------------------------
# 2. Frequency-domain analysis (DCT-based)
# ---------------------------------------------------------------------------

def _dct_1d(signal: np.ndarray) -> np.ndarray:
    """Compute the Type-II DCT of a 1-D signal (pure NumPy)."""
    N = len(signal)
    result = np.zeros(N, dtype=np.float64)
    for k in range(N):
        s = 0.0
        for n in range(N):
            s += signal[n] * math.cos(math.pi * k * (2 * n + 1) / (2 * N))
        result[k] = s
    return result


def frequency_analysis(image: Image.Image, block_size: int = 8) -> float:
    """
    Perform a simplified DCT-based frequency analysis.

    Real photographs tend to have more energy in higher DCT coefficients
    (sensor noise, fine texture). AI-generated images are often smoother,
    concentrating energy in lower frequencies.

    Returns a score in [0, 1] where higher = more likely AI-generated.
    """
    gray = np.array(image.convert("L"), dtype=np.float64)
    h, w = gray.shape

    # Crop to multiples of block_size
    h_blocks = h // block_size
    w_blocks = w // block_size
    gray = gray[: h_blocks * block_size, : w_blocks * block_size]

    high_energy_total = 0.0
    total_energy = 0.0
    num_blocks = 0

    for i in range(0, gray.shape[0], block_size):
        for j in range(0, gray.shape[1], block_size):
            block = gray[i : i + block_size, j : j + block_size]

            # Row-wise DCT then column-wise DCT (separable 2-D DCT)
            dct_rows = np.apply_along_axis(_dct_1d, axis=1, arr=block)
            dct_block = np.apply_along_axis(_dct_1d, axis=0, arr=dct_rows)

            energy = np.abs(dct_block)
            total_e = energy.sum()
            # High-frequency coefficients: bottom-right quadrant
            high_e = energy[block_size // 2 :, block_size // 2 :].sum()

            if total_e > 0:
                high_energy_total += high_e / total_e
            num_blocks += 1

    if num_blocks == 0:
        return 0.5

    avg_high_ratio = high_energy_total / num_blocks

    # Empirical mapping: real photos ≈ 0.04-0.08; AI images ≈ 0.01-0.03
    # Normalise to [0,1] where 1 = likely AI
    score = max(0.0, min(1.0, 1.0 - (avg_high_ratio - 0.01) / 0.07))
    return round(score, 4)


# ---------------------------------------------------------------------------
# 3. EXIF / metadata heuristic
# ---------------------------------------------------------------------------

def metadata_check(image: Image.Image) -> Tuple[float, str]:
    """
    Check for EXIF metadata that genuine camera photos usually contain.

    Returns (score, explanation) where score in [0, 1]:
      0   = rich camera metadata (likely real)
      0.5 = some metadata
      1   = no metadata at all (more suspicious)
    """
    exif = image.getexif()
    if not exif:
        return 1.0, "No EXIF metadata found – suspicious for a real photograph."

    camera_tags = {
        0x010F: "Make",
        0x0110: "Model",
        0x9003: "DateTimeOriginal",
        0x829A: "ExposureTime",
        0x829D: "FNumber",
        0x8827: "ISOSpeedRatings",
    }

    found = [name for tag, name in camera_tags.items() if tag in exif]

    if len(found) >= 3:
        return 0.0, f"Camera metadata present ({', '.join(found)}) – consistent with a real photo."
    elif found:
        return 0.5, f"Partial metadata ({', '.join(found)}) – inconclusive."
    else:
        return 0.8, "EXIF present but no camera-specific tags – slightly suspicious."


# ---------------------------------------------------------------------------
# 4. Combined verdict
# ---------------------------------------------------------------------------

def analyze_image(
    image: Image.Image,
    weight_vit: float = 0.70,
    weight_freq: float = 0.15,
    weight_meta: float = 0.15,
) -> Dict:
    """
    Run all three analysis pipelines and return a combined result.

    Parameters
    ----------
    image : PIL.Image
    weight_vit : float   – weight for the ViT deep-learning classifier
    weight_freq : float  – weight for frequency-domain analysis
    weight_meta : float  – weight for metadata heuristic

    Returns
    -------
    dict with keys:
        vit_result        – raw ViT probabilities
        freq_score        – DCT frequency score
        meta_score        – metadata heuristic score
        meta_explanation  – human-readable metadata note
        combined_score    – weighted aggregate (0 = real, 1 = AI)
        verdict           – "LIKELY AI-GENERATED" / "LIKELY REAL" / "UNCERTAIN"
        confidence        – percentage confidence in the verdict
    """
    # ViT
    vit_result = vit_classify(image)
    # The model labels may be "artificial"/"human" or similar
    ai_label = None
    for lbl in vit_result:
        if lbl.lower() in ("artificial", "ai", "fake", "generated", "ai-generated"):
            ai_label = lbl
            break
    if ai_label is None:
        # Fallback: pick label with higher prob
        ai_label = max(vit_result, key=vit_result.get)
    vit_ai_prob = vit_result.get(ai_label, 0.5)

    # Frequency
    freq_score = frequency_analysis(image)

    # Metadata
    meta_score, meta_explanation = metadata_check(image)

    # Weighted combination
    combined = (
        weight_vit * vit_ai_prob
        + weight_freq * freq_score
        + weight_meta * meta_score
    )
    combined = round(combined, 4)

    if combined >= 0.65:
        verdict = "🚨 LIKELY AI-GENERATED"
        confidence = round(combined * 100, 1)
    elif combined <= 0.35:
        verdict = "✅ LIKELY REAL"
        confidence = round((1 - combined) * 100, 1)
    else:
        verdict = "⚠️ UNCERTAIN"
        confidence = round((1 - abs(combined - 0.5) * 2) * 100, 1)

    return {
        "vit_result": vit_result,
        "freq_score": freq_score,
        "meta_score": meta_score,
        "meta_explanation": meta_explanation,
        "combined_score": combined,
        "verdict": verdict,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python detector.py <image_path>")
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.isfile(path):
        print(f"Error: '{path}' is not a valid file.")
        sys.exit(1)

    image = Image.open(path).convert("RGB")
    print(f"\n🔍 Analyzing: {path}\n")

    result = analyze_image(image)

    print("━" * 50)
    print(f"  ViT Classifier  : {result['vit_result']}")
    print(f"  Frequency Score : {result['freq_score']:.4f}  (0=real, 1=AI)")
    print(f"  Metadata Score  : {result['meta_score']:.2f}  – {result['meta_explanation']}")
    print("━" * 50)
    print(f"  Combined Score  : {result['combined_score']:.4f}")
    print(f"  Verdict         : {result['verdict']}")
    print(f"  Confidence      : {result['confidence']}%")
    print("━" * 50)


if __name__ == "__main__":
    main()

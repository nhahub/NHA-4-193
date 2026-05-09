"""
utils/image_utils.py
Low-level image helpers: quality analysis, face detection, face cropping.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from config.config import IMG_SIZE_PREPROCESS


# ── Haar Cascade (loaded once at import time) ─────────────────────────────────
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def analyze_image(path: str) -> dict | None:
    """
    Return basic quality metrics for one image file.
    Returns None if the file cannot be read.
    """
    try:
        img = cv2.imread(path)
        if img is None:
            return None
        h, w   = img.shape[:2]
        gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return {
            "width":      w,
            "height":     h,
            "blur":       round(cv2.Laplacian(gray, cv2.CV_64F).var(), 2),
            "brightness": round(gray.mean(), 2),
        }
    except Exception:
        return None


def detect_and_crop_face(
    img_path: str,
    target_size: tuple = IMG_SIZE_PREPROCESS,
) -> tuple:
    """
    Detect the largest face in the image and return a cropped RGB array.

    Returns
    -------
    (face_rgb_uint8, detected: bool)
        detected=True  — a face was found and cropped.
        detected=False — no face found; caller should skip this image.
        (None, False)  — file could not be read.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, False

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    if len(faces) == 0:
        return None, False

    # Pick the largest face
    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
    pad = int(0.2 * min(w, h))
    x1, y1 = max(0, x - pad),            max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)

    face_rgb = cv2.cvtColor(
        cv2.resize(img[y1:y2, x1:x2], target_size),
        cv2.COLOR_BGR2RGB,
    )
    return face_rgb, True


def preprocess_and_save(row: dict, output_root: str) -> tuple:
    """
    Detect face, crop, and save as uint8 PNG.

    Normalisation (/255 + mean/std) is applied at load-time inside the
    DataLoader, NOT here, so the saved files stay as uint8 PNGs.

    Returns
    -------
    (saved: bool, detected: bool)
    """
    face_rgb, detected = detect_and_crop_face(row["path"])
    if not detected:
        return False, False

    person_dir = Path(output_root) / row["person"]
    person_dir.mkdir(parents=True, exist_ok=True)
    out_path = person_dir / (Path(row["filename"]).stem + ".png")
    Image.fromarray(face_rgb).save(str(out_path))
    return True, True

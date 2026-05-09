"""
config/config.py
Central configuration — all paths, hyperparameters, and constants live here.
Change these values instead of editing any other file.
"""

import os
import numpy as np
from pathlib import Path

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_PATH    = r"C:\Users\hossa\Downloads\archive (1)\lfw-deepfunneled\lfw-deepfunneled"
OUTPUT_PATH     = "lfw_preprocessed"          # face-cropped images
AUG_OUTPUT_PATH = "lfw_train_augmented"       # augmentation-only images
MODEL_SAVE_PATH = "face_recognition_model_v2.pth"

# CSV outputs (produced by preprocessing, consumed by training)
LABEL_MAP_CSV = "label_map.csv"
TRAIN_CSV     = "train_split.csv"
VAL_CSV       = "val_split.csv"
TEST_CSV      = "test_split.csv"
SKIPPED_CSV   = "skipped_no_face.csv"

# Plot outputs
PLOT_DIR = "plots"

# ── Image settings ────────────────────────────────────────────────────────────
IMG_SIZE_PREPROCESS = (224, 224)   # size saved to disk during preprocessing
IMG_SIZE_TRAIN      = (112, 112)   # size fed to the model during training

NORM_MEAN = [0.485, 0.456, 0.406]  # ImageNet mean
NORM_STD  = [0.229, 0.224, 0.225]  # ImageNet std

# ── Dataset filtering & balancing ─────────────────────────────────────────────
MIN_IMAGES_PER_PERSON = 20   # identities with fewer images are discarded
TARGET_MIN_IMAGES     = 30   # augment training classes below this count

# ── Training hyperparameters ──────────────────────────────────────────────────
BATCH_SIZE        = 32
NUM_EPOCHS        = 15
LR_HEAD           = 1e-3    # warm-up phase (backbone frozen)
LR_FINETUNE       = 2e-4    # fine-tune phase (full model)
WEIGHT_DECAY      = 1e-4
EMBEDDING_DIM     = 512
MAX_TRAIN_SAMPLES = 5000    # cap training samples for CPU speed (None = no cap)
WARM_UP_EPOCHS    = 4       # freeze backbone for first N epochs
LABEL_SMOOTHING   = 0.1
EARLY_STOP_PATIENCE = 5

# ── ArcFace settings ──────────────────────────────────────────────────────────
ARCFACE_MARGIN = 0.35
ARCFACE_SCALE  = 32.0

# ── Verification evaluation ───────────────────────────────────────────────────
N_VERIFICATION_PAIRS = 3000

# ── Inference benchmark ───────────────────────────────────────────────────────
BENCHMARK_WARMUP_RUNS = 10
BENCHMARK_RUNS        = 100
BENCHMARK_BATCH_RUNS  = 20

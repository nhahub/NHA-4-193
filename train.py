"""
scripts/train.py
Milestone 2 — Model training.

Usage
-----
    python scripts/train.py

Prerequisites
-------------
Run scripts/preprocess.py first to generate the split CSVs.

What it does
------------
1. Loads train / val / test splits from CSV.
2. Builds FaceDataset + WeightedRandomSampler DataLoaders.
3. Builds MobileNetV2 + ArcFace model.
4. Runs two-phase training (warm-up → fine-tune) with early stopping.
5. Saves the best checkpoint to MODEL_SAVE_PATH.
6. Plots training curves.
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import (
    SEED, DEVICE_STR,          # note: DEVICE_STR not yet in config — we resolve below
    TRAIN_CSV, VAL_CSV, TEST_CSV, LABEL_MAP_CSV,
    MAX_TRAIN_SAMPLES, WARM_UP_EPOCHS,
)
from src.dataset import build_dataloaders
from src.model import build_model
from src.trainer import train
from utils.visualization import plot_training_curves

warnings.filterwarnings("ignore")
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() // 2))


def main():
    print(f"✅ Libraries loaded")
    print(f"🖥️  Device          : {DEVICE}")
    print(f"🧵 CPU threads used : {torch.get_num_threads()} / {os.cpu_count()}")

    # ── Load CSVs ──────────────────────────────────────────────────────────────
    df_train_full = pd.read_csv(TRAIN_CSV)
    df_val        = pd.read_csv(VAL_CSV)
    df_test       = pd.read_csv(TEST_CSV)

    # Stratified cap on training samples (for CPU speed)
    if MAX_TRAIN_SAMPLES and len(df_train_full) > MAX_TRAIN_SAMPLES:
        df_train = df_train_full.groupby("label", group_keys=False).apply(
            lambda g: g.sample(
                min(len(g), max(1, MAX_TRAIN_SAMPLES // df_train_full["label"].nunique())),
                random_state=SEED,
            )
        ).reset_index(drop=True)
    else:
        df_train = df_train_full

    num_classes = df_train["label"].nunique()
    print(f"Full train set  : {len(df_train_full):,} samples")
    print(f"Used for train  : {len(df_train):,} samples")
    print(f"Val samples     : {len(df_val):,}")
    print(f"Test samples    : {len(df_test):,}")
    print(f"Num classes     : {num_classes}")

    # ── Build DataLoaders ──────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(df_train, df_val, df_test)
    print(f"Train batches   : {len(train_loader)}")
    print(f"Val   batches   : {len(val_loader)}")

    # ── Build model ────────────────────────────────────────────────────────────
    model = build_model(num_classes=num_classes, device=DEVICE)
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model           : MobileNetV2 + ArcFace")
    print(f"Total params    : {total_params:,}  (~{total_params/1e6:.1f}M)")

    # ── Train ──────────────────────────────────────────────────────────────────
    history, best_val_acc = train(model, train_loader, val_loader, DEVICE)

    # ── Plot curves ────────────────────────────────────────────────────────────
    plot_training_curves(history, warm_up_epochs=WARM_UP_EPOCHS)

    print(f"\n✅ Training complete. Best val accuracy: {best_val_acc*100:.2f}%")
    print("Next step: python scripts/evaluate.py")


if __name__ == "__main__":
    main()

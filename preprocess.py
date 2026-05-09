"""
scripts/preprocess.py
Milestone 1 — Dataset exploration and preprocessing pipeline.

Usage
-----
    python scripts/preprocess.py

What it does
------------
1. Scans the raw LFW dataset and builds a DataFrame.
2. Analyses image quality (blur, brightness, resolution) on a sample.
3. Filters identities below MIN_IMAGES_PER_PERSON.
4. Splits into train / val / test (stratified, 70/15/15) — BEFORE augmentation.
5. Detects & crops faces with Haar Cascade; skips images with no face.
6. Applies offline augmentation to balance under-represented training classes.
7. Saves all split CSVs, the label map, and diagnostic plots.
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from sklearn.model_selection import train_test_split

# Make sure project root is importable from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import (
    SEED, DATASET_PATH, OUTPUT_PATH, AUG_OUTPUT_PATH,
    IMG_SIZE_PREPROCESS, MIN_IMAGES_PER_PERSON, TARGET_MIN_IMAGES,
    LABEL_MAP_CSV, TRAIN_CSV, VAL_CSV, TEST_CSV, SKIPPED_CSV,
)
from utils.image_utils import analyze_image, preprocess_and_save
from utils.augmentation import augment_image, balance_training_class
from utils.visualization import (
    plot_identity_distribution, plot_image_quality,
    plot_class_imbalance, plot_balance_before_after,
)

warnings.filterwarnings("ignore")
np.random.seed(SEED)
random.seed(SEED)


# ── Step 1: Scan dataset ──────────────────────────────────────────────────────

def scan_dataset(dataset_path: str) -> pd.DataFrame:
    records      = []
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    for person_dir in sorted(dataset_path.iterdir()):
        if not person_dir.is_dir():
            continue
        images = (list(person_dir.glob("*.jpg")) +
                  list(person_dir.glob("*.jpeg")) +
                  list(person_dir.glob("*.png")))
        for img_path in images:
            records.append({
                "person":   person_dir.name,
                "path":     str(img_path),
                "filename": img_path.name,
            })
    return pd.DataFrame(records)


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(AUG_OUTPUT_PATH, exist_ok=True)

    print("=" * 55)
    print("  STEP 1 — SCAN DATASET")
    print("=" * 55)
    df_raw = scan_dataset(DATASET_PATH)
    img_counts = df_raw["person"].value_counts()
    print(f"Total images      : {len(df_raw):,}")
    print(f"Total identities  : {df_raw['person'].nunique():,}")
    print(f"Avg images/person : {len(df_raw)/df_raw['person'].nunique():.2f}")
    plot_identity_distribution(img_counts)
    plot_class_imbalance(img_counts)

    print("\n" + "=" * 55)
    print("  STEP 2 — IMAGE QUALITY ANALYSIS")
    print("=" * 55)
    sample_df = df_raw.sample(min(2000, len(df_raw)), random_state=SEED)
    quality_records = []
    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df)):
        r = analyze_image(row["path"])
        if r:
            r["person"] = row["person"]
            quality_records.append(r)
    df_quality = pd.DataFrame(quality_records)
    print(f"Analyzed {len(df_quality)} images.")
    plot_image_quality(df_quality)

    print("\n" + "=" * 55)
    print("  STEP 3 — FILTER & LABEL")
    print("=" * 55)
    valid_persons = img_counts[img_counts >= MIN_IMAGES_PER_PERSON].index
    df_filtered   = df_raw[df_raw["person"].isin(valid_persons)].reset_index(drop=True)
    label_map     = {name: idx for idx, name in enumerate(sorted(df_filtered["person"].unique()))}
    df_filtered["label"] = df_filtered["person"].map(label_map)
    pd.DataFrame(list(label_map.items()), columns=["person", "label"]).to_csv(LABEL_MAP_CSV, index=False)
    print(f"Before : {len(df_raw):,} images | {df_raw['person'].nunique():,} identities")
    print(f"After  : {len(df_filtered):,} images | {df_filtered['person'].nunique():,} identities")
    print(f"Label map saved → {LABEL_MAP_CSV}")

    print("\n" + "=" * 55)
    print("  STEP 4 — TRAIN / VAL / TEST SPLIT  (before augmentation)")
    print("=" * 55)
    df_train_orig, df_temp = train_test_split(
        df_filtered, test_size=0.30, stratify=df_filtered["label"], random_state=SEED)
    df_val_orig, df_test_orig = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp["label"], random_state=SEED)
    print(f"Train : {len(df_train_orig):,}  ({len(df_train_orig)/len(df_filtered)*100:.1f}%)")
    print(f"Val   : {len(df_val_orig):,}   ({len(df_val_orig)/len(df_filtered)*100:.1f}%)")
    print(f"Test  : {len(df_test_orig):,}   ({len(df_test_orig)/len(df_filtered)*100:.1f}%)")

    print("\n" + "=" * 55)
    print("  STEP 5 — FACE DETECTION & PREPROCESSING")
    print("=" * 55)
    saved_count   = 0
    skipped_paths = []
    for _, row in tqdm(df_filtered.iterrows(), total=len(df_filtered)):
        saved, _ = preprocess_and_save(row, OUTPUT_PATH)
        if saved:
            saved_count += 1
        else:
            skipped_paths.append({"path": row["path"], "person": row["person"]})
    skipped_df = pd.DataFrame(skipped_paths)
    if not skipped_df.empty:
        skipped_df.to_csv(SKIPPED_CSV, index=False)
    print(f"Saved (face OK)            : {saved_count:,}  ({saved_count/len(df_filtered)*100:.1f}%)")
    print(f"Skipped (no face detected) : {len(skipped_paths):,}")

    # Rebuild splits using only successfully preprocessed files
    def build_proc_df(split_df, output_root, lmap):
        records = []
        for _, row in split_df.iterrows():
            out_path = Path(output_root) / row["person"] / (Path(row["filename"]).stem + ".png")
            if out_path.exists():
                records.append({"path": str(out_path), "person": row["person"], "label": lmap[row["person"]]})
        return pd.DataFrame(records)

    df_train_proc = build_proc_df(df_train_orig, OUTPUT_PATH, label_map)
    df_val_proc   = build_proc_df(df_val_orig,   OUTPUT_PATH, label_map)
    df_test_proc  = build_proc_df(df_test_orig,  OUTPUT_PATH, label_map)

    print("\n" + "=" * 55)
    print("  STEP 6 — AUGMENT TRAINING CLASSES (balance)")
    print("=" * 55)
    total_new   = 0
    classes_aug = 0
    train_by_person = df_train_proc.groupby("person")["path"].apply(list)
    for person_name, paths in tqdm(train_by_person.items()):
        new = balance_training_class(person_name, paths, TARGET_MIN_IMAGES, augment_image, AUG_OUTPUT_PATH)
        if new > 0:
            total_new   += new
            classes_aug += 1
    print(f"Classes that needed balancing : {classes_aug}")
    print(f"New augmented training images : {total_new:,}")

    # Merge augmented images into training set
    aug_records = []
    for img_path in Path(AUG_OUTPUT_PATH).rglob("*.png"):
        person = img_path.parent.name
        if person in label_map:
            aug_records.append({"path": str(img_path), "person": person, "label": label_map[person]})
    df_aug         = pd.DataFrame(aug_records) if aug_records else pd.DataFrame(columns=["path", "person", "label"])
    df_train_final = pd.concat([df_train_proc, df_aug], ignore_index=True)

    df_train_final.to_csv(TRAIN_CSV, index=False)
    df_val_proc.to_csv(VAL_CSV,      index=False)
    df_test_proc.to_csv(TEST_CSV,    index=False)

    filtered_counts = img_counts[img_counts >= MIN_IMAGES_PER_PERSON]
    after_counts    = df_train_final.groupby("person").size()
    plot_balance_before_after(filtered_counts, after_counts)

    print("\n" + "=" * 60)
    print("  MILESTONE 1 COMPLETE — Data ready for training!")
    print(f"  Saved: {TRAIN_CSV}, {VAL_CSV}, {TEST_CSV}, {LABEL_MAP_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()

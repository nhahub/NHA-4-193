"""
utils/augmentation.py
Albumentations-based augmentation pipeline used for training-set balancing.
"""

import numpy as np
import albumentations as A


# ── Offline augmentation pipeline (saved images) ─────────────────────────────
_aug_pipeline = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.RandomScale(scale_limit=0.1, p=0.3),
    A.CoarseDropout(max_holes=4, max_height=20, max_width=20, p=0.2),
])


def augment_image(img_array: np.ndarray) -> np.ndarray:
    """Apply the offline augmentation pipeline to a uint8 RGB array."""
    return _aug_pipeline(image=img_array)["image"]


def balance_training_class(
    person_name: str,
    train_paths: list,
    target_count: int,
    aug_fn,
    aug_root: str,
) -> int:
    """
    Generate and save augmented copies for one under-represented class.

    Parameters
    ----------
    person_name  : directory name for the person
    train_paths  : list of existing image paths for this person (training only)
    target_count : desired minimum number of images
    aug_fn       : callable(img_array) → aug_array
    aug_root     : root directory where augmented images are saved

    Returns
    -------
    Number of new images created (0 if already at or above target).
    """
    from pathlib import Path
    from PIL import Image

    current = len(train_paths)
    if current >= target_count:
        return 0

    person_dir = Path(aug_root) / person_name
    person_dir.mkdir(parents=True, exist_ok=True)
    needed = target_count - current

    for i in range(needed):
        src = train_paths[i % len(train_paths)]
        img = np.array(Image.open(src))
        aug = aug_fn(img)
        Image.fromarray(aug).save(str(person_dir / f"aug_{i:04d}.png"))

    return needed

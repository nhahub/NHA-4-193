"""
src/dataset.py
PyTorch Dataset and DataLoader factory for the face recognition pipeline.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image

from config.config import (
    IMG_SIZE_TRAIN,
    NORM_MEAN,
    NORM_STD,
    BATCH_SIZE,
    SEED,
)


class FaceDataset(Dataset):
    """Loads preprocessed face images from a DataFrame with 'path' and 'label' columns."""

    def __init__(self, dataframe, transform=None):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(row["path"]).convert("RGB")
        except Exception:
            # Graceful fallback: grey placeholder if the file is missing
            img = Image.fromarray(
                np.ones((IMG_SIZE_TRAIN[0], IMG_SIZE_TRAIN[1], 3), dtype=np.uint8) * 128
            )
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


# ── Standard transforms ───────────────────────────────────────────────────────

train_transform = transforms.Compose([
    transforms.Resize((120, 120)),
    transforms.RandomCrop(IMG_SIZE_TRAIN),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.10)),
])

eval_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE_TRAIN),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])


def build_dataloaders(df_train, df_val, df_test):
    """
    Build train / val / test DataLoaders with a WeightedRandomSampler
    for the training set to handle class imbalance.

    Parameters
    ----------
    df_train, df_val, df_test : pd.DataFrame
        Must have columns: ['path', 'label']

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    train_dataset = FaceDataset(df_train, transform=train_transform)
    val_dataset   = FaceDataset(df_val,   transform=eval_transform)
    test_dataset  = FaceDataset(df_test,  transform=eval_transform)

    # Weighted sampler so that every class is equally likely per batch
    class_counts   = df_train["label"].value_counts().sort_index().values
    sample_weights = 1.0 / class_counts[df_train["label"].values]
    sampler = WeightedRandomSampler(
        torch.DoubleTensor(sample_weights),
        num_samples=len(train_dataset),
        replacement=True,
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                              shuffle=False,  num_workers=0)

    return train_loader, val_loader, test_loader

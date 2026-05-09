"""
utils/visualization.py
All matplotlib / seaborn plotting helpers.
Each function saves its figure to PLOT_DIR and returns the figure object.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config.config import PLOT_DIR, MIN_IMAGES_PER_PERSON, TARGET_MIN_IMAGES

os.makedirs(PLOT_DIR, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> str:
    path = str(Path(PLOT_DIR) / name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    return path


def plot_identity_distribution(img_counts: pd.Series) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Identity Distribution in LFW Dataset", fontsize=15, fontweight="bold")

    axes[0].hist(img_counts.values, bins=50, color="steelblue", edgecolor="white", alpha=0.85)
    axes[0].set_xlabel("Images per Person")
    axes[0].set_ylabel("Number of People (log)")
    axes[0].set_title("Images per Identity")
    axes[0].axvline(img_counts.mean(), color="red", linestyle="--",
                    label=f"Mean={img_counts.mean():.1f}")
    axes[0].axvline(MIN_IMAGES_PER_PERSON, color="orange", linestyle=":",
                    label=f"Min filter={MIN_IMAGES_PER_PERSON}")
    axes[0].axvline(TARGET_MIN_IMAGES, color="green", linestyle=":",
                    label=f"Balance target={TARGET_MIN_IMAGES}")
    axes[0].legend()
    axes[0].set_yscale("log")

    top20 = img_counts.head(20)
    axes[1].barh(top20.index[::-1], top20.values[::-1], color="coral", edgecolor="white")
    axes[1].set_xlabel("Number of Images")
    axes[1].set_title("Top 20 Most Frequent Identities")
    for i, v in enumerate(top20.values[::-1]):
        axes[1].text(v + 0.5, i, str(v), va="center", fontsize=8)

    plt.tight_layout()
    _save(fig, "identity_distribution.png")
    return fig


def plot_image_quality(df_quality: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("Image Quality Analysis", fontsize=14, fontweight="bold")

    axes[0].scatter(df_quality["width"], df_quality["height"], alpha=0.4, s=10, color="teal")
    axes[0].axvline(224, color="red", linestyle="--", label="224px")
    axes[0].axhline(224, color="red", linestyle="--")
    axes[0].set_xlabel("Width"); axes[0].set_ylabel("Height")
    axes[0].set_title("Resolutions"); axes[0].legend()

    axes[1].hist(df_quality["blur"], bins=50, color="salmon", edgecolor="white")
    axes[1].axvline(100, color="red", linestyle="--", label="Blur threshold=100")
    axes[1].set_xlabel("Laplacian Variance"); axes[1].set_title("Blur Scores"); axes[1].legend()

    axes[2].hist(df_quality["brightness"], bins=50, color="gold", edgecolor="white")
    axes[2].axvline(df_quality["brightness"].mean(), color="red", linestyle="--",
                    label=f'Mean={df_quality["brightness"].mean():.1f}')
    axes[2].set_xlabel("Mean Pixel (0-255)"); axes[2].set_title("Brightness"); axes[2].legend()

    plt.tight_layout()
    _save(fig, "image_quality_analysis.png")
    return fig


def plot_class_imbalance(img_counts: pd.Series) -> plt.Figure:
    bins   = [1, 2, 5, 10, 20, 50, 100, img_counts.max() + 1]
    labels = ["1", "2-4", "5-9", "10-19", "20-49", "50-99", "100+"]
    cat    = pd.cut(img_counts.values, bins=bins, labels=labels, right=False)
    dist   = cat.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(dist.index, dist.values, color="mediumslateblue", edgecolor="white")
    ax.set_xlabel("Images per Person"); ax.set_ylabel("Number of People")
    ax.set_title("Class Imbalance — Images per Person Buckets")
    for bar, val in zip(bars, dist.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                str(val), ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    _save(fig, "class_imbalance.png")
    return fig


def plot_balance_before_after(
    filtered_counts: pd.Series,
    after_counts: pd.Series,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Class Balance: Before vs After Augmentation (Training Set Only)",
                 fontsize=13, fontweight="bold")

    axes[0].hist(filtered_counts.values, bins=40, color="salmon", edgecolor="white")
    axes[0].axvline(TARGET_MIN_IMAGES, color="red", linestyle="--",
                    label=f"Target = {TARGET_MIN_IMAGES}")
    axes[0].set_title("Before Balancing"); axes[0].set_xlabel("Images / Person")
    axes[0].set_ylabel("Count"); axes[0].legend(); axes[0].set_yscale("log")

    axes[1].hist(after_counts.values, bins=40, color="mediumseagreen", edgecolor="white")
    axes[1].axvline(TARGET_MIN_IMAGES, color="red", linestyle="--",
                    label=f"Min = {TARGET_MIN_IMAGES}")
    axes[1].set_title("After Balancing (Train only)"); axes[1].set_xlabel("Images / Person")
    axes[1].set_ylabel("Count"); axes[1].legend(); axes[1].set_yscale("log")

    plt.tight_layout()
    _save(fig, "balance_before_after.png")
    return fig


def plot_training_curves(history: dict, warm_up_epochs: int) -> plt.Figure:
    epochs_done = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle("Training Curves — MobileNetV2 + ArcFace", fontsize=13, fontweight="bold")

    axes[0].plot(epochs_done, history["train_loss"], "b-o", markersize=4, label="Train")
    axes[0].plot(epochs_done, history["val_loss"],   "r-o", markersize=4, label="Val")
    axes[0].axvline(warm_up_epochs, color="gray", linestyle="--", label="Unfreeze")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_done, [a*100 for a in history["train_acc"]], "b-o", markersize=4, label="Train Top-1")
    axes[1].plot(epochs_done, [a*100 for a in history["val_acc"]],   "r-o", markersize=4, label="Val Top-1")
    axes[1].plot(epochs_done, [a*100 for a in history["train_top5"]], "b--s", markersize=3, label="Train Top-5", alpha=0.6)
    axes[1].plot(epochs_done, [a*100 for a in history["val_top5"]],  "r--s", markersize=3, label="Val Top-5",   alpha=0.6)
    axes[1].axvline(warm_up_epochs, color="gray", linestyle="--")
    axes[1].set_title("Accuracy (%)"); axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    axes[2].plot(epochs_done, history["lr"], "g-o", markersize=4)
    axes[2].axvline(warm_up_epochs, color="gray", linestyle="--", label="Unfreeze")
    axes[2].set_title("Learning Rate"); axes[2].set_xlabel("Epoch")
    axes[2].set_yscale("log"); axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    _save(fig, "training_curves_v2.png")
    return fig


def plot_confusion_matrix(
    cm_norm: np.ndarray,
    class_names: list,
    per_class_acc: np.ndarray,
    overall_acc: float,
    label_to_person: dict,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Test Set Performance — Top 10 Identities", fontsize=13, fontweight="bold")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    axes[0].set_title("Normalized Confusion Matrix (Top 10)")
    plt.setp(axes[0].get_xticklabels(), rotation=40, ha="right", fontsize=8)

    cls_acc = per_class_acc.tolist()
    sorted_pairs = sorted(
        zip(cls_acc, [label_to_person.get(c, str(c)) for c in range(len(cls_acc))]),
        reverse=True,
    )[:20]
    accs_sorted, names_sorted = zip(*sorted_pairs)

    axes[1].barh(names_sorted[::-1], [a*100 for a in accs_sorted[::-1]],
                 color="steelblue", edgecolor="white")
    axes[1].axvline(overall_acc*100, color="red", linestyle="--",
                    label=f"Overall={overall_acc*100:.1f}%")
    axes[1].set_xlabel("Accuracy (%)")
    axes[1].set_title("Top-20 Per-Class Accuracy")
    axes[1].legend(); axes[1].grid(alpha=0.3, axis="x")

    plt.tight_layout()
    _save(fig, "confusion_matrix_v2.png")
    return fig


def plot_verification_analysis(ver: dict) -> plt.Figure:
    genuine   = ver["genuine_scores"]
    impostors = ver["impostor_scores"]
    fpr, tpr  = ver["fpr"], ver["tpr"]
    eer       = ver["eer"]
    eer_idx   = ver["eer_idx"]
    eer_thr   = ver["eer_threshold"]
    roc_auc   = ver["roc_auc"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle("Verification Performance (ArcFace Embeddings)", fontsize=13, fontweight="bold")

    axes[0].hist(genuine,   bins=50, alpha=0.7, color="green", label=f"Genuine  n={len(genuine)}")
    axes[0].hist(impostors, bins=50, alpha=0.7, color="red",   label=f"Impostor n={len(impostors)}")
    axes[0].axvline(eer_thr, color="black", linestyle="--", label=f"EER thr={eer_thr:.3f}")
    axes[0].set_xlabel("Cosine Similarity"); axes[0].set_title("Score Distributions"); axes[0].legend()

    axes[1].plot(fpr, tpr, "b-", lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    axes[1].scatter(fpr[eer_idx], tpr[eer_idx], color="red", s=120, zorder=5,
                    label=f"EER={eer*100:.2f}%")
    axes[1].set_xlabel("FAR"); axes[1].set_ylabel("TAR")
    axes[1].set_title("ROC Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fnr_curve = 1 - tpr
    fpr_safe  = np.where(fpr == 0, 1e-6, fpr)
    fnr_safe  = np.where(fnr_curve == 0, 1e-6, fnr_curve)
    axes[2].plot(fpr_safe*100, fnr_safe*100, "purple", lw=2)
    axes[2].scatter(fpr[eer_idx]*100, fnr_curve[eer_idx]*100, color="red", s=120, zorder=5,
                    label=f"EER={eer*100:.2f}%")
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_xlabel("FAR (%)"); axes[2].set_ylabel("FRR (%)")
    axes[2].set_title("DET Curve (log-log)"); axes[2].legend(); axes[2].grid(alpha=0.3, which="both")

    plt.tight_layout()
    _save(fig, "verification_analysis_v2.png")
    return fig


def plot_tsne(emb_2d: np.ndarray, lbl_sub: np.ndarray,
              top10_labels: list, label_to_person: dict) -> plt.Figure:
    palette = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, lbl in enumerate(sorted(top10_labels)):
        idx  = lbl_sub == lbl
        name = label_to_person.get(lbl, str(lbl))[:15]
        ax.scatter(emb_2d[idx, 0], emb_2d[idx, 1],
                   color=palette[i % 10], label=name, s=30, alpha=0.7)
    ax.set_title("t-SNE of Face Embeddings (Top-10 Identities)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, markerscale=1.5)
    ax.axis("off")
    plt.tight_layout()
    _save(fig, "tsne_embeddings.png")
    return fig

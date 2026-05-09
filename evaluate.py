"""
scripts/evaluate.py
Milestone 2 — Full evaluation: identification metrics, verification,
t-SNE, inference benchmark, and the final printed report.

Usage
-----
    python scripts/evaluate.py

Prerequisites
-------------
Run scripts/train.py first (produces MODEL_SAVE_PATH checkpoint).
"""

import sys
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, top_k_accuracy_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import (
    SEED, TEST_CSV, VAL_CSV, TRAIN_CSV, LABEL_MAP_CSV,
    MODEL_SAVE_PATH, BATCH_SIZE, EMBEDDING_DIM, WARM_UP_EPOCHS,
    NUM_EPOCHS, LABEL_SMOOTHING, EARLY_STOP_PATIENCE,
    IMG_SIZE_TRAIN, MAX_TRAIN_SAMPLES,
)
from src.dataset import build_dataloaders
from src.model import build_model
from src.inference import get_predictions, benchmark_inference
from utils.metrics import compute_far_frr, verification_evaluation
from utils.visualization import (
    plot_confusion_matrix, plot_verification_analysis, plot_tsne,
)

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    # ── Load data ──────────────────────────────────────────────────────────────
    df_train = pd.read_csv(TRAIN_CSV)
    df_val   = pd.read_csv(VAL_CSV)
    df_test  = pd.read_csv(TEST_CSV)
    df_lmap  = pd.read_csv(LABEL_MAP_CSV)
    label_to_person = dict(zip(df_lmap["label"], df_lmap["person"]))

    _, _, test_loader = build_dataloaders(df_train, df_val, df_test)
    num_classes = df_train["label"].nunique()

    # ── Load best model ────────────────────────────────────────────────────────
    model = build_model(num_classes=num_classes, device=DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    # ── Predictions ────────────────────────────────────────────────────────────
    y_true, y_pred, y_probs, embeddings = get_predictions(model, test_loader, DEVICE)
    print(f"Test samples     : {len(y_true)}")
    print(f"Embeddings shape : {embeddings.shape}")

    # ── Identification metrics ─────────────────────────────────────────────────
    acc       = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_true, y_pred,    average="weighted", zero_division=0)
    f1        = f1_score(y_true, y_pred,        average="weighted", zero_division=0)
    top5_acc  = top_k_accuracy_score(y_true, y_probs, k=5) if y_probs.shape[1] >= 5 else acc

    cm_full       = confusion_matrix(y_true, y_pred)
    per_class_acc = cm_full.diagonal() / cm_full.sum(axis=1)
    FAR, FRR      = compute_far_frr(y_true, y_pred)

    # ── Confusion matrix plot ──────────────────────────────────────────────────
    top_classes = pd.Series(y_true).value_counts().head(10).index.tolist()
    mask        = np.isin(y_true, top_classes)
    class_names = [label_to_person.get(c, str(c))[:12] for c in sorted(top_classes)]
    cm_top      = confusion_matrix(y_true[mask], y_pred[mask], labels=sorted(top_classes))
    cm_norm     = cm_top.astype("float") / cm_top.sum(axis=1, keepdims=True)
    plot_confusion_matrix(cm_norm, class_names, per_class_acc, acc, label_to_person)

    # ── Verification (cosine) ─────────────────────────────────────────────────
    ver = verification_evaluation(embeddings, y_true)
    plot_verification_analysis(ver)
    eer     = ver["eer"]
    roc_auc = ver["roc_auc"]
    genuine   = ver["genuine_scores"]
    impostors = ver["impostor_scores"]

    print(f"\nVerification AUC    : {roc_auc:.4f}")
    print(f"EER                 : {eer*100:.2f}%  (threshold={ver['eer_threshold']:.4f})")

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    top10_labels = pd.Series(y_true).value_counts().head(10).index.tolist()
    mask_tsne    = np.isin(y_true, top10_labels)
    emb_sub      = embeddings[mask_tsne]
    lbl_sub      = y_true[mask_tsne]
    print(f"\nRunning t-SNE on {len(emb_sub)} embeddings (top-10 identities)...")
    n_pca   = min(50, emb_sub.shape[1], emb_sub.shape[0] - 1)
    pca     = PCA(n_components=n_pca, random_state=SEED)
    emb_pca = pca.fit_transform(emb_sub)
    tsne    = TSNE(n_components=2, perplexity=min(30, len(emb_sub) - 1),
                   random_state=SEED, n_iter=500)
    emb_2d  = tsne.fit_transform(emb_pca)
    plot_tsne(emb_2d, lbl_sub, top10_labels, label_to_person)

    # ── Inference benchmark ───────────────────────────────────────────────────
    bench = benchmark_inference(model, DEVICE)
    print(f"\nLatency  : {bench['mean_ms']:.1f} ms  (p95={bench['p95_ms']:.1f} ms)")
    print(f"FPS      : {bench['fps']:.1f}  |  Batch FPS (bs={BATCH_SIZE}): {bench['batch_fps']:.1f}")

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("         MILESTONE 2 — MODEL EVALUATION REPORT")
    print("=" * 68)

    print("\n1. MODEL ARCHITECTURE")
    print("   Backbone       : MobileNetV2 (ImageNet pretrained)")
    print("   Head           : FC(1280→512) + BN + PReLU + Dropout(0.4)")
    print("   Classifier     : ArcFace cosine (margin=0.35, scale=32)")
    print(f"   Embedding dim  : {EMBEDDING_DIM}")
    print(f"   Total params   : {total_params:,}  (~{total_params/1e6:.1f}M)")
    print(f"   Input size     : {IMG_SIZE_TRAIN}")
    print(f"   Num classes    : {num_classes}")

    print("\n2. IDENTIFICATION METRICS (Test Set)")
    print(f"   Top-1 Accuracy : {acc*100:.2f}%")
    print(f"   Top-5 Accuracy : {top5_acc*100:.2f}%")
    print(f"   Precision (w)  : {precision*100:.2f}%")
    print(f"   Recall    (w)  : {recall*100:.2f}%")
    print(f"   F1-Score  (w)  : {f1*100:.2f}%")

    print("\n3. SECURITY METRICS")
    print(f"   FAR            : {FAR*100:.4f}%")
    print(f"   FRR            : {FRR*100:.4f}%")

    print("\n4. VERIFICATION METRICS (Cosine Similarity)")
    print(f"   AUC-ROC        : {roc_auc:.4f}")
    print(f"   EER            : {eer*100:.2f}%  (threshold={ver['eer_threshold']:.4f})")
    print(f"   Score sep.     : {np.mean(genuine)-np.mean(impostors):.4f}")

    print("\n5. INFERENCE SPEED")
    print(f"   Latency        : {bench['mean_ms']:.1f} ms / image  (p95={bench['p95_ms']:.1f} ms)")
    print(f"   Throughput     : {bench['fps']:.1f} FPS  (batch: {bench['batch_fps']:.1f} FPS)")

    print("\n" + "=" * 68)
    print("   MILESTONE 2 COMPLETE — Model ready for deployment!")
    print("=" * 68)


if __name__ == "__main__":
    main()

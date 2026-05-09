"""
utils/metrics.py
Evaluation helpers: FAR/FRR computation, verification (cosine-based) evaluation.
"""

import numpy as np
from collections import defaultdict
from sklearn.metrics import roc_curve, auc
from sklearn.metrics.pairwise import cosine_similarity

from config.config import SEED, N_VERIFICATION_PAIRS


def compute_far_frr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    """
    Compute macro-averaged False Acceptance Rate and False Rejection Rate
    from a multi-class confusion matrix.

    Returns
    -------
    (FAR, FRR)
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    FP = cm.sum(axis=0) - np.diag(cm)
    FN = cm.sum(axis=1) - np.diag(cm)
    TP = np.diag(cm)
    TN = cm.sum() - (FP + FN + TP)
    FAR = np.mean(FP / (FP + TN + 1e-9))
    FRR = np.mean(FN / (FN + TP + 1e-9))
    return FAR, FRR


def verification_evaluation(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_pairs: int = N_VERIFICATION_PAIRS,
) -> dict:
    """
    Sample genuine and impostor pairs, compute cosine similarity scores,
    and return ROC / EER statistics.

    Returns a dict with keys:
        genuine_scores, impostor_scores,
        fpr, tpr, thresholds, roc_auc,
        eer, eer_threshold, eer_idx
    """
    rng = np.random.RandomState(SEED)
    label_to_idxs = defaultdict(list)
    for i, lbl in enumerate(labels):
        label_to_idxs[lbl].append(i)
    unique_labels = [l for l in label_to_idxs if len(label_to_idxs[l]) >= 2]

    genuine_scores, impostor_scores = [], []

    for _ in range(n_pairs):
        # Genuine pair (same identity)
        if unique_labels:
            lbl  = rng.choice(unique_labels)
            i, j = rng.choice(label_to_idxs[lbl], size=2, replace=False)
            genuine_scores.append(
                cosine_similarity(embeddings[[i]], embeddings[[j]])[0, 0]
            )

        # Impostor pair (different identities)
        lbl_a, lbl_b = rng.choice(list(label_to_idxs.keys()), size=2, replace=False)
        ia = rng.choice(label_to_idxs[lbl_a])
        ib = rng.choice(label_to_idxs[lbl_b])
        impostor_scores.append(
            cosine_similarity(embeddings[[ia]], embeddings[[ib]])[0, 0]
        )

    scores = genuine_scores + impostor_scores
    gt     = [1] * len(genuine_scores) + [0] * len(impostor_scores)

    fpr, tpr, thresholds = roc_curve(gt, scores)
    roc_auc  = auc(fpr, tpr)
    fnr      = 1 - tpr
    eer_idx  = np.nanargmin(np.abs(fpr - fnr))
    eer      = (fpr[eer_idx] + fnr[eer_idx]) / 2
    eer_thr  = thresholds[eer_idx]

    return {
        "genuine_scores":  genuine_scores,
        "impostor_scores": impostor_scores,
        "fpr":             fpr,
        "tpr":             tpr,
        "thresholds":      thresholds,
        "roc_auc":         roc_auc,
        "eer":             eer,
        "eer_threshold":   eer_thr,
        "eer_idx":         eer_idx,
    }

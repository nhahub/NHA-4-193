"""
src/inference.py
Inference helpers: batch prediction, embedding extraction, speed benchmarking.
"""

import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config.config import (
    IMG_SIZE_TRAIN,
    BATCH_SIZE,
    BENCHMARK_WARMUP_RUNS,
    BENCHMARK_RUNS,
    BENCHMARK_BATCH_RUNS,
)


@torch.no_grad()
def get_predictions(model, loader, device):
    """
    Run the model over a DataLoader and collect labels, predictions,
    softmax probabilities, and L2-normalised embeddings.

    Returns
    -------
    (y_true, y_pred, y_probs, embeddings)  — all as numpy arrays
    """
    model.eval()
    all_labels, all_preds, all_probs, all_embeddings = [], [], [], []

    for imgs, labels in tqdm(loader, desc="Evaluating"):
        imgs            = imgs.to(device)
        logits, embeds  = model(imgs)
        probs           = F.softmax(logits, dim=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_embeddings.append(embeds.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.vstack(all_probs),
        np.vstack(all_embeddings),
    )


def benchmark_inference(model, device):
    """
    Measure single-image latency and batch throughput.

    Returns a dict with keys:
        mean_ms, p95_ms, fps, batch_fps
    """
    model.eval()
    dummy_single = torch.randn(1, 3, IMG_SIZE_TRAIN[0], IMG_SIZE_TRAIN[1]).to(device)
    dummy_batch  = torch.randn(BATCH_SIZE, 3, IMG_SIZE_TRAIN[0], IMG_SIZE_TRAIN[1]).to(device)

    # Warm-up
    with torch.no_grad():
        for _ in range(BENCHMARK_WARMUP_RUNS):
            model(dummy_single)

    # Single-image latency
    times = []
    with torch.no_grad():
        for _ in range(BENCHMARK_RUNS):
            t0 = time.perf_counter()
            model(dummy_single)
            times.append(time.perf_counter() - t0)

    mean_ms = np.mean(times) * 1000
    p95_ms  = np.percentile(times, 95) * 1000
    fps     = 1.0 / np.mean(times)

    # Batch throughput
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(BENCHMARK_BATCH_RUNS):
            model(dummy_batch)
        batch_fps = (BENCHMARK_BATCH_RUNS * BATCH_SIZE) / (time.perf_counter() - t0)

    return {
        "mean_ms":  mean_ms,
        "p95_ms":   p95_ms,
        "fps":      fps,
        "batch_fps": batch_fps,
    }

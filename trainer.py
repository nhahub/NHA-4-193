"""
src/trainer.py
Training loop, evaluation loop, and a high-level `train` entry point.
"""

import time
import torch
import torch.nn as nn
from tqdm import tqdm

from config.config import (
    LR_HEAD, LR_FINETUNE, WEIGHT_DECAY, LABEL_SMOOTHING,
    WARM_UP_EPOCHS, NUM_EPOCHS, EARLY_STOP_PATIENCE, MODEL_SAVE_PATH,
)
from src.model import freeze_backbone, unfreeze_backbone


# ── Low-level loops ───────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    """Run one training epoch. Returns (loss, top1_acc, top5_acc)."""
    model.train()
    total_loss = correct = top5_correct = total = 0

    for imgs, labels in tqdm(loader, leave=False, desc="  Train"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits, _ = model(imgs, labels)          # pass labels for ArcFace margin
        loss      = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()

        if logits.size(1) >= 5:
            top5_preds    = logits.topk(5, dim=1).indices
            top5_correct += (top5_preds == labels.unsqueeze(1)).any(dim=1).sum().item()
        else:
            top5_correct += correct

        total += imgs.size(0)

    return total_loss / total, correct / total, top5_correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Run one evaluation pass. Returns (loss, top1_acc, top5_acc)."""
    model.eval()
    total_loss = correct = top5_correct = total = 0

    for imgs, labels in tqdm(loader, leave=False, desc="  Val  "):
        imgs, labels = imgs.to(device), labels.to(device)
        logits, _    = model(imgs)               # inference: no margin
        loss         = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()

        if logits.size(1) >= 5:
            top5_preds    = logits.topk(5, dim=1).indices
            top5_correct += (top5_preds == labels.unsqueeze(1)).any(dim=1).sum().item()
        else:
            top5_correct += correct

        total += imgs.size(0)

    return total_loss / total, correct / total, top5_correct / total


# ── High-level trainer ────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, device):
    """
    Two-phase training:
      Phase 1 (warm-up)  : backbone frozen, head + classifier only, OneCycleLR.
      Phase 2 (fine-tune): full model, AdamW + CosineAnnealing.

    Returns history dict and best validation accuracy.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR_HEAD,
        steps_per_epoch=len(train_loader),
        epochs=WARM_UP_EPOCHS,
        pct_start=0.3,
    )

    history = {
        "train_loss": [], "val_loss":   [],
        "train_acc":  [], "val_acc":    [],
        "train_top5": [], "val_top5":   [],
        "lr":         [],
    }
    best_val_acc = 0.0
    patience_ctr = 0

    print("=" * 70)
    print("  TRAINING — MobileNetV2 + ArcFace @ 112×112")
    print(f"  Phase 1: Epoch 1–{WARM_UP_EPOCHS}  → head-only (backbone frozen)")
    print(f"  Phase 2: Epoch {WARM_UP_EPOCHS+1}–{NUM_EPOCHS} → full fine-tune")
    print("=" * 70)

    for epoch in range(1, NUM_EPOCHS + 1):

        # Phase switch
        if epoch == WARM_UP_EPOCHS + 1:
            unfreeze_backbone(model)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=NUM_EPOCHS - WARM_UP_EPOCHS, eta_min=1e-6
            )
            step_scheduler = None
        else:
            step_scheduler = scheduler if epoch <= WARM_UP_EPOCHS else None

        t0 = time.time()
        tr_loss, tr_acc, tr_top5 = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scheduler=step_scheduler,
        )
        vl_loss, vl_acc, vl_top5 = evaluate(model, val_loader, criterion, device)

        if epoch > WARM_UP_EPOCHS:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["train_top5"].append(tr_top5)
        history["val_top5"].append(vl_top5)
        history["lr"].append(current_lr)

        phase   = "HEAD " if epoch <= WARM_UP_EPOCHS else "FT   "
        elapsed = time.time() - t0
        print(
            f"Ep {epoch:02d}/{NUM_EPOCHS} [{phase}] "
            f"loss={tr_loss:.4f}/{vl_loss:.4f}  "
            f"top1={tr_acc*100:.1f}%/{vl_acc*100:.1f}%  "
            f"top5={tr_top5*100:.1f}%/{vl_top5*100:.1f}%  "
            f"lr={current_lr:.6f}  {elapsed:.0f}s"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  ✅ Best model saved  (val_acc={best_val_acc*100:.2f}%)")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= EARLY_STOP_PATIENCE:
                print(f"  ⏹️  Early stopping triggered at epoch {epoch}")
                break

    print("\n" + "=" * 70)
    print(f"  TRAINING DONE — Best Val Accuracy: {best_val_acc*100:.2f}%")
    print("=" * 70)
    return history, best_val_acc

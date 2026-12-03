"""
metrics.py - prediction + metrics shared by train.py and evaluate.py
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from data import CLASS_NAMES, NUM_CLASSES


@torch.no_grad()
def predict(model, loader, device, use_amp: bool = False, criterion=None, limit_batches: int | None = None):
    """Runs the model over a loader. Returns (probabilities (N, 4), true labels (N,), mean loss or None)."""
    model.eval()
    probs, labels, loss_sum, n = [], [], 0.0, 0
    for b, (x, y) in enumerate(loader):
        if limit_batches and b >= limit_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
    loss = loss_sum / max(n, 1) if criterion is not None else None
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), loss


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """accuracy, macro-F1, per-class precision / recall / F1 and the confusion matrix."""
    labels = list(range(NUM_CLASSES))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred, labels=labels),
    }
    for c, name in enumerate(CLASS_NAMES):
        out[f"precision_{name}"] = float(prec[c])
        out[f"recall_{name}"] = float(rec[c])
        out[f"f1_{name}"] = float(f1[c])
        out[f"support_{name}"] = int(support[c])
    return out

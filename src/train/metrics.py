"""
Evaluation metrics, by hand (no sklearn).

- accuracy: fraction predicted correctly.
- confusion matrix: C[true, predicted] = count. Off-diagonal cells show which
  signs get mixed up with which.
- macro-F1: compute F1 for each class, then average them EQUALLY. Unlike
  accuracy, a class with few test clips counts as much as a big one, so a
  model can't look good by only getting the common signs right.
    precision = TP / (TP + FP)   of clips predicted as X, how many were X
    recall    = TP / (TP + FN)   of real X clips, how many were found
    F1        = 2 * P * R / (P + R)
"""

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_f1(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(2 * precision * recall, precision + recall,
                     out=np.zeros_like(tp), where=(precision + recall) > 0)


def summarize(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    f1 = per_class_f1(cm)
    present = cm.sum(axis=1) > 0  # only average over classes that appear in this split
    return {
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class_f1": f1.tolist(),
        "confusion_matrix": cm.tolist(),
        "n": int(cm.sum()),
    }

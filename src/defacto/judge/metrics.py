"""Classification metrics for a judge treated as a classifier against gold labels.

Precision, recall, and F1 make the judge's reliability concrete per category,
which matters more than a single accuracy number when categories are imbalanced.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._validate import same_length
from .agreement import _label_index, _sorted_labels


def confusion_matrix(
    gold: Sequence,
    judge: Sequence,
    labels: Sequence | None = None,
) -> tuple[np.ndarray, list]:
    """Build a confusion matrix (rows are gold, columns are judge predictions).

    Abstentions (``None`` in ``judge``) are excluded. Returns the matrix and the
    ordered label list.
    """
    gold = list(gold)
    judge = list(judge)
    same_length(gold=gold, judge=judge)
    pairs = [(g, j) for g, j in zip(gold, judge, strict=False) if g is not None and j is not None]
    values = [p[0] for p in pairs] + [p[1] for p in pairs]
    labels = _sorted_labels(values) if labels is None else list(labels)
    idx = _label_index(labels, values)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for g, j in pairs:
        cm[idx[g], idx[j]] += 1
    return cm, labels


def classification_report(
    gold: Sequence,
    judge: Sequence,
    labels: Sequence | None = None,
) -> dict:
    """Per-label precision, recall, F1, and support, plus aggregates.

    Zero-division cases return 0.0 for that metric. Abstentions are excluded
    from all counts.
    """
    cm, labels = confusion_matrix(gold, judge, labels=labels)
    n = int(cm.sum())
    if n == 0:
        return {
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "labels": {},
            "n": 0,
        }

    row = cm.sum(axis=1)  # gold counts (support)
    col = cm.sum(axis=0)  # predicted counts
    diag = np.diag(cm).astype(float)

    per_label = {}
    f1s = []
    weighted = 0.0
    for i, lab in enumerate(labels):
        tp = diag[i]
        fp = float(col[i] - tp)
        fn = float(row[i] - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = int(row[i])
        per_label[str(lab)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }
        f1s.append(f1)
        weighted += f1 * support

    accuracy = float(diag.sum() / n)
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = weighted / n if n else 0.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": per_label,
        "n": n,
    }

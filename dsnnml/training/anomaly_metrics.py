"""One binary window-metric implementation for ordinary and paired evaluation."""

import math
from numbers import Real


def binary_anomaly_report(scores, labels, threshold):
    """O(N log N) tied-rank AUC plus explicit confusion counts; requires both classes."""
    import numpy as np

    scores, labels = np.asarray(scores), np.asarray(labels)
    if (scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape or not len(scores)
            or not np.issubdtype(scores.dtype, np.number) or np.iscomplexobj(scores)
            or not np.isfinite(scores).all() or np.any(scores < 0)
            or not np.issubdtype(labels.dtype, np.integer)
            or not np.isin(labels, [0, 1]).all() or set(np.unique(labels)) != {0, 1}):
        raise ValueError("anomaly metrics require finite nonnegative scores and both binary label classes")
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("anomaly threshold must be finite and nonnegative")
    positive = labels == 1
    detected = scores > threshold
    tp = int(np.count_nonzero(detected & positive))
    fp = int(np.count_nonzero(detected & ~positive))
    n_positive = int(np.count_nonzero(positive))
    n_negative = len(labels) - n_positive
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_positive
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    _, starts, counts = np.unique(ordered, return_index=True, return_counts=True)
    ranks = np.repeat(starts + (counts + 1) / 2.0, counts)
    positive_rank_sum = float(ranks[positive[order]].sum())
    auc = (positive_rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)
    return {
        "metrics": {
            "roc_auc": auc,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "precision": precision,
            "recall": recall,
            "false_positive_rate": fp / n_negative,
        },
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                             "true_negative": n_negative - fp, "false_negative": n_positive - tp},
    }

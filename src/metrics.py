"""Scores, matching CBT-Bench: sklearn f1_score(average="weighted") on multi-hot rows."""
import numpy as np
from sklearn.metrics import f1_score


def weighted_f1(y_true, y_pred):
    return 100 * f1_score(y_true, y_pred, average="weighted", zero_division=0)


def macro_f1(y_true, y_pred):
    return 100 * f1_score(y_true, y_pred, average="macro", zero_division=0)


def bootstrap_ci(y_true, y_pred, metric=weighted_f1, n=2000, seed=0):
    """95% confidence interval by resampling test items with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(metric(y_true[idx], y_pred[idx]))
    return np.percentile(scores, [2.5, 97.5])


def reliability(p, y, bins=10):
    """Per equal-width P(yes) bin: (mean P(yes), share actually yes, count). Empty bins dropped."""
    p, y = np.asarray(p, float).ravel(), np.asarray(y, float).ravel()
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [(p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def ece(p, y, bins=10):
    """Expected calibration error over yes/no decisions: count-weighted |P(yes) - share yes| per bin."""
    rows = reliability(p, y, bins)
    n = sum(c for _, _, c in rows)
    return sum(c * abs(conf - freq) for conf, freq, c in rows) / n


def paired_bootstrap(y_true, pred_a, pred_b, metric=weighted_f1, n=10000, seed=0):
    """metric(a) - metric(b) on the same resampled items: (diff, 95% CI low, high, two-sided p)."""
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return metric(y_true, pred_a) - metric(y_true, pred_b), lo, hi, p

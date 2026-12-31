"""Saliency metrics for UEyes evaluation.

Kept in this repository so the saliency repo stays self-contained (the sibling
``benchmark/`` checkout is not shipped with it).  The definitions mirror
``benchmark/metrics.py`` exactly, including its KLD convention (eps=1e-9 added
to the prediction denominator only); ``tests/test_metrics_ui.py`` pins equality
against that module on fixed inputs when the sibling repository is present.
"""

from __future__ import annotations

import numpy as np

KLD_EPS = 1e-9


def as_unit(image: np.ndarray) -> np.ndarray:
    """8-bit image -> float64 in [0, 1]."""
    return image.astype(np.float64) / 255.0


def cc(pred: np.ndarray, gt: np.ndarray) -> float:
    """Pearson correlation between the prediction and the density map."""
    p = pred - pred.mean()
    g = gt - gt.mean()
    denom = np.sqrt((p * p).sum() * (g * g).sum())
    if denom == 0.0:
        return float("nan")
    return float((p * g).sum() / denom)


def sim(pred: np.ndarray, gt: np.ndarray) -> float:
    """Sum of the per-pixel minimum of the two maps, each normalised to sum 1."""
    p = pred / pred.sum()
    g = gt / gt.sum()
    return float(np.minimum(p, g).sum())


def auc_values(pos_values: np.ndarray, neg_values: np.ndarray) -> float:
    """AUC of the prediction as a score, positives vs negatives, ties at 0.5."""
    if pos_values.size == 0 or neg_values.size == 0:
        return float("nan")
    levels = int(max(pos_values.max(), neg_values.max())) + 1
    pos_hist = np.bincount(pos_values, minlength=levels).astype(np.float64)
    neg_hist = np.bincount(neg_values, minlength=levels).astype(np.float64)
    strictly_below = np.cumsum(neg_hist) - neg_hist
    u = float((pos_hist * (strictly_below + 0.5 * neg_hist)).sum())
    return u / (pos_hist.sum() * neg_hist.sum())


def auc_judd(pred_u8: np.ndarray, fix: np.ndarray) -> float:
    """AUC-Judd: positives are the fixation pixels, negatives every other pixel."""
    return auc_values(pred_u8[fix], pred_u8[~fix])


def nss(pred: np.ndarray, fix: np.ndarray) -> float:
    """Normalised scanpath saliency: z-scored prediction averaged at fixations."""
    std = pred.std()
    if std == 0.0:
        return 0.0
    z = (pred - pred.mean()) / std
    return float(z[fix].mean())


def kld(pred: np.ndarray, gt: np.ndarray) -> float:
    """KL divergence of the density map from the prediction (lower is better)."""
    p = pred / pred.sum()
    g = gt / gt.sum()
    positive = g > 0
    return float(np.sum(g[positive] * np.log(g[positive] / (p[positive] + KLD_EPS))))

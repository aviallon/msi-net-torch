"""Torch losses and validation metrics for MSI-Net fine-tuning.

The KLD follows the SALICON reference loss.py (Kroner): per-image sum
normalisation of both maps, with eps=1e-7 in every division and in the
logarithm.  CC is the validation metric, averaged per image.
"""

from __future__ import annotations

import torch

KLD_EPS = 1e-7


def kld_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = KLD_EPS) -> torch.Tensor:
    """Mean per-image KL divergence of ``gt`` from ``pred``.

    Both maps are normalised to sum to 1 per image (eps added to the sum), then
    ``gt * log(eps + gt / (eps + pred))`` is summed over the spatial dimensions
    and averaged over the batch.  Tensor shapes are (N, 1, H, W) or (N, H, W).
    """
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs gt {tuple(gt.shape)}")
    dims = tuple(range(1, pred.ndim))
    p = pred.float()
    g = gt.float()
    g = g / (g.sum(dim=dims, keepdim=True) + eps)
    p = p / (p.sum(dim=dims, keepdim=True) + eps)
    return (g * torch.log(eps + g / (eps + p))).sum(dim=dims).mean()


def cc_per_image(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between pred and gt, one value per image.

    Returns NaN for an image where either map is constant (zero variance), the
    same convention as benchmark/metrics.py::cc.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs gt {tuple(gt.shape)}")
    p = pred.flatten(1).double()
    g = gt.flatten(1).double()
    p = p - p.mean(dim=1, keepdim=True)
    g = g - g.mean(dim=1, keepdim=True)
    denom = torch.sqrt((p * p).sum(dim=1) * (g * g).sum(dim=1))
    num = (p * g).sum(dim=1)
    return torch.where(denom > 0, num / denom, torch.full_like(denom, float("nan")))


def cc_mean(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Mean CC over images, ignoring images with a constant map (NaN).

    Returns NaN when every image is invalid: a fully degenerate prediction must
    never masquerade as a valid 0.0 validation score.
    """
    values = cc_per_image(pred, gt)
    valid = torch.isfinite(values)
    if not bool(valid.any()):
        return torch.full((), float("nan"), dtype=values.dtype, device=values.device)
    return values[valid].mean()

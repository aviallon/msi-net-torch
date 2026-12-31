import math

import numpy as np
import torch

from losses_torch import KLD_EPS, cc_mean, cc_per_image, kld_loss


def _numpy_kld(pred: torch.Tensor, gt: torch.Tensor, eps: float = KLD_EPS) -> float:
    p = pred.double().numpy()
    g = gt.double().numpy()
    g = g / (g.sum(axis=(1, 2, 3), keepdims=True) + eps)
    p = p / (p.sum(axis=(1, 2, 3), keepdims=True) + eps)
    per_image = (g * np.log(eps + g / (eps + p))).sum(axis=(1, 2, 3))
    return float(per_image.mean())


def test_kld_zero_for_identical_maps() -> None:
    torch.manual_seed(0)
    gt = torch.rand(4, 1, 24, 32)
    gt = gt / gt.sum(dim=(1, 2, 3), keepdim=True)
    loss = kld_loss(gt, gt)
    assert float(loss) < 1e-3, f"KLD(p, p) = {float(loss)} should be ~0"


def test_kld_matches_numpy_reference() -> None:
    torch.manual_seed(1)
    gt = torch.softmax(torch.randn(3, 1, 16, 16).flatten(1), dim=1).view(3, 1, 16, 16)
    pred = torch.softmax(torch.randn(3, 1, 16, 16).flatten(1), dim=1).view(3, 1, 16, 16)
    got = float(kld_loss(pred, gt))
    expected = _numpy_kld(pred, gt)
    assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6), f"{got} vs {expected}"


def test_kld_prefers_the_matching_map() -> None:
    torch.manual_seed(2)
    gt = torch.zeros(1, 1, 20, 20)
    gt[0, 0, 2:6, 3:9] = 1.0
    uniform = torch.ones_like(gt) / gt.numel()
    assert float(kld_loss(gt, gt)) < float(kld_loss(uniform, gt))


def test_kld_rejects_shape_mismatch() -> None:
    try:
        kld_loss(torch.zeros(2, 1, 8, 8), torch.zeros(2, 1, 8, 9))
    except ValueError:
        return
    raise AssertionError("kld_loss accepted mismatched shapes")


def test_cc_per_image_and_mean() -> None:
    gt = torch.rand(3, 1, 8, 8)
    assert torch.allclose(cc_per_image(gt, gt), torch.ones(3, dtype=torch.float64))
    assert torch.allclose(cc_per_image(gt, -gt), -torch.ones(3, dtype=torch.float64))
    constant = torch.full_like(gt, 0.5)
    assert torch.isnan(cc_per_image(constant, gt)).all()
    assert torch.isnan(cc_per_image(gt, constant)).all()
    mixed_pred = torch.cat([gt[:2], constant[:1]])
    assert torch.allclose(cc_mean(mixed_pred, gt), torch.tensor(1.0, dtype=torch.float64))
    assert float(cc_mean(constant, gt)) == 0.0

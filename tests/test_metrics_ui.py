import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import metrics_ui


def _benchmark_metrics() -> ModuleType | None:
    here = Path(__file__).resolve().parent
    for base in [here.parent, here.parent.parent, here.parent.parent.parent]:
        candidate = base / "benchmark" / "metrics.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("benchmark_metrics_under_test", candidate)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    return None


def _fixed_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    gt = rng.random((60, 80))
    gt[:10, :10] = 0.0
    pred = rng.random((60, 80))
    fix = np.zeros((60, 80), dtype=bool)
    fix[15:25, 30:40] = True
    pred_u8 = np.round(pred * 255).astype(np.uint8)
    return {"gt": gt, "pred": pred, "fix": fix, "pred_u8": pred_u8}


def test_metrics_self_consistency() -> None:
    values = _fixed_inputs()
    gt, fix, pred_u8 = values["gt"], values["fix"], values["pred_u8"]
    assert abs(metrics_ui.cc(gt, gt) - 1.0) < 1e-12
    assert abs(metrics_ui.sim(gt, gt) - 1.0) < 1e-12
    assert abs(metrics_ui.kld(gt, gt)) < 1e-4
    assert metrics_ui.nss(np.full_like(gt, 0.5), fix) == 0.0
    assert 0.0 <= metrics_ui.auc_judd(pred_u8, fix) <= 1.0


def test_metrics_match_benchmark_on_fixed_inputs() -> None:
    benchmark = _benchmark_metrics()
    if benchmark is None:
        pytest.skip("sibling benchmark/metrics.py not present")
    values = _fixed_inputs()
    gt, pred, fix, pred_u8 = values["gt"], values["pred"], values["fix"], values["pred_u8"]
    assert metrics_ui.cc(pred, gt) == pytest.approx(benchmark.cc(pred, gt), abs=0.0)
    assert metrics_ui.sim(pred, gt) == pytest.approx(benchmark.sim(pred, gt), abs=0.0)
    assert metrics_ui.kld(pred, gt) == pytest.approx(benchmark.kld(pred, gt), abs=0.0)
    assert metrics_ui.nss(pred, fix) == pytest.approx(benchmark.nss(pred, fix), abs=0.0)
    assert metrics_ui.auc_judd(pred_u8, fix) == pytest.approx(benchmark.auc_judd(pred_u8, fix), abs=0.0)

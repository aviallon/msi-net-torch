from pathlib import Path

import numpy as np
import torch

import eval_ui
from data_ui import TARGET_SIZE
from msinet_torch import MSINet


def _make_small_tree(root: Path) -> Path:
    from PIL import Image

    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name;Category;Block;Train/Test"]
    for index in range(2):
        name = f"ui_{index}"
        height, width = 100, 160
        image = np.full((height, width, 3), 30 + index * 50, dtype=np.uint8)
        Image.fromarray(image).save(images_dir / f"{name}.png")
        heat = np.zeros((height, width), dtype=np.uint8)
        heat[10:40, 30:80] = 255
        Image.fromarray(heat, mode="L").save(heat_dir / f"{name}.png")
        fix = np.zeros((height, width), dtype=np.uint8)
        fix[20:25, 40:45] = 255
        Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
        split = "Train" if index == 0 else "Test"
        rows.append(f"{name}.png;web;0;{split}")
    (dataset_dir / "image_types.csv").write_text("\r\n".join(rows) + "\r\n", encoding="utf-8-sig")
    return root


def test_postprocess_native_returns_native_uint8() -> None:
    pred = np.linspace(0.0, 1.0, 240 * 320, dtype=np.float32).reshape(240, 320)
    out = eval_ui.postprocess_native(pred, (100, 160))
    assert out.shape == (100, 160)
    assert out.dtype == np.uint8


def test_evaluate_reports_both_conventions(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = tmp_path / "init.pth"
    payload = {"state_dict": MSINet().state_dict(), "meta": {"dataset": "salicon", "dims": list(TARGET_SIZE)}}
    torch.save(payload, weights)
    result = eval_ui.evaluate(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=torch.device("cpu"),
        limit=1,
    )
    assert result["n_images"] == 1
    conventions = result["conventions"]
    assert isinstance(conventions, dict)
    for name in ("native", "model_grid"):
        summary = conventions[name]
        for key in ("cc", "sim", "auc", "nss", "kld"):
            assert np.isfinite(summary[key]["mean"]), f"{name}.{key} not finite"

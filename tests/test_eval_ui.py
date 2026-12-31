from pathlib import Path

import numpy as np
import pytest
import torch

import eval_ui
from data_ui import TARGET_SIZE, load_samples, stratified_split
from msinet_torch import MSINet


def _make_small_tree(root: Path, per_category: int = 2) -> Path:
    from PIL import Image

    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name;Category;Block;Train/Test"]
    for category in ("web", "poster"):
        for index in range(per_category):
            name = f"ui_{category}_{index}"
            height, width = 100, 160
            image = np.full((height, width, 3), (30 + index * 50) % 256, dtype=np.uint8)
            Image.fromarray(image).save(images_dir / f"{name}.png")
            heat = np.zeros((height, width), dtype=np.uint8)
            heat[10:40, 30:80] = 255
            Image.fromarray(heat, mode="L").save(heat_dir / f"{name}.png")
            fix = np.zeros((height, width), dtype=np.uint8)
            fix[20:25, 40:45] = 255
            Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
            split = "Test" if index == per_category - 1 else "Train"
            rows.append(f"{name}.png;{category};0;{split}")
    (dataset_dir / "image_types.csv").write_text("\r\n".join(rows) + "\r\n", encoding="utf-8-sig")
    return root


def _save_weights(tmp_path: Path, meta: dict[str, object] | None = None) -> Path:
    weights = tmp_path / "init.pth"
    payload = {
        "state_dict": MSINet().state_dict(),
        "meta": meta or {"dataset": "salicon", "dims": list(TARGET_SIZE)},
    }
    torch.save(payload, weights)
    return weights


def test_postprocess_native_returns_native_uint8() -> None:
    pred = np.linspace(0.0, 1.0, 240 * 320, dtype=np.float32).reshape(240, 320)
    out = eval_ui.postprocess_native(pred, (100, 160))
    assert out.shape == (100, 160)
    assert out.dtype == np.uint8


def test_evaluate_reports_both_conventions(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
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
            assert summary[key]["n_invalid"] == 0


def test_summarize_counts_nonfinite_and_does_not_propagate_nan() -> None:
    base = {"cc": 0.5, "sim": 0.4, "auc": 0.8, "nss": 1.2, "kld": 1.0}
    rows: list[dict[str, object]] = [
        {"name": "a", "category": "web", "model_grid": dict(base)},
        {"name": "b", "category": "web", "model_grid": {**base, "cc": float("nan")}},
    ]
    summary = eval_ui.summarize_convention(rows, "model_grid", strict=False)
    assert summary["cc"]["n_invalid"] == 1  # type: ignore[index]
    assert summary["cc"]["mean"] == pytest.approx(0.5)  # type: ignore[index]
    by_category = summary["by_category"]
    assert isinstance(by_category, dict)
    assert by_category["web"]["cc"] == pytest.approx(0.5)
    assert summary["by_category_invalid"]["web"]["cc"] == 1  # type: ignore[index]
    with pytest.raises(ValueError, match="non-finite per-image metrics"):
        eval_ui.summarize_convention(rows, "model_grid", strict=True)

    all_bad: list[dict[str, object]] = [
        {"name": "a", "category": "web", "model_grid": {**base, "cc": float("nan")}},
    ]
    summary_all = eval_ui.summarize_convention(all_bad, "model_grid", strict=False)
    assert summary_all["cc"]["n_invalid"] == 1  # type: ignore[index]


def test_evaluate_fails_loud_on_nonfinite_metric(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    test_heat = data_root / "UEyes_dataset" / "saliency_maps" / "heatmaps_3s" / "ui_web_1.png"
    from PIL import Image

    # Constant heatmap makes Pearson CC exactly NaN without invalid arithmetic warnings.
    Image.fromarray(np.full((100, 160), 128, dtype=np.uint8), mode="L").save(test_heat)
    with pytest.raises(ValueError, match="non-finite per-image metrics"):
        eval_ui.evaluate(
            weights=weights,
            data_root=data_root,
            split="test",
            window="3s",
            device=torch.device("cpu"),
            limit=1,
        )


def test_eval_val_split_follows_checkpoint_seed_and_fraction(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data", per_category=12)
    weights = _save_weights(
        tmp_path,
        {
            "dataset": "salicon",
            "dims": list(TARGET_SIZE),
            "seed": 7,
            "val_fraction": 0.1,
        },
    )
    samples = load_samples(data_root, window="3s")
    expected_seed7 = stratified_split(samples, val_fraction=0.1, seed=7)["val"]
    expected_seed42 = stratified_split(samples, val_fraction=0.1, seed=42)["val"]
    assert [s.name for s in expected_seed7] != [s.name for s in expected_seed42]

    result = eval_ui.evaluate(
        weights=weights,
        data_root=data_root,
        split="val",
        window="3s",
        device=torch.device("cpu"),
        conventions=("model_grid",),
    )
    assert result["split_seed"] == 7
    assert result["split_val_fraction"] == 0.1
    per_image = result["per_image"]
    assert isinstance(per_image, list)
    used = [row["name"] for row in per_image]
    assert used == [s.name for s in expected_seed7]

    with pytest.raises(ValueError, match="checkpoint records seed 7"):
        eval_ui.evaluate(
            weights=weights,
            data_root=data_root,
            split="val",
            window="3s",
            device=torch.device("cpu"),
            conventions=("model_grid",),
            seed=42,
        )

    fraction_weights = _save_weights(
        tmp_path, {"dataset": "salicon", "dims": list(TARGET_SIZE), "seed": 42, "val_fraction": 0.2}
    )
    expected_fraction = stratified_split(samples, val_fraction=0.2, seed=42)["val"]
    fraction_result = eval_ui.evaluate(
        weights=fraction_weights,
        data_root=data_root,
        split="val",
        window="3s",
        device=torch.device("cpu"),
        conventions=("model_grid",),
        limit=1,
    )
    assert fraction_result["split_val_fraction"] == 0.2
    fraction_rows = fraction_result["per_image"]
    assert isinstance(fraction_rows, list)
    assert fraction_rows[0]["name"] == expected_fraction[0].name

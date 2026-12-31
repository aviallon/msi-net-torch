from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import eval_multiaspect
import eval_stretch
import eval_ui
from data_ui import preprocess_image, preprocess_image_stretch, preprocess_map, preprocess_map_stretch
from msinet_torch import MSINet


def _make_small_tree(
    root: Path,
    categories: tuple[str, ...] = ("web", "poster"),
    per_category: int = 2,
    n_test_per_category: int = 1,
    height: int = 100,
    width: int = 160,
) -> Path:
    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name;Category;Block;Train/Test"]
    for category in categories:
        for index in range(per_category):
            name = f"ui_{category}_{index}"
            image = np.full((height, width, 3), (30 + index * 50) % 256, dtype=np.uint8)
            Image.fromarray(image).save(images_dir / f"{name}.png")
            heat = np.zeros((height, width), dtype=np.uint8)
            heat[10:40, 30:80] = 255
            Image.fromarray(heat, mode="L").save(heat_dir / f"{name}.png")
            fix = np.zeros((height, width), dtype=np.uint8)
            fix[20:25, 40:45] = 255
            Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
            is_test = index < n_test_per_category
            split = "Test" if is_test else "Train"
            rows.append(f"{name}.png;{category};0;{split}")
    (dataset_dir / "image_types.csv").write_text("\r\n".join(rows) + "\r\n", encoding="utf-8-sig")
    return root


def _save_weights(tmp_path: Path) -> Path:
    weights = tmp_path / "init.pth"
    payload = {
        "state_dict": MSINet().state_dict(),
        "meta": {"dataset": "salicon", "dims": [240, 320]},
    }
    torch.save(payload, weights)
    return weights


def _marker(height: int, width: int, rows: slice, cols: slice) -> np.ndarray:
    marker = np.zeros((height, width), dtype=np.float32)
    marker[rows, cols] = 255.0
    return marker


def test_stretch_shape_and_marker_lands_at_stretched_coordinate() -> None:
    box = (288, 512)
    height, width = 100, 160
    marker = _marker(height, width, slice(15, 45), slice(50, 90))
    image = np.stack([marker, marker, marker], axis=-1)

    image_pre = preprocess_image_stretch(image, box)
    map_pre = preprocess_map_stretch(marker, box)
    assert image_pre.shape == (*box, 3)
    assert map_pre.shape == box

    # Stimulus and ground-truth map undergo the same distortion.
    image_mask = image_pre[:, :, 0] > 127.0
    map_mask = map_pre > 127.0
    assert np.array_equal(image_mask, map_mask)
    assert int(map_mask.sum()) > 0

    # The marker centre lands where anisotropic scaling sends it, not where the
    # aspect-preserving transform (which would squeeze both axes by 2.88 and pad)
    # would put it.
    rows = np.where(map_mask.any(axis=1))[0]
    cols = np.where(map_mask.any(axis=0))[0]
    expected_row = 29.5 * (box[0] - 1) / (height - 1)
    expected_col = 69.5 * (box[1] - 1) / (width - 1)
    assert abs(float(rows.mean()) - expected_row) < 1.5
    assert abs(float(cols.mean()) - expected_col) < 1.5
    preserved_cols = np.where(preprocess_map(marker, box) > 127.0)[0]
    assert float(cols.min()) > float(preserved_cols.min())
    # Stretch fills the whole box: no padding band at the borders.
    assert float(map_pre[0, :].max()) == 0.0
    assert float(map_pre[:, 0].max()) == 0.0


def test_stretch_axes_are_independent() -> None:
    # Height grows 100 -> 288 (bicubic), width shrinks 1000 -> 256 (AREA):
    # an aspect-preserving transform would instead shrink both to 25x256 and pad.
    box = (288, 256)
    height, width = 100, 1000
    marker = _marker(height, width, slice(20, 60), slice(400, 600))
    image = np.stack([marker, marker, marker], axis=-1)
    image_pre = preprocess_image_stretch(image, box)
    map_pre = preprocess_map_stretch(marker, box)
    assert image_pre.shape == (*box, 3)
    assert map_pre.shape == box
    image_mask = image_pre[:, :, 0] > 127.0
    map_mask = map_pre > 127.0
    assert np.array_equal(image_mask, map_mask)
    mask_rows = np.where(map_mask.any(axis=1))[0]
    mask_cols = np.where(map_mask.any(axis=0))[0]
    expected_rows = 39.5 * (box[0] - 1) / (height - 1)
    expected_cols = 499.5 * (box[1] - 1) / (width - 1)
    assert abs(float(mask_rows.mean()) - expected_rows) < 2.0
    assert abs(float(mask_cols.mean()) - expected_cols) < 1.5
    # The tall marker stays tall after the vertical stretch and stays narrow after
    # the horizontal squash.
    assert float(mask_rows.max() - mask_rows.min()) > 90.0
    assert float(mask_cols.max() - mask_cols.min()) < 70.0


def test_stretch_matches_aspect_preserving_when_aspect_already_matches() -> None:
    # 480x640 -> 192x256 shrinks uniformly by 0.4 in both axes: no pad, no
    # distortion, so the stretch must equal the existing transform exactly.
    box = (192, 256)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(480, 640, 3)).astype(np.float32)
    mapping = rng.integers(0, 256, size=(480, 640)).astype(np.float32)
    assert np.array_equal(preprocess_image_stretch(image, box), preprocess_image(image, box))
    assert np.array_equal(preprocess_map_stretch(mapping, box), preprocess_map(mapping, box))

    # 150x200 -> 240x320 grows uniformly by 1.6 in both axes (bicubic, separable).
    box_grow = (240, 320)
    image = rng.integers(0, 256, size=(150, 200, 3)).astype(np.float32)
    mapping = rng.integers(0, 256, size=(150, 200)).astype(np.float32)
    assert np.allclose(preprocess_image_stretch(image, box_grow), preprocess_image(image, box_grow), atol=1e-3)
    assert np.allclose(preprocess_map_stretch(mapping, box_grow), preprocess_map(mapping, box_grow), atol=1e-3)


def test_stretch_is_deterministic() -> None:
    box = (288, 512)
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(100, 160, 3)).astype(np.float32)
    mapping = rng.integers(0, 256, size=(100, 160)).astype(np.float32)
    assert np.array_equal(preprocess_image_stretch(image, box), preprocess_image_stretch(image, box))
    assert np.array_equal(preprocess_map_stretch(mapping, box), preprocess_map_stretch(mapping, box))
    mixed = (288, 256)
    assert np.array_equal(preprocess_map_stretch(mapping, mixed), preprocess_map_stretch(mapping, mixed))


def test_stretch_eval_schema_matches_multiaspect(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    device = torch.device("cpu")
    stretch = eval_stretch.evaluate_stretch(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=device,
        boxes=[(320, 320)],
        batch_size=2,
        conventions=("model_grid", "native"),
    )
    preserved = eval_multiaspect.evaluate_multiaspect(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=device,
        boxes=[(320, 320)],
        batch_size=2,
        conventions=("model_grid", "native"),
    )
    assert set(stretch.keys()) == set(preserved.keys())
    for key in ("box_list", "n_images", "split_names_sha256", "checkpoint_meta", "weights"):
        assert stretch[key] == preserved[key]
    boxes = stretch["boxes"]
    assert isinstance(boxes, dict)
    box = boxes["320x320"]
    assert isinstance(box, dict)
    preserved_boxes = preserved["boxes"]
    assert isinstance(preserved_boxes, dict)
    preserved_box = preserved_boxes["320x320"]
    assert isinstance(preserved_box, dict)
    assert set(box.keys()) == set(preserved_box.keys())
    assert box["n_images"] == 2
    per_image = box["per_image"]
    assert isinstance(per_image, list)
    assert len(per_image) == 2
    preserved_per_image = preserved_box["per_image"]
    assert isinstance(preserved_per_image, list)
    first_row = per_image[0]
    first_preserved_row = preserved_per_image[0]
    assert isinstance(first_row, dict)
    assert isinstance(first_preserved_row, dict)
    assert set(first_row.keys()) == set(first_preserved_row.keys())
    box_conventions = box["conventions"]
    assert isinstance(box_conventions, dict)
    preserved_conventions = preserved_box["conventions"]
    assert isinstance(preserved_conventions, dict)
    for convention in ("model_grid", "native"):
        summary = box_conventions[convention]
        preserved_summary = preserved_conventions[convention]
        assert isinstance(summary, dict)
        assert isinstance(preserved_summary, dict)
        assert set(summary.keys()) == set(preserved_summary.keys())
        for key in eval_ui.METRIC_KEYS:
            entry = summary[key]
            assert isinstance(entry, dict)
            assert np.isfinite(entry["mean"])
            assert entry["n_invalid"] == 0


def test_evaluate_stretch_fails_loud_on_nonfinite_metric(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    test_heat = data_root / "UEyes_dataset" / "saliency_maps" / "heatmaps_3s" / "ui_web_0.png"
    Image.fromarray(np.zeros((100, 160), dtype=np.uint8), mode="L").save(test_heat)
    with pytest.raises(ValueError, match="non-finite per-image metrics"):
        eval_stretch.evaluate_stretch(
            weights=weights,
            data_root=data_root,
            split="test",
            window="3s",
            device=torch.device("cpu"),
            boxes=[(320, 320)],
            conventions=("model_grid",),
        )


def test_evaluate_stretch_rejects_empty_boxes(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    with pytest.raises(ValueError, match="box list is empty"):
        eval_stretch.evaluate_stretch(
            weights=weights,
            data_root=data_root,
            split="test",
            window="3s",
            device=torch.device("cpu"),
            boxes=[],
        )


def test_stretch_box_validation_matches_multiaspect() -> None:
    assert eval_stretch.parse_boxes("240x320, 288x512") == [(240, 320), (288, 512)]
    with pytest.raises(ValueError, match="not divisible by 8"):
        eval_stretch.parse_boxes("240x321")
    assert eval_stretch.DEFAULT_BOXES == eval_multiaspect.DEFAULT_BOXES
    assert len(eval_stretch.DEFAULT_BOXES) == 8

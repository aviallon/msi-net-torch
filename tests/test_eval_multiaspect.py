from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import eval_multiaspect
import eval_ui
from data_ui import preprocess_image, preprocess_map
from msinet_torch import MSINet


def _make_small_tree(
    root: Path,
    categories: tuple[str, ...] = ("web", "poster"),
    per_category: int = 2,
    n_test_per_category: int = 1,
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
            height, width = 100, 160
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


def test_default_boxes_are_all_valid() -> None:
    for height, width in eval_multiaspect.DEFAULT_BOXES:
        assert eval_multiaspect.validate_box(height, width) == (height, width)
    assert len(eval_multiaspect.DEFAULT_BOXES) == 8


def test_parse_boxes_rejects_non_divisible_by_8() -> None:
    assert eval_multiaspect.parse_boxes("240x320, 288x512") == [(240, 320), (288, 512)]
    for bad in ("240x321", "241x320", "244x322"):
        with pytest.raises(ValueError, match="not divisible by 8"):
            eval_multiaspect.parse_boxes(bad)
    with pytest.raises(ValueError, match="malformed box"):
        eval_multiaspect.parse_boxes("240-320")
    with pytest.raises(ValueError, match="malformed box"):
        eval_multiaspect.parse_boxes("ax320")
    with pytest.raises(ValueError, match="no boxes given"):
        eval_multiaspect.parse_boxes("  , ")
    with pytest.raises(ValueError, match="positive dimensions"):
        eval_multiaspect.validate_box(0, 320)
    with pytest.raises(ValueError, match="positive dimensions"):
        eval_multiaspect.validate_box(-240, 320)


def test_transform_parity_non_trained_box() -> None:
    box = (288, 512)
    height, width = 100, 160
    marker = np.zeros((height, width), dtype=np.float32)
    marker[15:45, 50:90] = 255.0
    image = np.stack([marker, marker, marker], axis=-1)
    image_pre = preprocess_image(image, box)
    map_pre = preprocess_map(marker, box)
    assert image_pre.shape == (*box, 3)
    assert map_pre.shape == box
    # Marker pixels (>127) must land on the same box coordinates for stimulus and map.
    image_mask = image_pre[:, :, 0] > 127.0
    map_mask = map_pre > 127.0
    assert np.array_equal(image_mask, map_mask)
    assert int(image_mask.sum()) > 0
    # Both transforms are centred with floor/ceil padding: the non-pad span is identical.
    content_rows = np.where(image_mask.any(axis=1))[0]
    map_rows = np.where(map_mask.any(axis=1))[0]
    assert np.array_equal(content_rows, map_rows)
    assert np.array_equal(np.where(image_mask.any(axis=0))[0], np.where(map_mask.any(axis=0))[0])


def test_harness_matches_eval_ui_at_240x320(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    device = torch.device("cpu")
    multi = eval_multiaspect.evaluate_multiaspect(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=device,
        boxes=[(240, 320)],
        batch_size=2,
        conventions=("model_grid", "native"),
    )
    single = eval_ui.evaluate(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=device,
        batch_size=2,
        conventions=("model_grid", "native"),
    )
    boxes = multi["boxes"]
    assert isinstance(boxes, dict)
    box = boxes["240x320"]
    assert isinstance(box, dict)
    assert box["n_images"] == single["n_images"] == 2
    multi_conventions = box["conventions"]
    single_conventions = single["conventions"]
    assert isinstance(multi_conventions, dict)
    assert isinstance(single_conventions, dict)
    for convention in ("model_grid", "native"):
        multi_summary = multi_conventions[convention]
        single_summary = single_conventions[convention]
        assert isinstance(multi_summary, dict)
        assert isinstance(single_summary, dict)
        for key in eval_ui.METRIC_KEYS:
            multi_entry = multi_summary[key]
            single_entry = single_summary[key]
            assert isinstance(multi_entry, dict)
            assert isinstance(single_entry, dict)
            assert multi_entry["mean"] == single_entry["mean"]
            assert multi_entry["stdev"] == single_entry["stdev"]


def test_synthetic_forward_on_three_320x320_images(tmp_path: Path) -> None:
    data_root = _make_small_tree(
        tmp_path / "data", categories=("web",), per_category=4, n_test_per_category=3
    )
    weights = _save_weights(tmp_path)
    result = eval_multiaspect.evaluate_multiaspect(
        weights=weights,
        data_root=data_root,
        split="test",
        window="3s",
        device=torch.device("cpu"),
        boxes=[(320, 320)],
        batch_size=2,
        conventions=("model_grid", "native"),
    )
    assert result["n_images"] == 3
    assert result["box_list"] == ["320x320"]
    boxes = result["boxes"]
    assert isinstance(boxes, dict)
    box = boxes["320x320"]
    assert isinstance(box, dict)
    assert box["n_images"] == 3
    assert box["peak_gpu_allocated_mb"] is None
    per_image = box["per_image"]
    assert isinstance(per_image, list)
    assert len(per_image) == 3
    box_conventions = box["conventions"]
    assert isinstance(box_conventions, dict)
    for convention in ("model_grid", "native"):
        summary = box_conventions[convention]
        assert isinstance(summary, dict)
        for key in eval_ui.METRIC_KEYS:
            entry = summary[key]
            assert isinstance(entry, dict)
            assert np.isfinite(entry["mean"])
            assert entry["n_invalid"] == 0


def test_evaluate_multiaspect_fails_loud_on_nonfinite_metric(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    test_heat = data_root / "UEyes_dataset" / "saliency_maps" / "heatmaps_3s" / "ui_web_0.png"
    Image.fromarray(np.zeros((100, 160), dtype=np.uint8), mode="L").save(test_heat)
    with pytest.raises(ValueError, match="non-finite per-image metrics"):
        eval_multiaspect.evaluate_multiaspect(
            weights=weights,
            data_root=data_root,
            split="test",
            window="3s",
            device=torch.device("cpu"),
            boxes=[(320, 320)],
            conventions=("model_grid",),
        )


def test_evaluate_multiaspect_rejects_empty_boxes(tmp_path: Path) -> None:
    data_root = _make_small_tree(tmp_path / "data")
    weights = _save_weights(tmp_path)
    with pytest.raises(ValueError, match="box list is empty"):
        eval_multiaspect.evaluate_multiaspect(
            weights=weights,
            data_root=data_root,
            split="test",
            window="3s",
            device=torch.device("cpu"),
            boxes=[],
        )

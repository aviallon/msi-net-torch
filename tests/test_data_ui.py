from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from data_ui import (
    TARGET_SIZE,
    UEyesDataset,
    load_samples,
    preprocess_image,
    preprocess_map,
    stratified_split,
)

CATEGORIES = ["webpage", "desktop UI", "mobile UI", "poster"]


def make_synthetic_tree(root: Path, per_category: int = 10) -> Path:
    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows = ["Image Name,Category,Block,Train/Test"]
    for category in CATEGORIES:
        for index in range(per_category):
            name = f"{category.replace(' ', '_')}_{index:02d}"
            height, width = 100, 160
            yy, xx = np.mgrid[0:height, 0:width]
            image = np.stack(
                [
                    ((yy + xx) % 255).astype(np.uint8),
                    ((yy * 2) % 255).astype(np.uint8),
                    ((xx * 3) % 255).astype(np.uint8),
                ],
                axis=2,
            )
            Image.fromarray(image).save(images_dir / f"{name}.png")
            heat = np.zeros((height, width), dtype=np.uint8)
            heat[10:30, 20:50] = 255
            Image.fromarray(heat, mode="L").save(heat_dir / f"{name}.png")
            fix = np.zeros((height, width), dtype=np.uint8)
            fix[20, 30] = 255
            Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
            split = "test" if index == 0 else "training"
            rows.append(f"{name}.png,{category},1,{split}")
    (dataset_dir / "info.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dataset_dir


def test_load_samples_and_stratified_split(tmp_path: Path) -> None:
    root = tmp_path / "data"
    make_synthetic_tree(root)
    samples = load_samples(root)
    assert len(samples) == 40
    assert sum(1 for s in samples if s.split == "test") == 4
    splits = stratified_split(samples, val_fraction=0.1, seed=42)
    # 9 train per category -> round(0.9) = 1 val per category
    assert len(splits["val"]) == 4
    assert len(splits["train"]) == 32
    assert len(splits["test"]) == 4
    assert {s.category for s in splits["val"]} == set(CATEGORIES)
    assert split_reproducible(samples)


def split_reproducible(samples: list) -> bool:
    first = stratified_split(samples, val_fraction=0.1, seed=42)
    second = stratified_split(samples, val_fraction=0.1, seed=42)
    return [s.name for s in first["val"]] == [s.name for s in second["val"]]


def test_dataset_item_shapes_and_padding(tmp_path: Path) -> None:
    root = tmp_path / "data"
    make_synthetic_tree(root)
    samples = load_samples(root)
    dataset = UEyesDataset(samples, limit=2)
    assert len(dataset) == 2
    image, heatmap = dataset[0]
    assert tuple(image.shape) == (3, *TARGET_SIZE)
    assert tuple(heatmap.shape) == (1, *TARGET_SIZE)
    assert float(image.min()) >= 0.0 and float(image.max()) <= 255.0
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0
    # 100x160 -> 200x320, padded 20 rows top/bottom with 126 (image) and 0 (map)
    assert float(image[:, :20, :].min()) == 126.0
    assert float(image[:, 220:, :].max()) == 126.0
    assert float(heatmap[:, :20, :].max()) == 0.0
    assert float(heatmap[:, 220:, :].max()) == 0.0
    assert float(heatmap.max()) > 0.0


def test_preprocess_map_and_image_geometry(tmp_path: Path) -> None:
    image = np.full((100, 160, 3), 7.0, dtype=np.float32)
    mapping = np.full((100, 160), 9.0, dtype=np.float32)
    out_image = preprocess_image(image)
    out_map = preprocess_map(mapping)
    assert out_image.shape == (240, 320, 3)
    assert out_map.shape == (240, 320)
    assert np.allclose(out_image[20:220], 7.0)
    assert np.allclose(out_map[20:220], 9.0)


def test_parses_semicolon_image_types_csv(tmp_path: Path) -> None:
    root = tmp_path / "data"
    dataset_dir = make_synthetic_tree(root, per_category=2)
    (dataset_dir / "info.csv").unlink()
    rows = ["Image Name;Category;Block;Train/Test"]
    for category in CATEGORIES:
        for index in range(2):
            name = f"{category.replace(' ', '_')}_{index:02d}.png"
            split = "Test" if index == 0 else "Train"
            rows.append(f"{name};{category};0,00E+00;{split}")
    (dataset_dir / "image_types.csv").write_text("\r\n".join(rows) + "\r\n", encoding="utf-8-sig")
    samples = load_samples(root)
    assert len(samples) == 8
    assert sum(1 for s in samples if s.split == "test") == 4


def test_dataloader_batches(tmp_path: Path) -> None:
    root = tmp_path / "data"
    make_synthetic_tree(root, per_category=2)
    samples = load_samples(root)
    loader = DataLoader(UEyesDataset(samples), batch_size=3, shuffle=True)
    images, heatmaps = next(iter(loader))
    assert images.shape[0] == 3
    assert images.shape[1:] == (3, *TARGET_SIZE)
    assert heatmaps.shape[1:] == (1, *TARGET_SIZE)


def test_duplicate_stem_is_rejected(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "data"
    make_synthetic_tree(root, per_category=2)
    images_dir = root / "UEyes_dataset" / "images"
    first = sorted(images_dir.glob("*.png"))[0]
    shutil.copy(first, first.with_suffix(".jpg"))
    try:
        load_samples(root)
    except ValueError as exc:
        assert "duplicate file stem" in str(exc)
    else:
        raise AssertionError("duplicate stem was silently accepted")


def test_empty_heatmap_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "data"
    make_synthetic_tree(root, per_category=2)
    samples = load_samples(root)
    target = samples[0]
    Image.fromarray(np.zeros((100, 160), dtype=np.uint8), mode="L").save(target.heatmap_path)
    dataset = UEyesDataset([target])
    try:
        dataset[0]
    except ValueError as exc:
        assert "empty ground-truth heatmap" in str(exc)
    else:
        raise AssertionError("empty heatmap was silently accepted")

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_ui import load_samples
from data_ui_aspect import (
    ASPECT_BUCKETS,
    TRAINED_BOX,
    AspectBucketBatchSampler,
    AspectUEyesDataset,
    epoch_rng,
    validate_buckets,
)


def make_marker_tree(root: Path) -> Path:
    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name;Category;Block;Train/Test"]
    for index in range(4):
        name = f"marker_{index}"
        height, width = 100, 160
        marker = np.zeros((height, width), dtype=np.uint8)
        marker[15:45, 50:90] = 255
        Image.fromarray(np.stack([marker] * 3, axis=-1)).save(images_dir / f"{name}.png")
        Image.fromarray(marker, mode="L").save(heat_dir / f"{name}.png")
        fix = np.zeros((height, width), dtype=np.uint8)
        fix[20, 60] = 255
        Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
        split = "Test" if index == 0 else "Train"
        rows.append(f"{name}.png;web;0;{split}")
    (dataset_dir / "image_types.csv").write_text("\r\n".join(rows) + "\r\n", encoding="utf-8-sig")
    return root


def test_default_buckets_valid_and_expected() -> None:
    assert ASPECT_BUCKETS == (
        (240, 320),
        (192, 256),
        (360, 480),
        (320, 320),
        (288, 512),
        (480, 240),
    )
    assert validate_buckets(ASPECT_BUCKETS) == ASPECT_BUCKETS
    assert TRAINED_BOX == (240, 320)
    for height, width in ASPECT_BUCKETS:
        assert height % 8 == 0 and width % 8 == 0


def test_validate_buckets_rejects_bad_lists() -> None:
    with pytest.raises(ValueError, match="bucket list is empty"):
        validate_buckets([])
    with pytest.raises(ValueError, match="duplicate bucket"):
        validate_buckets([(240, 320), (240, 320)])
    with pytest.raises(ValueError, match="not divisible by 8"):
        validate_buckets([(240, 321)])
    with pytest.raises(ValueError, match="positive dimensions"):
        validate_buckets([(0, 320)])


def test_sampler_each_image_once_homogeneous_and_partial_kept() -> None:
    n_samples, batch_size = 100, 8
    sampler = AspectBucketBatchSampler(n_samples, batch_size=batch_size, seed=42)
    for epoch in (0, 1, 5):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert len(batches) == len(sampler) == len(sampler.batches)
        flat = [index for batch in batches for index in batch]
        assert sorted(flat) == list(range(n_samples))
        assert len(flat) == n_samples
        assert sampler.assignment.shape == (n_samples,)
        assert int(sampler.assignment.min()) >= 0
        assert int(sampler.assignment.max()) < len(ASPECT_BUCKETS)
        bucket_sizes: dict[int, list[int]] = {}
        for batch in batches:
            assert 1 <= len(batch) <= batch_size
            buckets_in_batch = {int(sampler.assignment[index]) for index in batch}
            assert len(buckets_in_batch) == 1
            bucket = next(iter(buckets_in_batch))
            bucket_sizes.setdefault(bucket, []).append(len(batch))
        # Every bucket's batches cover its members, all full except the last one (kept partial).
        for bucket_index in range(len(ASPECT_BUCKETS)):
            count = int((sampler.assignment == bucket_index).sum())
            sizes = bucket_sizes.get(bucket_index, [])
            assert sum(sizes) == count
            assert sizes == [batch_size] * (len(sizes) - 1) + [count % batch_size or batch_size]
            if count:
                expected_batches = -(-count // batch_size)
                assert len(sizes) == expected_batches
        assert any(len(batch) == batch_size for batch in batches)
        assert any(len(batch) < batch_size for batch in batches)


def test_sampler_deterministic_and_epoch_dependent() -> None:
    first = AspectBucketBatchSampler(64, batch_size=8, seed=42)
    second = AspectBucketBatchSampler(64, batch_size=8, seed=42)
    for sampler in (first, second):
        sampler.set_epoch(3)
    assert first.batches == second.batches
    assert np.array_equal(first.assignment, second.assignment)

    other_epoch = AspectBucketBatchSampler(64, batch_size=8, seed=42)
    other_epoch.set_epoch(4)
    assert other_epoch.batches != first.batches
    assert not np.array_equal(other_epoch.assignment, first.assignment)

    other_seed = AspectBucketBatchSampler(64, batch_size=8, seed=7)
    other_seed.set_epoch(3)
    assert other_seed.batches != first.batches
    assert not np.array_equal(other_seed.assignment, first.assignment)
    assert np.array_equal(epoch_rng(42, 3).integers(0, 6, 64), first.assignment)


def test_sampler_uniform_bucket_draws() -> None:
    n_samples = 12_000
    sampler = AspectBucketBatchSampler(n_samples, batch_size=8, seed=42)
    counts = np.bincount(sampler.assignment, minlength=len(ASPECT_BUCKETS))
    expected = n_samples / len(ASPECT_BUCKETS)
    assert counts.sum() == n_samples
    assert np.all(np.abs(counts - expected) < 0.1 * expected), counts


def test_sampler_argument_guards() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        AspectBucketBatchSampler(0)
    with pytest.raises(ValueError, match="batch_size"):
        AspectBucketBatchSampler(10, batch_size=0)
    with pytest.raises(ValueError, match="epoch"):
        epoch_rng(42, -1)


def test_transform_at_non_baseline_box(tmp_path: Path) -> None:
    root = make_marker_tree(tmp_path / "data")
    samples = load_samples(root)
    box_index = ASPECT_BUCKETS.index((288, 512))
    assignment = np.full(len(samples), box_index, dtype=np.int64)
    dataset = AspectUEyesDataset(samples, assignment)
    image, heatmap = dataset[0]
    assert tuple(image.shape) == (3, 288, 512)
    assert tuple(heatmap.shape) == (1, 288, 512)
    image_mask = image[0].numpy() > 127.0
    map_mask = heatmap[0].numpy() * 255.0 > 127.0
    assert np.array_equal(image_mask, map_mask)
    assert int(image_mask.sum()) > 0
    assert np.array_equal(np.where(image_mask.any(axis=1))[0], np.where(map_mask.any(axis=1))[0])
    assert np.array_equal(np.where(image_mask.any(axis=0))[0], np.where(map_mask.any(axis=0))[0])
    # Pad geometry: 100x160 scaled to 288x460, so the leftmost column is pad
    # (RGB 126, map 0) and the marker region sits away from the top edge.
    assert int(np.where(image_mask.any(axis=1))[0].min()) > 0
    assert float(image[:, :, 0].max()) == 126.0
    assert float(heatmap[:, :, 0].max()) == 0.0


def test_dataset_assignment_and_empty_heatmap_guards(tmp_path: Path) -> None:
    root = make_marker_tree(tmp_path / "data")
    samples = load_samples(root)
    with pytest.raises(ValueError, match="assignment shape"):
        AspectUEyesDataset(samples, np.zeros(len(samples) + 1, dtype=np.int64))
    with pytest.raises(ValueError, match="integer dtype"):
        AspectUEyesDataset(samples, np.zeros(len(samples), dtype=np.float32))
    with pytest.raises(ValueError, match="assignment values"):
        AspectUEyesDataset(samples, np.full(len(samples), -1, dtype=np.int64))
    with pytest.raises(ValueError, match="assignment values"):
        AspectUEyesDataset(
            samples, np.full(len(samples), len(ASPECT_BUCKETS), dtype=np.int64)
        )
    dataset = AspectUEyesDataset(samples, np.zeros(len(samples), dtype=np.int64))
    with pytest.raises(ValueError, match="assignment shape"):
        dataset.set_assignment(np.zeros(len(samples) - 1, dtype=np.int64))
    with pytest.raises(ValueError, match="assignment values"):
        dataset.set_assignment(np.full(len(samples), len(ASPECT_BUCKETS), dtype=np.int64))

    Image.fromarray(np.zeros((100, 160), dtype=np.uint8), mode="L").save(samples[0].heatmap_path)
    empty = AspectUEyesDataset([samples[0]], np.zeros(1, dtype=np.int64))
    with pytest.raises(ValueError, match="empty ground-truth heatmap"):
        empty[0]

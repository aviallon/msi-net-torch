"""Aspect-bucketed UEyes loader for multi-box MSI-Net fine-tuning.

Every training epoch assigns each image to exactly one box from a fixed bucket
list (uniform draw, deterministic given seed and epoch), groups images by bucket
and yields homogeneous batches of ``batch_size`` with the remainder of each
bucket kept as a last partial batch.  Image and GT heatmap go through the
inference aspect-preserving resize + pad geometry at the assigned box.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data_ui import (
    UISample,
    load_image_array,
    load_map_array,
    preprocess_image,
    preprocess_map,
)
from eval_multiaspect import box_label, validate_box

ASPECT_BUCKETS: tuple[tuple[int, int], ...] = (
    (240, 320),  # trained box, 4:3 1x
    (192, 256),  # 4:3 0.8x
    (360, 480),  # 4:3 1.5x
    (320, 320),  # 1:1
    (288, 512),  # 16:9
    (480, 240),  # portrait 2:1
)
TRAINED_BOX = (240, 320)
BUCKET_LABELS = tuple(box_label(h, w) for h, w in ASPECT_BUCKETS)
DEFAULT_BATCH_SIZE = 8
DEFAULT_SEED = 42


def validate_buckets(buckets: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not buckets:
        raise ValueError("bucket list is empty")
    validated = tuple(validate_box(int(h), int(w)) for h, w in buckets)
    labels = [box_label(h, w) for h, w in validated]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate bucket in {labels}")
    return validated


def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
    """Deterministic generator for one epoch's bucket assignment."""
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    return np.random.default_rng([int(seed), int(epoch)])


class AspectBucketBatchSampler:
    """Per-epoch bucket assignment and homogeneous-batch sampler.

    Each image is drawn into one bucket uniformly at random for the epoch, then
    each bucket's members are shuffled and emitted in batches of ``batch_size``
    with the last partial batch kept.
    """

    def __init__(
        self,
        n_samples: int,
        buckets: Sequence[tuple[int, int]] = ASPECT_BUCKETS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.buckets = validate_buckets(buckets)
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = -1
        self.assignment = np.empty(0, dtype=np.int64)
        self.batches: list[list[int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = epoch_rng(self.seed, epoch)
        self.epoch = int(epoch)
        assignment = rng.integers(0, len(self.buckets), size=self.n_samples, dtype=np.int64)
        self.assignment = assignment
        batches: list[list[int]] = []
        for bucket_index in range(len(self.buckets)):
            members = np.flatnonzero(assignment == bucket_index)
            members = members[rng.permutation(len(members))]
            for start in range(0, len(members), self.batch_size):
                batches.append([int(index) for index in members[start:start + self.batch_size]])
        self.batches = batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class AspectUEyesDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Returns (image (3,H,W) in 0..255, heatmap (1,H,W) in 0..1) at the assigned box."""

    def __init__(
        self,
        samples: Sequence[UISample],
        assignment: np.ndarray,
        buckets: Sequence[tuple[int, int]] = ASPECT_BUCKETS,
        limit: int | None = None,
    ) -> None:
        selected = list(samples[:limit] if limit is not None else samples)
        self.samples = selected
        self.buckets = validate_buckets(buckets)
        self.assignment = np.empty(0, dtype=np.int64)
        self.set_assignment(assignment)

    def __len__(self) -> int:
        return len(self.samples)

    def set_assignment(self, assignment: np.ndarray) -> None:
        array = np.asarray(assignment)
        if array.shape != (len(self.samples),):
            raise ValueError(
                f"assignment shape {array.shape} does not match {len(self.samples)} samples"
            )
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"assignment must have an integer dtype, got {array.dtype}")
        if array.size and (int(array.min()) < 0 or int(array.max()) >= len(self.buckets)):
            raise ValueError(
                f"assignment values must lie in [0, {len(self.buckets)}), "
                f"got [{int(array.min())}, {int(array.max())}]"
            )
        self.assignment = array.astype(np.int64, copy=True)

    def box_for(self, index: int) -> tuple[int, int]:
        return self.buckets[int(self.assignment[index])]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        box = self.box_for(index)
        image = preprocess_image(load_image_array(sample.image_path), box)
        heatmap = preprocess_map(load_map_array(sample.heatmap_path), box) / 255.0
        if float(heatmap.sum()) <= 0.0:
            raise ValueError(
                f"empty ground-truth heatmap for {sample.name}: {sample.heatmap_path}"
            )
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0).float()
        return image_tensor, heatmap_tensor

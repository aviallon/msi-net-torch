"""UEyes dataset loader for MSI-Net fine-tuning (240x320, 3 s window).

Geometric transforms reuse ``predict.py`` (``resize_image`` / ``pad_image``), so
training-time inputs and ground-truth maps go through the same TF-compatible
resize as inference: aspect-preserving AREA shrink / BICUBIC enlarge, then
symmetric pad with 126 for RGB stimuli and 0 for single-channel maps.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from predict import pad_image, resize_image, stretch_image

DEFAULT_DATA_ROOT = Path.home() / ".local" / "share" / "saliency-ueyes"
TARGET_SIZE = (240, 320)
PAD_IMAGE = 126.0
PAD_MAP = 0.0
DEFAULT_WINDOW = "3s"
METADATA_NAMES = ("image_types.csv", "info.csv")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "tr": "train",
    "test": "test",
    "testing": "test",
    "te": "test",
}


def find_metadata_file(dataset_dir: Path) -> Path:
    for name in METADATA_NAMES:
        candidate = dataset_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"none of {METADATA_NAMES} found in {dataset_dir}")


def discover_dataset_dir(root: Path) -> Path:
    """Locate the directory holding ``image_types.csv`` (or ``info.csv``)."""
    candidates = [root, *[p for p in root.iterdir() if p.is_dir()]] if root.is_dir() else []
    for candidate in candidates:
        if any((candidate / name).is_file() for name in METADATA_NAMES):
            return candidate
    if root.is_dir():
        for name in METADATA_NAMES:
            for candidate in root.rglob(name):
                if candidate.is_file():
                    return candidate.parent
    raise FileNotFoundError(
        f"{METADATA_NAMES} not found under {root}; run `uv run fetch_ueyes.py unpack`"
    )


def _find_variant_dir(dataset_dir: Path, variant: str) -> Path:
    """Find ``heatmaps_3s`` / ``fixmaps_3s`` either under saliency_maps/ or at root."""
    for candidate in [dataset_dir / "saliency_maps" / variant, dataset_dir / variant]:
        if candidate.is_dir():
            return candidate
    for candidate in dataset_dir.rglob(variant):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"saliency variant directory {variant!r} not found under {dataset_dir}")


def _index_files(directory: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            previous = index.get(path.stem)
            if previous is not None and previous != path:
                raise ValueError(
                    f"duplicate file stem {path.stem!r} in {directory}: "
                    f"{previous.name} and {path.name}"
                )
            index[path.stem] = path
            index[path.name] = path
    return index


def _normalise_split(value: str) -> str:
    token = value.strip().lower()
    if token in SPLIT_ALIASES:
        return SPLIT_ALIASES[token]
    if "test" in token:
        return "test"
    if "train" in token:
        return "train"
    raise ValueError(f"unrecognised split value {value!r}")


def _pick_column(columns: list[str], patterns: tuple[str, ...], label: str) -> str:
    lowered = {column: column.strip().lower() for column in columns}
    for pattern in patterns:
        for column, name in lowered.items():
            if pattern in name:
                return column
    raise ValueError(f"could not find a {label} column among {columns}")


@dataclass(frozen=True)
class UISample:
    name: str
    category: str
    split: str
    image_path: Path
    heatmap_path: Path
    fixmap_path: Path


def load_samples(root: Path = DEFAULT_DATA_ROOT, window: str = DEFAULT_WINDOW) -> list[UISample]:
    """Read the split metadata (``image_types.csv`` or ``info.csv``) and join every row."""
    dataset_dir = discover_dataset_dir(root)
    images = _index_files(dataset_dir / "images")
    heatmaps = _index_files(_find_variant_dir(dataset_dir, f"heatmaps_{window}"))
    fixmaps = _index_files(_find_variant_dir(dataset_dir, f"fixmaps_{window}"))

    metadata_path = find_metadata_file(dataset_dir)
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        header_line = handle.readline()
        delimiter = ";" if ";" in header_line else ","
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    if not columns:
        raise ValueError(f"{metadata_path} has no header")
    name_col = _pick_column(columns, ("image", "name", "stimulus", "file"), "filename")
    category_col = _pick_column(columns, ("category", "type"), "category")
    split_col = _pick_column(columns, ("train", "test", "split"), "split")

    samples: list[UISample] = []
    for row in rows:
        raw_name = row[name_col].strip()
        stem = Path(raw_name).stem
        image_path = images.get(raw_name) or images.get(stem)
        heatmap_path = heatmaps.get(stem) or heatmaps.get(raw_name)
        fixmap_path = fixmaps.get(stem) or fixmaps.get(raw_name)
        if image_path is None or heatmap_path is None or fixmap_path is None:
            raise FileNotFoundError(
                f"missing files for row {raw_name!r}: image={image_path}, "
                f"heatmap={heatmap_path}, fixmap={fixmap_path}"
            )
        samples.append(
            UISample(
                name=stem,
                category=row[category_col].strip(),
                split=_normalise_split(row[split_col]),
                image_path=image_path,
                heatmap_path=heatmap_path,
                fixmap_path=fixmap_path,
            )
        )
    if not samples:
        raise ValueError(f"no rows in {metadata_path}")
    return samples


def stratified_split(
    samples: list[UISample], val_fraction: float = 0.1, seed: int = 42
) -> dict[str, list[UISample]]:
    """Split into train/val/test: test from the metadata split, val = stratified 10% of train."""
    test = [s for s in samples if s.split == "test"]
    train_pool = [s for s in samples if s.split == "train"]
    if not test or not train_pool:
        raise ValueError(f"empty split: train={len(train_pool)}, test={len(test)}")

    by_category: dict[str, list[UISample]] = {}
    for sample in train_pool:
        by_category.setdefault(sample.category, []).append(sample)
    rng = np.random.default_rng(seed)
    train: list[UISample] = []
    val: list[UISample] = []
    for category in sorted(by_category):
        group = sorted(by_category[category], key=lambda sample: sample.name)
        if len(group) <= 1:
            train.extend(group)
            continue
        order = rng.permutation(len(group))
        n_val = min(len(group) - 1, max(1, int(round(val_fraction * len(group)))))
        val_indices = set(order[:n_val].tolist())
        for index, sample in enumerate(group):
            (val if index in val_indices else train).append(sample)
    return {"train": train, "val": val, "test": test}


def load_image_array(path: Path) -> np.ndarray:
    """RGB float32 in 0..255 at native resolution."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).astype(np.float32)


def load_map_array(path: Path) -> np.ndarray:
    """Single-channel float32 in 0..255 at native resolution."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L")).astype(np.float32)


def preprocess_image(image: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """Aspect-preserving resize then symmetric pad with 126."""
    return pad_image(resize_image(image, target_size), target_size, PAD_IMAGE)


def preprocess_map(mapping: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """Same geometric transform as the stimulus, padded with 0."""
    return pad_image(resize_image(mapping, target_size), target_size, PAD_MAP)


def preprocess_image_stretch(
    image: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE
) -> np.ndarray:
    """Anisotropic resize to exactly the box (stretch control), no padding."""
    return stretch_image(image, target_size)


def preprocess_map_stretch(
    mapping: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE
) -> np.ndarray:
    """Same anisotropic transform as the stretched stimulus, so coordinates align."""
    return stretch_image(mapping, target_size)


class UEyesDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Returns (image (3,240,320) in 0..255, heatmap (1,240,320) in 0..1)."""

    def __init__(
        self,
        samples: list[UISample],
        target_size: tuple[int, int] = TARGET_SIZE,
        limit: int | None = None,
    ) -> None:
        self.samples = list(samples[:limit] if limit is not None else samples)
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = preprocess_image(load_image_array(sample.image_path), self.target_size)
        heatmap = preprocess_map(load_map_array(sample.heatmap_path), self.target_size) / 255.0
        if float(heatmap.sum()) <= 0.0:
            raise ValueError(
                f"empty ground-truth heatmap for {sample.name}: {sample.heatmap_path}"
            )
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0).float()
        return image_tensor, heatmap_tensor

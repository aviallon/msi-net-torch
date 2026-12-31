#!/usr/bin/env python3
"""Evaluate an MSI-Net checkpoint on UEyes (CC, KLD, NSS, SIM, AUC-Judd).

Two resolution conventions are supported and recorded separately:
- ``native``: prediction is postprocessed back to the screenshot resolution
  (overfull resize + centre crop, 8-bit PNG convention) and compared with the
  native heatmap/fixmap; every metric is computed from the 8-bit prediction.
- ``model_grid``: prediction stays at 240x320 and ground-truth heatmap/fixmap
  go through the same aspect-preserving resize + pad-0 transform as training.
  This is the convention of the published foveacast numbers. CC/SIM/NSS/KLD
  are computed from the unquantised float prediction clipped to [0, 1], while
  AUC quantises it to uint8 (the ~1e-4 difference from the native convention is
  documented in the evaluation report).

The validation split is derived from the checkpoint's recorded seed /
val_fraction when present, so ``--split val`` cannot silently disagree with the
training run that produced the checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

import metrics_ui as metrics
from data_ui import (
    DEFAULT_DATA_ROOT,
    TARGET_SIZE,
    UISample,
    load_image_array,
    load_map_array,
    load_samples,
    preprocess_image,
    preprocess_map,
    stratified_split,
)
from msinet_torch import MSINet
from predict import crop_image, load_checkpoint, resize_image, select_device

METRIC_KEYS = ("cc", "sim", "auc", "nss", "kld")


def postprocess_native(pred: np.ndarray, original_size: tuple[int, int]) -> np.ndarray:
    """predict.py's postprocess: x255, overfull resize, centre crop, round to uint8."""
    scaled = pred.astype(np.float32) * np.float32(255.0)
    resized = resize_image(scaled, original_size, overfull=True)
    cropped = crop_image(resized, original_size)
    return np.round(cropped).astype(np.uint8)


def _fix_mask(fix_raw: np.ndarray) -> np.ndarray:
    # UEyes fixmaps are 8-bit binary maps; benchmark's fixation_mask uses >127.
    if fix_raw.max() <= 1.0:
        return fix_raw > 0.5
    return fix_raw > 127.0


def _metrics_for_pair(
    pred_u8: np.ndarray,
    pred_float: np.ndarray,
    gt_unit: np.ndarray,
    fix_mask: np.ndarray,
) -> dict[str, float]:
    pred_unit = metrics.as_unit(pred_u8)
    return {
        "cc": metrics.cc(pred_unit, gt_unit),
        "sim": metrics.sim(pred_unit, gt_unit),
        "auc": metrics.auc_judd(pred_u8, fix_mask),
        "nss": metrics.nss(pred_unit, fix_mask),
        "kld": metrics.kld(pred_unit, gt_unit),
    }


def _metrics_grid(pred: np.ndarray, gt_grid: np.ndarray, fix_grid: np.ndarray) -> dict[str, float]:
    fix_mask = fix_grid > 127.0
    pred_unit = np.clip(pred.astype(np.float64), 0.0, 1.0)
    pred_u8 = np.round(pred_unit * 255.0).astype(np.uint8)
    return {
        "cc": metrics.cc(pred_unit, gt_grid),
        "sim": metrics.sim(pred_unit, gt_grid),
        "auc": metrics.auc_judd(pred_u8, fix_mask),
        "nss": metrics.nss(pred_unit, fix_mask),
        "kld": metrics.kld(pred_unit, gt_grid),
    }


def _metric_value(row: dict[str, object], convention: str, key: str) -> float:
    entry = row[convention]
    if not isinstance(entry, dict):
        raise TypeError(f"row has no dict for convention {convention!r}")
    return float(entry[key])


def summarize_convention(
    rows: list[dict[str, object]], convention: str, strict: bool = True
) -> dict[str, object]:
    """Aggregate per-image metrics, counting every non-finite value explicitly.

    With ``strict=True`` (the evaluation default), any non-finite value raises
    instead of silently shrinking the denominator and inflating a gate. With
    ``strict=False`` the summary carries ``n_invalid`` per metric/category and
    means are taken over the finite entries only (never propagating NaN).
    """
    summary: dict[str, object] = {}
    invalid_totals: dict[str, int] = {}
    for key in METRIC_KEYS:
        values = [_metric_value(row, convention, key) for row in rows]
        finite = [v for v in values if math.isfinite(v)]
        n_invalid = len(values) - len(finite)
        invalid_totals[key] = n_invalid
        summary[key] = {
            "mean": statistics.mean(finite) if finite else float("nan"),
            "stdev": statistics.stdev(finite) if len(finite) > 1 else 0.0,
            "n": len(finite),
            "n_invalid": n_invalid,
        }

    by_category: dict[str, dict[str, object]] = {}
    by_category_invalid: dict[str, dict[str, int]] = {}
    for category in sorted({str(row["category"]) for row in rows}):
        subset = [row for row in rows if row["category"] == category]
        category_means: dict[str, object] = {}
        category_invalid: dict[str, int] = {}
        for key in METRIC_KEYS:
            values = [_metric_value(row, convention, key) for row in subset]
            finite = [v for v in values if math.isfinite(v)]
            n_invalid = len(values) - len(finite)
            category_means[key] = statistics.mean(finite) if finite else float("nan")
            if n_invalid:
                category_invalid[key] = n_invalid
        by_category[category] = category_means
        if category_invalid:
            by_category_invalid[category] = category_invalid
    summary["by_category"] = by_category
    if by_category_invalid:
        summary["by_category_invalid"] = by_category_invalid

    if strict:
        bad = {key: count for key, count in invalid_totals.items() if count > 0}
        if bad:
            raise ValueError(
                f"non-finite per-image metrics for convention {convention!r}: {bad} "
                f"(out of {len(rows)} images)"
            )
    return summary


def _resolve_split_config(
    meta: dict | None, seed: int | None, val_fraction: float | None
) -> tuple[int, float]:
    meta_seed = meta.get("seed") if isinstance(meta, dict) else None
    if seed is not None and meta_seed is not None and int(meta_seed) != seed:
        raise ValueError(
            f"checkpoint records seed {meta_seed} but --seed {seed} was requested; "
            "refusing to score on a training-incompatible val split"
        )
    split_seed = int(meta_seed) if meta_seed is not None else (seed if seed is not None else 42)

    meta_fraction = meta.get("val_fraction") if isinstance(meta, dict) else None
    if (
        val_fraction is not None
        and meta_fraction is not None
        and not math.isclose(float(meta_fraction), val_fraction, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError(
            f"checkpoint records val_fraction {meta_fraction} but --val-fraction {val_fraction} "
            "was requested; refusing to score on a training-incompatible val split"
        )
    split_fraction = (
        float(meta_fraction)
        if meta_fraction is not None
        else (val_fraction if val_fraction is not None else 0.1)
    )
    return split_seed, split_fraction


def evaluate(
    weights: Path,
    data_root: Path,
    split: str,
    window: str,
    device: torch.device,
    limit: int | None = None,
    conventions: tuple[str, ...] = ("model_grid", "native"),
    batch_size: int = 8,
    seed: int | None = None,
    val_fraction: float | None = None,
) -> dict[str, object]:
    state_dict, meta = load_checkpoint(weights)
    model = MSINet()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    split_seed, split_val_fraction = _resolve_split_config(meta, seed, val_fraction)
    samples_all = load_samples(data_root, window=window)
    splits = stratified_split(samples_all, val_fraction=split_val_fraction, seed=split_seed)
    samples: list[UISample] = splits[split]
    if limit is not None:
        samples = samples[:limit]
    split_names = "\n".join(sample.name for sample in samples)

    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            images = []
            for sample in chunk:
                image = preprocess_image(load_image_array(sample.image_path), TARGET_SIZE)
                images.append(torch.from_numpy(image).permute(2, 0, 1))
            batch = torch.stack(images).float().to(device)
            preds = model(batch).cpu().numpy()[:, 0]
            for sample, pred in zip(chunk, preds, strict=True):
                original = load_image_array(sample.image_path)
                original_size = (original.shape[0], original.shape[1])
                row: dict[str, object] = {"name": sample.name, "category": sample.category}
                if "native" in conventions:
                    pred_u8 = postprocess_native(pred, original_size)
                    gt_native = metrics.as_unit(load_map_array(sample.heatmap_path))
                    fix_native = _fix_mask(load_map_array(sample.fixmap_path))
                    row["native"] = _metrics_for_pair(pred_u8, pred, gt_native, fix_native)
                if "model_grid" in conventions:
                    gt_grid = metrics.as_unit(preprocess_map(load_map_array(sample.heatmap_path)))
                    fix_grid = preprocess_map(load_map_array(sample.fixmap_path))
                    row["model_grid"] = _metrics_grid(pred, gt_grid, fix_grid)
                rows.append(row)

    result: dict[str, object] = {
        "weights": str(weights),
        "split": split,
        "window": window,
        "split_seed": split_seed,
        "split_val_fraction": split_val_fraction,
        "split_names_sha256": hashlib.sha256(split_names.encode("utf-8")).hexdigest(),
        "n_images": len(rows),
        "checkpoint_meta": meta,
        "conventions": {},
        "per_image": rows,
    }
    for convention in conventions:
        summary = summarize_convention(rows, convention, strict=True)
        result["conventions"][convention] = summary  # type: ignore[index]
    return result


def print_summary(result: dict[str, object]) -> None:
    print(f"checkpoint: {result['weights']}  split={result['split']}  n={result['n_images']}")
    print(f"  split_seed={result.get('split_seed')} val_fraction={result.get('split_val_fraction')}")
    conventions = result["conventions"]
    assert isinstance(conventions, dict)
    for convention, summary in conventions.items():
        assert isinstance(summary, dict)
        parts = []
        for key in METRIC_KEYS:
            entry = summary[key]
            invalid = entry.get("n_invalid", 0) if isinstance(entry, dict) else 0
            suffix = f" invalid={invalid}" if invalid else ""
            parts.append(f"{key}={entry['mean']:.4f}±{entry['stdev']:.3f}{suffix}")
        print(f"  {convention:10s} " + "  ".join(parts))
        by_cat = summary["by_category"]
        assert isinstance(by_cat, dict)
        for category, values in by_cat.items():
            assert isinstance(values, dict)
            print(
                f"    {category:12s} cc={values['cc']:.4f} kld={values['kld']:.4f} "
                f"nss={values['nss']:.4f} sim={values['sim']:.4f} auc={values['auc']:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MSI-Net on UEyes.")
    parser.add_argument("--weights", type=Path, default=Path("weights/msinet_salicon_cpu.pth"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--window", default="3s", choices=["1s", "3s", "7s"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--convention", choices=["native", "model_grid", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None,
                        help="split seed (default: the checkpoint's recorded seed, else 42)")
    parser.add_argument("--val-fraction", type=float, default=None,
                        help="validation fraction (default: the checkpoint's recorded val_fraction, else 0.1)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    conventions = ("model_grid", "native") if args.convention == "both" else (args.convention,)
    result = evaluate(
        args.weights, args.data_root, args.split, args.window, device,
        limit=args.limit, conventions=conventions, batch_size=args.batch_size,
        seed=args.seed, val_fraction=args.val_fraction,
    )
    print_summary(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f">> wrote {args.out}")


if __name__ == "__main__":
    main()

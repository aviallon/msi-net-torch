#!/usr/bin/env python3
"""Evaluate an MSI-Net checkpoint on UEyes over a list of input boxes.

Every box ``(H, W)`` must have both dimensions divisible by 8 (the encoder's
downsampling stride).  Each box is scored under eval_ui's two conventions:

- ``model_grid``: image and GT heatmap/fixmap are aspect-preserving resized and
  padded to the box itself (126 for RGB, 0 for maps); metrics are computed on
  that box grid, with the fixation mask taken as ``fixmap > 127``.
- ``native``: the box prediction is postprocessed back to the screenshot size
  with the same overfull resize + centre crop as eval_ui's native convention and
  compared with the native GT (8-bit prediction, the same metric helpers).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

import eval_ui
import metrics_ui as metrics
from data_ui import (
    DEFAULT_DATA_ROOT,
    UISample,
    load_image_array,
    load_map_array,
    load_samples,
    preprocess_image,
    preprocess_map,
    stratified_split,
)
from msinet_torch import MSINet
from predict import load_checkpoint, select_device

DEFAULT_BOXES: tuple[tuple[int, int], ...] = (
    (240, 320),  # trained box
    (192, 256),  # same aspect, 0.8x (0.75x 180x240 is not divisible by 8; 0.5x 120x160
                 # downscales isolated fixations below the >127 mask for 3/108 images)
    (360, 480),  # same aspect, 1.5x
    (480, 640),  # same aspect, 2x
    (320, 320),  # 1:1
    (288, 512),  # 16:9
    (320, 240),  # portrait 4:3
    (480, 240),  # portrait 2:1
)
CONVENTIONS = ("model_grid", "native")


def validate_box(height: int, width: int) -> tuple[int, int]:
    """Reject boxes MSI-Net's stride-8 encoder cannot produce at input size."""
    if height <= 0 or width <= 0:
        raise ValueError(f"box {height}x{width} must have positive dimensions")
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError(
            f"box {height}x{width} is not divisible by 8; MSI-Net's encoder downsamples by 8 "
            "and an off-grid box returns a map smaller than the input"
        )
    return height, width


def parse_boxes(spec: str) -> list[tuple[int, int]]:
    """Parse ``"240x320,288x512"`` into validated ``(H, W)`` pairs."""
    entries = [token.strip() for token in spec.split(",") if token.strip()]
    if not entries:
        raise ValueError("no boxes given; pass a comma-separated list like 240x320,288x512")
    boxes: list[tuple[int, int]] = []
    for entry in entries:
        if "x" in entry.lower():
            height_text, width_text = entry.lower().split("x", 1)
        else:
            raise ValueError(f"malformed box {entry!r}; expected HxW")
        try:
            height, width = int(height_text), int(width_text)
        except ValueError:
            raise ValueError(f"malformed box {entry!r}; expected HxW") from None
        boxes.append(validate_box(height, width))
    return boxes


def box_label(height: int, width: int) -> str:
    return f"{height}x{width}"


def _evaluate_box(
    model: MSINet,
    device: torch.device,
    samples: list[UISample],
    height: int,
    width: int,
    batch_size: int,
    conventions: tuple[str, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    box = (height, width)
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            images = [
                torch.from_numpy(preprocess_image(load_image_array(sample.image_path), box)).permute(2, 0, 1)
                for sample in chunk
            ]
            batch = torch.stack(images).float().to(device)
            preds = model(batch).cpu().numpy()[:, 0]
            if preds.shape[1:] != box:
                raise ValueError(
                    f"box {box_label(height, width)} returned prediction grid {preds.shape[1:]}, "
                    "not the input box"
                )
            for sample, pred in zip(chunk, preds, strict=True):
                original = load_image_array(sample.image_path)
                original_size = (original.shape[0], original.shape[1])
                row: dict[str, object] = {"name": sample.name, "category": sample.category}
                if "native" in conventions:
                    pred_u8 = eval_ui.postprocess_native(pred, original_size)
                    gt_native = metrics.as_unit(load_map_array(sample.heatmap_path))
                    fix_native = eval_ui._fix_mask(load_map_array(sample.fixmap_path))
                    row["native"] = eval_ui._metrics_for_pair(pred_u8, pred, gt_native, fix_native)
                if "model_grid" in conventions:
                    gt_grid = metrics.as_unit(preprocess_map(load_map_array(sample.heatmap_path), box))
                    fix_grid = preprocess_map(load_map_array(sample.fixmap_path), box)
                    row["model_grid"] = eval_ui._metrics_grid(pred, gt_grid, fix_grid)
                rows.append(row)
    return rows


def _gpu_memory_mb(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    torch.cuda.synchronize(device)
    return (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)),
        float(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)),
    )


def evaluate_multiaspect(
    weights: Path,
    data_root: Path,
    split: str,
    window: str,
    device: torch.device,
    boxes: list[tuple[int, int]] | tuple[tuple[int, int], ...] = DEFAULT_BOXES,
    batch_size: int = 8,
    seed: int | None = None,
    val_fraction: float | None = None,
    limit: int | None = None,
    conventions: tuple[str, ...] = CONVENTIONS,
) -> dict[str, object]:
    validated_boxes = [validate_box(int(h), int(w)) for h, w in boxes]
    if not validated_boxes:
        raise ValueError("box list is empty")

    state_dict, meta = load_checkpoint(weights)
    model = MSINet()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    split_seed, split_val_fraction = eval_ui._resolve_split_config(meta, seed, val_fraction)
    samples_all = load_samples(data_root, window=window)
    splits = stratified_split(samples_all, val_fraction=split_val_fraction, seed=split_seed)
    samples: list[UISample] = splits[split]
    if limit is not None:
        samples = samples[:limit]
    split_names = "\n".join(sample.name for sample in samples)

    box_results: dict[str, object] = {}
    for height, width in validated_boxes:
        label = box_label(height, width)
        if label in box_results:
            raise ValueError(f"duplicate box {label}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        rows = _evaluate_box(model, device, samples, height, width, batch_size, conventions)
        summaries: dict[str, object] = {}
        for convention in conventions:
            summaries[convention] = eval_ui.summarize_convention(rows, convention, strict=True)
        peak_allocated, peak_reserved = _gpu_memory_mb(device)
        box_results[label] = {
            "height": height,
            "width": width,
            "n_images": len(rows),
            "peak_gpu_allocated_mb": peak_allocated,
            "peak_gpu_reserved_mb": peak_reserved,
            "conventions": summaries,
            "per_image": rows,
        }

    return {
        "weights": str(weights),
        "split": split,
        "window": window,
        "split_seed": split_seed,
        "split_val_fraction": split_val_fraction,
        "split_names_sha256": hashlib.sha256(split_names.encode("utf-8")).hexdigest(),
        "n_images": len(samples),
        "checkpoint_meta": meta,
        "box_list": [box_label(h, w) for h, w in validated_boxes],
        "boxes": box_results,
    }


def print_summary(result: dict[str, object]) -> None:
    print(f"checkpoint: {result['weights']}  split={result['split']}  n={result['n_images']}")
    boxes = result["boxes"]
    assert isinstance(boxes, dict)
    for label, box_data in boxes.items():
        assert isinstance(box_data, dict)
        peak = box_data.get("peak_gpu_allocated_mb")
        peak_text = f"  peak_gpu={peak:.1f}MB" if isinstance(peak, float) else ""
        print(f"  box {label}{peak_text}")
        conventions = box_data["conventions"]
        assert isinstance(conventions, dict)
        for convention, summary in conventions.items():
            assert isinstance(summary, dict)
            parts = []
            for key in eval_ui.METRIC_KEYS:
                entry = summary[key]
                assert isinstance(entry, dict)
                parts.append(f"{key}={entry['mean']:.4f}±{entry['stdev']:.3f}")
            print(f"    {convention:10s} " + "  ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MSI-Net on UEyes over several input boxes.")
    parser.add_argument("--weights", type=Path, default=Path("weights/msinet_salicon_cpu.pth"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--window", default="3s", choices=["1s", "3s", "7s"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--boxes",
        default=",".join(box_label(h, w) for h, w in DEFAULT_BOXES),
        help="comma-separated HxW boxes, all divisible by 8",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None,
                        help="split seed (default: the checkpoint's recorded seed, else 42)")
    parser.add_argument("--val-fraction", type=float, default=None,
                        help="validation fraction (default: the checkpoint's recorded val_fraction, else 0.1)")
    parser.add_argument("--convention", choices=["native", "model_grid", "both"], default="both")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    boxes = parse_boxes(args.boxes)
    device = select_device(args.device)
    conventions = CONVENTIONS if args.convention == "both" else (args.convention,)
    result = evaluate_multiaspect(
        args.weights, args.data_root, args.split, args.window, device,
        boxes=boxes, batch_size=args.batch_size, seed=args.seed,
        val_fraction=args.val_fraction, limit=args.limit, conventions=conventions,
    )
    print_summary(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f">> wrote {args.out}")


if __name__ == "__main__":
    main()

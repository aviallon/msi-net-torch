#!/usr/bin/env python3
"""Predict a saliency map for one image with the MSI-Net model.

    uv run predict.py INPUT_IMAGE OUTPUT_IMAGE [--dataset salicon] [--weights PATH]

On a fresh checkout the PyTorch checkpoint is produced automatically (TensorFlow
is pulled into a throw-away environment for that one conversion only); afterwards
the cached ``weights/msinet_<dataset>_cpu.pth`` is reused and this script needs
nothing but numpy, pillow and torch.

Pre- and post-processing mirror ``data.py`` exactly, so the output matches what
``python main.py test`` writes with the original TF 1.13 code.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (dataset dimensions: the original single source of truth)
from msinet_torch import MSINet  # noqa: E402


def _area_weights(in_size: int, out_size: int, dtype: torch.dtype) -> torch.Tensor:
    """TF1 ``resize_area(align_corners=True)`` as a weight matrix.

    This is not the exact area ratio: TF walks the input with a span of
    ``(in-1)/(out-1)`` and averages whatever each span overlaps, whereas
    ``F.interpolate(mode="area")`` uses ``in/out`` (TF's align_corners=False).
    The two differ by up to 126 gray levels at edges, so the matrices are built
    explicitly rather than trusting a torch mode to mean the same thing.
    """
    span = (in_size - 1) / (out_size - 1) if out_size > 1 else float(in_size)
    weights = torch.zeros(out_size, in_size, dtype=dtype)
    for i in range(out_size):
        lo = i * span
        hi = min((i + 1) * span, float(in_size))
        for j in range(int(np.floor(lo)), min(int(np.ceil(hi)), in_size)):
            weights[i, j] = (min(hi, j + 1) - max(lo, j)) / (hi - lo)
    return weights


def resize_image(image: np.ndarray, target_size: tuple[int, int], overfull: bool = False) -> np.ndarray:
    """``data.py::_resize_image``: keep the aspect ratio, AREA when shrinking, BICUBIC when enlarging.

    data.py asks for ``align_corners=True`` in both branches. For bicubic that is
    exactly torch's ``align_corners=True`` (they agree to TF's weight LUT, 5e-4).
    For area it is not any torch mode, hence ``_area_weights``.
    """
    height, width = image.shape[:2]
    height_ratio = target_size[0] / float(height)
    width_ratio = target_size[1] / float(width)
    ratio = max(height_ratio, width_ratio) if overfull else min(height_ratio, width_ratio)

    new_size = tuple(int(np.round(dim * ratio)) for dim in (height, width))
    shrinking = new_size[0] < height or new_size[1] < width

    if image.ndim == 2:
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # 1,1,H,W
    else:
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)  # 1,C,H,W

    if shrinking:
        rows = _area_weights(height, new_size[0], tensor.dtype)
        cols = _area_weights(width, new_size[1], tensor.dtype)
        tensor = torch.matmul(torch.matmul(rows, tensor), cols.t())
    else:
        tensor = F.interpolate(tensor, size=new_size, mode="bicubic", align_corners=True)

    out = tensor.squeeze(0).permute(1, 2, 0) if image.ndim == 3 else tensor.squeeze()
    return np.clip(out.numpy().astype(np.float64), 0.0, 255.0)


def pad_image(image: np.ndarray, target_size: tuple[int, int], value: float) -> np.ndarray:
    """``data.py::_pad_image``: centre the image, floor before and ceil after."""
    height, width = image.shape[:2]
    pad_vertical = (target_size[0] - height) / 2.0
    pad_horizontal = (target_size[1] - width) / 2.0
    pad_top, pad_bottom = int(np.floor(pad_vertical)), int(np.ceil(pad_vertical))
    pad_left, pad_right = int(np.floor(pad_horizontal)), int(np.ceil(pad_horizontal))
    return np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="constant",
        constant_values=value,
    )


def crop_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """``data.py::_crop_image``: cut the centre back out of the (overfull) map."""
    height, width = image.shape[:2]
    crop_top = int(np.floor((height - target_size[0]) / 2.0))
    crop_left = int(np.floor((width - target_size[1]) / 2.0))
    return image[crop_top:crop_top + target_size[0], crop_left:crop_left + target_size[1]]


def ensure_weights(dataset: str, weights: Path) -> Path:
    """Convert (and download) the checkpoint on first use -- one code path, also when offline."""
    if weights.is_file():
        return weights
    if shutil.which("uv") is None:
        raise SystemExit(
            f"{weights} is missing and `uv` is not on PATH, so the checkpoint cannot be built.\n"
            f"Install uv (https://docs.astral.sh/uv/) and re-run, or pass --weights."
        )
    print(f">> {weights.name} not found, converting the published TF graph ...", flush=True)
    subprocess.run(
        ["uv", "run", str(ROOT / "tools" / "convert_weights.py"), "--dataset", dataset, "--out", str(weights)],
        check=True,
    )
    return weights


def main() -> None:
    datasets = sorted("salicon mit1003 cat2000 dutomron pascals osie fiwi".split())

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Predict one saliency map with MSI-Net.",
    )
    parser.add_argument("input", metavar="INPUT_IMAGE", type=Path)
    parser.add_argument("output", metavar="OUTPUT_IMAGE", type=Path)
    parser.add_argument("--dataset", default="salicon", choices=datasets)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    target_size = config.DIMS["image_size_" + args.dataset]
    weights = args.weights or ROOT / "weights" / f"msinet_{args.dataset}_cpu.pth"
    weights = ensure_weights(args.dataset, weights)

    payload = torch.load(weights, map_location="cpu", weights_only=True)
    model = MSINet()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()

    original = np.asarray(Image.open(args.input).convert("RGB")).astype(np.float32)
    original_size = original.shape[:2]

    image = resize_image(original, target_size)
    image = pad_image(image, target_size, 126.0)

    batch = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)
    with torch.inference_mode():
        maps = model(batch)
    saliency = maps[0].squeeze(0).cpu().numpy().astype(np.float64)

    saliency *= 255.0
    saliency = resize_image(saliency, original_size, overfull=True)
    saliency = crop_image(saliency, original_size)
    saliency = np.round(saliency).astype(np.uint8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    suffix = args.output.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        Image.fromarray(saliency).save(args.output, quality=100)
    else:
        Image.fromarray(saliency).save(args.output)  # PNG: lossless

    print(f">> wrote {args.output} ({saliency.shape[1]}x{saliency.shape[0]}) on {device}")


if __name__ == "__main__":
    main()

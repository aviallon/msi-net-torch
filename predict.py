#!/usr/bin/env python3
"""Predict a saliency map for one image with the MSI-Net model.

    uv run predict.py INPUT_IMAGE OUTPUT_IMAGE [--dataset salicon] [--weights PATH]

On a fresh checkout the PyTorch checkpoint is produced automatically (TensorFlow
is pulled into a throw-away environment for that one conversion only); afterwards
the cached ``weights/msinet_<dataset>_cpu.pth`` is reused and this script needs
nothing but numpy, pillow and torch.

Pre- and post-processing mirror ``data.py``, and ``tools/convert_weights.py``
checks them against TensorFlow on every conversion, so the output matches what
``python main.py test`` writes with the original TF 1.13 code.
"""

import argparse
import os
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (dataset dimensions: the original single source of truth)
from msinet_torch import MSINet  # noqa: E402

# (in_size, out_size, dtype) -> interpolation matrix, built once per process.
_AREA_WEIGHTS_CACHE: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}

# What each accelerator was measured at on a 16-core Zen 3 (benchmark/probe/RESULTS.md).
ACCELERATORS = {
    "torch.compile(backend=inductor)": "measured 1.66x, max|Δ| 1 gray level",
    "torch.compile(backend=aot_eager)": "compiler-free fallback, bit-identical to eager",
    "torch.jit.trace + freeze": "measured 1.07x, bit-identical (torch < 2.16)",
    "eager fp32": "the default path",
}


def _area_weights(in_size: int, out_size: int, dtype: torch.dtype) -> torch.Tensor:
    """TF1 ``resize_area(align_corners=True)`` as a weight matrix.

    This is not the exact area ratio: TF walks the input with a span of
    ``(in-1)/(out-1)`` and averages whatever each span overlaps, whereas
    ``F.interpolate(mode="area")`` uses ``in/out`` (TF's align_corners=False).
    The two differ by up to 126 gray levels at edges, so the matrices are built
    explicitly rather than trusting a torch mode to mean the same thing.

    The matrices depend only on the two sizes and the dtype, and every stimulus
    of one run asks for the same target sizes, so they are built once per process
    and shared afterwards: the double python loop is 4.6 ms per image otherwise.
    Callers only read the returned tensor.
    """
    if out_size > in_size:
        # The span formula only describes a shrink: enlarging it would leave input
        # rows unpicked and silently paint a black line into the output.
        raise ValueError(f"_area_weights cannot enlarge {in_size} -> {out_size}")
    key = (in_size, out_size, dtype)
    cached = _AREA_WEIGHTS_CACHE.get(key)
    if cached is not None:
        return cached
    span = (in_size - 1) / (out_size - 1) if out_size > 1 else float(in_size)
    weights = torch.zeros(out_size, in_size, dtype=dtype)
    for i in range(out_size):
        lo = i * span
        hi = min((i + 1) * span, float(in_size))
        for j in range(int(np.floor(lo)), min(int(np.ceil(hi)), in_size)):
            weights[i, j] = (min(hi, j + 1) - max(lo, j)) / (hi - lo)
    _AREA_WEIGHTS_CACHE[key] = weights
    return weights


def resize_image(image: np.ndarray, target_size: tuple[int, int], overfull: bool = False) -> np.ndarray:
    """``data.py::_resize_image``: keep the aspect ratio, AREA when shrinking, BICUBIC when enlarging.

    data.py asks for ``align_corners=True`` in both branches. For bicubic that is
    exactly torch's ``align_corners=True`` (they agree to TF's weight LUT, 5e-4).
    For area it is not any torch mode, hence ``_area_weights``.

    The dtype is preserved, like data.py: float32 goes in, float32 comes out.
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

    out = tensor.squeeze(0).permute(1, 2, 0) if image.ndim == 3 else tensor.squeeze(0).squeeze(0)
    return np.clip(out.numpy(), 0.0, 255.0)


def stretch_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Anisotropic resize to exactly ``target_size`` (no pad), stretch-control geometry.

    Each axis that shrinks uses the same TF-compatible AREA weight matrix as
    ``resize_image``; each axis that grows uses bicubic (align_corners=True).  The
    axes are resampled independently so the source aspect ratio changes, and the
    same call is made on stimuli and maps so their coordinates stay aligned.
    """
    target_height, target_width = int(target_size[0]), int(target_size[1])
    if target_height <= 0 or target_width <= 0:
        raise ValueError(f"target_size {target_size} must have positive dimensions")
    height, width = image.shape[:2]

    if image.ndim == 2:
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # 1,1,H,W
    else:
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)  # 1,C,H,W

    if target_height <= height:
        rows = _area_weights(height, target_height, tensor.dtype)
        tensor = torch.matmul(rows, tensor)
    else:
        tensor = F.interpolate(tensor, size=(target_height, width), mode="bicubic", align_corners=True)

    if target_width <= width:
        cols = _area_weights(width, target_width, tensor.dtype)
        tensor = torch.matmul(tensor, cols.t())
    else:
        tensor = F.interpolate(
            tensor, size=(tensor.shape[2], target_width), mode="bicubic", align_corners=True
        )

    out = tensor.squeeze(0).permute(1, 2, 0) if image.ndim == 3 else tensor.squeeze(0).squeeze(0)
    return np.clip(out.numpy(), 0.0, 255.0)


def pad_image(image: np.ndarray, target_size: tuple[int, int], value: float) -> np.ndarray:
    """``data.py::_pad_image``: centre the image, floor before and ceil after."""
    height, width = image.shape[:2]
    pad_vertical = (target_size[0] - height) / 2.0
    pad_horizontal = (target_size[1] - width) / 2.0
    pad_top, pad_bottom = int(np.floor(pad_vertical)), int(np.ceil(pad_vertical))
    pad_left, pad_right = int(np.floor(pad_horizontal)), int(np.ceil(pad_horizontal))
    channel_pad = ((0, 0),) * (image.ndim - 2)
    return np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right), *channel_pad),
        mode="constant",
        constant_values=value,
    )


def crop_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """``data.py::_crop_image``: cut the centre back out of the (overfull) map."""
    height, width = image.shape[:2]
    crop_top = int(np.floor((height - target_size[0]) / 2.0))
    crop_left = int(np.floor((width - target_size[1]) / 2.0))
    return image[crop_top:crop_top + target_size[0], crop_left:crop_left + target_size[1]]


def validate_input(path: Path) -> None:
    """Fail fast on an unreadable input, before the costly checkpoint work.

    Decoding is done here rather than later so a typo or a mislabelled file exits
    in milliseconds instead of after a 92 MB download.
    """
    if not path.exists():
        raise SystemExit(f"error: input image not found: {path}")
    if not path.is_file():
        raise SystemExit(f"error: input image is not a file: {path}")
    try:
        with Image.open(path) as probe:
            probe.load()  # decode now: a corrupt file must fail here, not mid-pipeline
    except Exception as exc:  # UnidentifiedImageError, truncated data, bomb, ...
        raise SystemExit(f"error: cannot decode input image: {path} ({exc})") from None


def validate_output(path: Path) -> None:
    """The destination must be writable. Nothing is created here, on purpose."""
    if path.exists():
        if path.is_dir():
            raise SystemExit(f"error: output path is a directory: {path}")
        if not os.access(path, os.W_OK):
            raise SystemExit(f"error: output file is not writable: {path}")
        return
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise SystemExit(f"error: cannot create the output directory of: {path}")
    if not os.access(ancestor, os.W_OK | os.X_OK):
        raise SystemExit(f"error: cannot write to output directory: {ancestor}")


def checkpoint_path(args: argparse.Namespace) -> Path:
    """Where the checkpoint lives: ``--weights`` or ``weights/msinet_<dataset>_cpu.pth``."""
    if args.weights is not None:
        return args.weights
    return ROOT / "weights" / f"msinet_{args.dataset or 'salicon'}_cpu.pth"


def ensure_weights(dataset: str, weights: Path, explicit: bool) -> Path:
    """Convert (and download) the checkpoint on first use -- one code path, also when offline."""
    if weights.is_file():
        return weights
    if explicit:
        raise SystemExit(
            f"{weights} does not exist.\n"
            f"Build it with: uv run tools/convert_weights.py --dataset {dataset} --out {weights}"
        )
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


def load_checkpoint(path: Path) -> tuple[dict, dict | None]:
    """Read a converted checkpoint, turning every failure into an actionable message."""
    if path.stat().st_size == 0:
        raise SystemExit(f"{path} is empty. Delete it and re-run to convert it again.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt zip, truncated pickle, unpicklable payload
        raise SystemExit(
            f"{path} could not be read as a PyTorch checkpoint ({type(exc).__name__}: {exc}).\n"
            f"Delete it and re-run to convert it again."
        ) from None
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise SystemExit(f"{path} has no 'state_dict'. Delete it and re-run to convert it again.")
    meta = payload.get("meta")
    return payload["state_dict"], meta if isinstance(meta, dict) else None


FINE_TUNE_DATASETS = ("ueyes",)


def resolve_dataset(dataset_arg: str | None, meta: dict | None) -> tuple[str, tuple[int, int]]:
    """Pick the dataset whose dims the model must be fed, refusing every ambiguity."""
    meta_dataset = meta.get("dataset") if meta else None
    if meta_dataset is not None and dataset_arg is not None and dataset_arg != meta_dataset:
        raise SystemExit(
            f"The checkpoint holds the '{meta_dataset}' model, but --dataset {dataset_arg} was requested.\n"
            f"Drop --dataset (the checkpoint names its own dataset), or pass the {dataset_arg} checkpoint."
        )
    dataset = dataset_arg or meta_dataset or "salicon"
    known = sorted({*[key[len("image_size_"):] for key in config.DIMS], *FINE_TUNE_DATASETS})
    if dataset not in config.DIMS and dataset not in FINE_TUNE_DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; known: {known}")

    meta_dims = tuple(meta["dims"]) if meta and meta.get("dims") else None
    if meta_dims is not None and len(meta_dims) != 2:
        raise SystemExit(f"checkpoint metadata has invalid dims {meta_dims!r}")
    if dataset in FINE_TUNE_DATASETS:
        dims = (int(meta_dims[0]), int(meta_dims[1])) if meta_dims else (240, 320)
        if meta_dims is None:
            print(f">> warning: the checkpoint carries no dims, assuming '{dataset}' at {dims[0]}x{dims[1]}")
        return dataset, dims

    config_dims = config.DIMS[f"image_size_{dataset}"]
    dims = (int(config_dims[0]), int(config_dims[1]))
    if meta_dims is not None and meta_dims != dims:
        raise SystemExit(
            f"The checkpoint was built for {meta_dims[0]}x{meta_dims[1]} but config.py says "
            f"{dataset} is {dims[0]}x{dims[1]}.\nOne of the two is stale; refusing to predict on the wrong grid."
        )
    if meta is None:
        print(f">> warning: the checkpoint carries no metadata, assuming '{dataset}' at {dims[0]}x{dims[1]}")
    elif not meta.get("verified", False):
        print(">> warning: this checkpoint was written with --skip-check, it was never compared against TF")
    return dataset, meta_dims or dims


def select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but torch reports no CUDA device; use --device cpu.")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_threads(threads: int | None) -> None:
    """``--threads``: torch's own default is left alone unless the user names a count."""
    if threads is None:
        return
    if threads < 1:
        raise SystemExit(f"error: --threads must be at least 1, got {threads}")
    torch.set_num_threads(threads)
    print(f">> torch intra-op threads: {torch.get_num_threads()}", flush=True)


def one_line(exc: BaseException, limit: int = 240) -> str:
    """One readable line: the innermost cause, which is where the failure really sits.

    An inductor failure is a multi-page stack whose own message is Dynamo
    boilerplate wrapped around the one thing that matters (``No such file or
    directory: 'openssl'``). The chain is walked to that cause, and both types are
    named when they differ.
    """
    root, seen = exc, {id(exc)}
    for _ in range(16):
        nxt = root.__cause__ or root.__context__
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(nxt))
        root = nxt
    text = " ".join(str(root).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    innermost = f"{type(root).__name__}: {text or 'no message'}"
    return innermost if root is exc else f"{type(exc).__name__} <- {innermost}"


def trace_and_freeze(model: torch.nn.Module, example: torch.Tensor) -> torch.nn.Module:
    """``torch.jit.trace`` + ``freeze``: only available on torch < 2.16.

    A measured lever of its own (1.074x on this model, bit-identical to the fp32
    eager map) when the API exists. Tracing specialises to the example batch's
    shape, which is sound here because the CLI traces on the very batch it then
    runs once.
    """
    if not (hasattr(torch.jit, "trace") and hasattr(torch.jit, "freeze")):
        raise RuntimeError("torch.jit.trace/freeze are not available in this torch build")
    # torch.jit is deprecated in favour of torch.compile in this torch, and this
    # path exists precisely because torch.compile is unavailable: its warning
    # would only tell the user to do what they already tried.
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        traced = torch.jit.trace(model, example, strict=False)  # type: ignore[attr-defined]
        return torch.jit.freeze(traced.eval())  # type: ignore[attr-defined]


def infer(model: torch.nn.Module, batch: torch.Tensor, compile_mode: str) -> torch.Tensor:
    """One forward pass, with ``--compile`` applied as far as this host allows.

    Each candidate is built and called on the real batch exactly once, so a
    fallback costs no extra inference. ``none`` (the default) has a single
    candidate: the fp32 eager call this CLI has always made, unchanged.
    """
    candidates: list[tuple[str, Callable[[], torch.nn.Module]]] = []
    if compile_mode == "inductor":
        # Measured on this model: inductor 1.66x with max|Δ| 1 gray level; the
        # compiler-free aot_eager fallback is bit-identical to eager. torch 2.16
        # removed torch.jit.trace/freeze, so that candidate is gated on the API.
        candidates.append(
            ("torch.compile(backend=inductor)", lambda: cast(torch.nn.Module, torch.compile(model, backend="inductor")))
        )
        candidates.append(
            (
                "torch.compile(backend=aot_eager)",
                lambda: cast(torch.nn.Module, torch.compile(model, backend="aot_eager")),
            )
        )
        if hasattr(torch.jit, "trace") and hasattr(torch.jit, "freeze"):
            candidates.append(("torch.jit.trace + freeze", lambda: trace_and_freeze(model, batch)))
    candidates.append(("eager fp32", lambda: model))

    def report(message: str) -> None:
        if compile_mode != "none":
            print(message, flush=True)

    for index, (label, build) in enumerate(candidates):
        try:
            ready = build()
            with torch.inference_mode():
                maps = ready(batch)
        except Exception as exc:  # noqa: BLE001 - a toolchain failure is the case this handles
            if index + 1 == len(candidates):
                raise
            report(f">> {label} is not usable on this machine ({one_line(exc)})")
            if label == "torch.compile(backend=inductor)":
                report(">> inductor needs a wrapped C++ compiler and the openssl CLI: on NixOS, "
                       "nix shell nixpkgs#gcc nixpkgs#openssl -c uv run predict.py ...")
            if candidates[index + 1][0] == "eager fp32":
                report(">> continuing eagerly instead: same map, the default fp32 speed")
            else:
                report(f">> falling back to {candidates[index + 1][0]}")
            continue
        report(f">> accelerator: {label} ({ACCELERATORS[label]})")
        return maps
    raise AssertionError("unreachable: the eager candidate does not fall back")


def main() -> None:
    datasets = sorted({*[key[len("image_size_"):] for key in config.DIMS], *FINE_TUNE_DATASETS})

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Predict one saliency map with MSI-Net.",
    )
    parser.add_argument("input", metavar="INPUT_IMAGE", type=Path)
    parser.add_argument("output", metavar="OUTPUT_IMAGE", type=Path)
    parser.add_argument("--dataset", default=None, choices=datasets,
                        help="dataset whose checkpoint and input size to use (default: salicon, or the "
                             "checkpoint's own dataset when --weights names one)")
    parser.add_argument("--weights", type=Path, default=None,
                        help="checkpoint to use (default: weights/msinet_<dataset>_cpu.pth)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=None, metavar="N",
                        help="torch intra-op threads; on a 16-core Zen 3 this model is 1.24x faster "
                             "at 8 than at 16 (298 vs 370 ms per image), and 1.04x faster at 8 with "
                             "--compile on; 16 is right for TranSalNet, and 32 loses everywhere "
                             "(0.63-0.72x). Default: torch's own choice")
    parser.add_argument("--compile", dest="compile_mode", default="none", choices=["none", "inductor"],
                        help="compile the model with torch.compile(backend='inductor'), 1.66x here; "
                             "it builds on the first image, so that image costs 10.2 s at the command "
                             "line instead of 1.4 s (3.6 s once the kernel cache is warm), and it "
                             "pays off from ~12 images up. Default: none (plain fp32 eager, unchanged)")
    args = parser.parse_args()

    validate_input(args.input)
    validate_output(args.output)
    set_threads(args.threads)

    device = select_device(args.device)
    weights = checkpoint_path(args)
    weights = ensure_weights(args.dataset or "salicon", weights, explicit=args.weights is not None)

    state_dict, meta = load_checkpoint(weights)
    dataset, target_size = resolve_dataset(args.dataset, meta)

    model = MSINet()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    original = np.asarray(Image.open(args.input).convert("RGB")).astype(np.float32)
    original_size = original.shape[:2]

    image = resize_image(original, target_size)
    image = pad_image(image, target_size, 126.0)

    batch = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    maps = infer(model, batch, args.compile_mode)
    saliency = maps[0, 0].numpy().copy()  # data.py keeps the saliency map in float32

    # postprocess_saliency_map: overfull resize, centre crop, round, 8-bit grayscale.
    saliency *= np.float32(255.0)
    saliency = resize_image(saliency, original_size, overfull=True)
    saliency = crop_image(saliency, original_size)
    saliency = np.round(saliency).astype(np.uint8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.output.suffix.lower() in (".jpg", ".jpeg"):
            Image.fromarray(saliency).save(args.output, quality=100)
        else:
            Image.fromarray(saliency).save(args.output)  # PNG: lossless
    except OSError as exc:
        raise SystemExit(f"error: cannot write output image: {args.output} ({exc})") from None

    print(f">> wrote {args.output} ({saliency.shape[1]}x{saliency.shape[0]}) "
          f"with the {dataset} model on {device}")


if __name__ == "__main__":
    main()

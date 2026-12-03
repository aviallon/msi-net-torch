#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.12"
# dependencies = ["tensorflow-cpu==2.15.0", "gdown", "numpy<2", "pillow", "torch"]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu" }]
# ///
"""Convert an MSI-Net frozen GraphDef into a PyTorch ``.pth`` checkpoint.

The authors published the trained models only as frozen TF 1.13 graphs, so the
weights have to be lifted out of the ``Const`` nodes once.  This script runs
TensorFlow in its own PEP 723 environment (uv fetches it on demand), imports the
real ``msinet_torch.MSINet`` and the real ``predict.py`` -- never a copy of
either -- and then proves the port by running both against TensorFlow:

* the frozen graph vs the module, on the dataset's own size, an odd feature grid
  and a non-multiple-of-8 size;
* ``predict.py``'s resize/pad/crop vs TF's own kernels, on synthetic edges, a
  smooth gradient and a real photograph, plus the whole pipeline end to end.

The downloaded ``.pb`` is kept next to the ``.pth`` (both under ``weights/``,
git-ignored): it is what a re-verification needs, and the self-check is free to
re-run against it.
"""

import argparse
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402  (no imports of its own, so this is safe in any env)
from msinet_torch import MSINet  # noqa: E402

# Google Drive file ids, copied verbatim from download.py::download_pretrained_weights.
# Only the _cpu graphs are listed on purpose: there is no installable GPU
# TensorFlow here, so a _gpu graph could never be executed or verified.
DRIVE_IDS = {
    "salicon": "1Xy9C72pcA8DO4CY0rc6B7wsuE9L9DDZY",
    "mit1003": "1jsESjYtsTvkMqKftA4rdstfB7mSYw5Ec",
    "cat2000": "1XxaEx7xxD6rHasQTa-VY7T7eVpGhMxuV",
    "dutomron": "14tuRZpKi8LMDKRHNVUylu6RuAaXLjHTa",
    "pascals": "1af9IvBqFamKWx64Ror6ALivuKNioOVIf",
    "osie": "1JD1tvAqZGxj_gEGmIfoxb9dTe5HOaHj1",
    "fiwi": "19qj9nAjd5gVHLB71oRn_YfYDw5n4Uf2X",
}

# Derived from config.py so the size the self-check verifies can never drift from
# the size predict.py feeds the model.
DIMS = {key[len("image_size_"):]: tuple(value) for key, value in config.DIMS.items()}
assert set(DIMS) == set(DRIVE_IDS), f"config.DIMS / DRIVE_IDS disagree: {set(DIMS) ^ set(DRIVE_IDS)}"

# The model output is float32 sums, so a ulp-level difference is expected; TF's
# legacy bicubic also quantises its cubic weights into a 128-entry table, which
# costs up to ~0.5 gray level on a hard edge.  Anything above these is a real bug.
TOLERANCE = 1e-4
RESIZE_TOLERANCE = {"area": 5e-2, "bicubic": 5e-1}
END_TO_END_TOLERANCE = 1  # gray level, after rounding to uint8


def tf_node_path(key: str) -> str:
    """State-dict key -> TF node path, e.g. ``aspp_conv1_3.weight`` -> ``aspp/conv1_3/kernel``."""
    param, _, kind = key.rpartition(".")
    if kind not in ("weight", "bias"):
        raise KeyError(f"unexpected state-dict entry {key!r}")
    suffix = "kernel" if kind == "weight" else "bias"
    if param.startswith("aspp_"):
        scope = "aspp/" + param[len("aspp_"):]
    elif param.startswith("decoder_"):
        scope = "decoder/" + param[len("decoder_"):]
    else:
        scope = param.split("_")[0] + "/" + param
    return f"{scope}/{suffix}"


def download_graph(dataset: str, weights_dir: Path) -> Path:
    """Fetch and extract ``model_<dataset>_cpu.pb``; returns its path."""
    pb = weights_dir / f"model_{dataset}_cpu.pb"
    if pb.is_file():
        print(f">> reusing {pb}")
        return pb

    import gdown

    weights_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={DRIVE_IDS[dataset]}&export=download"
    archive = weights_dir / "tmp.zip"
    print(f">> downloading model_{dataset}_cpu ...", flush=True)
    started = time.time()
    result = gdown.download(url, str(archive), quiet=True)
    if result is None or not archive.is_file() or archive.stat().st_size == 0:
        raise RuntimeError(f"download failed for {url}")
    print(f"   {archive.stat().st_size / 1e6:.1f} MB in {time.time() - started:.1f}s")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(weights_dir)
    archive.unlink()
    if not pb.is_file():
        raise RuntimeError(f"{pb.name} missing from the archive")
    return pb


def tf1():
    """TF 1.13 semantics: graph mode, no eager, and the legacy kernels."""
    import tensorflow as tf

    tf.compat.v1.disable_v2_behavior()
    return tf


def read_consts(pb: Path) -> dict[str, np.ndarray]:
    """Every ``Const`` node of the GraphDef, as numpy arrays keyed by node name."""
    tf = tf1()

    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(pb.read_bytes())
    consts = {}
    for node in graph_def.node:
        if node.op != "Const" or "value" not in node.attr:
            continue
        try:
            consts[node.name] = tf.make_ndarray(node.attr["value"].tensor).copy()
        except ValueError:
            continue  # non-numeric consts (shapes, strings) are not parameters
    print(f">> {len(graph_def.node)} graph nodes, {len(consts)} Const tensors")
    return consts


def build_state_dict(model: MSINet, consts: dict[str, np.ndarray]) -> dict:
    """Map the GraphDef onto the module, asserting every parameter is found."""
    state = {}
    missing, wrong_shape = [], []
    for key, expected in model.state_dict().items():
        node = tf_node_path(key)
        if node not in consts:
            missing.append(f"{key} ({node})")
            continue
        value = consts[node]
        if key.endswith(".weight"):
            # HWIO -> OIHW: the only layout change the port needs.
            value = np.transpose(value, (3, 2, 0, 1))
        if tuple(value.shape) != tuple(expected.shape):
            wrong_shape.append(f"{key}: torch {tuple(expected.shape)} vs tf {tuple(value.shape)}")
            continue
        state[key] = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
    if missing or wrong_shape:
        raise SystemExit(
            "state dict incomplete, refusing to write a half-converted checkpoint:\n  "
            + "\n  ".join(missing + wrong_shape)
        )
    return state


def tf_run(build):
    """Evaluate one tensor built against the TF1 op set (graph mode)."""
    tf = tf1()
    graph = tf.Graph()
    with graph.as_default():
        tensor = build(tf)
    with tf.compat.v1.Session(graph=graph) as sess:
        return sess.run(tensor)


def tf_output(pb: Path, images: np.ndarray) -> np.ndarray:
    """Run the frozen graph on an NHWC batch of 0..255 RGB floats."""
    tf = tf1()
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(pb.read_bytes())
    graph = tf.Graph()
    with graph.as_default():
        # import_graph_def prefixes every name with the default scope "import/".
        [output] = tf.compat.v1.import_graph_def(graph_def, return_elements=["output:0"])
    with tf.compat.v1.Session(graph=graph) as sess:
        return sess.run(output, feed_dict={"import/input:0": images})


def torch_output(model: MSINet, images: np.ndarray) -> np.ndarray:
    """Run the port on the same NHWC batch; returns its output in NHWC too."""
    tensor = torch.from_numpy(np.transpose(images, (0, 3, 1, 2)).copy())
    with torch.inference_mode():
        maps = model(tensor)
    return maps.numpy().transpose(0, 2, 3, 1)


# --- TF references for predict.py's hand-written pre/post-processing -----------
# data.py's geometry (aspect-preserving ratio, shrink test, floor/ceil padding) is
# transcribed here; the interpolation/padding itself is done by TF's own kernels,
# so what is compared is predict.py against TensorFlow, not against a copy of
# predict.py.  tf.compat.v1.image.resize_* are the TF 1.13 legacy kernels.


def tf_resize(image: np.ndarray, target_size: tuple[int, int], overfull: bool = False):
    """Returns (resized HWC array, which TF kernel was used)."""
    height, width = image.shape[:2]
    height_ratio = target_size[0] / float(height)
    width_ratio = target_size[1] / float(width)
    ratio = max(height_ratio, width_ratio) if overfull else min(height_ratio, width_ratio)
    new_size = [int(np.round(dim * ratio)) for dim in (height, width)]
    shrinking = height > new_size[0] or width > new_size[1]
    op = "resize_area" if shrinking else "resize_bicubic"

    def build(tf):
        kernel = getattr(tf.compat.v1.image, op)
        return kernel(tf.constant(image[None]), new_size, align_corners=True)

    return tf_run(build)[0], op


def tf_pad(image: np.ndarray, target_size: tuple[int, int], value: float) -> np.ndarray:
    height, width = image.shape[:2]
    pad_vertical = (target_size[0] - height) / 2.0
    pad_horizontal = (target_size[1] - width) / 2.0
    pad_top, pad_bottom = int(np.floor(pad_vertical)), int(np.ceil(pad_vertical))
    pad_left, pad_right = int(np.floor(pad_horizontal)), int(np.ceil(pad_horizontal))

    def build(tf):
        return tf.pad(tf.constant(image[None]),
                      [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]],
                      constant_values=value)

    return tf_run(build)[0]


def tf_crop(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    crop_top = int(np.floor((height - target_size[0]) / 2.0))
    crop_left = int(np.floor((width - target_size[1]) / 2.0))

    def build(tf):
        return tf.slice(tf.constant(image[None]), [0, crop_top, crop_left, 0],
                        [1, target_size[0], target_size[1], image.shape[2]])

    return tf_run(build)[0]


def step_edge(shape: tuple[int, int], axis: str) -> np.ndarray:
    """Left (or top) half 0, the rest 255: the case an edge row exposes."""
    rows, cols = shape
    image = np.zeros((rows, cols, 3), dtype=np.float32)
    if axis == "cols":
        image[:, cols // 2:] = 255.0
    else:
        image[rows // 2:, :] = 255.0
    return image


def gradient(shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    ramp = np.linspace(0.0, 255.0, cols, dtype=np.float32)
    column = np.linspace(0.0, 255.0, rows, dtype=np.float32)[:, None]
    return np.repeat(((ramp[None, :] + column) / 2.0)[:, :, None], 3, axis=2)


def self_check(pb: Path, model: MSINet, dims: tuple[int, int]) -> None:
    """Compare the module against the frozen graph on three input geometries."""
    cases = [("dataset", dims), ("odd-grid", (248, 312)), ("odd", (231, 307))]
    failures = []
    for label, (height, width) in cases:
        rng = np.random.default_rng(0)
        images = (rng.random((1, height, width, 3)) * 255.0).astype(np.float32)
        reference = tf_output(pb, images)
        produced = torch_output(model, images)
        if reference.shape != produced.shape:
            raise SystemExit(f"[{label}] shape mismatch: tf {reference.shape} vs torch {produced.shape}")
        diff = float(np.abs(reference - produced).max())
        print(
            f"[{label}] input {height}x{width} -> output {reference.shape[1]}x{reference.shape[2]}"
            f" (feature grid {reference.shape[1] // 8}x{reference.shape[2] // 8})"
            f"  max|tf - torch| = {diff:.3e}  mean = {float(np.abs(reference - produced).mean()):.3e}"
        )
        if diff > TOLERANCE:
            failures.append(f"{label}: {diff:.3e} > {TOLERANCE:g}")
    if failures:
        raise SystemExit("SELF-CHECK FAILED: " + "; ".join(failures))
    print(f"   model self-check passed (tolerance {TOLERANCE:g})")


def preprocessing_check(pb: Path, model: MSINet, dims: tuple[int, int]) -> None:
    """Compare predict.py's resize/pad/crop, and the whole pipeline, against TF."""
    from PIL import Image

    import predict

    failures = []
    real = np.asarray(Image.open(ROOT / "figures" / "results.jpg").convert("RGB")).astype(np.float32)

    resize_cases = [
        ("step edge cols 640x480 -> 240x320", step_edge((480, 640), "cols"), (240, 320)),
        ("step edge rows 640x480 -> 240x320", step_edge((480, 640), "rows"), (240, 320)),
        ("gradient 1920x1080 -> 216x384", gradient((1080, 1920)), (216, 384)),
        ("gradient 831x991 -> 481x639", gradient((831, 991)), (481, 639)),
        ("step edge 640x480 -> 480x640 (identity)", step_edge((480, 640), "cols"), (480, 640)),
        (f"photo {real.shape[1]}x{real.shape[0]} -> {dims[1]}x{dims[0]}", real, dims),
    ]
    for label, image, target in resize_cases:
        reference, op = tf_resize(image, target)
        produced = predict.resize_image(image, target)
        if reference.shape != produced.shape:
            raise SystemExit(f"[{label}] shape mismatch: tf {reference.shape} vs predict {produced.shape}")
        diff = float(np.abs(reference.astype(np.float64) - produced.astype(np.float64)).max())
        kind = "area" if op == "resize_area" else "bicubic"
        print(f"[resize {kind:7s}] {label}: -> {produced.shape[0]}x{produced.shape[1]} (HxW)"
              f"  max|tf - predict| = {diff:.3e}  (tol {RESIZE_TOLERANCE[kind]:g})")
        if diff > RESIZE_TOLERANCE[kind]:
            failures.append(f"resize {label}: {diff:.3e}")

    # Padding and cropping are pure copies, so they must agree exactly.
    padded_source = gradient((227, 101))  # odd mismatch in both axes: 6/7 and 109/110
    reference = tf_pad(padded_source, dims, 126.0)
    produced = predict.pad_image(padded_source, dims, 126.0)
    same = reference.shape == produced.shape and np.array_equal(reference, produced)
    print(f"[pad           ] 227x101 -> {dims[0]}x{dims[1]}: constant 126, floor/ceil split"
          f"  identical = {same}")
    if not same:
        failures.append(f"pad: max|d| = {np.abs(reference - produced).max():.3e}")

    cropped_source = gradient((485, 645))[:, :, :1]  # odd mismatch: 2 rows / 2 columns off
    reference = tf_crop(cropped_source, dims)
    produced = predict.crop_image(cropped_source, dims)
    same = reference.shape == produced.shape and np.array_equal(reference, produced)
    print(f"[crop          ] 485x645 -> {dims[0]}x{dims[1]}: centre crop  identical = {same}")
    if not same:
        failures.append(f"crop: max|d| = {np.abs(reference - produced).max():.3e}")

    # Whole pipeline on one array: resize -> pad -> graph -> x255 -> resize -> crop -> uint8.
    reference_input = tf_pad(tf_resize(real, dims)[0], dims, 126.0)
    produced_input = predict.pad_image(predict.resize_image(real, dims), dims, 126.0)
    reference_map = tf_output(pb, reference_input[None].astype(np.float32))[0, :, :, 0] * 255.0
    with torch.inference_mode():
        produced_map = model(torch.from_numpy(produced_input[None].transpose(0, 3, 1, 2).copy()))
    produced_map = np.array(produced_map[0, 0]) * np.float32(255.0)

    original_size = real.shape[:2]
    reference_final = tf_crop(tf_resize(reference_map[..., None].astype(np.float32), original_size,
                                        overfull=True)[0], original_size)[..., 0]
    produced_final = predict.crop_image(
        predict.resize_image(produced_map, original_size, overfull=True), original_size)
    reference_bytes = np.round(reference_final).astype(np.uint8)
    produced_bytes = np.round(produced_final).astype(np.uint8)
    differing = int((reference_bytes != produced_bytes).sum())
    worst = int(np.abs(reference_bytes.astype(int) - produced_bytes.astype(int)).max())
    print(f"[end to end    ] photo -> {original_size[0]}x{original_size[1]} uint8:"
          f" differing pixels = {differing}/{reference_bytes.size}  max|tf - predict| = {worst}"
          f"  (tol {END_TO_END_TOLERANCE})")
    if worst > END_TO_END_TOLERANCE:
        failures.append(f"end to end: {worst} > {END_TO_END_TOLERANCE}")

    if failures:
        raise SystemExit("PREPROCESSING CHECK FAILED: " + "; ".join(failures))
    print("   preprocessing self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dataset", default="salicon", choices=sorted(DRIVE_IDS))
    parser.add_argument("--out", default=None, help="output .pth (default weights/msinet_<dataset>_cpu.pth)")
    parser.add_argument("--skip-check", action="store_true", help="convert without the TF/torch comparison")
    args = parser.parse_args()

    dims = DIMS[args.dataset]
    weights_dir = ROOT / "weights"
    pb = download_graph(args.dataset, weights_dir)
    out = Path(args.out) if args.out else weights_dir / f"msinet_{args.dataset}_cpu.pth"

    model = MSINet()
    consts = read_consts(pb)
    state = build_state_dict(model, consts)
    n_params = sum(t.numel() for t in state.values())
    print(f">> {len(state)} parameters / {n_params} values matched")
    model.load_state_dict(state, strict=True)
    model.eval()

    # Prove the port before publishing the checkpoint, so a bad conversion can
    # never be cached and picked up by predict.py.
    if not args.skip_check:
        self_check(pb, model, dims)
        preprocessing_check(pb, model, dims)

    payload = {
        "state_dict": state,
        "meta": {
            "dataset": args.dataset,
            "dims": dims,
            "source": f"model_{args.dataset}_cpu.pb (drive id {DRIVE_IDS[args.dataset]})",
            "n_params": n_params,
            "verified": not args.skip_check,
        },
    }
    tmp = out.with_suffix(f".pth.tmp{os.getpid()}")
    torch.save(payload, tmp)
    shutil.move(tmp, out)  # atomic: the runtime path never sees a partial file
    print(f">> wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

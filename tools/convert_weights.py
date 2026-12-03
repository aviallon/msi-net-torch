#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.12"
# dependencies = ["tensorflow-cpu==2.15.0", "gdown", "numpy<2", "torch"]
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
real ``msinet_torch.MSINet`` -- never a copy of it -- and then proves the port by
running both implementations on the same inputs.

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

DIMS = {  # config.DIMS, keyed the way the checkpoint names them
    "salicon": (240, 320),
    "mit1003": (360, 360),
    "cat2000": (216, 384),
    "dutomron": (360, 360),
    "pascals": (360, 360),
    "osie": (240, 320),
    "fiwi": (216, 384),
}

TOLERANCE = 1e-4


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


def read_consts(pb: Path) -> dict[str, np.ndarray]:
    """Every ``Const`` node of the GraphDef, as numpy arrays keyed by node name."""
    import tensorflow as tf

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


def tf_output(pb: Path, images: np.ndarray) -> np.ndarray:
    """Run the frozen graph on an NHWC batch of 0..255 RGB floats."""
    import tensorflow as tf

    tf.compat.v1.disable_v2_behavior()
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


def self_check(pb: Path, model: MSINet, weights: dict) -> None:
    """Compare TF and torch on the dataset size and on an odd, non-multiple-of-8 size."""
    model.load_state_dict(weights, strict=True)
    model.eval()

    cases = [("dataset", DIMS_CURRENT), ("odd", (231, 307))]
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
            f"  max|tf - torch| = {diff:.3e}  mean = {float(np.abs(reference - produced).mean()):.3e}"
        )
        if diff > TOLERANCE:
            failures.append(f"{label}: {diff:.3e} > {TOLERANCE:g}")
    if failures:
        raise SystemExit("SELF-CHECK FAILED: " + "; ".join(failures))
    print(f"   self-check passed (tolerance {TOLERANCE:g})")


DIMS_CURRENT = (240, 320)  # set from --dataset in main(), read by self_check()


def main() -> None:
    global DIMS_CURRENT

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dataset", default="salicon", choices=sorted(DRIVE_IDS))
    parser.add_argument("--out", default=None, help="output .pth (default weights/msinet_<dataset>_cpu.pth)")
    parser.add_argument("--skip-check", action="store_true", help="convert without the TF/torch comparison")
    args = parser.parse_args()

    DIMS_CURRENT = DIMS[args.dataset]
    weights_dir = ROOT / "weights"
    pb = download_graph(args.dataset, weights_dir)
    out = Path(args.out) if args.out else weights_dir / f"msinet_{args.dataset}_cpu.pth"

    model = MSINet()
    consts = read_consts(pb)
    state = build_state_dict(model, consts)
    n_params = sum(t.numel() for t in state.values())
    print(f">> {len(state)} parameters / {n_params} values matched")

    # Prove the port before publishing the checkpoint, so a bad conversion can
    # never be cached and picked up by predict.py.
    if not args.skip_check:
        self_check(pb, model, state)

    payload = {
        "state_dict": state,
        "meta": {
            "dataset": args.dataset,
            "dims": DIMS[args.dataset],
            "source": f"model_{args.dataset}_cpu.pb (drive id {DRIVE_IDS[args.dataset]})",
            "n_params": n_params,
        },
    }
    tmp = out.with_suffix(f".pth.tmp{os.getpid()}")
    torch.save(payload, tmp)
    shutil.move(tmp, out)  # atomic: the runtime path never sees a partial file
    print(f">> wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

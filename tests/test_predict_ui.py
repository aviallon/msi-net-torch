import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import predict
from data_ui import TARGET_SIZE
from msinet_torch import MSINet


def test_resize_image_one_pixel_dimensions() -> None:
    tall = np.full((1, 320), 128.0, dtype=np.float32)
    out = predict.resize_image(tall, (240, 320))
    assert out.shape == (1, 320)
    padded = predict.pad_image(out, (240, 320), 0.0)
    assert padded.shape == (240, 320)

    skinny = np.full((320, 1), 128.0, dtype=np.float32)
    out_skinny = predict.resize_image(skinny, (240, 320))
    assert out_skinny.shape == (240, 1)
    padded_skinny = predict.pad_image(out_skinny, (240, 320), 0.0)
    assert padded_skinny.shape == (240, 320)


def test_resolve_dataset_accepts_ueyes_with_meta_dims() -> None:
    dataset, dims = predict.resolve_dataset(
        None, {"dataset": "ueyes", "dims": list(TARGET_SIZE)}
    )
    assert dataset == "ueyes"
    assert dims == TARGET_SIZE
    dataset, dims = predict.resolve_dataset(
        "ueyes", {"dataset": "ueyes", "dims": [192, 256]}
    )
    assert dataset == "ueyes"
    assert dims == (192, 256)


def test_predict_cli_accepts_fine_tuned_checkpoint(tmp_path: Path) -> None:
    weights = tmp_path / "fine_tuned.pth"
    torch.save(
        {
            "state_dict": MSINet().state_dict(),
            "meta": {
                "dataset": "ueyes",
                "dims": list(TARGET_SIZE),
                "seed": 42,
                "val_fraction": 0.1,
            },
        },
        weights,
    )
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (100, 160, 3), dtype=np.uint8)).save(input_path)
    script = Path(__file__).resolve().parent.parent / "predict.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            str(input_path),
            str(output_path),
            "--weights",
            str(weights),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert output_path.is_file()
    with Image.open(output_path) as produced:
        assert produced.size == (160, 100)
        assert produced.mode == "L"


def test_infer_falls_back_to_aot_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MSINet().eval()
    batch = torch.rand(1, 3, 64, 64) * 255
    attempted: list[str] = []
    real_compile = predict.torch.compile

    def fake_compile(module: torch.nn.Module, backend: str = "inductor", **kwargs: object) -> torch.nn.Module:
        attempted.append(backend)
        if backend == "inductor":
            raise RuntimeError("no C++ compiler")
        return module

    monkeypatch.setattr(predict.torch, "compile", fake_compile)
    try:
        maps = predict.infer(model, batch, "inductor")
    finally:
        monkeypatch.setattr(predict.torch, "compile", real_compile)
    assert attempted == ["inductor", "aot_eager"]
    with torch.inference_mode():
        expected = model(batch)
    assert torch.allclose(maps, expected)

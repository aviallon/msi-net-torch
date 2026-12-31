import json
from pathlib import Path

import torch

from data_ui import TARGET_SIZE
from msinet_torch import MSINet
from train_ui import run_training


def make_tree(root: Path) -> Path:
    import numpy as np
    from PIL import Image

    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name,Category,Block,Train/Test"]
    for category_index, category in enumerate(["webpage", "poster"]):
        for index in range(10):
            name = f"img_{category_index}_{index}"
            height, width = 100, 160
            image = np.full((height, width, 3), (40 * index + 20) % 256, dtype=np.uint8)
            Image.fromarray(image).save(images_dir / f"{name}.png")
            heat = np.zeros((height, width), dtype=np.uint8)
            heat[10:30, 20:60] = 255
            Image.fromarray(heat, mode="L").save(heat_dir / f"{name}.png")
            fix = np.zeros((height, width), dtype=np.uint8)
            fix[20, 30] = 255
            Image.fromarray(fix, mode="L").save(fix_dir / f"{name}.png")
            split = "test" if index == 0 else "train"
            rows.append(f"{name}.png,{category},1,{split}")
    (dataset_dir / "info.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def test_tiny_training_loop(tmp_path: Path) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = tmp_path / "init.pth"
    model = MSINet()
    torch.save({"state_dict": model.state_dict(), "meta": {"dataset": "salicon", "dims": list(TARGET_SIZE)}}, weights)
    out_dir = tmp_path / "out"

    history = run_training(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=2,
        epochs=1,
        seed=42,
        limit_train=2,
        limit_val=1,
    )
    assert (out_dir / "history.json").is_file()
    assert (out_dir / "best.pth").is_file()
    assert (out_dir / "last.pth").is_file()
    on_disk = json.loads((out_dir / "history.json").read_text())
    assert on_disk["config"]["n_train"] == 2
    assert len(on_disk["epochs"]) == 1
    row = on_disk["epochs"][0]
    assert row["epoch"] == 1
    assert row["peak_gpu_mb"] == 0.0
    assert "val_cc" in row and "train_loss" in row
    assert on_disk["best_val_cc"] == row["val_cc"]
    assert history["best_epoch"] == 1

    payload = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=True)
    assert payload["meta"]["dataset"] == "ueyes"
    assert tuple(payload["meta"]["dims"]) == TARGET_SIZE
    reloaded = MSINet()
    reloaded.load_state_dict(payload["state_dict"], strict=True)

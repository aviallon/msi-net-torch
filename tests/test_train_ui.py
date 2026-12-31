import json
import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import train_ui
from data_ui import TARGET_SIZE
from train_ui import run_training, split_global_batch, validate


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.conv(images)
        return torch.softmax(logits.flatten(1), dim=1).view_as(logits)


@pytest.fixture(autouse=True)
def _use_tiny_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_ui, "MSINet", TinyModel)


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


def make_weights(path: Path) -> Path:
    torch.manual_seed(0)
    model = TinyModel()
    torch.save(
        {"state_dict": model.state_dict(), "meta": {"dataset": "salicon", "dims": list(TARGET_SIZE)}},
        path,
    )
    return path


def test_tiny_training_loop(tmp_path: Path) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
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
    assert (out_dir / "last.pth").is_file()
    on_disk = json.loads((out_dir / "history.json").read_text())
    assert on_disk["config"]["n_train"] == 2
    assert len(on_disk["epochs"]) == 1
    row = on_disk["epochs"][0]
    assert row["epoch"] == 1
    assert row["peak_gpu_mb"] == 0.0
    assert "val_cc" in row and "train_loss" in row
    assert "val_kld_loss" in row and "val_kld" not in row
    assert on_disk["config"]["val_kld_convention"].startswith("losses_torch.kld_loss")
    assert "baseline_val_cc" in on_disk
    # No epoch beat the baseline by min_delta on this tiny run, or if one did
    # best must match the recorded maximum; never a best.pth worse than baseline.
    if (out_dir / "best.pth").exists():
        best_payload = torch.load(out_dir / "best.pth", map_location="cpu", weights_only=True)
        assert best_payload["meta"]["val_cc"] == on_disk["best_val_cc"]
        assert on_disk["best_val_cc"] > on_disk["baseline_val_cc"]
    else:
        assert on_disk["best_epoch"] == 0
        assert on_disk["best_val_cc"] == on_disk["baseline_val_cc"]
    assert history["best_epoch"] == on_disk["best_epoch"]

    payload = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=True)
    assert payload["meta"]["dataset"] == "ueyes"
    assert tuple(payload["meta"]["dims"]) == TARGET_SIZE
    assert payload["meta"]["val_fraction"] == 0.1
    assert payload["meta"]["seed"] == 42
    reloaded = TinyModel()
    reloaded.load_state_dict(payload["state_dict"], strict=True)


def test_best_tracks_improvement_and_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    sequence = iter([(0.50, 1.10), (0.49, 1.20), (0.60, 0.90)])
    monkeypatch.setattr(train_ui, "validate", lambda model, loader, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=2,
        epochs=2,
        seed=42,
        limit_train=2,
        limit_val=1,
    )
    rows = cast(list[dict[str, object]], history["epochs"])
    assert len(rows) == 2
    best_row = max(rows, key=lambda row: cast(float, row["val_cc"]))
    assert history["best_val_cc"] == best_row["val_cc"] == 0.60
    assert history["best_epoch"] == best_row["epoch"] == 2
    assert history["baseline_val_cc"] == 0.50
    payload = torch.load(out_dir / "best.pth", map_location="cpu", weights_only=True)
    assert payload["meta"]["epoch"] == 2
    assert payload["meta"]["val_cc"] == 0.60


def test_best_not_written_below_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    # Epoch 1 improves by only 5e-5 (< min_delta 1e-4), epoch 2 degrades.
    sequence = iter([(0.50, 1.10), (0.50005, 1.05), (0.48, 1.20)])
    monkeypatch.setattr(train_ui, "validate", lambda model, loader, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=2,
        epochs=2,
        seed=42,
        limit_train=2,
        limit_val=1,
    )
    assert history["best_epoch"] == 0
    assert history["best_val_cc"] == history["baseline_val_cc"] == 0.50
    assert not (out_dir / "best.pth").exists()


def test_lr_used_is_logged_before_plateau_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    # Baseline then flat validation: ReduceLROnPlateau eventually halves the LR.
    sequence = iter([(0.50, 1.10)] + [(0.40, 1.20)] * 5)
    monkeypatch.setattr(train_ui, "validate", lambda model, loader, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=1,
        epochs=5,
        seed=42,
        limit_train=1,
        limit_val=1,
    )
    rows = cast(list[dict[str, object]], history["epochs"])
    assert rows[0]["lr"] == 1e-6
    assert rows[0]["lr_next"] == 1e-6
    for previous, current in zip(rows, rows[1:], strict=False):
        assert current["lr"] == previous["lr_next"]
    decayed = [
        row for row in rows if cast(float, row["lr_next"]) < cast(float, row["lr"])
    ]
    assert decayed, "expected ReduceLROnPlateau to decay the LR on a flat val CC"
    decayed_row = decayed[0]
    assert decayed_row["lr"] == 1e-6
    assert decayed_row["lr_next"] == 5e-7
    decay_epoch = int(cast(int, decayed_row["epoch"]))
    if decay_epoch < len(rows):
        assert rows[decay_epoch]["lr"] == decayed_row["lr_next"]


def _run_small(
    weights: Path,
    data_root: Path,
    out_dir: Path,
    epochs: int,
    seed: int = 42,
    resume: Path | None = None,
) -> dict[str, object]:
    return run_training(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=1,
        epochs=epochs,
        seed=seed,
        limit_train=1,
        limit_val=1,
        resume=resume,
    )


def test_resume_round_trip(tmp_path: Path) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    full_dir = tmp_path / "full"
    full = _run_small(weights, data_root, full_dir, epochs=2)

    split_dir = tmp_path / "split"
    first = _run_small(weights, data_root, split_dir, epochs=1)
    first_rows = cast(list[dict[str, object]], first["epochs"])
    assert len(first_rows) == 1
    resumed = _run_small(
        weights, data_root, split_dir, epochs=2, resume=split_dir / "last.pth"
    )
    resumed_rows = cast(list[dict[str, object]], resumed["epochs"])
    full_config = cast(dict[str, object], full["config"])
    resumed_config = cast(dict[str, object], resumed["config"])
    full_rows = cast(list[dict[str, object]], full["epochs"])
    assert len(resumed_rows) == 2
    assert resumed_config["resumed_from"] == str(split_dir / "last.pth")
    assert resumed["baseline_val_cc"] == full["baseline_val_cc"]
    assert full_config["seed"] == 42
    for full_row, resumed_row in zip(full_rows, resumed_rows, strict=True):
        for key in ("epoch", "lr", "lr_next", "train_loss", "val_cc", "val_kld_loss"):
            assert math.isclose(
                float(cast(float, full_row[key])),
                float(cast(float, resumed_row[key])),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ), f"{key}: {full_row[key]} vs {resumed_row[key]}"
    assert not list(split_dir.glob(".*.tmp.*"))
    last = torch.load(split_dir / "last.pth", map_location="cpu", weights_only=True)
    assert last["epoch"] == 2


def test_resume_rejects_mismatched_seed(tmp_path: Path) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    out_dir = tmp_path / "out"
    _run_small(weights, data_root, out_dir, epochs=1)
    with pytest.raises(ValueError, match="resume config mismatch"):
        _run_small(weights, data_root, out_dir, epochs=2, seed=7, resume=out_dir / "last.pth")


def test_atomic_saves_leave_old_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch_target = tmp_path / "best.pth"
    train_ui.atomic_torch_save({"x": 1}, torch_target)

    def failing_save(payload: object, handle: object) -> None:
        handle.write(b"partial broken payload")  # type: ignore[attr-defined]
        raise RuntimeError("boom mid-write")

    monkeypatch.setattr(train_ui.torch, "save", failing_save)
    with pytest.raises(RuntimeError, match="boom mid-write"):
        train_ui.atomic_torch_save({"x": 2}, torch_target)
    assert torch.load(torch_target, map_location="cpu", weights_only=True) == {"x": 1}
    assert not list(tmp_path.glob(".*.tmp.*"))

    text_target = tmp_path / "history.json"
    train_ui.atomic_write_text(text_target, "old\n")
    monkeypatch.setattr(train_ui.os, "replace", lambda src, dst: (_ for _ in ()).throw(RuntimeError("replace boom")))
    with pytest.raises(RuntimeError, match="replace boom"):
        train_ui.atomic_write_text(text_target, "new\n")
    assert text_target.read_text(encoding="utf-8") == "old\n"
    assert not list(tmp_path.glob(".*.tmp.*"))


class _ConstantModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (images.shape[0], 1, images.shape[2], images.shape[3]),
            dtype=images.dtype,
            device=images.device,
        )


def test_validate_rejects_all_invalid_cc() -> None:
    images = torch.zeros(1, 3, 8, 8)
    target = torch.rand(1, 1, 8, 8)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        cast(Any, TensorDataset(images, target)), batch_size=1
    )
    with pytest.raises(FloatingPointError, match="non-finite validation CC"):
        validate(_ConstantModel(), loader, torch.device("cpu"))


@pytest.mark.parametrize("metrics", [(float("nan"), 1.0), (0.5, float("nan"))])
def test_loop_fails_loud_on_non_finite_val_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metrics: tuple[float, float]
) -> None:
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    monkeypatch.setattr(train_ui, "validate", lambda model, loader, device: metrics)
    with pytest.raises(FloatingPointError, match="non-finite"):
        run_training(
            weights=weights, data_root=data_root, out_dir=tmp_path / "out", device_name="cpu",
            lr=1e-6, batch_size=1, epochs=1, seed=42, limit_train=1, limit_val=1,
        )


def test_ddp_sampler_splits_train_without_overlap() -> None:
    dataset = TensorDataset(torch.arange(1694))
    rank_indices: list[list[int]] = []
    for rank in range(2):
        sampler: DistributedSampler[Any] = DistributedSampler(
            dataset, num_replicas=2, rank=rank, shuffle=True, seed=42, drop_last=False
        )
        rank_indices.append([int(index) for index in sampler])
    assert len(rank_indices[0]) == 847
    assert len(rank_indices[1]) == 847
    assert set(rank_indices[0]).isdisjoint(rank_indices[1])
    assert set(rank_indices[0]) | set(rank_indices[1]) == set(range(1694))
    per_rank_batch = split_global_batch(8, 2)
    assert per_rank_batch == 4
    assert per_rank_batch * 2 == 8
    assert split_global_batch(8, 1) == 8
    with pytest.raises(ValueError, match="divisible"):
        split_global_batch(8, 3)

import json
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from PIL import Image

import eval_multiaspect
import train_aspect
import train_ui
from data_ui_aspect import ASPECT_BUCKETS, BUCKET_LABELS, TRAINED_BOX
from eval_multiaspect import box_label
from msinet_torch import MSINet
from train_aspect import run_training_aspect, summarize_val


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.conv(images)
        return torch.softmax(logits.flatten(1), dim=1).view_as(logits)


def _patch_tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_aspect, "MSINet", TinyModel)


def make_tree(root: Path, per_category: int = 10) -> Path:
    dataset_dir = root / "UEyes_dataset"
    images_dir = dataset_dir / "images"
    heat_dir = dataset_dir / "saliency_maps" / "heatmaps_3s"
    fix_dir = dataset_dir / "saliency_maps" / "fixmaps_3s"
    for directory in (images_dir, heat_dir, fix_dir):
        directory.mkdir(parents=True, exist_ok=True)
    rows = ["Image Name,Category,Block,Train/Test"]
    for category_index, category in enumerate(["webpage", "poster"]):
        for index in range(per_category):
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


def make_weights(path: Path, model: torch.nn.Module | None = None) -> Path:
    torch.manual_seed(0)
    chosen = model if model is not None else TinyModel()
    torch.save(
        {"state_dict": chosen.state_dict(), "meta": {"dataset": "salicon", "dims": [240, 320]}},
        path,
    )
    return path


def _val_result(cc_by_box: float | dict[str, float], kld: float = 1.0) -> dict[str, tuple[float, float]]:
    if isinstance(cc_by_box, float):
        return {label: (cc_by_box, kld) for label in BUCKET_LABELS}
    return {label: (cc, kld) for label, cc in cc_by_box.items()}


def _run_small(
    weights: Path,
    data_root: Path,
    out_dir: Path,
    epochs: int,
    seed: int = 42,
    resume: Path | None = None,
    batch_size: int = 2,
) -> dict[str, object]:
    return run_training_aspect(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        limit_train=4,
        limit_val=1,
        resume=resume,
    )


def test_aspect_tiny_training_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    out_dir = tmp_path / "out"

    history = run_training_aspect(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=2,
        epochs=1,
        seed=42,
        limit_train=4,
        limit_val=1,
    )
    assert (out_dir / "history.json").is_file()
    assert (out_dir / "last.pth").is_file()
    on_disk = json.loads((out_dir / "history.json").read_text())
    config = on_disk["config"]
    assert config["buckets"] == [list(box) for box in ASPECT_BUCKETS]
    assert config["box_list"] == list(BUCKET_LABELS)
    assert config["trained_box"] == list(TRAINED_BOX)
    assert config["n_train"] == 4 and config["n_val"] == 1
    assert config["val_cc_convention"].startswith("mean over the aspect buckets")
    assert len(on_disk["epochs"]) == 1
    row = on_disk["epochs"][0]
    assert row["epoch"] == 1
    assert row["peak_gpu_mb"] == 0.0
    assert set(cast(dict[str, float], row["val_cc_by_box"])) == set(BUCKET_LABELS)
    assert set(cast(dict[str, float], row["val_kld_loss_by_box"])) == set(BUCKET_LABELS)
    assert row["val_cc"] == pytest.approx(
        sum(cast(dict[str, float], row["val_cc_by_box"]).values()) / len(BUCKET_LABELS)
    )
    assert row["val_cc_trained_box"] == cast(dict[str, float], row["val_cc_by_box"])["240x320"]
    assert row["train_seconds"] >= 0.0 and row["val_seconds"] >= 0.0
    assert row["epoch_seconds"] >= row["train_seconds"] + row["val_seconds"] - 1e-6
    assert row["n_batches"] >= 1
    assert sum(cast(dict[str, int], row["bucket_counts"]).values()) == 4
    assert "baseline_val_cc" in on_disk and "baseline_val_cc_by_box" in on_disk
    if (out_dir / "best.pth").exists():
        best_payload = torch.load(out_dir / "best.pth", map_location="cpu", weights_only=True)
        assert best_payload["meta"]["val_cc"] == on_disk["best_val_cc"]
        assert on_disk["best_val_cc"] > on_disk["baseline_val_cc"]
    else:
        assert on_disk["best_epoch"] == 0
        assert on_disk["best_val_cc"] == on_disk["baseline_val_cc"]

    payload = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=True)
    meta = payload["meta"]
    assert meta["dataset"] == "ueyes"
    assert tuple(meta["dims"]) == TRAINED_BOX
    assert meta["boxes"] == [list(box) for box in ASPECT_BUCKETS]
    assert meta["box_list"] == list(BUCKET_LABELS)
    assert meta["trained_box"] == list(TRAINED_BOX)
    assert meta["seed"] == 42 and meta["val_fraction"] == 0.1
    assert set(cast(dict[str, float], meta["val_cc_by_box"])) == set(BUCKET_LABELS)
    assert meta["val_cc_trained_box"] == cast(dict[str, float], meta["val_cc_by_box"])["240x320"]
    reloaded = TinyModel()
    reloaded.load_state_dict(payload["state_dict"], strict=True)
    assert history["best_epoch"] == on_disk["best_epoch"]


def test_best_tracks_improvement_and_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    sequence = iter([_val_result(0.50), _val_result(0.49), _val_result(0.60)])
    monkeypatch.setattr(train_aspect, "validate_all_buckets", lambda model, loaders, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training_aspect(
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
    assert history["baseline_val_cc"] == 0.50
    assert history["best_val_cc"] == rows[1]["val_cc"] == 0.60
    assert history["best_epoch"] == 2
    payload = torch.load(out_dir / "best.pth", map_location="cpu", weights_only=True)
    assert payload["meta"]["epoch"] == 2
    assert payload["meta"]["val_cc"] == 0.60
    assert payload["meta"]["val_cc_trained_box"] == 0.60


def test_best_not_written_below_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    dominated = {label: 0.50005 for label in BUCKET_LABELS}
    sequence = iter([_val_result(0.50), _val_result(dominated), _val_result(0.48)])
    monkeypatch.setattr(train_aspect, "validate_all_buckets", lambda model, loaders, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training_aspect(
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


def test_early_stop_patience_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    sequence = iter([_val_result(0.50)] + [_val_result(0.40)] * 5)
    monkeypatch.setattr(train_aspect, "validate_all_buckets", lambda model, loaders, device: next(sequence))

    out_dir = tmp_path / "out"
    history = run_training_aspect(
        weights=weights,
        data_root=data_root,
        out_dir=out_dir,
        device_name="cpu",
        lr=1e-6,
        batch_size=2,
        epochs=10,
        seed=42,
        limit_train=2,
        limit_val=1,
    )
    rows = cast(list[dict[str, object]], history["epochs"])
    assert len(rows) == 3
    assert history["best_epoch"] == 0
    assert history["best_val_cc"] == 0.50


def test_resume_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    full_dir = tmp_path / "full"
    full = _run_small(weights, data_root, full_dir, epochs=2)

    split_dir = tmp_path / "split"
    first = _run_small(weights, data_root, split_dir, epochs=1)
    assert len(cast(list[dict[str, object]], first["epochs"])) == 1
    resumed = _run_small(
        weights, data_root, split_dir, epochs=2, resume=split_dir / "last.pth"
    )
    resumed_rows = cast(list[dict[str, object]], resumed["epochs"])
    full_rows = cast(list[dict[str, object]], full["epochs"])
    assert len(resumed_rows) == 2
    resumed_config = cast(dict[str, object], resumed["config"])
    assert resumed_config["resumed_from"] == str(split_dir / "last.pth")
    assert resumed["baseline_val_cc"] == full["baseline_val_cc"]
    for full_row, resumed_row in zip(full_rows, resumed_rows, strict=True):
        for key in (
            "epoch",
            "lr",
            "lr_next",
            "train_loss",
            "val_cc",
            "val_kld_loss",
            "val_cc_trained_box",
        ):
            assert math.isclose(
                float(cast(float, full_row[key])),
                float(cast(float, resumed_row[key])),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ), f"{key}: {full_row[key]} vs {resumed_row[key]}"
        full_by_box = cast(dict[str, float], full_row["val_cc_by_box"])
        resumed_by_box = cast(dict[str, float], resumed_row["val_cc_by_box"])
        assert set(full_by_box) == set(resumed_by_box)
        for label in BUCKET_LABELS:
            assert math.isclose(
                full_by_box[label], resumed_by_box[label], rel_tol=1e-9, abs_tol=1e-9
            )
    assert not list(split_dir.glob(".*.tmp.*"))
    last = torch.load(split_dir / "last.pth", map_location="cpu", weights_only=True)
    assert last["epoch"] == 2


def test_resume_rejects_mismatched_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    out_dir = tmp_path / "out"
    _run_small(weights, data_root, out_dir, epochs=1)
    with pytest.raises(ValueError, match="resume config mismatch"):
        _run_small(weights, data_root, out_dir, epochs=2, seed=7, resume=out_dir / "last.pth")


def test_atomic_saves_leave_old_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    out_dir = tmp_path / "out"
    _run_small(weights, data_root, out_dir, epochs=1)
    old_last = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=True)
    old_history = (out_dir / "history.json").read_text(encoding="utf-8")

    def failing_save(payload: object, handle: object) -> None:
        handle.write(b"partial broken payload")  # type: ignore[attr-defined]
        raise RuntimeError("boom mid-write")

    monkeypatch.setattr(train_ui.torch, "save", failing_save)
    with pytest.raises(RuntimeError, match="boom mid-write"):
        _run_small(weights, data_root, out_dir, epochs=1)
    preserved = torch.load(out_dir / "last.pth", map_location="cpu", weights_only=True)
    assert preserved["epoch"] == old_last["epoch"] == 1
    assert (out_dir / "history.json").read_text(encoding="utf-8") == old_history
    assert not list(out_dir.glob(".*.tmp.*"))


def test_summarize_val_fails_loud_on_non_finite_and_missing_bucket() -> None:
    valid = _val_result(0.5)
    summary = summarize_val(valid, ASPECT_BUCKETS)
    assert summary["val_cc"] == 0.5
    assert summary["val_cc_trained_box"] == 0.5
    assert cast(dict[str, float], summary["val_cc_by_box"])["240x320"] == 0.5

    broken = valid.copy()
    broken["288x512"] = (float("nan"), 0.9)
    with pytest.raises(FloatingPointError, match="non-finite validation metrics at bucket 288x512"):
        summarize_val(broken, ASPECT_BUCKETS)
    broken_kld = valid.copy()
    broken_kld["192x256"] = (0.5, float("inf"))
    with pytest.raises(FloatingPointError, match="non-finite validation metrics"):
        summarize_val(broken_kld, ASPECT_BUCKETS)
    missing = {label: value for label, value in valid.items() if label != "320x320"}
    with pytest.raises(ValueError, match="validation buckets"):
        summarize_val(missing, ASPECT_BUCKETS)
    no_trained = ((192, 256), (288, 512), (320, 320), (360, 480), (480, 240))
    with pytest.raises(ValueError, match="trained box"):
        summarize_val(
            {box_label(h, w): (0.5, 1.0) for h, w in no_trained}, no_trained
        )


def test_loop_fails_loud_on_non_finite_per_bucket_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    bad = _val_result(0.5)
    bad["288x512"] = (float("nan"), 1.0)
    sequence = iter([_val_result(0.5), bad])
    monkeypatch.setattr(train_aspect, "validate_all_buckets", lambda model, loaders, device: next(sequence))

    with pytest.raises(FloatingPointError, match="non-finite validation metrics at bucket 288x512"):
        run_training_aspect(
            weights=weights,
            data_root=data_root,
            out_dir=tmp_path / "out",
            device_name="cpu",
            lr=1e-6,
            batch_size=2,
            epochs=1,
            seed=42,
            limit_train=2,
            limit_val=1,
        )


def test_training_fails_loud_on_non_finite_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_tiny(monkeypatch)
    data_root = make_tree(tmp_path / "data")
    weights = make_weights(tmp_path / "init.pth")
    monkeypatch.setattr(
        train_aspect, "kld_loss", lambda pred, gt: torch.tensor(float("nan"))
    )
    with pytest.raises(FloatingPointError, match="non-finite training loss"):
        run_training_aspect(
            weights=weights,
            data_root=data_root,
            out_dir=tmp_path / "out",
            device_name="cpu",
            lr=1e-6,
            batch_size=2,
            epochs=1,
            seed=42,
            limit_train=2,
            limit_val=1,
        )


def test_eval_multiaspect_accepts_aspect_checkpoint(tmp_path: Path) -> None:
    data_root = make_tree(tmp_path / "data", per_category=3)
    torch.manual_seed(0)
    model = MSINet()
    weights = make_weights(tmp_path / "init.pth", model=model)
    out_dir = tmp_path / "out"
    run_training_aspect(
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
    result = eval_multiaspect.evaluate_multiaspect(
        weights=out_dir / "last.pth",
        data_root=data_root,
        split="val",
        window="3s",
        device=torch.device("cpu"),
        boxes=[(240, 320), (288, 512)],
        batch_size=1,
        conventions=("model_grid",),
        limit=1,
    )
    meta = cast(dict[str, object], result["checkpoint_meta"])
    assert meta["box_list"] == list(BUCKET_LABELS)
    assert meta["boxes"] == [list(box) for box in ASPECT_BUCKETS]
    assert result["box_list"] == ["240x320", "288x512"]
    boxes = cast(dict[str, object], result["boxes"])
    for label in ("240x320", "288x512"):
        box = cast(dict[str, object], boxes[label])
        assert box["n_images"] == 1
        conventions = cast(dict[str, object], box["conventions"])
        model_grid = cast(dict[str, object], conventions["model_grid"])
        for key in ("cc", "kld", "nss", "sim", "auc"):
            entry = cast(dict[str, object], model_grid[key])
            assert math.isfinite(float(cast(float, entry["mean"])))
            assert entry["n_invalid"] == 0

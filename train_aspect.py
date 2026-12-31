#!/usr/bin/env python3
"""Aspect-bucket multi-box fine-tune of MSI-Net on UEyes, 3 s window.

Continues from the UEyes 3 s fine-tuned checkpoint: Adam lr 1e-6, grad clip 1.0,
batch 8, seed 42, up to 10 epochs, ReduceLROnPlateau on val mean CC (factor 0.5,
patience 3, absolute threshold 1e-4), early stop patience 3, best checkpoint on
val mean CC, pure KLD loss (no fixmap).  Every train image is assigned to one of
the six aspect buckets per epoch (uniform, deterministic given seed and epoch);
batches are homogeneous in bucket and the last partial batch of a bucket is
kept.  Each epoch validates the val split at every bucket; the validation score
is the arithmetic mean of the per-bucket mean val CC.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import cast

import torch
from torch.utils.data import DataLoader

import train_ui
from data_ui import DEFAULT_DATA_ROOT, UEyesDataset, load_samples, stratified_split
from data_ui_aspect import (
    ASPECT_BUCKETS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    TRAINED_BOX,
    AspectBucketBatchSampler,
    AspectUEyesDataset,
    validate_buckets,
)
from eval_multiaspect import box_label
from losses_torch import kld_loss
from msinet_torch import MSINet
from predict import load_checkpoint, select_device

DEFAULT_WEIGHTS = Path("results/ueyes-3s/best.pth")
DEFAULT_OUT_DIR = Path("results/ueyes-aspect")
EARLY_PATIENCE = 3
MIN_DELTA = 1e-4
VAL_CC_CONVENTION = (
    "mean over the aspect buckets of the per-bucket mean per-image Pearson CC, "
    "model_grid geometry (aspect-preserving resize+pad to the bucket)"
)
VAL_KLD_CONVENTION = train_ui.VAL_KLD_CONVENTION


def summarize_val(
    results: dict[str, tuple[float, float]],
    buckets: tuple[tuple[int, int], ...],
) -> dict[str, object]:
    """Check every per-bucket validation metric is finite and aggregate."""
    labels = [box_label(h, w) for h, w in buckets]
    if set(results) != set(labels):
        raise ValueError(f"validation buckets {sorted(results)} != requested {sorted(labels)}")
    cc_by_box: dict[str, float] = {}
    kld_by_box: dict[str, float] = {}
    for label in labels:
        cc, kld = results[label]
        if not math.isfinite(cc) or not math.isfinite(kld):
            raise FloatingPointError(
                f"non-finite validation metrics at bucket {label}: cc={cc} kld={kld}"
            )
        cc_by_box[label] = float(cc)
        kld_by_box[label] = float(kld)
    trained_label = box_label(*TRAINED_BOX)
    if trained_label not in cc_by_box:
        raise ValueError(f"trained box {trained_label} is not in the bucket list {labels}")
    return {
        "val_cc": sum(cc_by_box.values()) / len(labels),
        "val_kld_loss": sum(kld_by_box.values()) / len(labels),
        "val_cc_trained_box": cc_by_box[trained_label],
        "val_cc_by_box": cc_by_box,
        "val_kld_loss_by_box": kld_by_box,
    }


def validate_all_buckets(
    model: torch.nn.Module,
    val_loaders: dict[str, DataLoader[train_ui.Batch]],
    device: torch.device,
) -> dict[str, tuple[float, float]]:
    """Validate on every bucket loader; each call fails loud on non-finite output."""
    return {label: train_ui.validate(model, loader, device) for label, loader in val_loaders.items()}


def run_training_aspect(
    weights: Path,
    data_root: Path,
    out_dir: Path,
    window: str = "3s",
    device_name: str = "auto",
    lr: float = 1e-6,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = 10,
    seed: int = DEFAULT_SEED,
    limit_train: int | None = None,
    limit_val: int | None = None,
    val_fraction: float = 0.1,
    num_workers: int = 0,
    resume: Path | None = None,
    buckets: tuple[tuple[int, int], ...] = ASPECT_BUCKETS,
) -> dict[str, object]:
    validated_buckets = validate_buckets(buckets)
    labels = [box_label(h, w) for h, w in validated_buckets]
    device = select_device(device_name)
    train_ui.set_seed(seed)

    samples = load_samples(data_root, window=window)
    splits = stratified_split(samples, val_fraction=val_fraction, seed=seed)
    train_samples = splits["train"][:limit_train] if limit_train else splits["train"]
    val_samples = splits["val"][:limit_val] if limit_val else splits["val"]
    if not train_samples or not val_samples:
        raise ValueError(f"empty split: train={len(train_samples)} val={len(val_samples)}")
    print(
        f">> split: train={len(train_samples)} val={len(val_samples)} "
        f"(full train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}) "
        f"window={window} device={device} batch={batch_size} buckets={','.join(labels)}",
        flush=True,
    )

    sampler = AspectBucketBatchSampler(
        len(train_samples), buckets=validated_buckets, batch_size=batch_size, seed=seed
    )
    train_dataset = AspectUEyesDataset(train_samples, sampler.assignment, buckets=validated_buckets)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=num_workers)
    val_loaders: dict[str, DataLoader[train_ui.Batch]] = {
        label: DataLoader(
            UEyesDataset(val_samples, target_size=(height, width)),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        for label, (height, width) in zip(labels, validated_buckets, strict=True)
    }

    state_dict, checkpoint_meta = load_checkpoint(weights)
    resume_payload: dict[str, object] | None = None
    if resume is not None:
        raw = torch.load(resume, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict) or "state_dict" not in raw:
            raise ValueError(f"{resume} is not a readable checkpoint")
        for required in ("optimizer", "scheduler", "epoch", "history"):
            if required not in raw:
                raise ValueError(
                    f"{resume} has no training state ({required!r} missing); "
                    "resume from last.pth, not best.pth"
                )
        resume_payload = cast(dict[str, object], raw)
        state_dict = cast(dict[str, torch.Tensor], resume_payload["state_dict"])
        saved_history = cast(dict[str, object], resume_payload["history"])
        saved_config = cast(dict[str, object], saved_history["config"])
        expected_config: dict[str, object] = {
            "seed": seed,
            "batch_size": batch_size,
            "lr": lr,
            "window": window,
            "val_fraction": val_fraction,
            "limit_train": limit_train,
            "limit_val": limit_val,
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "buckets": [list(box) for box in validated_buckets],
        }
        mismatches = {
            key: (saved_config.get(key), value)
            for key, value in expected_config.items()
            if saved_config.get(key) != value
        }
        if mismatches:
            raise ValueError(f"resume config mismatch (saved, requested): {mismatches}")

    model = MSINet()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, threshold=1e-4, threshold_mode="abs"
    )

    if resume_payload is not None:
        history = cast(dict[str, object], resume_payload["history"])
        history_config = cast(dict[str, object], history["config"])
        history_config["epochs"] = epochs
        history_config["resumed_from"] = str(resume)
        epoch_rows = cast(list[dict[str, object]], history["epochs"])
        start_epoch = int(cast(int, resume_payload["epoch"]))
        best_val_cc = float(cast(float, resume_payload["best_val_cc"]))
        best_epoch = int(cast(int, resume_payload["best_epoch"]))
        epochs_without_improvement = int(cast(int, resume_payload["epochs_without_improvement"]))
        baseline_cc = float(cast(float, history["baseline_val_cc"]))
        baseline_kld = float(cast(float, history["baseline_val_kld_loss"]))
        optimizer.load_state_dict(cast(dict[str, object], resume_payload["optimizer"]))
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if isinstance(value, torch.Tensor):
                    opt_state[key] = value.to(device)
        scheduler.load_state_dict(cast(dict[str, object], resume_payload["scheduler"]))
        rng_state = resume_payload.get("rng")
        if isinstance(rng_state, dict):
            train_ui._restore_rng_state(cast(dict[str, object], rng_state))
        print(
            f">> resumed from {resume} at epoch {start_epoch} "
            f"(best epoch {best_epoch}, best val_cc {best_val_cc:.4f}, "
            f"epochs_without_improvement {epochs_without_improvement})",
            flush=True,
        )
    else:
        history = {
            "config": {
                "weights": str(weights),
                "data_root": str(data_root),
                "window": window,
                "device": str(device),
                "lr": lr,
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
                "limit_train": limit_train,
                "limit_val": limit_val,
                "val_fraction": val_fraction,
                "num_workers": num_workers,
                "n_train": len(train_samples),
                "n_val": len(val_samples),
                "n_test": len(splits["test"]),
                "buckets": [list(box) for box in validated_buckets],
                "box_list": labels,
                "trained_box": list(TRAINED_BOX),
                "checkpoint_meta": checkpoint_meta,
                "val_cc_convention": VAL_CC_CONVENTION,
                "val_kld_convention": VAL_KLD_CONVENTION,
            },
            "epochs": [],
        }
        epoch_rows = cast(list[dict[str, object]], history["epochs"])
        start_epoch = 0
        baseline_summary = summarize_val(
            validate_all_buckets(model, val_loaders, device), validated_buckets
        )
        baseline_cc = float(cast(float, baseline_summary["val_cc"]))
        baseline_kld = float(cast(float, baseline_summary["val_kld_loss"]))
        history["baseline_val_cc"] = baseline_cc
        history["baseline_val_kld_loss"] = baseline_kld
        history["baseline_val_cc_by_box"] = baseline_summary["val_cc_by_box"]
        history["baseline_val_cc_trained_box"] = baseline_summary["val_cc_trained_box"]
        best_val_cc = baseline_cc
        best_epoch = 0
        epochs_without_improvement = 0
        print(
            f">> baseline val_cc={baseline_cc:.4f} val_kld_loss={baseline_kld:.4f} "
            f"val_cc_trained_box={float(cast(float, baseline_summary['val_cc_trained_box'])):.4f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    def meta_for(epoch: int, summary: dict[str, object]) -> dict[str, object]:
        return {
            "dataset": "ueyes",
            "dims": list(TRAINED_BOX),
            "window": window,
            "epoch": epoch,
            "val_cc": summary["val_cc"],
            "val_kld_loss": summary["val_kld_loss"],
            "val_cc_trained_box": summary["val_cc_trained_box"],
            "val_cc_by_box": summary["val_cc_by_box"],
            "boxes": [list(box) for box in validated_buckets],
            "box_list": labels,
            "trained_box": list(TRAINED_BOX),
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "seed": seed,
            "val_fraction": val_fraction,
            "source": f"aspect fine-tune from {weights.name}",
            "verified": False,
        }

    for epoch in range(start_epoch + 1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()
        sampler.set_epoch(epoch)
        train_dataset.set_assignment(sampler.assignment)
        bucket_counts = {
            label: int((sampler.assignment == index).sum()) for index, label in enumerate(labels)
        }
        lr_used = float(optimizer.param_groups[0]["lr"])

        model.train()
        train_loss_sum = 0.0
        train_images = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(images)
            loss = kld_loss(preds, targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f"non-finite gradient norm at epoch {epoch}")
            optimizer.step()
            batch = images.shape[0]
            train_loss_sum += float(loss.detach()) * batch
            train_images += batch
        if train_images != len(train_samples):
            raise RuntimeError(
                f"epoch {epoch} trained on {train_images} images, expected {len(train_samples)}"
            )
        train_loss = train_loss_sum / max(train_images, 1)
        train_seconds = time.perf_counter() - epoch_start

        summary = summarize_val(validate_all_buckets(model, val_loaders, device), validated_buckets)
        val_cc = float(cast(float, summary["val_cc"]))
        val_kld_loss = float(cast(float, summary["val_kld_loss"]))

        scheduler.step(val_cc)
        lr_next = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        peak_gpu_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        row: dict[str, object] = {
            "epoch": epoch,
            "lr": lr_used,
            "lr_next": lr_next,
            "train_loss": train_loss,
            "val_cc": val_cc,
            "val_kld_loss": val_kld_loss,
            "val_cc_trained_box": summary["val_cc_trained_box"],
            "val_cc_by_box": summary["val_cc_by_box"],
            "val_kld_loss_by_box": summary["val_kld_loss_by_box"],
            "n_batches": len(sampler),
            "bucket_counts": bucket_counts,
            "train_seconds": train_seconds,
            "val_seconds": epoch_seconds - train_seconds,
            "epoch_seconds": epoch_seconds,
            "peak_gpu_mb": peak_gpu_mb,
        }
        epoch_rows.append(row)
        per_box = " ".join(
            f"{label}={float(cast(float, cast(dict[str, object], summary['val_cc_by_box'])[label])):.4f}"
            for label in labels
        )
        print(
            f">> epoch {epoch}/{epochs} lr={lr_used:.2e} train_loss={train_loss:.4f} "
            f"val_cc={val_cc:.4f} val_kld_loss={val_kld_loss:.4f} "
            f"val_cc_trained_box={float(cast(float, summary['val_cc_trained_box'])):.4f} "
            f"({per_box}) time={epoch_seconds:.1f}s (train {train_seconds:.1f}s) "
            f"peak_gpu={peak_gpu_mb:.0f}MB",
            flush=True,
        )

        if val_cc > best_val_cc + MIN_DELTA:
            best_val_cc = val_cc
            best_epoch = epoch
            epochs_without_improvement = 0
            train_ui.save_checkpoint(out_dir / "best.pth", model, meta_for(epoch, summary))
        else:
            epochs_without_improvement += 1

        history["epochs"] = epoch_rows
        history["best_epoch"] = best_epoch
        history["best_val_cc"] = best_val_cc
        training_state: dict[str, object] = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "best_val_cc": best_val_cc,
            "best_epoch": best_epoch,
            "rng": train_ui._capture_rng_state(),
            "history": history,
        }
        train_ui.save_checkpoint(out_dir / "last.pth", model, meta_for(epoch, summary), training_state)
        train_ui.atomic_write_text(out_dir / "history.json", json.dumps(history, indent=2) + "\n")

        if epochs_without_improvement >= EARLY_PATIENCE:
            print(
                f">> early stop at epoch {epoch} "
                f"(best epoch {best_epoch}, val_cc {best_val_cc:.4f})",
                flush=True,
            )
            break

    return history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aspect-bucket multi-box fine-tune of MSI-Net on UEyes (3 s window)."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--window", default="3s", choices=["1s", "3s", "7s"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None, help="cap train images (shortcut for --limit-train)")
    parser.add_argument("--limit-train", type=int, default=None, help="cap train images (smoke runs)")
    parser.add_argument("--limit-val", type=int, default=None, help="cap val images (smoke runs)")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None,
                        help="resume from a last.pth checkpoint (restores optimiser, scheduler, epoch, RNG)")
    args = parser.parse_args()

    limit_train = args.limit_train if args.limit_train is not None else args.limit
    run_training_aspect(
        weights=args.weights,
        data_root=args.data_root,
        out_dir=args.out_dir,
        window=args.window,
        device_name=args.device,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        limit_train=limit_train,
        limit_val=args.limit_val,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

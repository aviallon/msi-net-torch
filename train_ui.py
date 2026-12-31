#!/usr/bin/env python3
"""Fine-tune MSI-Net (SALICON init) on UEyes, 3 s window.

Recipe: full fine-tune, Adam lr 1e-6, grad clip 1.0, batch 8, up to 30 epochs,
ReduceLROnPlateau on val CC (factor 0.5, patience 3), early stop patience 5
(min_delta 1e-4), seed 42, stratified 10% validation split of the training
rows, no augmentation.  The model is trained through ``MSINet.forward``'s
trailing min-max normalisation, unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_ui import (
    DEFAULT_DATA_ROOT,
    TARGET_SIZE,
    UEyesDataset,
    load_samples,
    stratified_split,
)
from losses_torch import cc_mean, kld_loss
from msinet_torch import MSINet
from predict import load_checkpoint, select_device

DEFAULT_WEIGHTS = Path("weights/msinet_salicon_cpu.pth")
DEFAULT_OUT_DIR = Path("results/ueyes-3s")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate(
    model: MSINet, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]], device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_cc = 0.0
    total_kld = 0.0
    total_images = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            batch = images.shape[0]
            total_cc += float(cc_mean(preds, targets)) * batch
            total_kld += float(kld_loss(preds, targets)) * batch
            total_images += batch
    if total_images == 0:
        raise ValueError("validation loader is empty")
    return total_cc / total_images, total_kld / total_images


def save_checkpoint(path: Path, model: MSINet, meta: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def run_training(
    weights: Path,
    data_root: Path,
    out_dir: Path,
    window: str = "3s",
    device_name: str = "auto",
    lr: float = 1e-6,
    batch_size: int = 8,
    epochs: int = 30,
    seed: int = 42,
    limit_train: int | None = None,
    limit_val: int | None = None,
    val_fraction: float = 0.1,
    num_workers: int = 0,
) -> dict[str, object]:
    set_seed(seed)
    device = select_device(device_name)

    samples = load_samples(data_root, window=window)
    splits = stratified_split(samples, val_fraction=val_fraction, seed=seed)
    train_samples = splits["train"][:limit_train] if limit_train else splits["train"]
    val_samples = splits["val"][:limit_val] if limit_val else splits["val"]
    if not train_samples or not val_samples:
        raise ValueError(f"empty split: train={len(train_samples)} val={len(val_samples)}")
    print(
        f">> split: train={len(train_samples)} val={len(val_samples)} "
        f"(full train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}) "
        f"window={window} device={device}",
        flush=True,
    )

    train_dataset = UEyesDataset(train_samples)
    val_dataset = UEyesDataset(val_samples)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=generator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    state_dict, checkpoint_meta = load_checkpoint(weights)
    model = MSINet()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    history: dict[str, object] = {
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
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "n_test": len(splits["test"]),
            "checkpoint_meta": checkpoint_meta,
        },
        "epochs": [],
    }

    baseline_cc, baseline_kld = validate(model, val_loader, device)
    history["baseline_val_cc"] = baseline_cc
    history["baseline_val_kld"] = baseline_kld
    print(f">> baseline val_cc={baseline_cc:.4f} val_kld={baseline_kld:.4f}", flush=True)

    best_val_cc = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    early_patience = 5
    min_delta = 1e-4
    out_dir.mkdir(parents=True, exist_ok=True)
    epoch_rows: list[dict[str, object]] = []

    def meta_for(epoch: int, val_cc: float, val_kld: float) -> dict[str, object]:
        return {
            "dataset": "ueyes",
            "dims": list(TARGET_SIZE),
            "window": window,
            "epoch": epoch,
            "val_cc": val_cc,
            "val_kld": val_kld,
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "seed": seed,
            "source": f"fine-tune from {weights.name}",
            "verified": False,
        }

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch = images.shape[0]
            train_loss_sum += float(loss.detach()) * batch
            train_images += batch
        train_loss = train_loss_sum / max(train_images, 1)

        val_cc, val_kld = validate(model, val_loader, device)
        scheduler.step(val_cc)
        epoch_seconds = time.perf_counter() - epoch_start
        peak_gpu_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        row: dict[str, object] = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "val_cc": val_cc,
            "val_kld": val_kld,
            "epoch_seconds": epoch_seconds,
            "peak_gpu_mb": peak_gpu_mb,
        }
        epoch_rows.append(row)
        print(
            f">> epoch {epoch}/{epochs} lr={row['lr']:.2e} train_loss={train_loss:.4f} "
            f"val_cc={val_cc:.4f} val_kld={val_kld:.4f} "
            f"time={epoch_seconds:.1f}s peak_gpu={peak_gpu_mb:.0f}MB",
            flush=True,
        )

        if val_cc > best_val_cc + min_delta:
            best_val_cc = val_cc
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(out_dir / "best.pth", model, meta_for(epoch, val_cc, val_kld))
        else:
            epochs_without_improvement += 1
        save_checkpoint(out_dir / "last.pth", model, meta_for(epoch, val_cc, val_kld))

        history["epochs"] = epoch_rows
        history["best_epoch"] = best_epoch
        history["best_val_cc"] = best_val_cc
        (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        if epochs_without_improvement >= early_patience:
            print(f">> early stop at epoch {epoch} (best epoch {best_epoch}, val_cc {best_val_cc:.4f})", flush=True)
            break

    history["best_epoch"] = best_epoch
    history["best_val_cc"] = best_val_cc
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MSI-Net on UEyes (3 s window).")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--window", default="3s", choices=["1s", "3s", "7s"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="cap train images (shortcut for --limit-train)")
    parser.add_argument("--limit-train", type=int, default=None, help="cap train images (smoke runs)")
    parser.add_argument("--limit-val", type=int, default=None, help="cap val images (smoke runs)")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    limit_train = args.limit_train if args.limit_train is not None else args.limit
    run_training(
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
    )


if __name__ == "__main__":
    main()

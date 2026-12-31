#!/usr/bin/env python3
"""Fine-tune MSI-Net (SALICON init) on UEyes, 3 s window.

Recipe: full fine-tune, Adam lr 1e-6, grad clip 1.0, global batch 8, up to 30
epochs, ReduceLROnPlateau on val CC (factor 0.5, patience 3, threshold abs),
early stop patience 5 (min_delta 1e-4), seed 42, stratified 10% validation
split of the training rows, no augmentation.  The model is trained through
``MSINet.forward``'s trailing min-max normalisation, unchanged.

Data-parallel training (2+ GPUs) is active when torchrun sets WORLD_SIZE > 1:
the global batch is split across ranks, the train split is sharded by a
``DistributedSampler``, and rank 0 alone validates on the full val split and
owns checkpoints, history.json and logging.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from data_ui import (
    DEFAULT_DATA_ROOT,
    TARGET_SIZE,
    UEyesDataset,
    load_samples,
    stratified_split,
)
from losses_torch import cc_per_image, kld_loss
from msinet_torch import MSINet
from predict import load_checkpoint, select_device

DEFAULT_WEIGHTS = Path("weights/msinet_salicon_cpu.pth")
DEFAULT_OUT_DIR = Path("results/ueyes-3s")
VAL_KLD_CONVENTION = (
    "losses_torch.kld_loss (eps=1e-7 inside log and denominators, sum-normalised); "
    "eval_ui.py and the acceptance gate use metrics_ui.kld (eps=1e-9, denominator only)"
)
Batch = tuple[torch.Tensor, torch.Tensor]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_torch_save(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _capture_rng_state() -> dict[str, object]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            str(numpy_state[0]),
            [int(value) for value in numpy_state[1].tolist()],
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: dict[str, object]) -> None:
    python_state = state.get("python")
    if isinstance(python_state, tuple):
        random.setstate(python_state)
    numpy_state = state.get("numpy")
    if isinstance(numpy_state, (list, tuple)) and len(numpy_state) == 5:
        np.random.set_state(
            (
                str(numpy_state[0]),
                np.asarray(numpy_state[1], dtype=np.uint32),
                int(numpy_state[2]),
                int(numpy_state[3]),
                float(numpy_state[4]),
            )
        )
    torch_state = state.get("torch")
    if isinstance(torch_state, torch.Tensor):
        torch.set_rng_state(torch_state.cpu())
    cuda_states = state.get("cuda")
    if torch.cuda.is_available() and isinstance(cuda_states, list) and cuda_states:
        torch.cuda.set_rng_state_all([cast(torch.Tensor, s).cpu() for s in cuda_states])


def _distributed_env() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size > 1, rank, local_rank, world_size


def split_global_batch(batch_size: int, world_size: int) -> int:
    """Per-rank batch size for a fixed global batch."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if batch_size % world_size != 0:
        raise ValueError(
            f"global batch size {batch_size} is not divisible by world_size {world_size}"
        )
    per_rank = batch_size // world_size
    if per_rank < 1:
        raise ValueError(f"per-rank batch size {per_rank} must be >= 1")
    return per_rank


def validate(
    model: torch.nn.Module, loader: DataLoader[Batch], device: torch.device
) -> tuple[float, float]:
    """Full-set validation: mean per-image CC and mean KLD loss."""
    model.eval()
    total_cc = 0.0
    total_kld = 0.0
    total_images = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            if not bool(torch.isfinite(preds).all()):
                raise FloatingPointError("non-finite validation prediction")
            per_image_cc = cc_per_image(preds, targets)
            if not bool(torch.isfinite(per_image_cc).all()):
                invalid = int((~torch.isfinite(per_image_cc)).sum())
                raise FloatingPointError(f"non-finite validation CC for {invalid} image(s)")
            batch_kld = kld_loss(preds, targets)
            if not bool(torch.isfinite(batch_kld)):
                raise FloatingPointError("non-finite validation KLD loss")
            batch = images.shape[0]
            total_cc += float(per_image_cc.mean()) * batch
            total_kld += float(batch_kld) * batch
            total_images += batch
    if total_images == 0:
        raise ValueError("validation loader is empty")
    return total_cc / total_images, total_kld / total_images


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    meta: dict[str, object],
    training_state: dict[str, object] | None = None,
) -> None:
    payload: dict[str, object] = {"state_dict": model.state_dict(), "meta": meta}
    if training_state is not None:
        payload.update(training_state)
    atomic_torch_save(payload, path)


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
    resume: Path | None = None,
) -> dict[str, object]:
    distributed, rank, local_rank, world_size = _distributed_env()
    coord_group: dist.ProcessGroup | None = None
    if distributed:
        use_cuda = torch.cuda.is_available() and device_name != "cpu"
        if device_name == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda was requested but torch reports no CUDA device")
        backend = "nccl" if use_cuda else "gloo"
        if backend == "nccl":
            # RCCL P2P across these two RX 7900 XT (separate PCIe roots) hung
            # the GPUs with MMU page faults; host-staged copies are stable.
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if backend == "nccl":
            # CPU-side coordination so a non-validating rank never spins a GPU
            # collective while rank 0 validates.
            coord_group = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = select_device(device_name)
    is_main = rank == 0
    set_seed(seed + rank)

    samples = load_samples(data_root, window=window)
    splits = stratified_split(samples, val_fraction=val_fraction, seed=seed)
    train_samples = splits["train"][:limit_train] if limit_train else splits["train"]
    val_samples = splits["val"][:limit_val] if limit_val else splits["val"]
    if not train_samples or not val_samples:
        raise ValueError(f"empty split: train={len(train_samples)} val={len(val_samples)}")
    per_rank_batch = split_global_batch(batch_size, world_size) if distributed else batch_size
    if is_main:
        print(
            f">> split: train={len(train_samples)} val={len(val_samples)} "
            f"(full train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}) "
            f"window={window} device={device} world_size={world_size} "
            f"global_batch={batch_size} per_rank_batch={per_rank_batch}",
            flush=True,
        )

    train_dataset = UEyesDataset(train_samples)
    val_dataset = UEyesDataset(val_samples)
    generator: torch.Generator | None = None
    sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = None
    if distributed:
        sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=per_rank_batch,
            sampler=sampler,
            num_workers=num_workers,
        )
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=per_rank_batch,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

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
    if distributed:
        train_model: torch.nn.Module = DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )
    else:
        train_model = model

    optimizer = torch.optim.Adam(train_model.parameters(), lr=lr)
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
            _restore_rng_state(cast(dict[str, object], rng_state))
        train_generator_state = resume_payload.get("train_generator")
        if generator is not None and isinstance(train_generator_state, torch.Tensor):
            generator.set_state(train_generator_state.cpu())
        if is_main:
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
                "per_rank_batch_size": per_rank_batch,
                "world_size": world_size,
                "distributed": distributed,
                "epochs": epochs,
                "seed": seed,
                "limit_train": limit_train,
                "limit_val": limit_val,
                "val_fraction": val_fraction,
                "n_train": len(train_samples),
                "n_val": len(val_samples),
                "n_test": len(splits["test"]),
                "checkpoint_meta": checkpoint_meta,
                "val_kld_convention": VAL_KLD_CONVENTION,
            },
            "epochs": [],
        }
        epoch_rows = cast(list[dict[str, object]], history["epochs"])
        start_epoch = 0
        if is_main:
            baseline_cc, baseline_kld = validate(model, val_loader, device)
        else:
            baseline_cc, baseline_kld = 0.0, 0.0
        if distributed:
            baseline_pair = torch.tensor([baseline_cc, baseline_kld], dtype=torch.float64)
            dist.broadcast(baseline_pair, src=0, group=coord_group)
            baseline_cc, baseline_kld = float(baseline_pair[0]), float(baseline_pair[1])
        if not math.isfinite(baseline_cc) or not math.isfinite(baseline_kld):
            raise FloatingPointError(
                f"non-finite baseline validation metrics: cc={baseline_cc} kld={baseline_kld}"
            )
        history["baseline_val_cc"] = baseline_cc
        history["baseline_val_kld_loss"] = baseline_kld
        best_val_cc = baseline_cc
        best_epoch = 0
        epochs_without_improvement = 0
        if is_main:
            print(
                f">> baseline val_cc={baseline_cc:.4f} val_kld_loss={baseline_kld:.4f}",
                flush=True,
            )

    early_patience = 5
    min_delta = 1e-4
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    def meta_for(epoch: int, val_cc: float, val_kld_loss: float) -> dict[str, object]:
        return {
            "dataset": "ueyes",
            "dims": list(TARGET_SIZE),
            "window": window,
            "epoch": epoch,
            "val_cc": val_cc,
            "val_kld_loss": val_kld_loss,
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "seed": seed,
            "val_fraction": val_fraction,
            "source": f"fine-tune from {weights.name}",
            "verified": False,
        }

    for epoch in range(start_epoch + 1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()
        if sampler is not None:
            sampler.set_epoch(epoch)
        lr_used = float(optimizer.param_groups[0]["lr"])

        train_model.train()
        train_loss_sum = 0.0
        train_images = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = train_model(images)
            loss = kld_loss(preds, targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch} rank {rank}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f"non-finite gradient norm at epoch {epoch} rank {rank}")
            optimizer.step()
            batch = images.shape[0]
            train_loss_sum += float(loss.detach()) * batch
            train_images += batch
        if distributed:
            stats = torch.tensor([train_loss_sum, float(train_images)], dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=coord_group)
            train_loss = float(stats[0] / stats[1]) if float(stats[1]) > 0 else 0.0
        else:
            train_loss = train_loss_sum / max(train_images, 1)

        if is_main:
            val_cc, val_kld_loss = validate(model, val_loader, device)
        else:
            val_cc, val_kld_loss = 0.0, 0.0
        if distributed:
            val_pair = torch.tensor([val_cc, val_kld_loss], dtype=torch.float64)
            dist.broadcast(val_pair, src=0, group=coord_group)
            val_cc, val_kld_loss = float(val_pair[0]), float(val_pair[1])
        if not math.isfinite(val_cc) or not math.isfinite(val_kld_loss):
            raise FloatingPointError(
                f"non-finite validation metrics at epoch {epoch}: cc={val_cc} kld={val_kld_loss}"
            )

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
            "epoch_seconds": epoch_seconds,
            "peak_gpu_mb": peak_gpu_mb,
        }
        epoch_rows.append(row)
        if is_main:
            print(
                f">> epoch {epoch}/{epochs} lr={lr_used:.2e} train_loss={train_loss:.4f} "
                f"val_cc={val_cc:.4f} val_kld_loss={val_kld_loss:.4f} "
                f"time={epoch_seconds:.1f}s peak_gpu={peak_gpu_mb:.0f}MB",
                flush=True,
            )

        if val_cc > best_val_cc + min_delta:
            best_val_cc = val_cc
            best_epoch = epoch
            epochs_without_improvement = 0
            if is_main:
                save_checkpoint(out_dir / "best.pth", model, meta_for(epoch, val_cc, val_kld_loss))
        else:
            epochs_without_improvement += 1

        history["epochs"] = epoch_rows
        history["best_epoch"] = best_epoch
        history["best_val_cc"] = best_val_cc
        if is_main:
            training_state: dict[str, object] = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "best_val_cc": best_val_cc,
                "best_epoch": best_epoch,
                "rng": _capture_rng_state(),
                "train_generator": generator.get_state() if generator is not None else None,
                "history": history,
            }
            save_checkpoint(
                out_dir / "last.pth",
                model,
                meta_for(epoch, val_cc, val_kld_loss),
                training_state,
            )
            atomic_write_text(out_dir / "history.json", json.dumps(history, indent=2) + "\n")

        if epochs_without_improvement >= early_patience:
            if is_main:
                print(
                    f">> early stop at epoch {epoch} "
                    f"(best epoch {best_epoch}, val_cc {best_val_cc:.4f})",
                    flush=True,
                )
            break

    if distributed and dist.is_initialized():
        dist.destroy_process_group()
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MSI-Net on UEyes (3 s window).")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--window", default="3s", choices=["1s", "3s", "7s"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="GLOBAL batch size (divided across ranks under torchrun)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="cap train images (shortcut for --limit-train)")
    parser.add_argument("--limit-train", type=int, default=None, help="cap train images (smoke runs)")
    parser.add_argument("--limit-val", type=int, default=None, help="cap val images (smoke runs)")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None,
                        help="resume from a last.pth checkpoint (restores optimiser, scheduler, epoch, RNG)")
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
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

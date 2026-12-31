# MSI-Net UI fine-tune — phase 2 report (review fixes + DDP)

Date: 2026-12-31. Worktree: `saliency.worktrees/ui-finetune` (branch `ui-finetune`).
Code commit: `f18127e` (`fix: harden UEyes fine-tune pipeline and add DDP training`);
the docs/commit with this report follows that commit. Reviews folded in:
`research/review-phase1.md`, `research/review-phase1-glm.md`,
`research/review-phase1-mimo.md`.

## 1. Review follow-ups fixed (file:line)

| Finding (review) | Fix | Test |
|---|---|---|
| eval silently drops non-finite metrics; `by_category` propagates NaN | `eval_ui.py:101` `summarize_convention` counts `n_invalid` per metric/category and raises in strict mode (`eval_ui.py:145-152`); categories average finite entries only and report `by_category_invalid`; `evaluate` uses `strict=True` | `tests/test_eval_ui.py::test_summarize_counts_nonfinite_and_does_not_propagate_nan`, `::test_evaluate_fails_loud_on_nonfinite_metric` |
| val split hardcoded seed 42 (and val_fraction 0.1) | `eval_ui.py:155` `_resolve_split_config` derives seed + `val_fraction` from checkpoint meta, rejects conflicting `--seed`/`--val-fraction`, and `eval_ui.py:184-240` records `split_seed`, `split_val_fraction`, `split_names_sha256`; `train_ui.py:424-433` writes `seed`/`val_fraction` into checkpoint meta | `test_eval_ui.py::test_eval_val_split_follows_checkpoint_seed_and_fraction` (seed 7 ≠ 42 and val_fraction 0.2) |
| `cc_mean` returns 0.0 when all val images are non-finite | `losses_torch.py:49-58` returns NaN on all-invalid; `train_ui.py:153-174` validates predictions, per-image CC and KLD loss and raises `FloatingPointError`; loop also rejects non-finite `val_cc`/`val_kld_loss` (`train_ui.py:482-485`) | `tests/test_losses.py::test_cc_per_image_and_mean`; `tests/test_train_ui.py::test_validate_rejects_all_invalid_cc`, `::test_loop_fails_loud_on_non_finite_val_metric` (two parametrised cases) |
| `best.pth` written on epoch 1 even below baseline | Baseline val CC measured before epoch 1, `best_val_cc` initialised to it (`train_ui.py:408-412`), improvement requires `> best + 1e-4` (`:514-519`); baseline kept in `history.json` (`baseline_val_cc`, `baseline_val_kld_loss`) | `tests/test_train_ui.py::test_best_tracks_improvement_and_baseline`, `::test_best_not_written_below_baseline` (2 epochs each, asserts max/argmax and baseline guard) |
| no resume; checkpoints + history written non-atomically | `train_ui.py:65`/`:79` atomic text/torch writes via same-dir tmp + `os.replace`; `last.pth` stores optimizer, scheduler, epoch, counters, RNG (Python/NumPy/torch/CUDA) and shuffle generator (`:521-542`); `--resume` (`:210`, `:577`) restores them with config-mismatch rejection (`:286-317`, `:334-365`) | `tests/test_train_ui.py::test_resume_round_trip` (short run → resume, epochs/rows match uninterrupted run), `::test_resume_rejects_mismatched_seed`, `::test_atomic_saves_leave_old_file_on_failure` |
| ReduceLROnPlateau relative threshold ≠ absolute `min_delta` | `train_ui.py:335` sets `threshold_mode="abs"`, `threshold=1e-4` (torch's API knob is `threshold_mode`, not `threshold="abs"`) | `tests/test_train_ui.py::test_lr_used_is_logged_before_plateau_step` (decay occurs, `lr` stable) |
| `predict.py` rejects `ueyes` checkpoints | `predict.py:219` `FINE_TUNE_DATASETS=("ueyes",)`; `resolve_dataset` (`:222-248`) accepts it and takes dims from checkpoint meta; CLI choices include it (`:371`) | `tests/test_predict_ui.py::test_resolve_dataset_accepts_ueyes_with_meta_dims`, `::test_predict_cli_accepts_fine_tuned_checkpoint` |
| `torch.jit.trace` gone in torch 2.16, fallback silently eager | `predict.py:300-308` gates trace/freeze on `hasattr`; `:329-342` tries `torch.compile(backend="aot_eager")` before eager; `ACCELERATORS` updated (`:43`); README updated (`README.md:80-101`) | `tests/test_predict_ui.py::test_infer_falls_back_to_aot_eager`; CPU probe recorded in README: aot_eager bit-identical to eager (0.461 s vs 0.470 s, first call 3.01 s), `hasattr(torch.jit,"trace")` False |
| 1-px image crashes `squeeze()` | `predict.py:111` uses `squeeze(0).squeeze(0)` | `tests/test_predict_ui.py::test_resize_image_one_pixel_dimensions` (1×320 and 320×1 through pad) |
| uv indexes lost `explicit = true`; AMD packages attributed to PyTorch registry | `pyproject.toml:53`/`:58` both indexes `explicit = true`; `rocm[libraries,device-gfx1100]==10.2.0` kept (`:11`); because uv applies `tool.uv.sources` only to direct deps, `rocm-sdk-index` group + sources (`:19-90`) anchor the transitive `triton-rocm`/`rocm-sdk-*` packages to the right indexes; `uv.lock` now attributes `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, all 25 `rocm-sdk-device-*` to `stable.repo.amd.com`, torch/triton to `download.pytorch.org`, normal packages to PyPI; versions unchanged | `uv lock --check` OK, `uv sync --frozen` "Checked 52 packages" (no changes) |
| dead `UEYES_ROOT` setdefault | removed `import os` and `os.environ.setdefault` (`fetch_ueyes.py:185-198`) | existing fetch tests green |
| README stale env/CPU-table/index wording + fine-tune flags | `README.md:60-68` (20 GB ROCm venv, torch 2.16 ROCm, `requires-python >=3.11`), `:80-101` (CPU table labelled torch 2.15 measurements; aot_eager fallback), `:125-151` (`--resume`, torchrun DDP, model_grid headline, `val_kld_loss` naming) | — |
| plan §7.4 said native headline | `research/msinet-ui-finetune-plan.md:131-137` records `model_grid` as adopted headline with native second column; gate stays defined under `model_grid` (`:95`) | — |
| mimo: logged `lr` was next epoch's rate | `train_ui.py:446` captures `lr_used` before training/scheduler; `:497-498` logs `lr` and `lr_next`; printed line uses `lr_used` (`:508`) | `test_train_ui.py::test_lr_used_is_logged_before_plateau_step` |
| mimo: `val_kld` name collides with gate KLD convention | renamed history/meta keys to `val_kld_loss` (`train_ui.py:431`, `:501`, `:509`) and recorded `val_kld_convention` in history config (`:390`); baseline key `baseline_val_kld_loss` (`:409`) | `test_train_ui.py::test_tiny_training_loop` asserts key rename + convention |
| mimo: `_index_files` silently last-wins on duplicate stem | `data_ui.py:74-86` raises on duplicate stem | `tests/test_data_ui.py::test_duplicate_stem_is_rejected` |
| mimo: all-zero GT heatmap gives silent perfect loss | `data_ui.py:236-239` rejects an empty GT heatmap in `UEyesDataset.__getitem__` | `tests/test_data_ui.py::test_empty_heatmap_is_rejected` |
| model_grid float vs uint8 quantisation note | documented in `eval_ui.py` module docstring (`:11-15`) | — |

Deferred (not in the fix list or explicitly left for later):
- no committed ruff/mypy pre-commit/pre-push hooks (config exists; manual runs green);
- `--limit-train/--limit-val` still slice category-grouped split lists (desktop-only smoke bias), unchanged to preserve the phase-1 prototype semantics;
- eval_ui still decodes each image twice for native `original_size`;
- checkpoint sha256 not stored in history/eval JSON (split-name hash is now recorded);
- full 2-GPU smoke/timing proof (blocked by the GPU hang incident below; see §3).

Mutation proofs (break-on-purpose, restored after; logs in gitignored `results/mutation_eval.log` and `results/mutation_train.log`):
- eval_ui non-finite guard removed → `test_summarize_counts_nonfinite...` and
  `test_evaluate_fails_loud_on_nonfinite_metric` both failed (`DID NOT RAISE ValueError`), rc=1.
- `cc_mean` reverted to 0.0 + `validate` non-finite guard removed → `test_cc_per_image_and_mean`
  failed (got 0.0 instead of NaN) and `test_validate_rejects_all_invalid_cc` failed
  (`DID NOT RAISE FloatingPointError`), rc=1.

## 2. DDP design (train_ui.py)

- Launch: `torchrun --standalone --nproc_per_node=2 train_ui.py ...`; `_distributed_env()`
  reads `WORLD_SIZE/RANK/LOCAL_RANK/LOCAL_RANK` from torchrun (defaults to single-process,
  path unchanged for CPU/single GPU). Backend is `nccl` on CUDA and `gloo` on CPU
  (probed: `nccl=True`, `gloo=True`, 2× "AMD Radeon RX 7900 XT", allreduce 3.0 on both ranks).
- Global batch stays 8: `split_global_batch(8, 2) == 4` samples per rank
  (`train_ui.py:139-151`, used at `:254`); non-divisible batch raises.
- `DistributedSampler` over the TRAIN split only (`train_ui.py:267-276`), seed=`seed`,
  `set_epoch(epoch)` each epoch (`:449`); per-rank RNG seed `seed + rank` (`:238`).
  Unit test `tests/test_train_ui.py::test_ddp_sampler_splits_train_without_overlap`:
  1,694 train images split into 847/847 with zero overlap, global batch 8 → 4/rank.
- Validation is never sharded: rank 0 validates the full val split (188 full / 25 smoke),
  batch size = global batch (`:273-275`, `:474-476`). Metadata (baseline, val CC/KLD,
  train-loss stats) crosses ranks via a CPU `gloo` subgroup (`:225-228`, `:396-400`,
  `:469-471`, `:480-481`) so a waiting rank never spins a GPU collective during validation.
- Rank 0 owns logging, `best.pth`, `last.pth` and `history.json` writes (`:415`, `:508-546`);
  epoch line is `>> epoch N/M lr=... train_loss=... val_cc=... val_kld_loss=... time=...s peak_gpu=...MB`.
  Checkpoints and history are atomic; resume works on single-rank and DDP.
- NCCL/RCCL default: `train_ui.py:222` sets `NCCL_P2P_DISABLE=1` (via `setdefault`) before
  `init_process_group` for the nccl backend, based on the incident below; an explicit env
  value still overrides it.

CPU 2-rank smoke (only proven distributed run):
`uv run --frozen --offline torchrun --standalone --nproc_per_node=2 train_ui.py
--weights weights/msinet_salicon_cpu.pth --device cpu --epochs 1 --batch-size 2
--limit-train 2 --limit-val 1 --out-dir results/ddp-cpu-smoke`
→ both ranks ran, baseline val_cc 0.5455, epoch 1 val_cc 0.5456, 4.5 s, rank-0 history.json
written with `distributed: true, world_size: 2, per_rank_batch_size: 1`.

## 3. GPU hang incident (2-GPU smoke NOT proven)

Device mapping probed: `cuda:0` = PCI `0000:0d:00.0` (`card1`, `renderD128`, display GPU
used by Xwayland/plasmashell/Telegram/Firefox, has CRTCs); `cuda:1` = `0000:10:00.0`
(`card0`, `renderD129`, headless, "Cannot find any crtc or sizes"). Both GPUs run MSINet
forward/backward individually (card1 14.5 s, card0 6.8 s for one batch 4 step).

Attempt 1 — 2026-12-31 04:24 (journal local time):
`uv run --frozen --offline torchrun --standalone --nproc_per_node=2 train_ui.py
--weights weights/msinet_salicon_cpu.pth --device cuda --epochs 2 --batch-size 8
--limit-train 100 --limit-val 25 --out-dir results/ddp-smoke-2gpu`
- Log reached only `>> split: ... world_size=2 global_batch=8 per_rank_batch=4` and
  `>> baseline val_cc=0.5109 val_kld_loss=1.1437`; no epoch line, no checkpoint/history.
- `HW Exception by GPU node-3 ... reason :GPU Hang`; rank 1 (`pid 442616`) abort S6,
  rank 0 SIGTERM. Journal: `amdgpu 0000:10:00.0: MES failed to respond to
  msg=REMOVE_QUEUE/SUSPEND`, `reset compute queue (1:3:2)`, `queue id 0x1 at pasid 442616
  is reset`, `device wedged, but no recovery needed`; later `[gfxhub] page faults`
  at `0x00007fff002ef000` (`GCVM_L2_PROTECTION_FAULT_STATUS:0x00000A30`, CPC client).
- `gpu_busy_percent` card0 100%, card1 ~0 after the hang.

Attempt 2 — 2026-12-31 04:29, after adding the CPU gloo coordination subgroup:
same command/out-dir; both ranks reached baseline again and then both GPUs hung:
`HW Exception ... GPU Hang` on node-2 and node-3.
Journal: 04:29:45 `0000:0d:00.0` (card1/cuda:0, rank 0 `pid 514434`) MES failed
REMOVE_QUEUE/SUSPEND, `reset compute queue (1:2:2)`, `queue id 0x2 at pasid 514434 is reset`,
`device wedged`; 04:29:50 `0000:10:00.0` (card0/cuda:1, rank 1 `pid 514435`) same;
04:30:13 `SET_SHADER_DEBUGGER` failed on both; 04:30:17 page faults on both GPUs at
`0x00007fff002ef000` / `0x00007fff02600000` (`GCVM_L2_PROTECTION_FAULT_STATUS:0x00000A30`,
CPC client). Processes killed; no epoch line, no checkpoint/history.
Afterward a plain `torch.ones(4,4,device="cuda:0")` hung for >15 s, card1
`gpu_busy_percent` stuck at 100, kernel kept logging page faults on `0000:0d`; no root/sudo
on this host to write `/sys/class/drm/card1/device/reset` (root-only). Main confirmed the
same wedged state; the operator was asked how to recover (reboot vs root reset).

Probe evidence on the likely mechanism: a single 1-step DDP probe (MSINet batch 4/rank,
no clip) succeeded once (7.7 s); an earlier 5-step probe could not run because card1 was
still wedged from the preceding attempt. After card1 recovered enough, the 5-step DDP probe
(`results/ddp_train_probe.py`: MSINet, DDP, batch 4/rank, `clip_grad_norm_` 1.0, 5 steps)
completed on both ranks with `NCCL_P2P_DISABLE=1` in 15.1 s, all finite loss/grad norms
(both ranks stepping 0→4). This ran before the stop-GPU instruction; no GPU work was run
after the stop. Hypothesis: RCCL P2P across the two RX 7900 XT on different PCIe roots
faults/hangs GPUs under sustained/overlapped compute; `NCCL_P2P_DISABLE=1` forces
host-staged copies and is now the `train_ui.py:222` default for nccl.

**Status: the 2-GPU GPU smoke run of `train_ui.py` is NOT proven** (no completed epoch,
no DDP val CC, no DDP wall-clock timing, `results/ddp-smoke-2gpu` has logs only).
Per-step/full-run timing estimates for 2 GPUs are therefore deferred; single-GPU prototype
reference remains `results/prototype-ui-3s/history.json` (epochs 63.3 s + 39.9 s,
val_cc 0.5109 → 0.5389 → 0.5594 on 100 train / 25 val, batch 4).

Next attempt after GPU recovery/reboot:
1. Run the 2-rank smoke with P2P disabled (now default in code, or set explicitly):
   `NCCL_P2P_DISABLE=1 uv run --frozen --offline torchrun --standalone --nproc_per_node=2
   train_ui.py --weights weights/msinet_salicon_cpu.pth --device cuda --epochs 2
   --batch-size 8 --limit-train 100 --limit-val 25 --out-dir results/ddp-smoke-2gpu`
   and verify both `card0`/`card1` `gpu_busy_percent` show load and the
   `>> epoch ... val_cc=...` lines appear; record val CC and epoch wall clock.
2. If the display GPU (`cuda:0`) is not immediately usable, run the single-GPU prototype
   on the headless GPU: `HIP_VISIBLE_DEVICES=1 uv run --frozen --offline train_ui.py
   --weights weights/msinet_salicon_cpu.pth --device cuda --epochs 2 --batch-size 4
   --limit-train 100 --limit-val 25 --out-dir results/prototype-ui-3s-headless`.
3. Re-measure per-epoch wall clock and estimate full 30-epoch 2-GPU time.

## 4. Exact command for the full 30-epoch run

```
NCCL_P2P_DISABLE=1 uv run --frozen --offline torchrun --standalone --nproc_per_node=2 \
  train_ui.py --weights weights/msinet_salicon_cpu.pth --device cuda \
  --batch-size 8 --epochs 30 --seed 42 --out-dir results/ueyes-3s
```
(`train_ui.py` also sets `NCCL_P2P_DISABLE=1` by default for the nccl backend, so plain
`uv run --frozen --offline torchrun ...` is equivalent on this host. Resume by appending
`--resume results/ueyes-3s/last.pth`.)

## 5. Verification run this session

- `uv run --frozen --offline ruff check .` → all checks passed.
- `uv run --frozen --offline mypy predict.py data_ui.py losses_torch.py metrics_ui.py
  train_ui.py eval_ui.py fetch_ueyes.py msinet_torch.py tests` → no issues (16 files).
- `uv run --frozen --offline pytest -q` → 41 passed (9.16 s).
- `uv lock --check` OK; `uv sync --frozen` → "Checked 52 packages in 0.37ms" (no changes).
- CPU 2-rank torchrun smoke: passed (see §2).
- Mutation proofs: both silent-failure fixes discriminate (see §1).

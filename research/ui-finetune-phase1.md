# MSI-Net UI fine-tune — phase 1 report

Date: 2026-12-31. Worktree: `saliency.worktrees/ui-finetune` (branch `ui-finetune`).

## 1. Compute environment (ROCm)

| Item | Value |
|---|---|
| torch | `2.16.0+rocm10.2` from `https://download.pytorch.org/whl/rocm10.2` (cp312 wheel `torch-2.16.0+rocm10.2-cp312-cp312-manylinux_2_28_x86_64.whl`, sha256 `ed7412d6…6992`) |
| ROCm runtime | `rocm[libraries,device-gfx1100]==10.2.0` from `https://stable.repo.amd.com/rocm/core/whl-next/` (plus `rocm-sdk-*`) |
| `torch.version.hip` | `7.17.26434` |
| `torch.cuda.is_available()` | `True`, 2 devices |
| Device name | `AMD Radeon RX 7900 XT` |
| Real op proof | 512×512 fp32 matmul on `cuda:0` vs CPU float64 reference: max abs diff `9.54e-5` (`DEVICE PROOF OK`) |
| `.venv` size | 20 GB (`_rocm_sdk_libraries` 15 GB, torch 2.2 GB, `_rocm_sdk_core` 1.6 GB, triton 1.3 GB) |

Resolution notes: the PyTorch index alone was not enough because the 2.16 wheel
declares `rocm[device-all,libraries]==10.2.*`; the AMD index supplies `rocm`
10.2.0 sdist and the SDK wheels. `requires-python` moved from `>=3.10` to
`>=3.11` because the 2.16 ROCm wheel has no cp310 build. No environment/LD
workaround was needed on this NixOS host.

CPU inference regression after the bump (`uv run predict.py … --device cpu` on
MIT1003 `i05june05_static_street_boston_p1010764.jpeg` vs the checked-in bench
prediction `predictions/msinet/…png`): max abs diff **1 gray level**,
100 % pixels within ±1 (mean abs 7.6e-6).

## 2. UEyes dataset

Fetched to `~/.local/share/saliency-ueyes/` (12,912,746,325 bytes, md5
`c2d53e6af0a47e1f459416d6839ec2c1` verified). Layout and metadata details in
`research/ueyes-layout.md` (notably the split file ships as
`image_types.csv`, semicolon-delimited, not `info.csv`). Split with seed 42:
1,684 train / 188 val / 108 test, 47 val per category.

## 3. Zero-shot gate (`msinet_salicon_cpu.pth`, UEyes test 108, 3 s)

| Convention | CC | KLD (benchmark) | NSS | SIM | AUC-Judd |
|---|---:|---:|---:|---:|---:|
| **model_grid (240×320 GT, adopted)** | **0.4912 ± 0.163** | **1.1966 ± 0.403** | **1.5650 ± 0.646** | 0.4481 | 0.8395 |
| native (prediction upscaled, native GT) | 0.4425 ± 0.171 | 1.1898 ± 0.418 | 1.0544 ± 0.444 | 0.4538 | 0.7592 |
| published (foveacast) | 0.4934 ± 0.094 | 1.1682 ± 0.246 | 1.5776 ± 0.451 | — | — |

The `model_grid` convention (ground truth resized/padded to 240×320, prediction
kept at model resolution) reproduces the published numbers (ΔCC −0.002, ΔNSS
−0.013, ΔKLD +0.028); the native-resolution convention is far off on NSS
(1.054 vs 1.578) and CC (−0.051). **Adopted convention: model_grid** (headline);
native reported as second column. The published ± values are stdev over 27
batches (foveacast `eval.py`), ours over 108 images, hence the wider std.

Metrics: CC/SIM/AUC-Judd/NSS and KLD use the definitions of the sibling
`benchmark/metrics.py` (KLD eps=1e-9 in the denominator only), replicated in
`metrics_ui.py` and pinned by `tests/test_metrics_ui.py`. Per-category
breakdown in `research/eval-zeroshot-ueyes-test3s.json`; summary in
`research/ueyes-summary.json`.

## 4. Prototype run (GPU, RX 7900 XT)

Command: `uv run train_ui.py --weights weights/msinet_salicon_cpu.pth --device cuda
--epochs 2 --batch-size 4 --limit-train 100 --limit-val 25 --out-dir results/prototype-ui-3s`
(seed 42, lr 1e-6, from `weights/msinet_salicon_cpu.pth`, state_dict strict=True).

| Metric | Baseline (epoch 0) | Epoch 1 | Epoch 2 |
|---|---:|---:|---:|
| train loss (KLD) | — | 1.0415 | 0.9602 |
| val CC (25 imgs) | 0.5109 | 0.5389 | 0.5594 |
| val KLD | 1.1437 | 1.0648 | 1.0089 |
| epoch wall clock | — | 63.3 s | 39.9 s |
| peak GPU memory | 1287 MB | 1287 MB | 1287 MB |

Smoke gate: val CC moved 0.5109 → 0.5389 → 0.5594 (+0.0485 over two
epochs, monotone) and val KLD fell 1.1437 → 1.0089; train loss fell too.
Epoch 1 is slower than epoch 2 (first-step MIOpen warm-up / data cache).
Artifacts: `results/prototype-ui-3s/{best,last}.pth`, `history.json` (gitignored).
Full-run timing is not started in this pass; linear scaling from the 125-image
prototype (39.9 s steady epoch) puts a full 1,872-image epoch at ~8–10 min
(~4–5 h for 30 epochs), with no attempt to optimise the loader yet.

## 5. Tests / lints

- `uv run pytest -q`: 22 tests (losses, transform parity, gradient flow
  through the trailing min-max normalisation, metrics parity vs
  `benchmark/metrics.py`, UEyes loader/split, eval both conventions, synthetic
  fetch/unpack/summary, tiny training loop).
- `uv run ruff check .` and `uv run mypy …`: green (legacy TF1 stack excluded
  from ruff; mypy checked the torch code).
- Mutation check: dropping `torch.log` from the KLD made the two KLD tests
  fail (then restored).

## 6. Review follow-ups (2026-12-31)

Fixed after the phase-1 reviews (`review-phase1.md`, `review-phase1-glm.md`,
`review-phase1-mimo.md`; full detail in `research/ui-finetune-phase2.md` §1):

- Non-finite per-image metrics are counted (`n_invalid`) and fail loud in
  `eval_ui.py:101-152`; categories no longer propagate NaN.
- `eval_ui.py:155-240` derives the val split seed and `val_fraction` from the
  checkpoint metadata (rejects conflicting flags, records split seed/fraction/hash);
  `train_ui.py:424-433` records both in checkpoint meta.
- `losses_torch.py:49-58` returns NaN on all-invalid `cc_mean`; `train_ui.py:153-174`
  and `:482-485` fail loud on non-finite validation predictions/CC/KLD and val metrics.
- Baseline val CC is measured before epoch 1 and initialises `best_val_cc`
  (`train_ui.py:408-412`, `:514-519`); baseline is in `history.json`; `best.pth` is only
  written on a real improvement.
- `train_ui.py:65,79,184,210,286-365,521-542,577`: atomic checkpoint/history writes and
  `--resume` restoring optimizer/scheduler/epoch/counters/RNG/shuffle state.
- `train_ui.py:335`: ReduceLROnPlateau uses `threshold_mode="abs"`, `threshold=1e-4`.
- `predict.py:219-248` accepts `ueyes` with dims from checkpoint meta;
  `predict.py:111` fixes the 1-px `squeeze`; `predict.py:300-342` gates `torch.jit.trace`
  and falls back to `torch.compile(backend="aot_eager")`.
- `pyproject.toml:19-90,53,58` restores `explicit = true` on both uv indexes and anchors
  the transitive ROCm SDK packages to the AMD index in `uv.lock` (keeping
  `rocm[libraries,device-gfx1100]==10.2.0`); `uv lock --check` and `uv sync --frozen` pass.
- `fetch_ueyes.py:185-198` drops the dead `UEYES_ROOT` setdefault.
- README (`:60-68`, `:80-101`, `:125-151`) updated for the ROCm venv/torch pin, aot_eager
  fallback, model_grid headline, `--resume` and torchrun DDP; plan §7.4 updated
  (`research/msinet-ui-finetune-plan.md:131-137`).
- mimo review: `lr` logged is the rate used for that epoch (`train_ui.py:446,497-498`);
  validation loss renamed `val_kld_loss` with its convention recorded (`:390,431,501`);
  duplicate file stems rejected (`data_ui.py:74-86`); all-zero GT heatmap rejected
  (`data_ui.py:236-239`).
- New DDP support in `train_ui.py` (global batch 8 = 4/rank, DistributedSampler on train,
  full val on rank 0, rank-0 checkpoints/history/logging) and tests; two silent-failure
  mutation proofs recorded in phase 2 §1. The 2-GPU GPU smoke is **not** proven because
  of the DDP GPU hang incident documented in `research/ui-finetune-phase2.md` §3; the CPU
  2-rank torchrun smoke is the only proven distributed run.

Deferred: committed ruff/mypy hooks, seeded limit-train/limit-val slicing, avoiding the
double image decode in `eval_ui.py`, checkpoint sha256 provenance, and the 2-GPU GPU
smoke/timing proof (blocked by the GPU hang incident).

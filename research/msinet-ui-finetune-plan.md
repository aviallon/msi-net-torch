# Plan — fine-tuning MSI-Net (SALICON) for UI saliency

Status: draft for the operator's decision. Evidence lives in the three sibling notes:
`ui-saliency-datasets.md` (dataset inventory), `ui-saliency-finetune-lit.md`
(recipe, traps, published numbers), `local-training-code.md` (what the current
code can and cannot do).

## 1. Goal

Fine-tune the existing SALICON MSI-Net checkpoint (`saliency/weights/msinet_salicon_cpu.pth`,
state_dict of 46 tensors, 240×320 input) on a UI eye-tracking dataset, and evaluate
with the metrics already implemented in `benchmark/metrics.py` (CC, SIM, AUC-Judd,
sAUC, NSS, KLD).

## 2. Dataset: UEyes (CHI 2023)

| Attribute | Value |
|---|---|
| Screens | 1,980: 495 webpage, 495 desktop UI, 495 mobile UI, 495 poster |
| Viewers | 62 (of 66 recruited), 7 s free viewing, 1920×1200 monitor, Gazepoint GP3 60 Hz |
| Labels | fixation maps + heatmaps at 1 s / 3 s / 7 s, scanpaths, raw logs; `info.csv` with a train/test flag |
| Licence | CC BY 4.0, open |
| Download | `https://zenodo.org/api/records/8010312/files/UEyes_dataset.zip/content`, 12.9 GB, md5 `c2d53e6af0a47e1f459416d6839ec2c1` |
| Disk | 98 GB free on `/` — zip + extraction ≈ 26 GB, fits |

Alternatives considered and why not first: Mobile UI Saliency (193 images, licence
unstated), FiWI (149 images, 11 viewers, Dropbox unreadable), Imp1k (mouse importance
not gaze, host down), MASSVIS (no redistribution, form down), WebSaliency (no link).
Mobile UI Saliency is the only credible second dataset (small enough to be a
smoke test and a cross-dataset check).

## 3. Recipe (from the foveacast precedent: SALICON MSI-Net → UEyes)

| Knob | Value | Note |
|---|---|---|
| Init | `msinet_salicon_cpu.pth` | from-scratch was rejected by the precedent ("would underfit" on 1,980 images) |
| Freeze | none — full fine-tune | no source found that freezes the VGG16 encoder |
| Loss | KLD, per-image sum-normalised, `eps=1e-7` in every division and log | the exact Kroner formula; the precedent's port |
| Optimiser | Adam, lr 1e-6, grad_clip 1.0 | 10× below the SALICON lr 1e-5 |
| Batch | 8 | 1,684 train → ~211 steps/epoch |
| Epochs | 30, early stop patience 5 (`min_delta` 1e-4) | best checkpoint was at epoch 25 |
| Schedule | ReduceLROnPlateau on val CC, factor 0.5, patience 3 | |
| Input | 240×320, aspect-preserving resize + symmetric pad (126 stimuli, 0 maps) | already implemented in `saliency/predict.py` for inference; must be mirrored for training |
| Target | `heatmaps_3s` (closest UEyes window to SALICON's ~5 s) | one model per window; do not mix windows between train and eval |
| Augmentation | none | precedent's explicit choice |
| Validation metric | Pearson CC on val images | |
| Split | test = `info.csv` test flag (108 images); val = stratified 10 % of train (188), seed 42; train = 1,684 | same numbers as the precedent |

### Expected baseline (published, 108-image UEyes test, 3 s)

| Model | CC | KLD | NSS |
|---|---|---|---|
| MSI-Net zero-shot | 0.4934 | 1.1682 | 1.5776 |
| MSI-Net fine-tuned | 0.7068 | 0.6574 | 2.2879 |

These are the acceptance references. The zero-shot row is also the reproducibility
gate for our own preprocessing (step 2 below).

### Two known subtleties to settle in the code, with a stated default

1. **Min–max normalisation inside `MSINet.forward`** (`msinet_torch.py:167-170`):
   the TF graph had it, so SALICON was trained through it. Default: keep forward
   unchanged and train through the normalisation (parity with the graph); if the
   loss proves unstable, the alternative is a raw-logit head — not the first try.
2. **Evaluation resolution**: metrics need prediction and GT on the same grid.
   `benchmark/analyze.py` compares at GT resolution (prediction upscaled back,
   overfull resize + centre crop, as `predict.py` postprocess already does). The
   precedent's numbers may have been computed at 240×320. Decide from the data:
   run the zero-shot model both ways (native 1920×1200 GT vs GT resized to 240×320)
   and keep the convention that reproduces ≈ CC 0.49 / KLD 1.17 / NSS 1.58; record
   which one in the evaluation report and never mix conventions across rows.

## 4. What must be built (all inside `saliency/`, torch only)

| Piece | File | Content |
|---|---|---|
| UEyes loader | `data_ui.py` | reads `info.csv`, image → 240×320 pad/resize, GT heatmap/fixmap → same transform with pad 0; no hardcoded count assertion; DataLoader with shuffle |
| Losses | `losses_torch.py` | KLD (sum-normalised, `eps=1e-7`); CC as a validation metric |
| Training loop | `train_ui.py` | Adam 1e-6, grad clip, ReduceLROnPlateau on val CC, early stop, `best.pth` + `last.pth` with `meta`, history JSON; CLI flags for lr/batch/epochs/input size/window/seed |
| Evaluation | `eval_ui.py` (or an entry in `benchmark/`) | imports `benchmark/metrics.py` (CC, SIM, AUC-Judd, sAUC, NSS, KLD); per-category (web/desktop/mobile/poster) breakdown; writes preds as 8-bit PNG at GT resolution |
| Config | `config_ui.py` or constants in `train_ui.py` | separate from `config.py`'s frozen SALICON values |
| Tests | `tests/` (or the repo's existing test convention) | GT-map transform parity vs the image transform; KLD ≈ 0 for identical maps; gradient flows through the normalisation; a 2-epoch smoke run on 100 images |

Not in scope for the first pass: ONNX export (`msinet-ort/` already knows how to
convert an ONNX graph, but re-quantising is a later track), TranSalNet fine-tune.

## 5. Steps and gates

| # | Step | Gate |
|---|---|---|
| 1 | Download UEyes to `~/.local/share/saliency-ueyes/`, verify md5, unpack | md5 matches; `info.csv` has the expected rows and train/test flags |
| 2 | Zero-shot eval of `msinet_salicon_cpu.pth` on the 108 test images | CC/KLD/NSS within noise of 0.49 / 1.17 / 1.58 → preprocessing and eval are right |
| 3 | Build loader + loss + loop + tests | unit tests green; a 2-epoch 100-image run completes and val CC moves |
| 4 | Prototype timing run: 100 train images, batch 4, 2 epochs | wall-clock per epoch measured on this machine → decide CPU vs GPU for the full run |
| 5 | Full 3 s fine-tune: 1,684 / 188 / 108, 30 epochs max | best val CC checkpoint; test (`model_grid` convention) CC ≥ 0.70, KLD ≤ 0.66, NSS ≥ 2.29 |
| 6 | Evaluation report in `saliency/research/` | table: zero-shot vs fine-tuned, per category, with paired bootstrap CI (reuse `benchmark/stats.py`) |
| 7 | Optional second pass (only after 6) | input resolution 360×480 (or per-category box), UMSI++ loss schedule, 1 s / 7 s windows, Mobile UI Saliency cross-dataset check |

## 6. Compute

**Decision (operator, 2026-12-31): bump torch to 2.16 from the official ROCm 10.2
index, and take the ROCm runtime from the AMD pip index.**

| Source | Package | Checked live this session |
|---|---|---|
| `https://download.pytorch.org/whl/rocm10.2` | `torch==2.16.0` (`torch-2.16.0+rocm10.2`, cp312, manylinux_2_28_x86_64) | index serves it |
| `https://stable.repo.amd.com/rocm/whl-next/` | `rocm[libraries,device-gfx1100]==10.2.0` | index lists `rocm` 10.2.0, `rocm-sdk-libraries` / `rocm-sdk-device-gfx1100` 10.2.0 wheels, and `amd-torch-device-gfx1100` 2.15.0+rocm10.2.0 (AMD's own torch stops at 2.15) |

So `saliency/pyproject.toml` declares both indexes, replaces the CPU index source for
torch with the rocm10.2 one at `torch==2.16.0`, adds the `rocm[libraries,device-gfx1100]`
dependency from the AMD index, and `uv lock` / `uv sync` re-resolve the existing
`.venv`. One env for both inference and training; `predict.py --device cpu` must still
pass its checks after the bump.

Fallback allowed by the operator: if the pytorch 2.16 wheel's bundled ROCm libraries
duplicate the `rocm` pip SDK and waste disk, use the AMD index's own torch build
(`torch 2.15.0+rocm10.2.0` / `amd-torch-device-gfx1100`) that shares the SDK instead —
accepting the 2.15 downgrade to avoid the duplicated libs. Pick the smaller of the two
working setups and report torch version + source + venv size.

The AMD device is `/dev/kfd` + `renderD128/129` (gfx1100). Proof that the ROCm build
works must be a real tensor op on the device (not `torch.cuda.is_available()` alone).
The precedent's 30 epochs took ~3.5 h on an M4 (MPS); step 4 still measures the wall
clock of one prototype epoch on this machine before any long run.

## 7. Decisions (operator, 2026-12-31)

1. Dataset: **UEyes only** (CC BY 4.0, 12.9 GB, 3 s maps).
2. Target window: **3 s only** (matches the precedent and its baseline numbers).
3. Compute: **ROCm uv venv on rocm10.2** (official torch ROCm wheel index).
4. Evaluation convention: settled by the zero-shot gate (step 2): **model_grid**
   (ground truth resized/padded to 240×320, prediction kept at model resolution) is the
   adopted headline convention — it reproduces the published numbers (zero-shot test
   CC 0.4912 vs 0.4934, NSS 1.5650 vs 1.5776, KLD 1.1966 vs 1.1682) while the
   native-resolution convention is off by ~0.5 on NSS; native metrics are reported as
   the second column. The acceptance gate (step 5) is defined under `model_grid`:
   test CC ≥ 0.70, KLD ≤ 0.66, NSS ≥ 2.29.
5. Implementation: **launched** — a worker in its own worktree
   (`saliency.worktrees/ui-finetune`).

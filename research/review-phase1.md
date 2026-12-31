# Adversarial review — UEyes/MSI-Net fine-tune pipeline, commit 08e573e (diff cff6ff3..08e573e)

Reviewer session: 2026-12-31, worktree `saliency.worktrees/ui-finetune`. Read-only on code;
every probe ran via `uv run --frozen --offline` inside the worktree (torch 2.16.0+rocm10.2,
Python 3.12.12, `torch.version.hip` 7.17.26434, `cuda.is_available()` True, AMD Radeon RX 7900 XT).

## Files Reviewed
- `data_ui.py` (1-232)
- `losses_torch.py` (1-55)
- `metrics_ui.py` (1-70)
- `train_ui.py` (1-282)
- `eval_ui.py` (1-204)
- `msinet_torch.py` (129-170, diff cff6ff3..08e573e)
- `predict.py` (81-135, 227-240, 296-330, diff cff6ff3..08e573e)
- `pyproject.toml` (1-52), `uv.lock` (rocm/torch blocks)
- `README.md` (100-130, 60-90)
- `tests/` (`test_transform.py`, `test_data_ui.py`, `test_losses.py`, `test_metrics_ui.py`, `test_eval_ui.py`, `test_train_ui.py`)
- sibling read-only: `/home/aviallon/Programing/Pro/saliency/benchmark/metrics.py`, `benchmark/analyze.py` (80-150)

## Verdict

**Non-blocking.** The recipe, data split, transform parity and zero-shot gate all hold under
probe; I reproduced the committed gate numbers exactly from the committed code. No finding
can waste the 30-epoch run, but six warnings should be fixed or explicitly accepted before
launching it (silent NaN hiding in the eval summary, no resume, non-atomic checkpoint
writes, val-split seed drift, `predict.py` refusing the fine-tuned checkpoint, unseeded
best-checkpoint).

## Critical (must fix)
- none.

## Warnings (should fix)

- **`eval_ui.py:141-151` — non-finite per-image metrics are silently dropped from the
  headline mean, while `by_category` does not filter.** `finite = [v for v in values if
  np.isfinite(v)]` drops a NaN image and the mean is computed over the rest with no count;
  `by_category` (`statistics.mean(...)`, line 150) propagates NaN. A diverged fine-tuned
  checkpoint, a constant prediction (`metrics_ui.cc` → NaN) or an empty fix mask (`nss` →
  NaN) would either inflate the headline CC/NSS (fewer images in the denominator) or turn
  a category into NaN — the exact metric that decides the acceptance gate (CC ≥ 0.70).
  *Fix:* count `n_nonfinite` per metric, record it in the summary, fail (or at least warn)
  when it is > 0, and apply the same filter in `by_category`.
  Latent today: all 108 test rows are finite and the one image with an empty fixation map
  (`00ee0c`, poster) is in **train** (verified via `stratified_split`).

- **`train_ui.py:67-69, 229-230` — no resume path, and checkpoints hold weights+meta only.**
  `save_checkpoint` writes `{"state_dict", "meta"}`: no optimizer moments, no scheduler
  epoch/counter, no `epochs_without_improvement`, no RNG state; `run_training` has no
  `--resume`. The phase-1 timing extrapolates 4-6 h for 30 epochs; an interruption at
  epoch 20 loses Adam/scheduler state and the early-stop counter (history survives only
  because it is rewritten each epoch, `train_ui.py:231-232`).
  *Fix:* add `--resume` reading `last.pth`, and store `optimizer`/`scheduler`/`epoch`/
  `epochs_without_improvement`/`rng` in `last.pth`.

- **`train_ui.py:67-69` — checkpoint writes are not atomic.** `torch.save(...)` writes
  directly onto `best.pth` / `last.pth`; a crash or OOM-kill mid-write leaves a truncated
  file that `load_checkpoint` refuses, and `best.pth` may already have been truncated
  before `last.pth` was written. *Fix:* `torch.save` to `<path>.tmp` then `os.replace`.

- **`eval_ui.py:98` — the val split is pinned to the default seed 42, not the training
  seed.** `stratified_split(samples_all)` is called with its defaults. `train_ui.py` takes
  `--seed` (default 42); a run with `--seed N` with `eval_ui.py --split val` would score a
  val partition that overlaps its own training set (the single-image `val` reconstructions
  differ; verified: `stratified_split(samples, seed=1)` differs from seed 42 on val, test
  identical across seeds). *Fix:* add `--seed` to `eval_ui.py` and also record the list of
  val/test names (or a hash) in the JSON so a leak can be checked after the fact.

- **`predict.py:227-232` (`resolve_dataset`) — the fine-tuned checkpoint cannot be used with
  `predict.py`.** `train_ui.py:169` writes `meta["dataset"] = "ueyes"`; `resolve_dataset`
  rejects anything not in `config.DIMS` ("unknown dataset 'ueyes'") — so the shipped
  inference path refuses the one model this pipeline produces. *Fix:* map `ueyes → (240,
  320)` in `predict.py` without editing the frozen SALICON table in `config.py`, or emit a
  dataset name `resolve_dataset` knows.

- **`train_ui.py:150, 222-227` — `best.pth` is never seeded with the zero-shot baseline and
  there is no guard when fine-tuning degrades.** `best_val_cc = -inf`, so epoch 1 always
  writes `best.pth` even if its val CC is below the baseline (which is measured at
  `train_ui.py:145-148` and printed but unused). A run that degrades on every epoch still
  leaves a "best" checkpoint worse than the init, and its `meta.val_cc` would be the only
  hint. *Fix:* initialise `best_val_cc = baseline_cc` and `best_epoch = 0`, and/or refuse
  to overwrite `best.pth` below the baseline.

- **`pyproject.toml:18-28` — both `[[tool.uv.index]]` lost `explicit = true`.** The diff
  removes it from `pytorch-cpu` and adds neither index as explicit, so both
  `download.pytorch.org/whl/rocm10.2` and `stable.repo.amd.com/rocm/core/whl-next/` are
  candidates for *every* package. The lock shows the symptom: `rocm-sdk-core` and all 26
  `rocm-sdk-device-*` are recorded `source = { registry = "https://download.pytorch.org/
  whl/rocm10.2" }` while their wheel URLs come from `stable.repo.amd.com` (`uv.lock:449-
  590`). *Fix:* keep `explicit = true` on `pytorch-rocm` (torch/triton-rocm are named in
  `[tool.uv.sources]`), leave only the AMD index non-explicit, then `uv lock`. Also note
  `rocm[device-gfx1100]` is dead weight: `torch==2.16.0` itself requests
  `rocm[device-all, libraries]` (`uv.lock:819`), which is why the venv carries every
  device package and 20 GB.

## Suggestions (consider)

- **`predict.py:110` — `resize_image`'s 2-D branch uses `tensor.squeeze()`.** A 1-pixel input
  dimension collapses the array to 1-D and `pad_image` then raises
  `ValueError: not enough values to unpack` (reproduced: 1×320 map). No UEyes image hits it
  (smallest resized side over all 1,980 is 24 px, measured), but a robust form is
  `tensor[0, 0]` / `tensor.squeeze(0).squeeze(0)`.

- **`eval_ui.py:69-80` — the two conventions disagree on quantisation.** `model_grid`
  computes CC/SIM/NSS/KLD from the unquantised float prediction but AUC from `pred_u8`
  (line 72), while `native` quantises everything through `as_unit(pred_u8)` — which is what
  `benchmark/analyze.py:137` does for every metric. Effect is ~1e-4 in CC; *fix* by either
  quantising both or documenting that the model_grid column is float-valued.

- **`eval_ui.py:70` — the model_grid NSS/AUC positive set is the thresholded *resampled*
  fixmap** (`preprocess_map(fixmap) > 127`), not the resampled thresholded mask. Measured
  on the 108 test images: median 5.9 % of native fixation pixels survive the threshold
  (min 0.9 % = 26 px, max 32 %). It reproduces the published NSS within 0.013, so it is the
  precedent convention — but the report should say so (also that `metrics_ui.nss` z-scores
  over the full 240×320 grid, padding included, so the 126-pad region counts as negatives).

- **`train_ui.py:59-64` — `validate()` weights `cc_mean` by the full batch size** although
  `cc_mean` already dropped its NaN images (`losses_torch.py:51-56`), a small bias if a
  constant prediction appears. Also: val predictions are not checked for finiteness (a NaN
  val batch makes `val_cc` shrink silently and `val_kld` NaN), and gradient finiteness is
  not checked before `optimizer.step()` — a NaN grad turns into a poisoned step and surfaces
  only at the *next* batch's loss check (`train_ui.py:187`). Checking
  `torch.isfinite(grad).all()` before the step costs nothing and keeps one bad step out.

- **`train_ui.py:88-90` — `--limit-train/--limit-val` slice the category-grouped split list.**
  `stratified_split` emits train/val grouped by sorted category, so `--limit-train 100
  --limit-val 25` (the prototype command in `research/ui-finetune-phase1.md` §4) trains and
  validates on **desktop only**. Fine as a smoke gate, but the val CC 0.5109→0.5594 is a
  desktop-only figure and should not be quoted as a representative val CC. *Fix:* shuffle
  the split lists (seeded) before slicing, or stratify the limit.

- **`README.md:68` and `README.md:88` — stale claims after the ROCm bump.** Line 68 says
  "nothing but numpy, pillow and torch is installed" (the env now also installs ~20 GB of
  ROCm SDK) and the CPU-levers section still quotes `torch 2.15.0+cpu with oneDNN`
  measurements while `pyproject.toml:10` pins `torch==2.16.0` (rocm build). Mention the
  3.10 → 3.11 `requires-python` floor too.

- **`msinet_torch.py:141` — `int(features.shape[-2])` pins a static shape guard under
  `torch.compile`** (previously `torch.Size` of SymInt propagated). Numeric output is
  identical; only dynamic-shape compilation would recompile per size. Reasoned, not
  measured.

- **`eval_ui.py:114` — every image is decoded twice at native size** (`load_image_array`
  again for `original_size`), even when only `--convention model_grid` is requested. Cheap
  to avoid by reading the size from `Image.open(...).size`.

- **`eval_ui.py:129` / `train_ui.py:159-176` — record provenance.** Neither the eval JSON
  nor `history.json` records the sha256 of the checkpoint used
  (`weights/msinet_salicon_cpu.pth` = `e6f594581b5267bb20157e4e46d1bc9e4476130cc4fd12774eb
  56c00df9525af` today), the split file, or the name lists. The gate claims "same weights"
  and "no leak" only by path today.

## Verified OK (evidence: what I ran)

| Check | Result |
|---|---|
| Image vs GT-map geometry (item 1) | `preprocess_image` vs `preprocess_map` interior max delta **0.0** (exact) for 16 shapes incl. 1200×1920, 566×400, 1920×1080, 1152×2048, 801×1281, 100×1000, 1000×100, 240×321, 241×320, 17×19; image pad is 126, map pad is 0, same offsets (floor before/ceil after). Both call `predict.resize_image` (TF-compatible area shrink / bicubic enlarger, `predict.py:81-111`) and `predict.pad_image`. |
| Dataset integrity | 1,980 rows; 468 train + 27 test per category; image/heatmap/fixmap native sizes identical for **all 1,980** pairs; 0 duplicate stems in any of the three dirs; 0 extension mismatches; no degenerate resize (min resized side 24 px). Mixed modes (RGB 1664, RGBA 304, P 10, L 1, CMYK 1) all go through `convert("RGB")`, which matches TF `decode_png(channels=3)` in `data.py:591-597`. |
| Split (item 2) | 1,684 / 188 / 108; val 47 per category; train 421 per category; **0** overlap train/val/test; deterministic across two calls; val changes with the seed while test is identical across seeds. |
| Loss (item 3) | `losses_torch.kld_loss` is line-for-line Kroner `loss.py` (per-image sum normalisation, `eps=1e-7` in the sum, the ratio and the log, mean over images). Real backward on 4 UEyes images: loss 1.7033, **46/46** parameters receive a gradient, no NaN grad. GT is 0..1 here vs 0..255 in the TF docstring — mathematically equivalent after sum normalisation (eps contributes ~1e-7 relative; verified numerically). |
| Constant / dead prediction (item 3) | all-zero pred: loss 6.569, finite grads; all-one: 1.692; zeroed weights → forward returns exactly 0, loss 6.569, finite grads (max 6.1e12, clipped by the norm-1.0 clip). `MSINet.forward:167-170` min-max uses `amin/amax` (differentiable, no detach, no in-place); no NaN path found. |
| GPU / ROCm | RX 7900 XT, step on a real batch of 8 at 240×320: loss 1.8150, `grad_norm` before clip **50.9**, step 21.5 s incl. MIOpen warm-up, peak 2067 MB, no NaN params, inference deterministic across two runs. |
| Metrics (item 4) | `metrics_ui.py` is bit-identical to `benchmark/metrics.py` on the pinned inputs (the parity test **ran**, not skipped: sibling present at `Pro/saliency/benchmark/metrics.py`) — KLD eps=1e-9 denominator-only, CC NaN on constant, NSS z-score over the whole grid, AUC-Judd histograms. Eval uses `heatmaps_3s` for CC/KLD/SIM and `fixmaps_3s` for NSS/AUC (`eval_ui.py:116-124`). |
| Training loop (item 5) | Adam lr 1e-6, `clip_grad_norm_` 1.0, batch 8, `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on val CC, early stop patience 5 / `min_delta` 1e-4, best by val CC, no augmentation, seeded `Generator` for the shuffle, `set_seed` on random/numpy/torch/cuda. No val image reaches the optimizer (verified disjoint). |
| Eval gate (item 6) | Committed `research/eval-zeroshot-ueyes-test3s.json` records `weights/msinet_salicon_cpu.pth` (the same file `train_ui.py:36` starts from). `split="test"` comes from the `Train/Test` column of `image_types.csv` (108). GT is resized to 240×320 with the same `preprocess_map` used for training. **Reproduced**: `src/eval_ui.py --split test --convention model_grid --device cuda --limit 8` → cc 0.4823, nss 1.2547, kld 1.2054, exactly the mean of the first 8 rows of the committed JSON. |
| Regression (item 8) | `uv run --frozen --offline pytest -q` → **22 passed in 9.38 s**. `uv run uv lock --check --offline` → OK (56 packages). `pad_image` change (`predict.py:121-124`) is byte-identical for 3-D/4-D input and only enables 2-D maps; `msinet_torch.py:141` `int()` change has no numeric effect; `trace_and_freeze`/`resolve_dataset` edits are typing-only. `uv run` imports torch 2.16.0+rocm10.2. |
| Phase-1 report claims | `results/prototype-ui-3s/history.json` matches the report **exactly**: baseline val CC 0.510889 / KLD 1.143660; ep1 1.04152 / 0.538855 / 1.06481 / 63.33 s; ep2 0.96019 / 0.559390 / 1.00886 / 39.86 s; peak 1287 MB. `best.pth`/`last.pth` `meta.epoch` = 2. |

## Summary
The pipeline implements the locked recipe faithfully: transform parity between stimuli and
GT is exact on real and extreme geometries, the split is leak-free and deterministic, the
KLD is the precedent's verbatim, the model trains through the min-max normalisation with no
NaN path (even for a dead model), and the committed zero-shot gate reproduces from the
committed code. The six warnings are all about what happens around the 30-epoch run and its
acceptance measurement — an eval summary that can hide NaN images, no resume and no atomic
checkpoints on a 5-hour run, a val-split seed that can drift from the training seed, a
`predict.py` that rejects the fine-tuned checkpoint, a `best.pth` that is never compared to
the baseline, and two non-explicit uv indexes. None blocks launching the run; the first
three are worth fixing in the same pass.

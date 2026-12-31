# Adversarial review (mimo) — UEyes/MSI-Net fine-tune pipeline, commit 08e573e (diff cff6ff3..08e573e)

Reviewer session: 2026-03-08, worktree `saliency.worktrees/ui-finetune`. Model:
xiaomi/mimo-v2.6-pro. Read-only on code; probes ran via `uv run --frozen --offline`
(ROCm venv, torch 2.16.0+rocm10.2). Companion reviews: `research/review-phase1.md`
(first review) and `research/review-phase1-glm.md`; findings already recorded there
are not repeated unless this pass adds evidence.

## Verdict

**Non-blocking.** The pipeline reproduces the locked recipe faithfully: transform
parity holds at every extreme aspect ratio probed, the real-CSV split is 1,684/188/108
with zero overlap and full determinism, `losses_torch.kld_loss` matches the Kroner
`loss.py` formula to float noise, the trailing min-max normalisation passes finite
gradients (dead model included), and the committed zero-shot gate regenerates exactly
from committed code. Nothing found here can corrupt the 30-epoch run itself; the
two new warnings concern provenance of what the run will record.

## Critical (must fix)
- none (see `research/review-phase1.md` warnings — resume/atomic checkpoints, eval NaN
  counting, val-seed pinning remain the ones to fix before launch).

## Warnings (should fix)

- **`train_ui.py:198,207` — the logged `lr` is the *next* epoch's rate once the plateau
  fires.** `scheduler.step(val_cc)` (line 198) runs before `row["lr"]` is read from
  `optimizer.param_groups[0]["lr"]` (line 207) and printed (line 216). Before any decay
  the two coincide, so the bug is invisible until `ReduceLROnPlateau` halves the LR —
  from then on `history.json` attributes epoch N's metrics to the LR of epoch N+1 (and
  the epoch that actually ran at the decayed rate is logged one step late). For a run
  whose whole analysis is "did the schedule behave", that is a poisoned provenance row.
  *Fix:* capture `lr_used = optimizer.param_groups[0]["lr"]` right before the epoch loop
  body (or before `scheduler.step`), and log it; optionally log `lr_next` alongside.

- **`train_ui.py:210` / `eval_ui.py` — `val_kld` and the acceptance-gate `kld` are two
  different metrics with the same name.** Training/validation reports
  `losses_torch.kld_loss` (per-image sum-normalised, `eps=1e-7` inside log and
  denominators — the Kroner loss), while `eval_ui.py` and the gate (KLD ≤ 0.66) use
  `metrics_ui.kld` (benchmark convention, `eps=1e-9` in the denominator only). Same
  units, different conventions: baseline val_kld 1.1437 vs zero-shot test KLD 1.1966
  look comparable but are not. A reader plotting `history.json` against the gate will
  draw the wrong conclusion. *Fix:* rename to `val_kld_loss` (or state the convention
  in `history.json`'s `config` block and the report).

## Suggestions (consider)

- **`eval_ui.py:98` — `stratified_split(samples_all)` also pins `val_fraction=0.1`
  by default**, extending the seed-drift finding in `research/review-phase1.md`: a
  training run with `--val-fraction N` (or `--seed N`) cannot be scored on *its* val
  split by `eval_ui.py` at all. Fold into that fix (`--val-fraction` flag or, better,
  recording the val/test name lists in `history.json`).

- **`data_ui.py:74-79` — `_index_files` keys both `path.stem` and `path.name`; a stem
  collision (`x.png` + `x.jpg` in one directory) silently resolves to the last path in
  sorted order.** No collision exists today (0 duplicate stems across images/heatmaps/
  fixmaps — re-verified), but a mispackaged dataset would train on the wrong file with
  no error. *Fix:* raise on stem collision.

- **`losses_torch.py:35-39` / training guard — an all-zero ground-truth heatmap gives
  `kld_loss == 0.0`** (both sums 0 → `g` is 0 → term is 0), i.e. a silently perfect
  no-signal sample. I scanned all 1,980 heatmaps: **none is empty**, so latent today;
  a `sum == 0` assert in `UEyesDataset.__getitem__` would make it impossible to
  introduce silently later.

- **`uv.lock:449-451` — `rocm-sdk-core` is recorded `source = { registry =
  "https://download.pytorch.org/whl/rocm10.2" }`** although its wheel comes from the
  AMD index; concrete evidence for the non-explicit-index warning of the first review
  (`pyproject.toml` lost `explicit = true`). `uv lock --check --offline` passes
  regardless, so this is cosmetic attribution, but it will keep spreading as more
  AMD-index packages enter.

## Verified OK (evidence: what I ran)

| Check | Result |
|---|---|
| Split on real `image_types.csv` | 1,684 train / 188 val / 108 test; val 47 and train 421 **per category**; 0 overlap across all three; two calls bit-identical; `seed=1` changes val only, test invariant. |
| KLD exactness vs Kroner `loss.py` | NumPy transcription of the TF op sequence (`y/(eps+sum)`, `y*log(eps + y/(eps+pred))`, sum, mean) vs `kld_loss` on 5 random batches: max delta **8.9e-8** (float32 noise). Identical maps → −6.3e-6 (eps artefact, within the test's tolerance); all-zero pred → 12.14, finite; zero GT → 0.0 (see suggestion above). |
| Min-max normalisation (`msinet_torch.py:167-170`) | Dead model (all params zeroed): forward returns exactly 0.0, all 46 params receive finite gradients. Tiny-range (params ×1e-12): output finite, max 0.0. Healthy model: output in [0, 1), grads on 46/46 params, min grad |sum| 226. No 0/0 path (`maps / (1e-7 + high)`). |
| Transform parity, extreme aspect ratios | `preprocess_image` vs `preprocess_map` content identical (≤1e-3) and pad geometry identical for 12 shapes: 1200×1920, 566×400, 100×1000, 1000×100, 241×320, 17×19, 2000×40, 40×2000, 239×321, 1333×2000, 1201×1921, 3×5. Pad constant 126 vs 0 is the only difference. 1-pixel input reproduces the known `squeeze()` bug (`ValueError` in `pad_image`) — already in the first review. |
| Eval gate reproducibility | `eval_ui.py --split test --convention model_grid --device cpu --limit 8` → cc 0.4823 / nss 1.2547 / kld 1.2054, exactly the mean of the first 8 `per_image` rows of `research/eval-zeroshot-ueyes-test3s.json` (108 rows, overall cc 0.49122 matching the reported 0.4912). `postprocess_native` chain is byte-identical to `predict.py:393-398` (`*255`, overfull resize, centre crop, `np.round`). |
| Metrics conventions | `metrics_ui` bit-identical to sibling `benchmark/metrics.py` (parity test executed, not skipped); KLD eps=1e-9 denominator-only both sides. |
| Training loop recipe | Adam 1e-6, `clip_grad_norm_` 1.0, batch 8, `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on val CC, early stop patience 5 `min_delta` 1e-4, seed 42 (`random`/`numpy`/`torch`/`cuda`), seeded shuffle `Generator`, `num_workers=0`, no augmentation. Pure-conv model (no BatchNorm/Dropout) — train/eval mode cannot skew batch statistics. |
| Degenerate data scan | Across all 1,980 heatmaps: none all-zero. Exactly one empty fixmap (`00ee0c`, poster) — lands in **train**, and fixmaps are unused by training. |
| Hygiene | `uv run pytest -q` → 22 passed (9.8 s); `ruff check .` clean; `mypy` clean on the 6 torch files; `uv lock --check --offline` OK (56 packages, `requires-python` matches `>=3.11,<3.13`). |

## Summary
Independent re-verification confirms the first review's core claims (split, KLD, transform
parity, gate reproduction) and adds no blocker: the only new defects are that `history.json`
will attribute each epoch's metrics to the *next* epoch's learning rate once the plateau
decays it (`train_ui.py:198,207`), and that `val_kld` shares a name but not a convention with
the acceptance-gate KLD (`train_ui.py:210`). Fix those two labels before the 30-epoch run so
its record is trustworthy; everything else is either already flagged or latent.

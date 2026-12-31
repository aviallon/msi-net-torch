# Second-opinion review (GLM) — UEyes/MSI-Net fine-tune pipeline, commit 08e573e (diff cff6ff3..08e573e)

Reviewer session: 2026-12-31, worktree `saliency.worktrees/ui-finetune`, read-only on code.
Probes ran via `uv run --frozen --offline` inside the worktree (torch 2.16.0+rocm10.2,
Python 3.12). Focus: what the first review (`research/review-phase1.md`) could miss —
silent-failure modes, gates that test what they claim, numerical health over 30 epochs,
split counts on the real CSV, eval-convention consistency, environment, scope/hygiene.
I agree with all six of the first review's warnings and do not repeat them except where
extended.

## Files Reviewed
- `predict.py` (296-331, diff), `msinet_torch.py` (129-170, diff), `train_ui.py` (49-232),
  `losses_torch.py` (49-56), `eval_ui.py` (98-151), `metrics_ui.py` (all), `data_ui.py` (all),
  `fetch_ueyes.py` (all), `pyproject.toml` (diff), `tests/` (all 7 files),
  `research/msinet-ui-finetune-plan.md` §7, `research/ui-finetune-phase1.md` §3-4.

## Critical (must fix)
- none.

## Warnings (should fix)

- **`predict.py:296-306` — the `torch.jit.trace` fallback of `--compile inductor` is dead
  code on torch 2.16: `torch.jit` no longer has `trace`/`freeze`.** Live probe:
  `hasattr(torch.jit, "trace")` → **False**, `hasattr(torch.jit, "freeze")` → **False**
  (torch 2.16.0+rocm10.2); tracing MSINet raises
  `AttributeError: module 'torch.jit' has no attribute 'trace'`. So on a host where inductor
  cannot build (the NixOS no-gcc case this fallback exists for, README:100-102), `infer`
  silently ends on eager and the message blames "this machine". The first review called
  the `trace_and_freeze` edit "typing-only"; numerically yes, but the capability the
  `# type: ignore[attr-defined]` marks is gone at runtime. The phase-1 CPU-regression check
  ran the default eager path, so it could not see this.
  *Fix:* gate the candidate on `hasattr(torch.jit, "trace")` and replace it with a
  compiler-free `torch.compile(model, backend="aot_eager")` candidate (or another no-C++
  backend measured the same way), and update README:100-102's "continues with
  torch.jit.trace + freeze" claim.

- **`losses_torch.py:54` — a fully-dead validation batch reports `val_cc = 0.0`, not a
  fault ("zero used as unknown").** `cc_mean` returns `torch.zeros(())` when *no* image is
  finite. A model whose predictions went constant (e.g. diverged batch-norm-free but
  saturated decoder) yields CC = NaN per image → `validate()` returns 0.0, the loop counts
  "no improvement" and early-stops quietly at epoch 6 with a `best.pth` from epoch 1 — the
  train-loss `FloatingPointError` guard (`train_ui.py:186`) never fires because constant
  outputs give finite KLD. Complements the first review's NaN-weighting finding; the fix is
  different: make `cc_mean` return NaN (or raise) on the all-invalid case, and fail loud in
  `train_ui` on non-finite `val_cc`, symmetric with the train-loss guard.

- **`train_ui.py:231` — `history.json` is also written non-atomically** (`write_text`
  truncates in place). It extends the first review's checkpoint-atomicity warning: since the
  checkpoints carry weights+meta only, history is the sole record of the run; a crash
  mid-write destroys it. *Fix:* same `tmp` + `os.replace` pattern as the checkpoints need.

- **`tests/test_train_ui.py:52-53` — the best-tracking asserts cannot fail.** With
  `epochs=1` and `best_val_cc=-inf`, `assert on_disk["best_val_cc"] == row["val_cc"]` and
  `assert history["best_epoch"] == 1` hold for any finite epoch-1 result; flipping the
  comparison in `train_ui.py:222` leaves the test green. *Fix:* run ≥2 epochs and assert
  `best_val_cc == max(row["val_cc"])` / `best_epoch == argmax`, so the gate discriminates
  the logic it names. (Related: `test_metrics_ui.py`'s parity test genuinely pins
  `metrics_ui` against the sibling `benchmark/metrics.py` and **ran**, not skipped —
  `pytest -q -rs`: 22 passed, no skips.)

- **`research/msinet-ui-finetune-plan.md` §7.4 vs `research/ui-finetune-phase1.md` §3 —
  the plan says "native-resolution metrics as the headline", the report adopted
  `model_grid` as headline.** The adoption is right (native NSS is off by ~0.5 vs published;
  model_grid reproduces CC −0.002/NSS −0.013), but the acceptance gate for the fine-tuned
  run (CC ≥ 0.70, KLD ≤ 0.66, NSS ≥ 2.29) is only defined under `model_grid`. A reader of
  the plan alone would headline native and fail the gate on NSS by construction. *Fix:*
  amend the plan's decision 4 to record that the zero-shot gate settled on `model_grid`
  (native demoted to second column), and state the convention explicitly in the final
  evaluation report.

## Suggestions (consider)

- **`train_ui.py:151,152,222` — the two "improvement" definitions differ.** Early-stop and
  best-checkpoint use absolute `min_delta=1e-4`; `ReduceLROnPlateau` defaults to a
  *relative* threshold (1e-4 × best ≈ 5.5e-5 at CC 0.55). A ~7e-5 gain resets the LR plateau
  but not the best/early-stop counters. Torch defaults, so recipe-faithful; pass
  `threshold="abs"` explicitly if the precedent's semantics were meant to match.
- **`fetch_ueyes.py:200` — dead code**: `os.environ.setdefault("UEYES_ROOT", ...)`; nothing
  in the repo reads `UEYES_ROOT`. Remove.
- **No ruff/mypy hooks are wired** — the commit adds `[tool.ruff]`/`[tool.mypy]` config and
  the phase-1 report says both are green, but no pre-commit/pre-push hook is committed to
  the repo, so the green is by manual run only. Add the hooks (the config is already there).

## Verified OK (probed this session, beyond the first review)

| Check | Result |
|---|---|
| Split on the real CSV | 1,684 / 188 / 108; val = 47/category, test = 27/category; **0** overlap train/val/test; val changes with seed, test invariant across seeds — matches plan §3 exactly. |
| Plateau at epoch 1 | Cannot trigger: the first `scheduler.step(val_cc)` records the epoch-1 value as best (torch semantics); early-stop epoch 1 always "improves" from −inf. Patience units are epochs (5 and 3), matching the recipe. |
| Constant output through min-max | `maps / (1e-7 + high)` (`msinet_torch.py:170`): a constant output yields exactly 0, not NaN — no 0/0 path. The danger is downstream (the `cc_mean` 0.0 fallback above), not in the normalisation. |
| Eval convention machinery | `eval_ui.py` defaults `--convention both`, prints model_grid first; fix-mask thresholds (>127) consistent between native and model_grid; the one asymmetry (float vs 8-bit pred for CC/SIM/NSS/KLD, ~1e-4) is already in the first review. |
| Hygiene | Commit trailer present (`Assisted-by: ~deepseek/deepseek-flash-latest`); `results/` gitignored (line 4); only untracked file is the first review's own report; no out-of-scope code changes found (predict.py edits all serve the 2-D map path or typing; pyproject tooling sections are justified by the new test suite). |

## Summary
The pipeline is faithful to the locked recipe and the split is provably leak-free on the real
CSV; nothing found here wastes the 30-epoch run. The one substantive miss beyond the first
review is environmental: the torch 2.16 bump silently deleted `torch.jit.trace`, killing the
documented `--compile inductor` fallback while leaving README and the code claiming it works
— and the train-side NaN handling (0.0-for-all-NaN in `cc_mean`, non-atomic history) means a
degraded run would be described, not alarmed. Fix the dead fallback, make `cc_mean` fail
loud, make history.json atomic, and reconcile the plan's headline-convention text before
launching the full 30-epoch fine-tune.

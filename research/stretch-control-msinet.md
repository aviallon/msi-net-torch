# MSI-Net anisotropic stretch control (2026-12-31)

Direct test of the operator's theory that the aspect ratio of UI elements
influences saliency. The same three checkpoints, the same 108 UEyes test images
(3 s window), the same 8 boxes and the same metric code as
`research/eval-multiaspect-*.json`, with one change: the screenshot and its
ground-truth maps are resized **anisotropically** to exactly `(W, H)` (no aspect
preservation, no padding) instead of fit + pad.

## Protocol

| Item | Aspect-preserved (reference) | Stretch (this control) |
|---|---|---|
| Stimulus | `predict.resize_image` uniform `min` scale, then centre pad 126 | `predict.stretch_image` to exactly `(H, W)` |
| GT heatmap | same transform, pad 0 | same anisotropic transform, no pad |
| GT fixmap / mask | same transform, `> 127` | same anisotropic transform, `> 127` |
| Resampling | AREA weights when shrinking, bicubic when enlarging | AREA weights on each shrinking axis, bicubic on each growing axis (`_area_weights`, `align_corners=True`) |
| `model_grid` metrics | on the box grid, float prediction clipped `[0,1]`, AUC u8 | identical (`eval_ui._metrics_grid`) |
| `native` metrics | prediction back to screenshot via overfull resize + crop | prediction stretched back to screenshot size (exact inverse geometry), then u8 |
| Split | test, seed 42, val_fraction 0.1, `n=108` | identical `split_names_sha256` |
| Fail-loud | any non-finite per-image metric raises | identical (`summarize_convention(..., strict=True)`) |

### Geometric meaning of the stretch, per box

The distortion an image suffers is `(box_aspect / source_aspect)`, where the
aspect is `W/H`. Source aspect over the 108 test images ranges 0.416–2.340
(median 1.250; 26 of 108 are portrait 1080×1920, aspect 0.5625). Stretch factor
below is `box_aspect / source_aspect` (width scaled relative to height).

| Box | box aspect | median stretch | p10–p90 |
|---|---:|---:|---:|
| 240×320 | 1.333 | 1.067 | 0.748–2.370 |
| 192×256 | 1.333 | 1.067 | 0.748–2.370 |
| 360×480 | 1.333 | 1.067 | 0.748–2.370 |
| 480×640 | 1.333 | 1.067 | 0.748–2.370 |
| 320×320 | 1.000 | 0.800 | 0.561–1.778 |
| 288×512 | 1.778 | 1.422 | 0.997–3.160 |
| 320×240 | 0.750 | 0.600 | 0.421–1.333 |
| 480×240 | 0.500 | 0.400 | 0.280–0.889 |

## Environment

ROCm GPU (AMD Radeon RX 7900 XT, headless card `HIP_VISIBLE_DEVICES=1`), ROCm
10.2, torch 2.16.0+rocm10.2, `uv run --frozen --offline`, data root
`~/.local/share/saliency-ueyes`. Checkpoints read-only from the main checkout:
`weights/msinet_salicon_cpu.pth` (SALICON zero-shot),
`results/ueyes-3s/best.pth` (epoch 23), `results/ueyes-aspect/best.pth`
(epoch 10).

## Results

All numbers below are the `model_grid` convention (float prediction on the
box grid, GT stretched to the same box), which is the convention used in
`research/msinet-multiaspect-result.md`. All 108 images produced finite
metrics for every box and checkpoint (`n_invalid = 0`).

### Aggregate across the 8 boxes

| Checkpoint | CC pres | CC stretch | ΔCC | KLD pres | KLD stretch | ΔKLD | NSS pres | NSS stretch | ΔNSS | native CC Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero-shot (SALICON) | 0.4731 | 0.3585 | **−0.1145** | 1.2764 | 1.5686 | **+0.2922** | 1.5903 | 0.8882 | **−0.7021** | −0.0584 |
| fine-tuned (UEyes 3 s, ep 23) | 0.6597 | 0.5840 | **−0.0757** | 0.7672 | 0.8531 | **+0.0859** | 2.2372 | 1.4659 | **−0.7713** | −0.0475 |
| aspect-fine-tuned (multi-aspect, ep 10) | 0.6818 | 0.6202 | **−0.0615** | 0.7137 | 0.7677 | **+0.0540** | 2.2883 | 1.5388 | **−0.7496** | −0.0349 |

Pooled over the 3 checkpoints × 8 boxes (24 cells): mean ΔCC = −0.0839
(range −0.1361 to −0.0309), mean ΔKLD = +0.1440, mean ΔNSS = −0.7410.
Stretching lowers CC on **every** box and checkpoint; the mean ΔSIM is −0.0203 /
−0.0174 / −0.0133 and mean ΔAUC-Judd is −0.1093 / −0.0713 / −0.0665 (same
three rows). The `native` convention has the same sign on all 24 cells, with a
smaller mean CC delta (last column): the inverse stretch maps the prediction
back and the native GT is not distorted, so only the stimulus distortion remains.

### Per box — CC / KLD / NSS, preserved → stretch (Δ = stretch − preserved)

| Box | zero-shot CC | Δ | zero-shot KLD | Δ | zero-shot NSS | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 240×320 | 0.4912 → 0.3818 | −0.1094 | 1.1966 → 1.4424 | +0.2458 | 1.5650 → 0.9480 | −0.6170 |
| 192×256 | 0.4825 → 0.3828 | −0.0996 | 1.2359 → 1.4819 | +0.2460 | 1.5378 → 0.9333 | −0.6045 |
| 360×480 | 0.4578 → 0.3457 | −0.1121 | 1.3238 → 1.5876 | +0.2637 | 1.4903 → 0.8743 | −0.6160 |
| 480×640 | 0.4021 → 0.2926 | −0.1095 | 1.5324 → 1.7698 | +0.2373 | 1.3209 → 0.7365 | −0.5844 |
| 320×320 | 0.4937 → 0.3802 | −0.1135 | 1.1817 → 1.5094 | +0.3277 | 1.5908 → 0.9389 | −0.6519 |
| 288×512 | 0.4761 → 0.3401 | −0.1361 | 1.3054 → 1.5261 | +0.2207 | 1.6496 → 0.8674 | −0.7822 |
| 320×240 | 0.4960 → 0.3930 | −0.1030 | 1.1873 → 1.5171 | +0.3298 | 1.6658 → 0.9538 | −0.7120 |
| 480×240 | 0.4853 → 0.3522 | −0.1331 | 1.2479 → 1.7143 | +0.4664 | 1.9023 → 0.8535 | −1.0488 |

| Box | fine-tuned CC | Δ | fine-tuned KLD | Δ | fine-tuned NSS | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 240×320 | 0.7072 → 0.6536 | −0.0536 | 0.6629 → 0.7127 | +0.0497 | 2.2882 → 1.6309 | −0.6573 |
| 192×256 | 0.6868 → 0.6559 | −0.0309 | 0.7046 → 0.7134 | +0.0088 | 2.2127 → 1.6245 | −0.5882 |
| 360×480 | 0.6428 → 0.5581 | −0.0847 | 0.7911 → 0.8914 | +0.1003 | 2.1387 → 1.4154 | −0.7233 |
| 480×640 | 0.5612 → 0.4532 | −0.1080 | 0.9758 → 1.1129 | +0.1370 | 1.8924 → 1.1628 | −0.7297 |
| 320×320 | 0.6895 → 0.6258 | −0.0637 | 0.7055 → 0.7736 | +0.0681 | 2.2499 → 1.5655 | −0.6844 |
| 288×512 | 0.6751 → 0.5674 | −0.1077 | 0.7236 → 0.8496 | +0.1260 | 2.3937 → 1.4443 | −0.9494 |
| 320×240 | 0.6747 → 0.6224 | −0.0523 | 0.7417 → 0.7793 | +0.0376 | 2.2445 → 1.5443 | −0.7002 |
| 480×240 | 0.6406 → 0.5356 | −0.1050 | 0.8327 → 0.9921 | +0.1594 | 2.4776 → 1.3394 | −1.1382 |

| Box | aspect-ft CC | Δ | aspect-ft KLD | Δ | aspect-ft NSS | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 240×320 | 0.7047 → 0.6604 | −0.0444 | 0.6689 → 0.6975 | +0.0286 | 2.2686 → 1.6310 | −0.6375 |
| 192×256 | 0.6856 → 0.6541 | −0.0316 | 0.7110 → 0.7165 | +0.0055 | 2.2038 → 1.6077 | −0.5961 |
| 360×480 | 0.6779 → 0.6123 | −0.0657 | 0.7078 → 0.7738 | +0.0660 | 2.2250 → 1.5297 | −0.6952 |
| 480×640 | 0.6287 → 0.5374 | −0.0913 | 0.8140 → 0.9209 | +0.1069 | 2.0893 → 1.3574 | −0.7319 |
| 320×320 | 0.7014 → 0.6546 | −0.0467 | 0.6762 → 0.7023 | +0.0261 | 2.2645 → 1.6159 | −0.6485 |
| 288×512 | 0.6932 → 0.6014 | −0.0918 | 0.6784 → 0.7790 | +0.1005 | 2.4325 → 1.5097 | −0.9228 |
| 320×240 | 0.6899 → 0.6502 | −0.0397 | 0.7054 → 0.7126 | +0.0072 | 2.2727 → 1.5963 | −0.6765 |
| 480×240 | 0.6729 → 0.5917 | −0.0812 | 0.7479 → 0.8393 | +0.0914 | 2.5504 → 1.4625 | −1.0879 |

### Dose–response: degradation tracks the amount of distortion

Per-image paired analysis (108 images × 8 boxes per checkpoint), binned by the
absolute aspect distortion `|log(box_aspect / source_aspect)|` (aspect = W/H;
source aspect measured from each test image's real dimensions, 0.416–2.340).

| Distortion | n | zero-shot mean ΔCC | fine-tuned mean ΔCC | aspect-ft mean ΔCC |
|---|---:|---:|---:|---:|
| < 10 % (factor 1.0–1.1) | 59 | −0.0145 | −0.0002 | +0.0005 |
| 10–30 % (factor 1.1–1.3) | 198 | −0.0453 | −0.0258 | −0.0178 |
| 30–100 % (factor 1.3–2.0) | 291 | −0.1030 | −0.0592 | −0.0455 |
| > 100 % (factor > 2.0) | 316 | −0.1872 | −0.1364 | −0.1153 |

The 3 images per matching-aspect box (1024×768 sources for the four 4:3 boxes;
2048×1152 for 288×512) have source aspect equal to the box aspect, so the
aspect-preserving transform needs no padding and the stretch is the identical
transform: their per-image ΔCC is exactly 0.0 on every checkpoint. Per-image
correlation between `|log(stretch factor)|` and ΔCC on the trained box
(240×320) is −0.556 (zero-shot −0.600, aspect-ft −0.542); for 288×512 it is
−0.695 to −0.743.

Per-image paired CC: stretch is worse for 62–92 % of images depending on box
and checkpoint (mean across boxes: 87.9 % zero-shot, 81.4 % fine-tuned, 78.3 %
aspect-ft).

### Multi-aspect fine-tuning and stretch sensitivity

Stretch drop in CC (`preserved − stretch`, higher = more sensitive):

| Box | zero-shot | fine-tuned | aspect-ft | aspect-ft − fine-tuned |
|---|---:|---:|---:|---:|
| 240×320 | 0.1094 | 0.0536 | 0.0444 | −0.0092 |
| 192×256 | 0.0996 | 0.0309 | 0.0316 | +0.0006 |
| 360×480 | 0.1121 | 0.0847 | 0.0657 | −0.0190 |
| 480×640 | 0.1095 | 0.1080 | 0.0913 | −0.0167 |
| 320×320 | 0.1135 | 0.0637 | 0.0467 | −0.0170 |
| 288×512 | 0.1361 | 0.1077 | 0.0918 | −0.0159 |
| 320×240 | 0.1030 | 0.0523 | 0.0397 | −0.0126 |
| 480×240 | 0.1331 | 0.1050 | 0.0812 | −0.0238 |

Mean CC drop: zero-shot 0.1145, fine-tuned 0.0757, aspect-ft 0.0615. Multi-aspect
fine-tuning reduced the stretch drop by 0.0142 CC (−19 % relative to the UEyes
3 s fine-tune) on 7 of 8 boxes (192×256 flat, +0.0006); mean KLD delta improved
+0.0859 → +0.0540, mean NSS delta barely moved (−0.7713 → −0.7496). It does
not remove the sensitivity: the > 100 % distortion bin still loses 0.1153 CC,
and stretch remains worse than aspect-preserved on every box.

## Tests and mutation proof

- `uv run --frozen --offline ruff check .` → `All checks passed!`
- `uv run --frozen --offline mypy eval_stretch.py predict.py data_ui.py tests/test_eval_stretch.py`
  → `Success: no issues found in 4 source files`. Repo-wide `mypy .` still
  reports pre-existing errors in untouched `main.py` / `tools/convert_weights.py`.
- `uv run --frozen --offline pytest -q` → `75 passed` in 96.25 s.

New tests in `tests/test_eval_stretch.py`: exact box shape (no pad band), same
distortion on image and GT (masks equal, marker centre lands at the stretched
coordinate for grow and mixed grow/shrink axes), stretch equals the existing
transform when the source aspect already matches (exact for shrink, allclose
1e-3 for bicubic grow), determinism, JSON schema parity with
`eval_multiaspect`, fail-loud on non-finite metric, and box validation.

Two deliberate mutations, each reverted after observing the failure:

| Mutated guard | Mutation | Test that failed |
|---|---|---|
| anisotropic geometry | `predict.stretch_image` return replaced by aspect-preserving `pad_image(resize_image(...))` | `test_stretch_shape_and_marker_lands_at_stretched_coordinate`, `test_stretch_axes_are_independent` (2 failed, 6 passed) |
| fail-loud summary | `eval_stretch.py`: `summarize_convention(..., strict=True)` → `strict=False` | `test_evaluate_stretch_fails_loud_on_nonfinite_metric` (1 failed, DID NOT RAISE) |

After reverting both, `git diff` shows no `MUTATION` marker and the targeted
tests pass again.

## Artifacts

- `research/eval-stretch-zeroshot.json`
- `research/eval-stretch-finetuned.json`
- `research/eval-stretch-aspect-ft.json`
- reference: `research/eval-multiaspect-{zeroshot,finetuned,aspect-ft}.json`
- `eval_stretch.py`, `predict.stretch_image`, `data_ui.preprocess_{image,map}_stretch`,
  `tests/test_eval_stretch.py`
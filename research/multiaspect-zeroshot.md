# MSI-Net zero-shot and fine-tuned behaviour across input boxes on UEyes (3 s)

Step 1 of the variable-aspect roadmap: measure how MSI-Net behaves when the
input box changes in scale and aspect ratio, holding the checkpoints fixed.
No model weights are trained or modified in this step.

## Protocol

- Data: UEyes 3 s maps, test split (108 images), same `image_types.csv` split
  as `research/eval-zeroshot-ueyes-test3s.json` and
  `research/eval-finetuned-ueyes-test3s.json` (`split_names_sha256`
  `992b3f…d584`).
- Checkpoints (read-only from the main checkout):
  - zero-shot SALICON: `weights/msinet_salicon_cpu.pth`
  - fine-tuned UEyes 3 s: `results/ueyes-3s/best.pth`
- Harness: `eval_multiaspect.py`, boxes all divisible by 8. At each box the
  image is aspect-preserving resized and padded with 126 to (H, W); GT
  heatmap/fixmap are aspect-preserving resized and padded with 0. Two
  conventions per box, reusing `eval_ui` exactly:
  - `model_grid`: metrics on the box grid, fixation mask `fixmap > 127`.
  - `native`: prediction postprocessed to the native screenshot size with the
    same overfull resize + centre crop as `eval_ui`'s native convention,
    compared with the native heatmap/fixmap (8-bit prediction).
- Non-finite per-image metrics fail loud (`eval_ui.summarize_convention`,
  `strict=True`); summaries count `n_invalid` and raise if any metric is
  non-finite. The finished runs have `n_invalid = 0` for every box, convention
  and metric.
- Box list: trained `(240, 320)`; same-aspect scales `(192, 256)` 0.8x,
  `(360, 480)` 1.5x, `(480, 640)` 2x; aspect changes `(320, 320)` 1:1,
  `(288, 512)` 16:9, `(320, 240)` portrait 4:3, `(480, 240)` portrait 2:1.
- Box-size caveats found while running:
  - `(180, 240)` is not divisible by 8 (180 = 8 * 22.5); the encoder returns
    176x240 instead of 180x240, so the divisibility guard rejects it.
    Same-aspect neighbour `(192, 256)` (0.8x) is used instead.
  - `(120, 160)` (0.5x same aspect) was tried and rejected by the fail-loud
    guard: 3/108 images have an empty fixation mask after the area downscale
    (`fixmap > 127` vanishes), making NSS/AUC non-finite. That run failed in
    `summarize_convention(strict=True)` before writing a JSON; the 0.8x box
    keeps all 108 masks non-empty.
- Run command (both checkpoints, GPU card 1 via `HIP_VISIBLE_DEVICES=1`,
  batch 8): `eval_multiaspect.py --split test --window 3s --device cuda
  --batch-size 8 --out research/eval-multiaspect-{zeroshot,finetuned}.json`.

## Gates at the trained box (240x320)

- **Zero-shot SALICON: bit-exact reproduction, tolerance 0.** All five
  `model_grid` means match `research/eval-zeroshot-ueyes-test3s.json` with
  diff 0.0: CC `0.491219589524261`, KLD `1.1965827469043504`, NSS
  `1.5649870196780782`, SIM `0.44811464040831056`, AUC `0.8395235930231104`;
  native means also diff 0.0. All 108x10 per-image values match with max
  absolute diff 0.0.
- **Fine-tuned UEyes: matches at the published 4-decimal precision, not
  bit-exact to the committed JSON.** Observed `model_grid`: CC `0.7071790755332326`
  (committed `0.7071801658277295`, diff −1.09e-6), KLD `0.6629336889777616`
  (committed `0.6629496185693162`, diff −1.59e-5), NSS `2.2882332837973607`
  (committed `2.2882107495724955`, diff +2.25e-5); rounded values reproduce
  CC `0.7072`, KLD `0.6629`, NSS `2.2882` exactly. Max summary diff is
  2.9e-5, max per-image diff is 1.3e-3 (per-image mismatches 1080 of 2160).
  The observed numbers are **bit-exact** (diff 0.0, 0 per-image mismatches)
  to the main-checkout rerun `results/ueyes-3s/eval-finetuned-rerun.json`
  (same checkpoint epoch 23, re-scored at 12:27). So the 240x320 harness is
  the same pipeline; the committed `research/eval-finetuned-ueyes-test3s.json`
  is an older scoring of the same epoch-23 artefact, differing by ~1e-5 in
  the means and still matching at 4 decimals.

## Results

### SALICON zero-shot (`weights/msinet_salicon_cpu.pth`)

| Box | Aspect / scale | model_grid CC | KLD | NSS | SIM | AUC | native CC | KLD | NSS | SIM | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 240x320 (trained) | 4:3 1x | 0.4912 | 1.1966 | 1.5650 | 0.4481 | 0.8395 | 0.4425 | 1.1898 | 1.0544 | 0.4538 | 0.7592 |
| 192x256 | 4:3 0.8x | 0.4825 | 1.2359 | 1.5378 | 0.4419 | 0.8345 | 0.4314 | 1.2160 | 1.0167 | 0.4487 | 0.7497 |
| 360x480 | 4:3 1.5x | 0.4578 | 1.3238 | 1.4903 | 0.4285 | 0.8271 | 0.4025 | 1.3409 | 0.9871 | 0.4320 | 0.7437 |
| 480x640 | 4:3 2x | 0.4021 | 1.5324 | 1.3209 | 0.3987 | 0.8082 | 0.3394 | 1.5737 | 0.8396 | 0.4013 | 0.7163 |
| 320x320 | 1:1 | 0.4937 | 1.1817 | 1.5908 | 0.4455 | 0.8467 | 0.4414 | 1.1768 | 1.0675 | 0.4504 | 0.7612 |
| 288x512 | 16:9 | 0.4761 | 1.3054 | 1.6496 | 0.4386 | 0.8351 | 0.4213 | 1.3206 | 1.0200 | 0.4429 | 0.7486 |
| 320x240 | 4:3 portrait | 0.4960 | 1.1873 | 1.6658 | 0.4434 | 0.8502 | 0.4461 | 1.1725 | 1.0753 | 0.4495 | 0.7620 |
| 480x240 | 2:1 portrait | 0.4853 | 1.2479 | 1.9023 | 0.4309 | 0.8579 | 0.4324 | 1.2344 | 1.0589 | 0.4381 | 0.7573 |

### UEyes fine-tuned (`results/ueyes-3s/best.pth`)

| Box | Aspect / scale | model_grid CC | KLD | NSS | SIM | AUC | native CC | KLD | NSS | SIM | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 240x320 (trained) | 4:3 1x | 0.7072 | 0.6629 | 2.2882 | 0.5834 | 0.8967 | 0.6852 | 0.6571 | 1.6486 | 0.5878 | 0.8424 |
| 192x256 | 4:3 0.8x | 0.6868 | 0.7046 | 2.2127 | 0.5703 | 0.8911 | 0.6625 | 0.6928 | 1.5676 | 0.5763 | 0.8333 |
| 360x480 | 4:3 1.5x | 0.6428 | 0.7911 | 2.1387 | 0.5376 | 0.8870 | 0.6140 | 0.7903 | 1.5282 | 0.5410 | 0.8276 |
| 480x640 | 4:3 2x | 0.5612 | 0.9758 | 1.8924 | 0.4855 | 0.8683 | 0.5237 | 0.9782 | 1.3220 | 0.4883 | 0.8001 |
| 320x320 | 1:1 | 0.6895 | 0.7055 | 2.2499 | 0.5665 | 0.8985 | 0.6633 | 0.6957 | 1.6234 | 0.5719 | 0.8377 |
| 288x512 | 16:9 | 0.6751 | 0.7236 | 2.3937 | 0.5608 | 0.8939 | 0.6511 | 0.7258 | 1.5975 | 0.5640 | 0.8367 |
| 320x240 | 4:3 portrait | 0.6747 | 0.7417 | 2.2445 | 0.5541 | 0.8966 | 0.6475 | 0.7254 | 1.5676 | 0.5624 | 0.8320 |
| 480x240 | 2:1 portrait | 0.6406 | 0.8327 | 2.4776 | 0.5238 | 0.8974 | 0.6106 | 0.8112 | 1.5051 | 0.5347 | 0.8220 |

### Delta vs trained box (ΔCC / ΔKLD / ΔNSS; lower KLD is better)

| Box | ZS model_grid | ZS native | FT model_grid | FT native |
|---|---|---|---|---|
| 192x256 | −0.0088 / +0.0393 / −0.0272 | −0.0111 / +0.0262 / −0.0377 | −0.0204 / +0.0416 / −0.0756 | −0.0227 / +0.0357 / −0.0810 |
| 360x480 | −0.0334 / +0.1272 / −0.0746 | −0.0400 / +0.1511 / −0.0673 | −0.0644 / +0.1282 / −0.1496 | −0.0712 / +0.1332 / −0.1204 |
| 480x640 | −0.0891 / +0.3358 / −0.2440 | −0.1032 / +0.3839 / −0.2148 | −0.1460 / +0.3129 / −0.3958 | −0.1615 / +0.3210 / −0.3266 |
| 320x320 | +0.0024 / −0.0149 / +0.0258 | −0.0011 / −0.0130 / +0.0131 | −0.0177 / +0.0426 / −0.0383 | −0.0219 / +0.0386 / −0.0252 |
| 288x512 | −0.0151 / +0.1088 / +0.0846 | −0.0212 / +0.1308 / −0.0344 | −0.0320 / +0.0607 / +0.1055 | −0.0341 / +0.0687 / −0.0511 |
| 320x240 | +0.0048 / −0.0093 / +0.1008 | +0.0036 / −0.0173 / +0.0209 | −0.0325 / +0.0788 / −0.0437 | −0.0377 / +0.0683 / −0.0809 |
| 480x240 | −0.0059 / +0.0514 / +0.3373 | −0.0101 / +0.0446 / +0.0045 | −0.0666 / +0.1697 / +0.1893 | −0.0746 / +0.1541 / −0.1435 |

### Peak GPU memory (batch 8, 20 GB RX 7900 XT via `HIP_VISIBLE_DEVICES=1`)

Allocated peak by box: 240x320 1684 MB, 192x256 1111 MB, 360x480 3663 MB,
480x640 **6428 MB** (reserved 8278 MB), 320x320 2212 MB, 288x512 3134 MB,
320x240 1684 MB, 480x240 2476 MB. Every box fits comfortably; 480x640 is 4x
the trained box area and still peaks under 8.3 GB reserved.

### Per category (model_grid, trained box 240x320)

| Category | n | ZS CC | ZS KLD | ZS NSS | FT CC | FT KLD | FT NSS |
|---|---|---|---|---|---|---|---|
| desktop | 27 | 0.4568 | 1.2887 | 1.4092 | 0.6451 | 0.8347 | 1.9885 |
| mobile | 27 | 0.5660 | 0.9580 | 2.0050 | 0.8039 | 0.4636 | 2.9887 |
| poster | 27 | 0.5411 | 1.0808 | 1.6907 | 0.7399 | 0.5685 | 2.3114 |
| web | 27 | 0.4021 | 1.4580 | 1.1548 | 0.6399 | 0.7850 | 1.8643 |

Per-category summaries for every box are in the JSON files under
`boxes.<label>.conventions.<convention>.by_category`.

## What it means

- **Which box keeps performance (fine-tuned, model_grid):** 0.8x same-aspect
  `192x256` keeps most of it (CC 0.6868 vs 0.7072, 97%); 1.5x `360x480` keeps
  CC 0.6428 (91%); 2x `480x640` drops to CC 0.5612 (79%), NSS −0.3958 and
  KLD +0.3129. No off-box beats the trained box in CC or KLD; the best aspect
  change is 1:1 `320x320` (CC −0.0177, KLD +0.0426).
- **Zero-shot is more aspect-robust than the fine-tuned checkpoint around the
  same area:** at `320x240` zero-shot CC +0.0048 / NSS +0.1008 / KLD −0.0093,
  at `320x320` CC +0.0024 / NSS +0.0258; fine-tuned loses ~0.018–0.033 CC on
  every aspect change. Its off-box collapses mirror the same ordering.
- **Bigger same-aspect box does not help either checkpoint zero-shot:** both
  degrade monotonically with scale (zero-shot model_grid CC 0.4912 → 0.4825
  at 0.8x → 0.4578 at 1.5x → 0.4021 at 2x; NSS 1.5650 → 1.5378 → 1.4903 →
  1.3209). Upscaling the input box is not a free lever for MSI-Net.
- **Model_grid vs native convention changes the ranking.** Native drops NSS
  strongly for all boxes (zero-shot ~0.5 lower, fine-tuned ~0.64 lower) and
  reverses several apparent aspect-change NSS gains: zero-shot `288x512` NSS
  +0.0846 model_grid becomes −0.0344 native, `480x240` +0.3373 becomes +0.0045
  native; fine-tuned `480x240` is the model_grid NSS winner (+0.1893, 2.4776)
  but is below the trained box in native (1.5051 vs 1.6486), and `288x512`
  +0.1055 model_grid becomes −0.0511 native. The trained box stays best in
  native CC/KLD for both checkpoints; native does not make any off-box better.
- **Per category:** mobile is easiest for both checkpoints (highest CC/NSS,
  lowest KLD), web and desktop the hardest; the relative category ordering is
  stable across boxes in the JSON summaries.

## TranSalNet-Res (architecture fact, not run on GPU)

The source hard-codes `position_embeddings` of flat token lengths 9x12=108,
18x24=432, 36x48=1728, i.e. the feature grids of a 288x384 input only.
A 288x384 forward works (output 288x384); a 240x320 forward fails with token
length 80 vs 108, already probed in `TranSalNet/research/probe_output.txt`
(and the Dense variant fails 70 vs 108). A multi-aspect TranSalNet therefore
needs position-embedding interpolation plus fine-tuning (next step). Its only
box-level reference already measured is at 288x384
(`TranSalNet/research/eval-zeroshot-transalnet-ueyes-test3s.json`,
`model_grid_TN`: CC 0.4809, NSS 1.5313, KLD 1.1743, SIM 0.4312, AUC 0.8339).

## Tests

- `tests/test_eval_multiaspect.py`: default-box validity; `parse_boxes` /
  `validate_box` divisibility-by-8 guard (and empty/malformed rejection);
  transform parity for the non-trained box `288x512` (image and GT marker land
  on identical coordinates and spans); harness-vs-`eval_ui` parity at 240x320
  (same means and stdevs on a synthetic tree); synthetic 3-image forward at
  `320x320` in both conventions with finite metrics; non-finite fail-loud
  guard (empty heatmap raises `non-finite per-image metrics`); empty box list
  rejection.
- Mutation proof: disabling the divisibility condition in `validate_box` makes
  `test_parse_boxes_rejects_non_divisible_by_8` fail; restored, green.
- `ruff check .`, `mypy eval_multiaspect.py eval_ui.py data_ui.py metrics_ui.py
  tests/test_eval_multiaspect.py` and `pytest -q` all pass (48 tests).

## Artifacts

- `eval_multiaspect.py` — multi-box evaluation entry point.
- `tests/test_eval_multiaspect.py` — unit tests listed above.
- `research/eval-multiaspect-zeroshot.json` — per-image + summary JSON for the
  zero-shot SALICON checkpoint (all 8 boxes, both conventions).
- `research/eval-multiaspect-finetuned.json` — per-image + summary JSON for the
  UEyes fine-tuned checkpoint (all 8 boxes, both conventions).
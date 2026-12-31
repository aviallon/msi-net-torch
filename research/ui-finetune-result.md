# UEyes 3 s fine-tune — result

Run of 2026-12-31 (Europe/Paris), single GPU (headless card 0000:10,
`HIP_VISIBLE_DEVICES=1`), torch 2.16.0+rocm10.2, on branch `ui-finetune`.

Command:

```
HIP_VISIBLE_DEVICES=1 python train_ui.py --weights weights/msinet_salicon_cpu.pth \
  --device cuda --batch-size 8 --epochs 30 --seed 42 --out-dir results/ueyes-3s
```

Recipe: SALICON MSI-Net init, full fine-tune, Adam lr 1e-6, grad clip 1.0,
batch 8, no augmentation, KLD loss (per-image sum-normalised, eps 1e-7),
ReduceLROnPlateau on val CC (factor 0.5, patience 3, absolute threshold),
early stop patience 5 min_delta 1e-4, target `heatmaps_3s`.

## Run facts

| Item | Value |
|---|---|
| Split | 1,684 train / 188 val / 108 test |
| Epochs run | 28 (early stop after 28; best = epoch 23, val CC 0.7266) |
| Wall clock | 13,507 s (3 h 45 min) |
| Per-epoch time | 466–523 s (mean ≈ 480 s) |
| Peak GPU memory | 2,266 MB |
| Test metric | `eval_ui.py --split test --window 3s --convention both` on `results/ueyes-3s/best.pth` |

## Test set (108 images), model_grid convention

| Model | CC | KLD | NSS | SIM | AUC-Judd |
|---|---|---|---|---|---|
| zero-shot SALICON checkpoint (ours) | 0.4912 ± 0.163 | 1.1966 ± 0.403 | 1.5650 ± 0.646 | 0.4481 | 0.8395 |
| published zero-shot (foveacast) | 0.4934 | 1.1682 | 1.5776 | — | — |
| **fine-tuned (ours)** | **0.7072 ± 0.142** | **0.6629 ± 0.274** | **2.2882 ± 0.785** | 0.5834 | 0.8967 |
| published fine-tuned (foveacast) | 0.7068 | 0.6574 | 2.2879 | — | — |

Acceptance gate from the plan (CC ≥ 0.70, KLD ≤ 0.66, NSS ≥ 2.29):
CC and KLD pass; NSS is 2.2882 vs 2.29 (Δ −0.0018), inside the published
NSS itself (2.2879) and far below the per-image spread (σ 0.785).

## Per category (model_grid, fine-tuned)

| Category | n | CC | KLD | NSS | SIM | AUC-Judd |
|---|---|---|---|---|---|---|
| desktop | 27 | 0.6450 | 0.8347 | 1.9885 | 0.5193 | 0.8744 |
| mobile | 27 | 0.8039 | 0.4636 | 2.9887 | 0.6549 | 0.9332 |
| poster | 27 | 0.7399 | 0.5685 | 2.3114 | 0.6163 | 0.9081 |
| web | 27 | 0.6399 | 0.7850 | 1.8643 | 0.5433 | 0.8709 |

## Native-resolution convention (second column)

| Model | CC | KLD | NSS | SIM | AUC-Judd |
|---|---|---|---|---|---|
| fine-tuned, native | 0.6852 ± 0.146 | 0.6572 ± 0.277 | 1.6486 ± 0.476 | 0.5878 | 0.8424 |

The model_grid convention is the headline (it is the one that reproduces the
published zero-shot numbers, see `ui-finetune-phase1.md` §3).

## Artifacts

| Path | Content |
|---|---|
| `results/ueyes-3s/best.pth` | best-val-CC checkpoint (epoch 23), 100 MB, gitignored |
| `results/ueyes-3s/last.pth` | last checkpoint (epoch 28), 299 MB, gitignored |
| `results/ueyes-3s/history.json` | per-epoch history incl. baseline val CC |
| `results/ueyes-3s/train.log` | epoch log lines |
| `research/eval-finetuned-ueyes-test3s.json` | per-image metrics, both conventions |
| `research/eval-zeroshot-ueyes-test3s.json` | per-image metrics, zero-shot |

## Not done in this pass

- 2-GPU DDP GPU smoke run: not proven (the two attempts hung both GPUs;
  incident in `ui-finetune-phase2.md` §3). Training used the single headless
  GPU; the DDP path is only proven on CPU (2-rank gloo smoke) plus a 5-step
  GPU probe with `NCCL_P2P_DISABLE=1`.
- 1 s / 7 s windows: out of scope by decision (3 s only).
- Fine-tuned checkpoint through `predict.py` end-to-end: the CLI now accepts
  meta dataset `ueyes` (unit-tested), not exercised on a real screenshot in
  this pass.

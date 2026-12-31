# Aspect-ratio constraint — operator note and verification (2026-12-31)

Operator: « les images source ne doivent pas avoir leur aspect ratio modifié.
Ma théorie est que l'aspect ratio des éléments a un impact sur la saliency, et
donc sur les résultats. »

## Rule

No geometric transform in a saliency pipeline may change the aspect ratio of the
source image (or of its elements). Only uniform (aspect-preserving) scaling +
constant padding is allowed; an anisotropic resize of an image to fit a box is
forbidden.

## Verified in the current code (2026-12-31)

| Path | Transform | Aspect preserved? |
|---|---|---|
| MSI-Net training / eval (`saliency/data_ui.py:209,214` → `predict.py:82,113`) | uniform scale `min(target_h/H, target_w/W)` (AREA shrink / BICUBIC grow) then centre pad (126 image, 0 map) | yes |
| MSI-Net multi-aspect buckets (`saliency.worktrees/aspect-ft/data_ui_aspect.py`, `preprocess_image` per box) | same aspect-preserving transform to the per-batch box | yes |
| MSI-Net native postprocess (`predict.py:102-110`, `eval_ui.py:53`) | `overfull` uniform `max` scale then centre crop | yes |
| TranSalNet training / eval (`TranSalNet/data_ui_tn.py:223-310`) | upstream `preprocess_img` geometry: uniform fit-inside with integer floor + centre pad (1/255 image, 0 map); native postprocess analogous | yes (floor leaves a ≤1 px rounding, e.g. 460.8→460 at 288×384 from 1920×1200, ~0.2 %, inherited from the authors) |
| TranSalNet pos-embedding interpolation (`posemb_tn.py`) | affects token grid only, not pixels | n/a |

Tests already pin transform parity on extreme aspect ratios (2000×40, 40×2000,
17×19, 1×320) in `saliency/tests/test_data_ui.py`/`test_data_ui_aspect.py` and
`TranSalNet/tests/test_data_ui_tn.py`: image and ground truth land on the same
coordinates; nothing stretches the content.

## Consequence for the readings

- In both the step-1 measurement and the multi-aspect runs, every box was fed
  by aspect-preserving fit + pad: the observed changes with box shape are
  therefore due to the canvas/padding and the change of pixel scale, never to
  element distortion. Any difference against a stretch protocol would isolate
  the operator's theory.
- To test the theory directly: an anisotropic "stretch control" — evaluate the
  same checkpoints on screenshots resized anisotropically to the box (no pad) —
  compared to the aspect-preserved numbers. A large drop would be evidence that
  element aspect ratio is load-bearing.
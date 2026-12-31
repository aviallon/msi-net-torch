# UEyes on-disk layout (Zenodo 8010312)

Downloaded 2026-12-31 by the `ui-finetune` worker into
`/home/aviallon/.local/share/saliency-ueyes/`:

- `UEyes_dataset.zip` = 12,912,746,325 bytes, md5
  `c2d53e6af0a47e1f459416d6839ec2c1` (matches the Zenodo record; verified
  locally before unpack).
- Unpacked tree root: `UEyes_dataset/` (13.51 GB of file payload as recorded in
  the zip central directory; the archive also carries an 83,584-entry
  `__MACOSX/` AppleDouble sidecar that `fetch_ueyes.py` skips).

## Directory tree

| Path | Files | Content |
|---|---:|---|
| `images/` | 1,980 | UI screenshots, `.png`/`.jpg`, mixed native sizes (sampled: 400×566, 720×800, 1080×1920, 1280×800, 2048×1152 …), mostly RGB with a few RGBA/L |
| `saliency_maps/heatmaps_1s/ \| _3s/ \| _7s/` | 1,980 each | 8-bit single-channel (`L`) PNG, same native size as the stimulus, values 0–255 |
| `saliency_maps/fixmaps_1s/ \| _3s/ \| _7s/` | 1,980 each | 8-bit `L` fixation maps, same native size; mostly 0/255 binary, some mobile files are JPEG-saved (`*.jpg`, ringing gives intermediate values — threshold >127 matches `benchmark`'s `fixation_mask`) |
| `saliency_maps/overlay_heatmaps_*` | 1,980 each | RGB overlays, visualisation only |
| `eyetracker_logs/` | 558 | raw Gazepoint CSV logs |
| `scanpaths/` | 57,267 | per-participant scanpath PNGs under one folder per stimulus |
| `image_types.csv` | 1 | **the split metadata (the README calls it `info.csv`; the archive ships `image_types.csv`)** |
| `README.md` | 1 | upstream readme |

## `image_types.csv`

- **Semicolon-delimited** (`;`), UTF-8 with BOM, CRLF line endings.
- Header: `Image Name;Category;Block;Train/Test`.
- 1,980 rows (one per screenshot), filename carries the extension
  (e.g. `2021b7.png`, `c27e4e.jpg`).
- `Block`: integer string (some rows have Excel-formatted variants such as
  `0,00E+00`); unused by the loader.
- Categories: `web` 495, `desktop` 495, `mobile` 495, `poster` 495.
- Split: `Train` 1,872, `Test` 108; each category is exactly 468 train + 27 test.
- Validation split (our construction, seed 42, `default_rng`): 10 % of Train
  stratified per category → 47 × 4 = 188 val, 1,684 train.

## Preprocessing notes

- Stimuli and heatmaps share the native image size per pair.
- `data_ui.py` reuses `predict.py`'s `resize_image` (aspect-preserving AREA
  shrink / BICUBIC enlarge) + `pad_image` to 240×320 (pad 126 for stimuli, 0
  for maps), padding the same geometry for image and map.
- Model-grid evaluation (published foveacast convention) uses the same 240×320
  transform for `heatmaps_3s`/`fixmaps_3s`; NSS mask is `fixmap > 127`.

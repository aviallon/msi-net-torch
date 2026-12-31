# Inventory: what already exists for fine-tuning MSI-Net

Scope: read-only inventory of `/home/aviallon/Programing/Pro/saliency/{saliency,benchmark,msinet-ort,TranSalNet}`
and `/home/aviallon/.local/share/saliency-bench`. All code claims cite `file:line`.

---

## A. `saliency/` repo (MSI-Net; original TF 1.13, partly ported to torch)

### A.1 `main.py` — the training/testing entrypoint (TF 1.13 only, cannot run today)

| Item | Where / value |
|---|---|
| TF import | `saliency/main.py:5` (`import tensorflow as tf`), `tf.logging` at `saliency/main.py:11` |
| Can it run in `saliency/.venv`? | **No.** Probe `uv run --project . python -c "import tensorflow"` → `ModuleNotFoundError: No module named 'tensorflow'`. `config.py` imports fine (`uv run --project . python -c "import config"` works). |
| Training loop | `train_model()` at `saliency/main.py:61-142`: builds TF dataset iterator, `MSINET()` graph, `forward()`, `train()`, then per-epoch loop: train batches `saliency/main.py:115-119`, validation batches `saliency/main.py:123-126` |
| Epochs | `config.PARAMS["n_epochs"] = 10` (`saliency/config.py:10`) |
| Batch size | `config.PARAMS["batch_size"] = 1` (`saliency/config.py:11`); test/online iterator forces batch 1 (`saliency/data.py:557`) |
| Optimiser | Adam, `tf.train.AdamOptimizer(learning_rate)` (`saliency/model.py:356`), blind `minimize(error)` (`saliency/model.py:357`) |
| LR schedule | **None** — constant lr = `1e-5` (`saliency/config.py:12`), no decay anywhere |
| Loss | `loss.kld(ground_truth, predicted_maps)` (`saliency/model.py:352` → `saliency/loss.py:4-30`) |
| Checkpointing | Every epoch: save "latest" (`saliency/main.py:132`); when validation loss is the min so far: save "best" and freeze to `.pb` (`saliency/main.py:136-141`). Saver writes `model_<dataset>_<device>.ckpt.*` (`saliency/model.py:361-375`); freeze/optimise via `freeze_graph.freeze_graph` + TransformGraph (`saliency/model.py:424-467`) |
| History / logging | `utils.History` writes `results/history/train_*.txt`, `valid_*.txt`, `curve_*.png` (`saliency/utils.py` History class, lines 12-99); `utils.Progbar` (`saliency/utils.py:102-173`) |
| Resume | `MSINET.restore()` (`saliency/model.py:377-422`): resumes from `results/ckpts/latest/`; for non-SALICON datasets requires a SALICON `best` checkpoint ("Train model on SALICON first", `saliency/model.py:410`); otherwise restores VGG16 `vgg16_hybrid` pretrained weights (downloaded) |
| Train/test split | Handled inside `data.py` per dataset class (see A.2). SALICON uses the fixed `stimuli/train|val` dirs (`saliency/data.py:39-46`); MIT1003 / DUT-OMRON / PASCALS / OSIE / FIWI use a **random split with `np.random.RandomState(42)`** (`saliency/data.py:759-771`, used at `saliency/data.py:104-107` etc.) |
| `test_model()` | TF only: reads frozen `.pb` graph, downloads pretrained if missing (`saliency/main.py:145-206`) |
| CLI | `phase` (`train`/`test`), `-d/--data` (`salicon|mit1003|cat2000|dutomron|pascals|osie|fiwi`), `-p/--path` (`saliency/main.py:220-238`) |
| Data download | `download.py`: `download_salicon` (Google Drive via gdown, `saliency/download.py:14`), `download_mit1003` (fetches `ALLSTIMULI.zip` / `ALLFIXATIONMAPS.zip` from `https://people.csail.mit.edu/tjudd/WherePeopleLook/`, `saliency/download.py:60-120`), similarly `download_cat2000`, `download_dutomron`, `download_pascals`, `download_osie`, `download_fiwi` (`saliency/download.py:125+`) |
| Paths | data → `data/<dataset>/`, results → `results/{history,images,ckpts/{best,latest}}`, weights → `weights/` (`saliency/main.py:17-56`) |

### A.2 Input preprocessing and ground truth (`data.py`)

- Datasets supported: `SALICON` (10k/5k, `saliency/data.py:11-65`), `MIT1003` (803/200 of 1003, `saliency/data.py:68-126`), `CAT2000` (1600/400 of 2000, `saliency/data.py:128-197`), `DUTOMRON` (4168/1000, `saliency/data.py:199-258`), `PASCALS` (650/200, `saliency/data.py:260-319`), `OSIE` (500/200, `saliency/data.py:321-378`), `FIWI` (99/50 of 149 webpages, `saliency/data.py:380-437`).
- Expected file layout: `data_path + "stimuli/..."` and `data_path + "saliency/..."` per class (e.g. `saliency/data.py:32-38` for SALICON; `saliency/data.py:93-97` for MIT1003 with the `.zip` extraction layout from `download_mit1003`). Files accepted: `.png/.jpg/.jpeg` (`saliency/data.py:728-750`). Matching is by **filename stem equality**, stripping `_fixMap` / `_fixPts` suffixes (`_check_consistency`, `saliency/data.py:778-795`); counts are hard-asserted (`10000`, `5000`, `1003`, `5000`, ...) so an unknown dataset fails those asserts.
- Annotations format: **precomputed saliency/fixation map images**, one per stimulus, 1 channel grayscale (decoded with `channels = 3 if count == 0 else 1`, `saliency/data.py:569-607` at 596). There is **no** loader that turns a raw fixation-coordinate list into a density map — the repo consumes ready-made map images only.
- Resize/pad/crop: `_parse_function` (`saliency/data.py:569`) calls `_resize_image(image, target_size)` then `_pad_image(image, target_size)`; the **same** transform is applied to stimulus and GT map (`saliency/data.py:575-590`).
  - `_resize_image` (`saliency/data.py:610-662`): aspect-preserving; `target_ratio = min(h_ratio, w_ratio)` (or `max` when `overfull`); resize with **AREA** when shrinking, **BICUBIC** when enlarging, `align_corners=True`.
  - `_pad_image` (`saliency/data.py:664-695`): symmetric padding with **126.0 for RGB images**, **0.0 for the 1-channel GT map** (`saliency/data.py:677-680`), floor before / ceil after.
  - Target resolutions per dataset: `config.DIMS` (`saliency/config.py:23-31`): salicon (240,320), mit1003 (360,360), cat2000 (216,384), dutomron/pascals (360,360), osie (240,320), fiwi (216,384). Must be divisible by 8.
  - Postprocess: `postprocess_saliency_map` (`saliency/data.py:508-534`) scales ×255, overfull resize + centre crop back to original size, rounds to uint8 grayscale JPEG.
- TF data pipeline: `tf.data.Dataset.from_tensor_slices` → `shuffle` (train only) → `map(_parse_function)` → `batch` → `prefetch(5)` (`saliency/data.py:536-567`).

### A.3 `msinet_torch.py` — torch port: **trainable in principle, but inference-only in practice**

- `msinet_torch.py:31-170` defines `class MSINet(nn.Module)` with the full forward pass (`msinet_torch.py:111-170`): VGG16 encoder with dilated conv5, `_maxpool_same` (TF SAME stride-1 pool), ASPP with global branch, 3-step bilinear decoder using a manual `_upsample` lerp matching TF1 `ResizeBilinear(align_corners=False, half_pixel_centers=False)` (`msinet_torch.py:83-110`), and input mean subtraction of `IMAGENET_MEAN = (103.939, 116.779, 123.68)` on raw 0..255 RGB (`msinet_torch.py:16,118`).
- All ops are standard differentiable torch ops (`F.relu`, `F.conv2d`, `F.max_pool2d`, `torch.lerp`, `index_select`, `amin/amax`) — no `.detach()`, no frozen graph, no `inference_mode` inside the module. Final per-image **min–max normalisation is inside `forward()`** (`msinet_torch.py:167-170`), same as TF `_normalize` (`saliency/model.py:291-307`), so gradients flow but the normalisation is part of the graph.
- **No torch training loop exists anywhere**: grep for `Adam|optimizer|backward(` across `saliency/*.py` only hits `model.py:351-359` (the TF `MSINET.train`) and `main.py:87,118` (TF session). `main.py` is still 100% TF. `predict.py` wraps the forward in `torch.inference_mode()` (`saliency/predict.py:299-302,341`).
- There is no torch loss module (`loss.py` is TF-only, `saliency/loss.py:1`).

### A.4 Checkpoints in `saliency/weights/`

| File | Size | Format |
|---|---|---|
| `weights/msinet_salicon_cpu.pth` | 99.8 MB | torch dict: `{'state_dict': ..., 'meta': ...}` |
| `weights/model_salicon_cpu.pb` | 99.8 MB | frozen TF1 GraphDef (source of the conversion) |

- `msinet_salicon_cpu.pth` loads with `torch.load(..., weights_only=True)` into a dict with exactly two keys, `state_dict` and `meta`; `meta = {'dataset': 'salicon', 'dims': (240, 320), 'source': 'model_salicon_cpu.pb (drive id 1Xy9C72pcA8DO4CY0rc6B7wsuE9L9DDZY)', 'n_params': 24934209, 'verified': True}` (probe via `uv run --project .`).
- `state_dict` has **46 tensors, all float32**, e.g. `conv1_1.weight (64,3,3,3)`, `conv1_1.bias (64,)`, ..., `decoder_conv4.weight (1,32,3,3)`. They are plain `nn.Conv2d` weights with the TF names mapped (`msinet_torch.py` docstring; `tools/convert_weights.py`).
- **Usable as a starting point for fine-tuning**: yes — `model = MSINet(); model.load_state_dict(payload["state_dict"], strict=True)` (exactly what `saliency/predict.py:308-311` and `benchmark/infer_msinet.py:41-47` do). It is a plain state_dict, not a full pickled model.
- Only the `_cpu` checkpoint is converted; `_gpu` graphs are explicitly unsupported (`saliency/README.md`, `saliency/tools/convert_weights.py:51-53`). No other dataset's `.pth` is on disk.

### A.5 `predict.py` CLI (torch inference)

- Signature: `predict.py INPUT_IMAGE OUTPUT_IMAGE` (`saliency/predict.py:353-355`).
- Options: `--dataset {salicon,mit1003,cat2000,dutomron,pascals,osie,fiwi}` (`saliency/predict.py:355-357`), `--weights PATH` (`:358`), `--device {auto,cpu,cuda}` (`:360`), `--threads N` (`:361`), `--compile {none,inductor}` (`:366`). `--device cuda` is recounted to a hard error when `torch.cuda.is_available()` is False (`saliency/predict.py:242-249`).
- Dataset-specific preprocessing already implemented in torch: `resize_image` (`saliency/predict.py:80-110`, replicates `data.py::_resize_image` including TF's `resize_area(align_corners=True)` via an explicit interpolation weight matrix `_area_weights`), `pad_image` with 126.0 (`:113-125`), and postprocess `resize_image(..., overfull=True)` + `crop_image` + round to uint8 (`:396-403`). The target size comes from `config.DIMS` keyed by the dataset (`resolve_dataset`, `saliency/predict.py:216-240`).
- It auto-converts the checkpoint on first use (`ensure_weights`, `saliency/predict.py:177-197`) by shelling out to `uv run tools/convert_weights.py` (which uses a PEP 723 env with TF 2.15 for the one-time extraction, `saliency/tools/convert_weights.py:1-10`).

---

## B. `benchmark/` repo

### B.1 `metrics.py` — metric definitions (all pure numpy, float64, `uv run`-importable)

`benchmark/metrics.py` header states conventions: CC, SIM, AUC, sAUC, NSS higher-is-better; KLD lower-is-better (`benchmark/metrics.py:14-16`). Functions:

| Metric | Function (line) | Definition as implemented |
|---|---|---|
| CC | `cc` (`metrics.py:30-37`) | Pearson correlation between `pred` and density `gt`; NaN if either is constant (`:28-29`) |
| SIM | `sim` (`metrics.py:40-44`) | continuous `sum(min(p/sum(p), g/sum(g)))` |
| AUC-Judd | `auc_judd` ← `auc_values` (`metrics.py:47-66`) | exact Mann–Whitney U over 8-bit prediction levels, positives = fixation mask pixels, negatives = all others; ties at 0.5 |
| sAUC | `sauc` + `shuffled_negatives` (`metrics.py:69-100`) | negatives = fixation coordinates of other stimuli (block of next 50, rescaled to this image); coincidence not removed (measured in controls) |
| NSS | `nss` (`metrics.py:136-143`) | z-score of `pred`, mean over fixation mask; 0 for flat map |
| KLD | `kld` (`metrics.py:145-150`) | `sum(g log(g / (p + eps)))` with **eps added to denominator only**, `KLD_EPS = 1e-9` (`metrics.py:22`) |
| SIM (MIT300/Judd histogram form) | `sim_histogram` (`metrics.py:103-122`) | 256-bin histogram intersection, kept for the convention comparison |
| KLD (eps both maps) | `kld_add_both` (`metrics.py:124-133`) | other convention, kept for comparison |
| self-test | `self_test` (`metrics.py:153-...`) | degenerate cases (self-CC, flat-map AUC=0.5, NSS=0, shifted/random controls) |

### B.2 Other benchmark modules

- `clusters.py`: GT fixation clusters via disc dilation (`gt_clusters`, `DEFAULT_RADIUS_FRAC = 0.01`, lines 38-81), predicted regions by area threshold (`area_threshold`, `predicted_regions`, lines 85-118), cross-tab and missed/wrong accounting (`crosstab:110`, `cluster_metrics:121`, `cluster_report:207`, `radial_sweep:230`).
- `stats.py`: percentile bootstrap over images, `BOOTSTRAP_SAMPLES = 2000`, `SEED = 12345` (`stats.py:12-13`), `mean_ci` (`:21-35`), `paired_difference` (`:37-57`), `format_ci` (`:59-60`).
- `controls.py`: negative controls (matched / shifted 20 px / mismatched-other-image) plus the three convention deviations; reads `DATA_ROOT = Path.home() / ".local/share/saliency-bench"` (`controls.py:44-45`), `lists/pairs.tsv` (`controls.py:65`), `predictions/<model>/<name>.png` (`controls.py:77-81`).
- `analyze.py`: the evaluation driver. `evaluate_predictor(name, pred_u8, gt, gt_by_radius, fix, negatives, qs)` (`analyze.py:127-157`) computes cc/sim/auc/sauc/nss/kld + cluster metrics; `ground_truth(index)` (`analyze.py:175-182`) loads `fixMap` (density, `as_unit(load_u8(pair.fix_map))`) and builds the fixation mask from `fixPts` (`fixation_mask`, `:92-95`); `evaluate_model_image` expects `predictions/<model>/<pair.name>.png` at GT resolution and errors on shape mismatch (`analyze.py:196-200`); `AVAILABLE = ["msinet", "transalnet_res", "transalnet_dense"]` (`analyze.py:44`). Writes `report/data/per_image.csv`, `summary.json` (`analyze.py:242-250`).
- **There is no `benchmark/data.py`** — `benchmark/data/` is an empty directory. MIT1003 loading lives in: `pairs.py` (archive layout: `stimuli/ALLSTIMULI/*.jpeg` joined to `fixationmaps/ALLFIXATIONMAPS/*_fixPts.jpg` and `*_fixMap.jpg` on the full stem, refusing partial joins; writes `lists/pairs.tsv` + `lists/stimuli.txt`, `pairs.py:1-88`) and `analyze.py::read_pairs` (`analyze.py:84-90`).
- **Reusable for evaluating a fine-tuned UI model**: yes, metrics are model-free (deps only numpy/pillow/scipy/matplotlib, `benchmark/pyproject.toml`), but the dataset-specific piece is the TSV + PNG join: a UI dataset needs its own `<name>\t<stimulus>\t<fixPts>\t<fixMap>` pairs file and predictions written as 8-bit PNG at ground-truth resolution. `metrics.*` can be called directly on arrays; `analyze.evaluate_predictor` needs `clusters.GtClusters` from a fixation mask + `shuffled_negatives` from a normalised fixation-coordinate pool.

---

## C. `msinet-ort/` and `TranSalNet/` (one line each)

- **`msinet-ort/`**: ONNX/ONNX-Runtime re-expression of MSI-Net (`convert.py`, `graphpasses.py`, `prepost.py`, `predict.py`, quantisation sweep models in `models/`), **inference/quantisation only, nothing trainable**.
- **`TranSalNet/`**: torch TranSalNet-Res/Dense inference repo (`predict.py` CLI, `TranSalNet_Res.py`/`TranSalNet_Dense.py`) that **does ship a trainable torch loop**, the authors' `fine-tune&train.ipynb` (Adam lr 1e-5, `StepLR(step_size=3, gamma=0.1)`, batch 4, 30 epochs, `SaliencyLoss` in `utils/loss_function.py` with cc/kldiv/sim/nss, `MyDataset` in `utils/data_process.py` resizing to 288×384, loading `datasets/{train,val}/{*_stimuli,*_saliency,*_fixation}` — those dirs are empty on disk).

---

## D. Environment / compute

### D.1 Python & torch in `saliency/.venv`

Probe (`cd saliency && uv run --project . python -c ...`, ≤2 s):
- Python **3.12.12**, **torch 2.15.0+cpu**, `torch.version.cuda = None`, `torch.version.hip = None`, `torch.cuda.is_available() = False`, `torch.cuda.device_count() = 0`.
- So this venv's torch is a **CPU-only** build (pinned deliberately: `saliency/pyproject.toml` has `[[tool.uv.index]] name = "pytorch-cpu"` + `[tool.uv.sources] torch = [{index = "pytorch-cpu"}]`; TranSalNet's pyproject pins the same for torch/torchvision).
- The hardware does expose the AMD device: `/dev/kfd` and `/dev/dri/renderD128`, `renderD129` exist (crw-rw-rw-); kfd topology shows two GPU nodes with `simd_count 168`, `gfx_target_version 110000` (gfx1100-class). `rocm-smi` exists at `/run/current-system/sw/bin/rocm-smi`. **A GPU torch build is not installed in any of the uv envs** — a GPU fine-tune needs either a ROCm torch wheel/index added to `pyproject.toml` or a Nix-provided torch; nothing here has been probed for that.

### D.2 Datasets already on disk

`/home/aviallon/.local/share/saliency-bench` (per `INDEX.md`):

| Path | Contents / count | Size |
|---|---|---|
| `archives/` | `ALLSTIMULI.zip`, `ALLFIXATIONMAPS.zip` | 234 MB |
| `stimuli/ALLSTIMULI/` | 1003 `.jpeg` MIT1003 stimuli, 142 sizes | 233 MB |
| `fixationmaps/ALLFIXATIONMAPS/` | 1003 `*_fixPts.jpg` (binary fixation points) + 1003 `*_fixMap.jpg` (density maps) + 1 malformed duplicate = 2007 files | 28 MB |
| `lists/pairs.tsv` | 1003 rows: name, stimulus, fixPts, fixMap | 380 KB dir |
| `lists/stimuli.txt` | 1003 stimulus paths | |
| `predictions/{msinet,transalnet_res,transalnet_dense}/` | 1003 8-bit PNG each | 240 MB |
| `probe/` (incl. `maps/`), `cli-work/`, `_test/` | perf/quantisation probe outputs | 95 MB / 411 MB / 724 KB |

- **No `saliency/data` directory exists** (probe: `ls saliency/data` → No such file or directory) — SALICON and the other 6 datasets are not downloaded.
- **No UI screenshot dataset anywhere under either scoped root** — there is no UI dataset on disk to fine-tune on; nothing in the workspace references one.

### D.3 `pyproject.toml` dependency sets

| Repo | Python | Runtime deps | Notes |
|---|---|---|---|
| `saliency/` | `>=3.10,<3.13` | `numpy`, `pillow`, `torch` (pytorch-cpu index) | `package = false`; TF only inside `tools/convert_weights.py` PEP 723 header (`tensorflow-cpu==2.15.0`, `gdown`, `numpy<2`, `pillow`, `torch`) |
| `benchmark/` | `>=3.10,<3.13` | `numpy`, `pillow`, `scipy`, `matplotlib` | dev: `ruff`, `mypy`; ruff line-length 120, `E,F,W,I,B,UP,SIM`; mypy `disallow_untyped_defs = true` |
| `TranSalNet/` | `>=3.10,<3.13` | `numpy`, `pillow`, `opencv-python-headless`, `torch`, `torchvision`, `gdown`, `pip-system-certs` | torch/torchvision from pytorch-cpu index |
| `msinet-ort/` | — | Nix flake (`flake.nix`), ONNX Runtime | no uv pyproject |

Legacy TF requirements still present but uninstallable: `saliency/requirements.txt` / `requirements.yml` pin `tensorflow-gpu==1.13.1`, python 3.6.8, `matplotlib==3.0.3`, `scipy==1.4.1`, `gdown==4.6.3`, `requests==2.21.1`.

---

## E. Gaps to close before a fine-tune can run

1. **No torch training loop at all.** `main.py` is TF 1.13 only and cannot even import in `.venv` (no TensorFlow). Everything needed for a torch loop (optimizer, per-epoch loop, best-checkpoint selection, history) exists only in the frozen TF code — must be written fresh in torch.
2. **No torch loss.** `loss.py::kld` is TF ops (`tf.reduce_sum`, `tf.log`, in-place `y_true /=`). A torch KLD (or CC/SIM/NSS) loss is missing; `TranSalNet/utils/loss_function.py` is a reference implementation only.
3. **No UI dataset loader, and no UI dataset on disk.** `data.py` only knows the 7 hard-asserted academic datasets (exact counts, `stimuli/` + `saliency/` layout). A UI-screenshot dataset has neither downloaded bytes nor a loader; file counts in `_check_consistency` are hardcoded per dataset.
4. **No density-map / fixation handling for torch training.** `data.py` only reads precomputed 1-channel GT map images; conversion from raw fixation coordinates to a density map (and the correct resize/pad train-time transform in torch) is not implemented. `predict.py` has the resize/pad/crop primitives but no GT-map path and no augmentation or shuffling/DataLoader.
5. **No train-time preprocessing parity harness.** `predict.py`'s resize/pad match TF inference; nothing gates GT-map transformations or shows that a torch training input pipeline matches `data.py`'s `_resize_image`/`_pad_image` for maps (pad value 0 for maps vs 126 for images).
6. **No evaluation script for a new model.** `benchmark/analyze.py` evaluates only `AVAILABLE = ["msinet","transalnet_res","transalnet_dense"]` hard-wired over MIT1003 `lists/pairs.tsv` + `predictions/<model>/`. Reusing metrics on a UI validation set needs: a pairs file (or an adapted loader), an `--models` entry / new prediction dir, and metrics that currently assume MIT1003 resolution-matched PNGs.
7. **No GPU torch build.** All uv venvs pin `torch` from the CPU-only index (`2.15.0+cpu`, `torch.version.hip is None`, `torch.cuda.is_available() False`) even though `/dev/kfd` + `renderD128/129` (gfx1100) exist. Fine-tuning MSI-Net (VGG16+ASPP, ~25 M params) on CPU would be slow; a ROCm/CUDA torch build must be chosen before the run.
8. **No checkpointing / config for fine-tuning.** No torch save/resume code, no `config` for a fine-tune (lr schedule, epochs, freeze-encoder option). The only torch checkpoint on disk is the verified SALICON one (`msinet_salicon_cpu.pth`, 46 tensors, `meta.dims=(240,320)`) — it can seed the fine-tune via `load_state_dict(strict=True)`, but at 240×320 the model's input grid is fixed by `config.DIMS` and the `_upsample` divisor logic requires multiples of 8.
9. **A subtlety to verify before training:** `msinet_torch.MSINet.forward` ends with per-image min–max normalisation (`msinet_torch.py:167-170`) identical to the TF graph; a KLD/CC training loss on a min–max-normalised map behaves differently from one on raw logits — decide and document whether the fine-tune trains through the normalisation or replaces it.

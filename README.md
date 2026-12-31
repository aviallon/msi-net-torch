# Contextual Encoder-Decoder Network <br/> for Visual Saliency Prediction

<img src="./figures/results.jpg" width="800"/>

This repository contains the official **TensorFlow** implementation of the **MSI-Net** (multi-scale information network), as described in the Neural Networks paper [Contextual encoder-decoder network for visual saliency prediction](https://www.sciencedirect.com/science/article/pii/S0893608020301660) (2020) and on [arXiv](https://arxiv.org/abs/1902.06634).

**_Abstract:_** *Predicting salient regions in natural images requires the detection of objects that are present in a scene. To develop robust representations for this challenging task, high-level visual features at multiple spatial scales must be extracted and augmented with contextual information. However, existing models aimed at explaining human fixation maps do not incorporate such a mechanism explicitly. Here we propose an approach based on a convolutional neural network pre-trained on a large-scale image classification task. The architecture forms an encoder-decoder structure and includes a module with multiple convolutional layers at different dilation rates to capture multi-scale features in parallel. Moreover, we combine the resulting representations with global scene information for accurately predicting visual saliency. Our model achieves competitive and consistent results across multiple evaluation metrics on two public saliency benchmarks and we demonstrate the effectiveness of the suggested approach on five datasets and selected examples. Compared to state of the art approaches, the network is based on a lightweight image classification backbone and hence presents a suitable choice for applications with limited computational resources, such as (virtual) robotic systems, to estimate human fixations across complex natural scenes.*

Our results are available on the original [MIT saliency benchmark](http://saliency.mit.edu/results.html) and the updated [MIT/Tübingen saliency benchmark](https://saliency.tuebingen.ai/results.html). The latter are derived from a probabilistic version of our model with metric-specific postprocessing for a fair model comparison.

## Architecture

<img src="./figures/architecture.jpg" width="700"/>

## Requirements

[![](https://img.shields.io/badge/tensorflow--gpu-v1.13.1-orange.svg?style=flat-square)](https://www.tensorflow.org/)

The code is based on **Python v3.6.8** and **TensorFlow v1.13.1** and is compatible with both Windows and Linux. We strongly recommend to use TensorFlow with GPU acceleration, especially when training the model. Nevertheless, a slower CPU version is officially supported. To install the required dependencies, use either `pip` or `conda`:
```
pip install -r requirements.txt
```
```
conda env create -f requirements.yml
```
For newer GPUs, you may need to install [nvidia-tensorflow](https://github.com/NVIDIA/tensorflow) to successfully run the scripts (see issues [#25](https://github.com/alexanderkroner/saliency/issues/25) and [#26](https://github.com/alexanderkroner/saliency/issues/26)).

## Training

The results of our paper can be reproduced by first training the MSI-Net via the following command:

```
python main.py train
```

This will start the training procedure for the SALICON dataset with the hyperparameters defined in `config.py`. If you want to optimize the model for CPU usage, please change the corresponding `device` value in the configurations file. Optionally, the dataset and download path can be specified via command line arguments:

```
python main.py train -d DATA -p PATH
```

Here, the `DATA` argument must be `salicon`, `mit1003`, `cat2000`, `dutomron`, `pascals`, `osie`, or `fiwi`. It is required that the model is first trained on the SALICON dataset before fine-tuning it on any of the other ones. By default, the selected saliency dataset will be downloaded to the folder `data/` but you can point to a different directory via the `PATH` argument.

All results are then stored under the folder `results/`, which contains the training history and model checkpoints. This allows to continue training or perform inference on test instances, as described in the next section.

## Testing

To test a pre-trained model on image data and produce saliency maps, execute the following command:

```
python main.py test -d DATA -p PATH
```

If no checkpoint is available from prior training, it will automatically download our pre-trained model to `weights/`. The `DATA` argument defines which network is used and must be `salicon`, `mit1003`, `cat2000`, `dutomron`, `pascals`, `osie`, or `fiwi`. It will then resize the input images to the dimensions specified in the configurations file. Note that this might lead to excessive image padding depending on the selected dataset.

The `PATH` argument points to the folder where the test data is stored but can also denote a single image file directly. As for network training, the `device` value can be changed to CPU in the configurations file. This ensures that the model optimized for CPU will be utilized and hence improves the inference speed. All results are finally stored in the folder `results/images/` with the original image dimensions.

## Quick start (uv)

Inference runs on **PyTorch** and needs neither TensorFlow nor Python 3.6. [`uv`](https://docs.astral.sh/uv/) resolves the environment and fetches a matching interpreter by itself. The project pins `torch==2.16.0+rocm10.2` from the PyTorch ROCm 10.2 index and `rocm[libraries,device-gfx1100]==10.2.0` from the AMD index; both indexes are `explicit = true`, the ROCm SDK packages torch pulls are attributed to the AMD index in `uv.lock`, and `requires-python` is `>=3.11,<3.13` (torch 2.16 ROCm has no cp310 wheel). The resulting `.venv` is ~20 GB because the ROCm SDK libraries ship with it.

```
uv run predict.py INPUT_IMAGE OUTPUT_IMAGE
uv run predict.py INPUT_IMAGE OUTPUT_IMAGE --dataset mit1003
uv run predict.py INPUT_IMAGE OUTPUT_IMAGE --device cpu --weights weights/msinet_salicon_cpu.pth
```

The result is written at the original image dimensions as an 8-bit grayscale map. On the first run, `tools/convert_weights.py` downloads the published frozen graph and converts it to `weights/msinet_<dataset>_cpu.pth`; that conversion is the only step that needs TensorFlow, which uv pulls into a throw-away environment (declared inline in the script, PEP 723). Afterwards the cached checkpoint is reused; numpy, pillow and the ROCm PyTorch/SDK stack stay installed in `.venv` (~20 GB). Only the `_cpu` graphs are supported: the `_gpu` graphs cannot be executed by an installable TensorFlow here, so they could never be verified. `main.py` defaults to `device: "gpu"` in `config.py`, so its `test` phase uses the `_gpu` graph — for a like-for-like comparison with `predict.py`, set `device` to `"cpu"` there (or accept that the two differ by floating-point noise, since the graphs are trained separately).

The conversion verifies itself: it runs the original frozen graph and the PyTorch module on the same inputs, checks the hand-written preprocessing against TensorFlow's own kernels (resize, pad, crop, and the whole pipeline end to end), and refuses to write the checkpoint if any of it disagrees. To re-run that proof at any time:

```
uv run tools/convert_weights.py --dataset salicon
```

The original TensorFlow 1.13 training code (`main.py`, `model.py`, `data.py`, `loss.py`, `utils.py`, `config.py`, and the `train` phase) is kept **unchanged** and still requires TensorFlow 1.13 and Python 3.6 as described above. `predict.py` is the modern inference path: it mirrors the preprocessing and postprocessing of `data.py` and produces the same saliency maps as `python main.py test` with the **cpu** model. Running both pipelines on the same image gives maps that differ only through the JPEG decoder (PIL here, TensorFlow's own decoder there) and by ±1 gray level where TensorFlow's quantised bicubic weight table rounds differently. Writing the output as `.png` is byte-lossless; a `.jpg` output additionally goes through the JPEG encoder and is not.

### Faster on CPU

`predict.py` runs eager fp32 by default, unchanged. Two flags speed it up, both off by default. The inductor/threads rows were measured under **torch 2.15.0+cpu with oneDNN** (40 MIT1003 stimuli); the project now pins **torch 2.16.0+rocm10.2**, so those two rows are recorded measurements from the CPU pin, not a fresh 2.16 CPU benchmark. The `aot_eager` row is the current fallback measured on torch 2.16.

| lever | per image / batch | paired fp32 baseline | speedup | max\|Δ\| vs fp32 | metric deltas (CC, SIM, AUC-Judd, NSS) |
| --- | ---: | ---: | ---: | ---: | --- |
| `--compile inductor` (`torch.compile`, oneDNN kernels) | 186.9 ms | 310.9 ms | **1.66×** | 1 gray level | 0.0000 |
| `--threads 8` (torch's default here is 16) | 297.9 ms | 370.2 ms | **1.24×** | 1 gray level | 0.0000 |
| automatic fallback, `torch.compile(backend=aot_eager)` | 0.461 s/batch | 0.470 s/batch | ~1.02× (CPU probe) | 0 (bit-identical) | 0.0000 |

- Inductor/threads machine: AMD Ryzen 9 5950X (Zen 3, no AVX-512, no AMX), torch 2.15.0+cpu with oneDNN, 40 MIT1003 stimuli. Every lever is measured against a baseline taken in the **same process, interleaved per image**, and the three control runs (baseline against itself) come out at 0.990×, 0.990× and 0.999×: milliseconds are therefore only comparable within a row, and a lever under ~1.01× is inside the noise band and is not claimed as a speedup. The protocol and the raw JSON are in the saliency-bench `benchmark/probe/` checkout, `RESULTS.md`.
- `torch.jit.trace` + `freeze` measured 1.07× (324.0 ms vs 348.0 ms, bit-identical) under torch 2.15, but torch 2.16 removed both APIs (`hasattr(torch.jit, "trace")` is False); `predict.py` now gates that candidate on the API and uses `aot_eager` as the compiler-free fallback. On the torch 2.16 CPU probe, `aot_eager` was bit-identical to eager (0.461 s vs 0.470 s on the second call, 3.01 s first call for compilation at 240×320, batch 1).
- `--compile` builds its kernels on the first image. Measured at the command line, one image costs **1.41 s** eager, **10.21 s** with a cold inductor cache and **3.61 s** with a warm one. On a folder it is the per-image cost that counts, and a 1003-stimulus run of the same pipeline in one process took **365 s eager against 178 s compiled (2.05×)**; the interleaved 40-image protocol gives a more conservative 1.66×, always against a baseline taken beside it (both agree on the compiled side, 187 ms vs 178 ms per image). At those rates (186 ms saved per image) the break-even is ~12 images on a warm cache and ~47 on a cold build, so leave it off for one image, on for a folder, and point `TORCHINDUCTOR_CACHE_DIR` somewhere persistent if you run it repeatedly.
- 8 intra-op threads beat 16 for this model (298 ms vs 370 ms per image) and they still do with `--compile` on, but only by 1.04× (174 ms vs 181 ms, 200 stimuli, measured twice); 32 loses everywhere (0.63×). TranSalNet, the sibling repository, is the other way round: 16 is right there. With `--threads` absent, torch's own default is left untouched.
- `channels_last` (0.98×), bf16 (111× slower without AVX512-BF16), int8 static (cannot be built: `_maxpool_same` calls `torch.finfo` on an fx Proxy) and dynamic (1.00×, a no-op here), and IPEX (no wheel for this torch, AVX-512/AMX only) were measured too and are not shipped; `RESULTS.md` carries the number that rejected each.
- The `_area_weights` interpolation matrices are memoised inside `predict.py`, keyed on `(in_size, out_size, dtype)`: built once per process instead of once per image (4.6 ms per image saved, output bit-identical).

On NixOS, inductor needs a wrapped C++ compiler and the `openssl` CLI (it hashes its precompiled headers with it):

```
nix shell nixpkgs#gcc nixpkgs#openssl -c uv run predict.py INPUT_IMAGE OUTPUT_IMAGE --compile inductor
```

Without them, `--compile inductor` prints what failed and why and the NixOS command, then falls back to `torch.compile(backend="aot_eager")` (compiler-free, bit-identical to eager), then to `torch.jit.trace` + `freeze` only when that API exists (torch < 2.16), then to eager fp32 instead of failing.

## Fine-tune on UEyes (3 s window)

UEyes (CHI 2023, CC BY 4.0) comes as a single 12.9 GB archive from Zenodo record 8010312, md5
`c2d53e6af0a47e1f459416d6839ec2c1`:

```
mkdir -p ~/.local/share/saliency-ueyes
curl -L --retry 5 -C - -o ~/.local/share/saliency-ueyes/UEyes_dataset.zip \
  https://zenodo.org/api/records/8010312/files/UEyes_dataset.zip/content
uv run fetch_ueyes.py verify
uv run fetch_ueyes.py unpack
uv run fetch_ueyes.py summary
```

`data_ui.py` reuses `predict.py`'s resize+pad (`240x320`, pad 126 for stimuli, 0 for maps); the
target is `heatmaps_3s` and NSS uses the binary `fixmaps_3s`. Evaluation uses the metric
definitions of the sibling `benchmark/metrics.py`, replicated in `metrics_ui.py` so this repository
stays self-contained and pinned by `tests/test_metrics_ui.py`. The published foveacast numbers use
the model-grid convention (ground truth resized to 240x320) as the adopted headline, with the native
convention as a second column; `eval_ui.py` reports both and derives the val split seed/val_fraction
from the checkpoint metadata (failing loudly on non-finite per-image metrics):

```
uv run eval_ui.py --weights weights/msinet_salicon_cpu.pth --split test --convention both
uv run train_ui.py --weights weights/msinet_salicon_cpu.pth --device cuda --out-dir results/ueyes-3s
```

Two-GPU data-parallel training uses the same global batch (8 => 4 samples per rank; the train split is
sharded by `DistributedSampler`, validation stays the full 188-image val set on rank 0, and rank 0 owns
checkpoints, `history.json` and logging). On this host RCCL P2P between the two RX 7900 XT (separate PCIe
roots) hung the GPUs; `train_ui.py` therefore sets `NCCL_P2P_DISABLE=1` by default for the nccl backend
(override via env if desired), see `research/ui-finetune-phase2.md`:

```
uv run torchrun --standalone --nproc_per_node=2 train_ui.py \
  --weights weights/msinet_salicon_cpu.pth --device cuda --batch-size 8 --out-dir results/ueyes-3s
```

`train_ui.py` writes checkpoints and `history.json` atomically, records the baseline val CC before epoch 1
and only overwrites `best.pth` on an improvement over it (`best_epoch=0` means the baseline stayed best),
logs `lr` (used for that epoch) and `lr_next`, and names the validation loss `val_kld_loss`
(`losses_torch.kld_loss`, eps 1e-7) to distinguish it from the acceptance-gate KLD (`metrics_ui.kld`,
eps 1e-9). Resume from a `last.pth` (optimizer, scheduler, epoch, RNG state restored):

```
uv run train_ui.py --weights weights/msinet_salicon_cpu.pth --device cuda \
  --out-dir results/ueyes-3s --resume results/ueyes-3s/last.pth
```

Smoke runs: single GPU `uv run train_ui.py --epochs 2 --batch-size 4 --limit-train 100 --limit-val 25`;
two GPUs `uv run torchrun --standalone --nproc_per_node=2 train_ui.py --device cuda --epochs 2 --batch-size 8 --limit-train 100 --limit-val 25`.

## Hub Version

[![](https://img.shields.io/badge/tensorflow-v2.15.0-orange.svg?style=flat-square)](https://www.tensorflow.org/)

A version of the model trained on SALICON was converted to **TensorFlow v2.15.0** and made available on [Kaggle Hub](https://www.kaggle.com/models/alexanderkroner/msi-net) and [HuggingFace Hub](https://huggingface.co/alexanderkroner/MSI-Net). To load the model from one of the platforms, run the following code snippet:

<details>
  <summary>Kaggle Hub</summary>
  
  ```python
  from tensorflow_hub import load

  model = load("https://www.kaggle.com/models/alexanderkroner/msi-net/tensorFlow2/salicon/1").signatures["serving_default"]
  ```

</details>

<details>
  <summary>HuggingFace Hub</summary>
  
  ```python
  from huggingface_hub import from_pretrained_keras

  model = from_pretrained_keras("alexanderkroner/MSI-Net")
  ```

</details>

For more information on the example usage of the loaded model for predicting saliency from an image, please refer to the guides on [Kaggle](https://www.kaggle.com/models/alexanderkroner/msi-net/tensorFlow2/salicon/1#example-use) and [HuggingFace](https://huggingface.co/alexanderkroner/MSI-Net#example-use). A code notebook for the former can be found [here](https://www.kaggle.com/code/alexanderkroner/visual-saliency-prediction).

## Demo

<img src="./figures/webcam.gif" width="750"/>

A demonstration of saliency prediction in the browser is available [here](https://storage.googleapis.com/msi-net/demo/index.html). It computes saliency maps based on the input from a webcam via **TensorFlow.js**. Since the library uses the machine's hardware, model performance is dependent on your local configuration. The buttons allow you to select the quality, ranging from *very low* for a version trained on low image resolution with high inference speed, to *very high* for a version trained on high image resolution with slow inference speed.

<img src="./figures/huggingface.jpg" width="750"/>

Another demonstration to predict where humans fixate on an image can be found on [HuggingFace Spaces](https://huggingface.co/spaces/alexanderkroner/saliency). Upload an image file, take a snapshot from your webcam, or paste an image from the clipboard to compute the saliency map and download the results.

## Reference

If you use this code or model in your research, please cite the following paper:

```
@article{kroner2020contextual,
  title={Contextual encoder-decoder network for visual saliency prediction},
  author={Kroner, Alexander and Senden, Mario and Driessens, Kurt and Goebel, Rainer},
  url={http://www.sciencedirect.com/science/article/pii/S0893608020301660},
  doi={https://doi.org/10.1016/j.neunet.2020.05.004},
  journal={Neural Networks},
  publisher={Elsevier},
  year={2020},
  volume={129},
  pages={261--270},
  issn={0893-6080}
}
```

## Contact

For questions, bug reports, and suggestions about this work, please create an [issue](https://github.com/alexanderkroner/saliency/issues) in this repository.

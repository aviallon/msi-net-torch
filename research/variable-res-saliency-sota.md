# Variable resolution / aspect ratio in human-saliency models — SOTA notes

Method: every factual claim carries the URL of a page fetched with `fetch_urls` in this session. Anything not confirmed by a fetched page is marked **NON VÉRIFIÉ — à confirmer**. URLs are grouped per `fetch_urls` call at the end.

---

## 1. Input geometry of the main saliency models

| Model | Fixed input box (paper/code) | Aspect-ratio handling | Source (fetched) |
|---|---|---|---|
| MIT/Tübingen benchmark (submission rule) | maps must be exactly stimulus size | benchmark no longer rescales; submitter chooses the resize operator | https://saliency.tuebingen.ai/evaluation.html |
| DeepGaze I / II / IIE / III (official repo) | trained on MIT1003, 35 px per degree visual angle, "image size of mostly 1024 pixel in the longer side"; DeepGaze I retrained on MIT1003 images "of size 1024x768" | "Depending how your images have been presented, you might have to downscale or upscale them before passing them to the DeepGaze models" | https://github.com/matthias-k/DeepGaze |
| DeepGaze IIE (paper) | "images of various dimensions which we resized to either 1024×786 or 768×1024"; downsampled by 1.5 (SALICON) and 2.0 (MIT1003/MIT300) | resize-to-box (no pad/crop described) | https://ar5iv.labs.arxiv.org/html/2105.12441 |
| DeepGaze MSDB (ICCV 2025) | "processes images at multiple scales"; needs `pixel_per_dva` of the display setup (MIT1003 = 35) | multi-scale + learned dataset-specific parameters (13 scalars) | https://github.com/matthias-k/DeepGaze |
| MSI-Net (repo) | per-dataset boxes in `config.py`: salicon (240,320), mit1003 (360,360), cat2000 (216,384), dutomron (360,360), pascals (360,360), osie (240,320), fiwi (216,384); "They must be divisible by 8 due to the model's downsampling operations"; "all pretrained models for download were trained on these image dimensions" | "It will then resize the input images to the dimensions specified in the configurations file. Note that this might lead to excessive image padding depending on the selected dataset" -> resize + padding to a fixed box | https://github.com/alexanderkroner/saliency , https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py |
| MSI-Net (paper) | "our network does not include any fully-connected layers"; striding removed in last two poolings -> representations at 1/8 of input; ASPP-like module | fully convolutional encoder-decoder; output "of the same image resolution as the input" | https://arxiv.org/html/1902.06634v4 |
| TranSalNet (repo) | "The spatial size of inputs should be 384×288 (width×height)" | single fixed box only; no other geometry documented | https://github.com/LJOVO/TranSalNet |
| TranSalNet-Res (code) | learned position embeddings of fixed lengths: `spatial_size=9*12` (108), `18*24` (432), `36*48` (1728); `x = x.flatten(2)...; embeddings = x + self.position_embeddings` | any other H×W breaks the add (shape mismatch) — *our reading of the code*; 288×384 gives feature maps 9×12, 18×24, 36×48 | https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py |
| UNISAL | no input geometry stated in the repo README | resize rule **NON VÉRIFIÉ — à confirmer** (`unisal/config.py` returned 404) | https://github.com/rdroste/unisal , https://raw.githubusercontent.com/rdroste/unisal/master/unisal/config.py |
| UniAR (Google, 2024) | unified multimodal transformer across natural images, webpages, graphic designs; predicts heatmaps/scanpaths/ratings | "upsampling so that the output will match the resolution of the input image" seen in search snippet only -> **NON VÉRIFIÉ** (not in the fetched prefix) | https://arxiv.org/html/2312.10175v3 |
| DeepGaze3.5-VL (ECCV 2026, scanpath) | no pixel box: "Coordinates are integers on a 0–99 grid (the image is treated as 100×100)" | aspect-ratio-agnostic coordinate grid; per-image centre-bias prior file | https://github.com/Susmit-A/DeepGaze3.5-VL |
| OpenVAM (2026) | VLM-based; outputs dense map + what/why text | input box **NON VÉRIFIÉ** | https://arxiv.org/abs/2609.31364 (search result only, not fetched) |

Not retrieved, therefore not stated here: SAM/EML-Net/SUM/OpenVAM per-model input boxes -> **NON VÉRIFIÉ — à confirmer**.

---

## 2. DeepGaze IIE / III: resolution, mixture of Gaussians, spatial bias

- DeepGaze IIE readout: 1×1 convolutions on frozen ImageNet backbones, then "a blur and a center bias prior are applied before a softmax"; "The readout network, along with the blur size and the centerbias weight are the only parts of the pipeline that undergo training." (https://ar5iv.labs.arxiv.org/html/2105.12441)
- DeepGaze IIE code: 4 backbones (ShapeNetC, EfficientNetB5, DenseNet201, ResNext50) × `components=3*10`; `downsample=2, readout_factor=16, saliency_map_factor=2` (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/deepgaze2e.py)
- DeepGaze III code: **10-component mixture** (`DeepGazeIIIMixture`), each component = saliency network + scanpath network + fixation-selection network, combined by `predictions.logsumexp(dim=1)`; `Finalizer(sigma=8.0, learn_sigma=True, saliency_map_factor=4)`; `downsample=2`, `readout_factor=4`, `included_fixations=[-1,-2,-3,-4]`; backbone RGBDenseNet201 (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/deepgaze3.py)
- Bias mechanism (code, authoritative): `Finalizer` docstring lists "resizing to the stimulus size, smoothing ... weighted addition of the center bias, normalization"; `out = out + self.center_bias_weight * downscaled_centerbias` with `center_bias_weight` a trained parameter, then `out - out.logsumexp(...)` (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/modules.py)
- Scanpath-history / inhibition-type mechanism (code): for each of 4 included fixations, channels are `XS - x_hist`, `YS - y_hist` and `distances = sqrt(XS**2+YS**2)` — i.e. relative offsets + distance to each previous fixation, in **native pixel coordinates of the image**, then `F.interpolate`-d to readout shape (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/modules.py). "Inhibition of return" as a named mechanism is **NON VÉRIFIÉ** (paper body not retrieved; PMC/PMC9055565 blocked both static and JS fetch).
- Arbitrary resolution in code: `readout_shape = [ceil(orig_shape[2]/downsample/readout_factor), ceil(orig_shape[3]/downsample/readout_factor)]` and input is only `F.interpolate(x, scale_factor=1/downsample)` — geometry derives from input H×W, so the network runs at any size; the **centre-bias array must be passed at stimulus size** and is interpolated with `scale_factor=1/saliency_map_factor`, and the output log-density is defined at that size (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/modules.py)
- Centre bias at deploy time = MIT1003 1024×1024 log-density template rescaled by `scipy.ndimage.zoom(..., order=0, mode='nearest')` to the image size and renormalised with `logsumexp` (https://github.com/matthias-k/DeepGaze)
- DeepGaze MSDB (2025): "dataset-agnostic encoder-decoder structure with fewer than 20 dataset-specific parameters" governing "multi-scale structure, center bias, and fixation spread"; "complex multi-scale effects that combine both absolute and relative sizes" (https://openaccess.thecvf.com/content/ICCV2025/html/Kummerer_Modeling_Saliency_Dataset_Bias_ICCV_2025_paper.html)
- "DeepGaze III evaluated on MIT1003 at 360×360" -> **NON VÉRIFIÉ**. What is verified: 360×360 is **MSI-Net's** MIT1003 training box (https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py), while DeepGaze IIE states 1024×786 / 768×1024 (https://ar5iv.labs.arxiv.org/html/2105.12441) and the DeepGaze repo states "mostly 1024 pixel in the longer side" (https://github.com/matthias-k/DeepGaze).

---

## 3. Resolution / aspect ratio studies, multi-scale, UI domains

- Judd et al. (via Yohanandan et al.): fixations on low-res colour images (76×64 px) predict fixations on high-res colour images (610×512 px) well, "AUC-Judd > 0.85" (https://arxiv.org/html/1712.02048v3)
- "Deep artificial neural networks are not inherently scale-invariant. Therefore, multi-resolution models are often used to capture saliency at different scales"; Advani et al. three-level fovea 960×960 / 640×640 / 480×480; Shen et al. multi-scale acuity stacks (https://arxiv.org/html/1712.02048v3)
- Saliency preserved in low-resolution greyscale: images downsampled so height = 64 px, width proportional -> aspect-preserving downscale (https://arxiv.org/html/1712.02048v3)
- DeepGaze MSDB is the 2025 instance of a resolution-aware design: multi-scale structure **plus** `pixel_per_dva` (absolute pixel scale) plus relative sizes (https://openaccess.thecvf.com/content/ICCV2025/html/Kummerer_Modeling_Saliency_Dataset_Bias_ICCV_2025_paper.html , https://github.com/matthias-k/DeepGaze)
- Scanpath SOTA 2026 normalises geometry away instead of resampling: DeepGaze3.5-VL emits coordinates on a 0–99 grid, "the image is treated as 100×100" (https://github.com/Susmit-A/DeepGaze3.5-VL)
- UEyes (CHI 2023): 1,980 UI screenshots over webpage / desktop UI / mobile UI / poster (495 each); shown on a 24-inch 1920×1200 px monitor, "same visual angle for all UI types"; "Fixations beyond image boundaries (6.8% of the fixations) were not considered" (https://arxiv.org/html/2402.05202v1)
- UEyes repo + UMSI++ README document dataset layout, losses (MSE then KL+CC+SIM+NSS), and how to run; **no resize/pad rule for the variable-aspect screenshots is documented there** -> handling **NON VÉRIFIÉ — à confirmer** (https://github.com/YueJiang-nj/UEyes-CHI2023 , https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/README.md , https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/saliency_models/UMSI%2B%2B/README.md)
- FiWI (Shen & Zhao, ECCV 2014): 149 webpages, 11 subjects, multi-scale feature maps + face maps + positional bias (https://www-users.cse.umn.edu/~qzhao/webpage_saliency.html) — webpage input geometry not stated on that page -> **NON VÉRIFIÉ**
- Imp1k (Fosco et al. 2020) is cited as a source of posters/page images (https://arxiv.org/html/2402.05202v1); its own resolution convention not fetched -> **NON VÉRIFIÉ**

---

## 4. Evaluation practice when trains-box ≠ test-size

- MIT/Tübingen: "So far, the MIT Saliency Benchmark accepted saliency maps of arbitrary sizes and rescaled them to the size of the input images. However, the rescaling operation has a lot of parameters that can be chosen (nearest neighbour upsampling, cubic, etc.) and that might affect the metric performance especially of metrics that are very sensitive in some scale regions (e.g. KLDiv). ... Therefore, new submissions have to have saliency maps of the same size as the evaluated images" (https://saliency.tuebingen.ai/evaluation.html)
- Same page: ground-truth smoothing is a Gaussian of 35 px with nearest padding; duplicate fixations previously dropped are now all counted; probabilistic models are scored with the metric-optimal map derived from their density (Kümmerer et al. ECCV 2018 rule)
- Bylinskii et al. 2016: in the MIT300 setup "one degree of visual angle is approximately 35 pixels"; fixations are blurred with sigma = one degree of visual angle; metrics differ in FP/FN sensitivity, blur behaviour, centre-bias behaviour (https://ar5iv.labs.arxiv.org/html/1604.03605)
- DeepGaze IIE: "the true saliency of an image is liable to shift when transformations are applied on it, severely limiting potential augmentations" (https://ar5iv.labs.arxiv.org/html/2105.12441)
- What to watch when changing the input box of a pretrained model (sources as above): (a) pixel-per-degree mismatch — repository explicitly says downscale/upscale to the 35 px/dva MIT1003 regime (https://github.com/matthias-k/DeepGaze); (b) centre bias must be rescaled to the new size and the density renormalised over pixels, since `logsumexp` normalisation mass changes with the box (https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/modules.py); (c) padding pixels enter convolutions and dilation/ASPP receptive fields (https://github.com/alexanderkroner/saliency); (d) output must be at stimulus size or the metric silently averages an interpolated map (https://saliency.tuebingen.ai/evaluation.html); (e) MSI-Net repo saves predictions "with the original image dimensions" (https://github.com/alexanderkroner/saliency).

---

## 5. Options ranked for our two models (precedent vs our inference)

| Option | MSI-Net (VGG16 f.c., 1/8 stride, ASPP, boxes 240×320 / 360×360 / 216×384) | TranSalNet-Res (fixed pos-emb 9×12, 18×24, 36×48; box 384×288) | Published saliency precedent |
|---|---|---|---|
| No-retrain: letterbox/resize to the trained box + rescale output | **Supported by official code**: repo resizes to configured dims and keeps original output size | Officially mandated ("spatial size of inputs should be 384×288") | yes — both repos (https://github.com/alexanderkroner/saliency , https://github.com/LJOVO/TranSalNet) |
| No-retrain: multi-scale ensemble / tiling at native resolution | Compatible in principle (fully conv, no FC layers); tiling+cropping of large screens is **our inference, no saliency precedent fetched** | works only inside the 384×288 box per tile; **our inference** | multi-scale yes (DeepGaze MSDB, Yohanandan multi-resolution); tiling **NON VÉRIFIÉ** |
| Fine-tune at aspect buckets | precedent in the repo itself: separate per-dataset checkpoints for 16:9 (216×384), 4:3 (240×320), square (360×360) | same idea, but any new box requires new position embeddings for 3 lengths | yes — MSI-Net per-dataset boxes (https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py) |
| Fine-tune with position-embedding interpolation | n/a (no learned pos-emb) | **our inference**; not found in a saliency paper in this session -> NON VÉRIFIÉ as precedent | none found |
| Re-architecture: RoPE / relative bias / conv-only | no change needed architecturally (paper: no FC layers, 1/8 stride) | replace absolute pos-emb with relative/2D-interpolated scheme -> **our inference**, no saliency precedent fetched | relative schemes: none fetched; scale-aware precedent is DeepGaze MSDB + px/dva (https://openaccess.thecvf.com/content/ICCV2025/html/Kummerer_Modeling_Saliency_Dataset_Bias_ICCV_2025_paper.html) |

---

## 6. URLs per `fetch_urls` call

- Call 1: https://saliency.tuebingen.ai/evaluation.html , https://github.com/matthias-k/DeepGaze , https://github.com/LJOVO/TranSalNet , https://github.com/rdroste/unisal
- Call 2 (all failed): https://arxiv.org/abs/1904.09525 , https://arxiv.org/abs/2002.02479 , https://arxiv.org/abs/1705.04443 , https://arxiv.org/abs/2211.11184
- Call 3: https://github.com/alexanderkroner/saliency , https://ar5iv.labs.arxiv.org/html/2105.12441 , https://ar5iv.labs.arxiv.org/html/2003.05477 , https://ar5iv.labs.arxiv.org/html/1705.04443 (wrong paper, discarded)
- Call 4: https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py , https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py , https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/deepgaze3.py , https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/deepgaze2e.py
- Call 5: https://raw.githubusercontent.com/matthias-k/DeepGaze/main/deepgaze_pytorch/modules.py , https://raw.githubusercontent.com/rdroste/unisal/master/unisal/config.py (404) , https://openaccess.thecvf.com/content/ICCV2025/html/Kummerer_Modeling_Saliency_Dataset_Bias_ICCV_2025_paper.html , https://ar5iv.labs.arxiv.org/html/1604.03605
- Call 6: https://arxiv.org/html/1902.06634v4 , https://arxiv.org/html/2402.05202v1 , https://arxiv.org/html/1712.02048v3 , https://arxiv.org/html/2312.10175v3
- Call 7: https://github.com/YueJiang-nj/UEyes-CHI2023/tree/main/saliency_models , https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/saliency_models/UMSI%2B%2B/README.md , https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/README.md
- Call 8: https://pmc.ncbi.nlm.nih.gov/articles/PMC9055565/ (failed, twice) , https://github.com/Susmit-A/DeepGaze3.5-VL
- Other fetched/irrelevant: https://jov.arvojournals.org/article.aspx?articleid=2778870 (wrong JOV article, discarded) , https://github.com/YueJiang-nj/UEyes-CHI2023/tree/main/saliency_models/UMSI%2B%2B/src , https://www-users.cse.umn.edu/~qzhao/webpage_saliency.html

## 7. Open gaps

- DeepGaze III paper body (mixture/inhibition-of-return wording, MIT300 evaluation resolution): **NON VÉRIFIÉ** — PMC blocked; only the repo/code statements are used here.
- SAM, EML-Net, SUM, OpenVAM input boxes: **NON VÉRIFIÉ**.
- UMSI++/UEyes resize logic for 1920×1200 and tall mobile screenshots: **NON VÉRIFIÉ** (not in READMEs; notebook not fetched).
- UNISAL input size: **NON VÉRIFIÉ**.

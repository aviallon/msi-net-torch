# Variable resolution / arbitrary aspect-ratio dense prediction architectures — SOTA notes

Scope: how dense-prediction models are made H×W- and aspect-ratio-flexible; what applies to MSI-Net (fully convolutional VGG16 + ASPP + decoder) and TranSalNet (ResNet + transformer encoder with learned position embeddings + decoder).

Method note: every factual claim below carries the URL of a page fetched with `fetch_urls` in this session. Items not confirmed by a fetched page are labelled **NON VÉRIFIÉ — à confirmer**.

---

## 0. Baseline facts about the two target models (primary code/paper, fetched)

### MSI-Net
- Official TensorFlow implementation of MSI-Net (multi-scale information network), encoder–decoder based on a CNN pretrained on ImageNet; the paper's ASPP-like module uses "multiple convolutional layers at different dilation rates to capture multi-scale features in parallel" and combines representations "with global scene information" — https://github.com/alexanderkroner/saliency
- Testing resizes the input images to the dimensions in `config.py`; the README explicitly warns "this might lead to excessive image padding depending on the selected dataset" — https://github.com/alexanderkroner/saliency
- `config.py`: predefined sizes per dataset, e.g. SALICON (240,320), MIT1003 (360,360), CAT2000 (216,384), OSIE (240,320), FIWI (216,384). Comment: "They must be divisible by 8 due to the model's downsampling operations. Furthermore, all pretrained models for download were trained on these image dimensions." — https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py
- `model.py`: encoder is VGG16 conv trunk with all dense layers discarded; "the last 3 layers are dilated at a rate of 2 to account for the omitted downsampling"; encoder concatenates activations of 3 layers (`layer10`, `layer14`, `layer18`). All encoder convs use `padding="same"` — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py
- `model.py` ASPP: parallel branches 1×1; 3×3 dilation 4; 3×3 dilation 8; 3×3 dilation 12; plus a 5th branch `branch5 = tf.reduce_mean(features, axis=self._dims_axis, keepdims=True)` (global-average over H,W), 1×1 conv, then `self._upsample(branch5, shape, 1)` back to the feature shape, then concatenation of all 5 branches — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py
- Consequence (from the fetched code): the conv/ASPP/decoder path is resolution-agnostic (same padding + dilated convs), but (a) global spatial average couples the whole map into one vector, and (b) pooling/downsampling imposes the "divisible by 8" constraint quoted above.

### TranSalNet
- Two variants: CNN backbone ResNet-50 (TranSalNet_Res) or DenseNet-161 (TranSalNet_Dense), pretrained on SALICON; README: "Please note: The spatial size of inputs should be 384×288 (width×height)." — https://github.com/LJOVO/TranSalNet
- Paper: integrates transformer components into a CNN architecture for long-range context — https://ar5iv.labs.arxiv.org/html/2110.03593
- `TranSalNet_Res.py` (fetched): each transformer level does 1×1 conv patch embedding (`nn.Conv2d(..., kernel_size=1, stride=1)`), flattens to tokens, then `embeddings = x + self.position_embeddings` where `self.position_embeddings = nn.Parameter(torch.zeros(1, spatial_size, cfg['hidden_size']))`. Hard-coded `spatial_size` values: `TransEncoder1(in_channels=2048, spatial_size=9*12)`, `TransEncoder2(..., spatial_size=18*24)`, `TransEncoder3(..., spatial_size=36*48)` — exactly the feature grids of a 384×288 input (12×9, 24×18, 48×36). There is no interpolation/resize of the embedding and no runtime check that `a*b == spatial_size`, so any other H×W (or the swapped 288×384) mismatches the token length — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py
- Decoder in the same file uses `nn.BatchNorm2d(..., track_running_stats=True)` at 6 stages and `nn.Upsample(scale_factor=2, mode='nearest')` — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py

---

## 1. Transformers with fixed positional embeddings: what breaks, and known fixes

### 1.1 What breaks
- Learned absolute position embeddings are bounded by the trained length/grid: "the upper bound L limited the method's ability to extrapolate to sequences longer than L without using interpolation techniques" — https://iclr-blogposts.github.io/2025/blog/positional-embedding/
- The standard workaround is interpolating (resizing) position embeddings (and patch-embedding kernels) when the patch grid/resolution changes; FlexiViT: "In order to change the patch size, we simply resize the patch embedding weights ω and the position embeddings π with bilinear interpolation … For the position embeddings, this resize approach was already proposed in the original ViT paper to fine-tune at higher resolution." — https://arxiv.org/html/2212.08013v2
- VisionLLaMA: "DeiT adopts bicubic interpolations when trained on different resolutions. CPVT uses convolution-based position encoding" — https://arxiv.org/html/2403.00522v2
- Interpolation alone leaves a resolution gap: ResFormer abstract: "ViTs … suffer from vulnerable resolution scalability, i.e., the performance drops drastically when presented with input resolutions that are unseen during training" — https://openaccess.thecvf.com/content/CVPR2023/html/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.html
- **Interaction bug (absolute PE + window attention)**: "interpolating position embeddings while using window attention is wrong"; both Hiera and ViTDet suffer. For ViTDet: it pretrains with global attention and adds windows for fine-tuning, so "after interpolating, each window only has a piece of the full position embedding". Fix: absolute window-aware position embedding ("absolute win") = tiled window embedding + interpolated global embedding; yields HieraDet 61.7 box mAP on COCO with ImageNet-1k-only pretraining, and lets ViTDet remove almost all relative position embeddings (up to 43% speed-up while increasing mAP) — https://arxiv.org/html/2311.05613v1
- ViTDet itself (fetched): plain ViT, "simple feature pyramid from a single-scale feature map (without the common FPN design)", non-overlapping window attention + a few cross-window blocks, "adaptations … made only during fine-tuning and do not alter pre-training", MAE pretraining, up to 61.3 APbox on COCO — https://arxiv.org/html/2203.16527v2
- NaViT / Pix2Struct: a learned 2D absolute table of size [maxLen, maxLen] indexed by (x,y) "enables variable aspect ratios, with resolutions of up to R = P·maxLen. However, every combination of (x,y) coordinates must be seen during training." — https://arxiv.org/html/2307.06304v1
- **Caveat — non-square inputs**: a flattened learned table trained on one grid does not encode a different aspect ratio at all (TranSalNet's `spatial_size = 9*12` etc. is a flat length, so 12×9 vs 9×12 cannot even be distinguished without code carrying (h,w)); this is visible directly in the TranSalNet code above (https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py). General "aspect ratio changes need per-axis/factorized embeddings" statement is supported by NaViT's factorized formulation (https://arxiv.org/html/2307.06304v1).

### 1.2 Fix A — interpolation of learned/sinusoidal embeddings (+ fine-tuning or multi-res training)
- ViT recipe: resize pos embeddings at higher resolution during fine-tuning — https://arxiv.org/html/2212.08013v2
- ResFormer: multi-resolution training on replicated images of several resolutions with a scale-consistency loss, plus a "global-local positional embedding strategy that changes smoothly conditioned on input sizes"; ResFormer-B-MR reaches 75.86% (res 96) and 81.72% (res 640), i.e. "48% and 7.49% better than DeiT-B"; extends to semantic segmentation, object detection, video — https://openaccess.thecvf.com/content/CVPR2023/html/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.html
- NaViT: trains on native resolutions/aspect ratios with sequence packing; most images are non-square (ImageNet 85.9% non-square, LVIS 92.2%, WebLI 57.3%); resizing and padding both called flawed/inefficient — https://arxiv.org/html/2307.06304v1
- SPAR: swap/adapt via distillation training: "the student is exposed to diverse resolutions and aspect ratios" during training; unfreezing only a small subset of layers suffices — https://arxiv.org/html/2604.02252v1
- Note: interpolation quality is not free; see the "window attention" interaction bug above and the ResFormer/SPAR degradation statements — https://arxiv.org/html/2311.05613v1 , https://arxiv.org/html/2604.02252v1

### 1.3 Fix B — relative position bias / continuous bias (Swin family)
- Swin relative position bias adds a bias matrix B to attention logits; for window size M the parameterized bias matrix is (2M−1)×(2M−1), and when transferring across window sizes "the learnt relative position bias matrix in pre-training is used to initialize the bias matrix of a different size in fine-tuning by bi-cubic interpolation" — https://arxiv.org/html/2111.09883v2 (section 3.1; from the fetched Swin V2 HTML; note the same page's intro says bi-cubic interpolation of position bias maps is "somewhat ad-hoc and the result is usually sub-optimal")
- Swin V2's Log-CPB: "generates bias values for arbitrary coordinate ranges by applying a small meta network on the log-spaced coordinate inputs"; "a pre-trained model will be able to freely transfer across window sizes by sharing weights of the meta network"; coordinate log-spacing keeps extrapolation ratio low; Swin V2 trains at up to 1536×1536 — https://arxiv.org/html/2111.09883v2
- VisionLLaMA also notes window-based ViTs (Swin) are the natural case for additive relative position encodings — https://arxiv.org/html/2403.00522v2

### 1.4 Fix C — RoPE (and 2D RoPE)
- Original ALiBi paper remarks: rotary position method improves over sinusoidal for extrapolation but "still does not achieve satisfying results" in 1D language extrapolation — https://arxiv.org/html/2108.12409v2
- **1D RoPE is not enough for images**: VisionLLaMA's pyramid Twins-SVT-S with 1D RoPE gets 81.5% top-1 at 224×224 but "the performance severely degrades to zero when evaluated on 448×448" — https://arxiv.org/html/2403.00522v2
- VisionLLaMA 2D RoPE: splits embedding dims across the two axes with shared frequencies so that R^T_{i1,j1} R_{i2,j2} = R_{i1−i2, j1−j2}; plus **AS2DRoPE** auto-scaled interpolation from an anchor training resolution B: R'_{i,j} x_{i,j} = R_{i·B/H, j·B/H}, "does not introduce an extra cost"; plain VisionLLaMA adds no positional encoding at the input because RoPE lives inside the attention blocks — https://arxiv.org/html/2403.00522v2
- EVA-02 (TrV block): SwiGLU + sub-LN + **2D RoPE** + xavier init; Table 2 base ViT after 300-epoch MIM on IN-1K: abs. PE 85.2 vs 2D RoPE 85.6 top-1 (and standard relative PE or post-LN+RoPE diverged/unstable) — https://arxiv.org/html/2303.11331v2
- RoPE-ViT (Heo et al. 2024): comprehensive study of RoPE for ViTs; two variants axial 2D RoPE vs **RoPE-Mixed** (learnable frequencies covering both axes, handles diagonals); claim: "RoPE demonstrates impressive extrapolation performance, i.e., maintaining precision while increasing image resolution at inference", giving gains on ImageNet-1k multi-resolution classification, COCO detection, ADE20k segmentation; applied to both ViT and Swin — https://arxiv.org/html/2403.13298v2
- DINOv3: "the DINOv3 variants leverage rotary position embeddings"; "DINOv3 models can operate on a broader range of resolutions thanks to rotary position embeddings. The image processor still defaults to square crops but custom sizes can be supplied" — https://huggingface.co/docs/transformers/en/model_doc/eomt_dinov3
- DINOv2 positional-embedding recipe / resolution behavior: the fetched Transformers DINOv2 page only describes it as a ViT feature extractor with 14×14 patches and default 224×224 processor output — **NON VÉRIFIÉ — à confirmer** (no DINOv2-specific recipe was retrieved from a fetched primary source in this session) — https://huggingface.co/docs/transformers/en/model_doc/dinov2
- Caveat (RoPE long extrapolation): "RoPE's extrapolation performance on sequence lengths much longer than those seen during training is somewhat limited" — https://iclr-blogposts.github.io/2025/blog/positional-embedding/

### 1.5 Fix D — no positional encoding at all / conditional and factorized encodings
- **SegFormer**: encoder "does not need positional encoding, thereby avoiding the interpolation of positional codes which leads to decreased performance when the testing resolution differs from training" and "can easily adapt to arbitrary test resolutions without impacting the performance"; uses MiT hierarchical encoder (stages 1/4, 1/8, 1/16, 1/32), overlapping patch merging (K=7,S=4,P=3 then K=3,S=2,P=1), Mix-FFN with 3×3 conv in the FFN, and an All-MLP decoder; 4×4 patches — https://arxiv.org/html/2105.15203v2
- NaViT **factorized & fractional positional embeddings**: decomposes positional embeddings into separate per-axis components to "support variable aspect ratios and readily extrapolate to unseen resolutions" — https://arxiv.org/html/2307.06304v1
- CPVT conditional position encoding (conv-based, input-dependent) is cited as generalizing to arbitrary input resolutions — https://arxiv.org/html/2403.00522v2

### 1.6 ALiBi in vision
- ALiBi mechanism (fetched, language domain): "does not add positional embeddings to word embeddings; instead, it biases query-key attention scores with a penalty that is proportional to their distance"; trained on length 1024, extrapolates to 2048 matching a sinusoidal model trained on 2048; "performance peaks at around two times the number of tokens that the model was trained on, ALiBi maintains strong performance even on sequences of length 10,000" — https://arxiv.org/html/2108.12409v2
- A 2D ALiBi vision architecture/result: **NON VÉRIFIÉ — à confirmer** (the ICLR 2025 blogpost announces an ALiBi-vs-RoPE comparison in ViTs, but its experimental section fell outside the fetched text; no vision-ALiBi numbers were verified here) — https://iclr-blogposts.github.io/2025/blog/positional-embedding/

---

## 2. Convolutional / hybrid architectures: native H×W flexibility and residual failure points

### 2.1 What is natively flexible
- FCN: "fully convolutional" networks "that take input of arbitrary size and produce correspondingly-sized output with efficient inference and learning"; VGG/AlexNet/GoogLeNet adapted by reinterpreting dense layers as convs; in-network upsampling enables pixelwise prediction — https://ar5iv.labs.arxiv.org/html/1411.4038
- U-Net: fully convolutional, "does not have any fully connected layers and only uses the valid part of each convolution"; "seamless segmentation of arbitrarily large images by an overlap-tile strategy" with missing border context extrapolated by mirroring — https://ar5iv.labs.arxiv.org/html/1505.04597
- DeepLab / atrous convolution: dilated convs explicitly "adjust filter's field-of-view as well as control the resolution of feature responses … without requiring learning extra parameters"; ASPP stacks parallel atrous rates plus "image-level features encoding global context" — https://ar5iv.labs.arxiv.org/html/1706.05587
- ConvNeXt: pure ConvNet built from standard modules, argues ConvNets have translation equivariance and intrinsic sliding-window computation, competes with hierarchical ViTs (87.8% ImageNet top-1) — https://ar5iv.labs.arxiv.org/html/2201.03545

### 2.2 What still breaks spatial flexibility
| Failure point | Evidence |
|---|---|
| Global average pooling / image-level branch couples all spatial positions (and therefore scale/aspect) into a fixed vector | DeepLab ASPP adds "image-level features encoding global context"; with a very large atrous rate a 3×3 conv fails due to image boundary effects and degenerates to 1×1 — https://ar5iv.labs.arxiv.org/html/1706.05587 . MSI-Net ASPP branch 5 is exactly `tf.reduce_mean` over H,W then upsample — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py |
| Pooling / strided downsampling imposes a divisibility constraint and padding/cropping arithmetic | MSI-Net config: image sizes "must be divisible by 8 due to the model's downsampling operations" — https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py . U-Net: "it is important to select the input tile size such that all 2×2 max-pooling operations are applied to a layer with an even x- and y-size" — https://ar5iv.labs.arxiv.org/html/1505.04597 |
| Fixed-size learned absolute position grid (TranSalNet: flat `spatial_size` per level, added with `x + position_embeddings`) | https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py |
| BatchNorm running statistics / train–test resolution statistics shift | FixRes: changing crop size shifts statistics; "fine-tune two layers in order to compensate for the shift in statistics caused by the changing the crop size"; a ResNet-50 trained at 224 adapted to test resolution 320 reaches 79.8% — https://ar5iv.labs.arxiv.org/html/1906.06423 . TranSalNet decoder uses `BatchNorm2d(..., track_running_stats=True)` — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py |
| Fixed-size classification head / flattening / linear layers | U-Net explicitly has none (https://ar5iv.labs.arxiv.org/html/1505.04597); FCN replaces dense layers with convs (https://ar5iv.labs.arxiv.org/html/1411.4038). MSI-Net drops VGG16 dense layers (https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py) |
| Learned padding/alignment bugs: pos-embed interpolation under window attention | "interpolating position embeddings while using window attention is wrong" (Hiera/ViTDet); fixed by absolute window-aware embedding — https://arxiv.org/html/2311.05613v1 |
| Resizing/padding at the fixed box distorts or wastes compute | MSI-Net README: resizing to config dims "might lead to excessive image padding" — https://github.com/alexanderkroner/saliency ; NaViT: resizing harms performance, padding is inefficient — https://arxiv.org/html/2307.06304v1 ; NovelAI bucketing rejects masked padding as unnecessary computation — https://github.com/NovelAI/novelai-aspect-ratio-bucketing |

- VisionLLaMA: for CNNs vs ViTs, "Convolutional neural networks use the sliding window mechanism to deal with the variable length. In contrast, most vision transformers apply local window operations or interpolations." — https://arxiv.org/html/2403.00522v2

---

## 3. Practical input-geometry recipes for arbitrary aspect ratios

### 3.1 Fixed box via resize/padding (letterbox-style)
- MSI-Net's own test path resizes to dataset-specific fixed dims and the README notes the resulting excessive padding — https://github.com/alexanderkroner/saliency , https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py
- NaViT frames the fixed-resolution resize/pad paradigm as "ubiquitous and demonstrably suboptimal", with resizing harming performance and padding inefficient — https://arxiv.org/html/2307.06304v1
- Exact letterbox implementation details (scale-to-fit, pad-to-multiple-of-stride, Ultralytics auto) were not retrieved from a fetched page in this session: **NON VÉRIFIÉ — à confirmer**. (The Ultralytics predict page was fetched but its letterbox section was beyond the retrieved excerpt: https://docs.ultralytics.com/modes/predict)

### 3.2 Aspect-ratio buckets
- NovelAI aspect-ratio bucketing: each batch has one uniform image size but batch sizes differ; buckets enumerated (width 256..1024 step 64, area ≤ 512·768), image assigned to the nearest aspect-ratio bucket (`argmin |bucket_aspect − image_aspect|`), image scaled preserving aspect ratio to cover the bucket then randomly cropped (mean aspect error 0.033), extreme aspects pruned; masked-padding alternative explicitly rejected — https://github.com/NovelAI/novelai-aspect-ratio-bucketing

### 3.3 Dynamic patch grids / native-resolution sequence training
- NaViT: sequence packing of patches from different images (masked self-attention + masked pooling), variable resolution and aspect ratio preserving at training and inference; enables a test-time cost/performance trade-off per resolution — https://arxiv.org/html/2307.06304v1
- FlexiViT: randomize patch size during training, resize patch-embed and position-embed parameters per step; one set of weights works across patch sizes; applies to classification, retrieval, detection, panoptic/semantic segmentation — https://arxiv.org/html/2212.08013v2
- SPAR: single-pass any-resolution inference on 1024×2048 images with unchanged architecture after distillation — https://arxiv.org/html/2604.02252v1

### 3.4 Tiling / sliding-window inference with overlap fusion (large or very wide images)
- U-Net: overlap-tile strategy for arbitrarily large images (valid convolutions, mirror context at image borders) — https://ar5iv.labs.arxiv.org/html/1505.04597
- SAHI: slice image into M×N overlapping patches, resize preserving aspect ratio, run detector independently on each patch, map results back and merge with NMS, optional full-image pass to keep large objects; generic (no fine-tuning); AP improvement +6.8% / +5.1% / +5.3% for FCOS / VFNet / TOOD; slicing-aided fine-tuning (patch augmentation) raises cumulative AP by up to +12.7% / +13.4% / +14.5%; caveat: large objects may not fit inside small slices — https://arxiv.org/html/2202.06934v5
- SPAR: sliding-window feature extraction with overlapping windows and stitching by averaging overlapping regions aligned to original positions; "strides that are not divisible by the patch size lead to even better results"; teacher uses 512×512 windows with stride 24; small strides are costly, hence distillation into a single-pass student — https://arxiv.org/html/2604.02252v1
- No-retraining tiling is also the natural way to feed a fixed-grid model (e.g. 384×288) over a much larger image: each tile fits the trained grid — supported by U-Net's arbitrary-large-by-tiling and SAHI's generic slicing — https://ar5iv.labs.arxiv.org/html/1505.04597 , https://arxiv.org/html/2202.06934v5

### 3.5 Multi-scale test-time inference + ensembling
- MMCV `MultiScaleFlipAug`: TTA with multiple scales and flips; e.g. `scales=[(1333,400),(1333,800)]`, `flip=True` produces 4 inputs (2 scales × 2 flip states), default resize `keep_ratio=True`; flip directions horizontal/vertical/diagonal — https://mmcv.readthedocs.io/en/2.x/api/generated/mmcv.transforms.MultiScaleFlipAug.html
- DeepLabv3 related work: image-pyramid/multi-scale input fusion is traditionally applied at inference due to GPU memory cost — https://ar5iv.labs.arxiv.org/html/1706.05587
- Saliency-specific multi-scale: MSI-Net's ASPP is multi-scale inside the network, not multi-scale input TTA; the paper motivates multi-scale feature extraction from the HVS — https://github.com/alexanderkroner/saliency , https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py

---

## 4. Papers explicitly aimed at "arbitrary resolution / any-resolution / resolution-agnostic" dense prediction (2020–2026)

| Work | Technique | Claimed result | Drop-in for a pretrained ckpt or retraining? |
|---|---|---|---|
| SPAR: "Single-Pass Any-Resolution ViT for Open-vocabulary Segmentation" (2026) | Distill a finely-strided sliding-window teacher into a single-pass student with a feature regression loss, no architectural change, no pixel-level labels; student sees diverse resolutions and aspect ratios; only a small subset of layers unfrozen | improves single-pass baselines by up to 10.5 mIoU; up to 52× faster than sliding-window teacher; surpasses teacher | **Requires training** (distillation), but no architecture change — https://arxiv.org/html/2604.02252v1 |
| SegFormer (2021) | Positional-encoding-free hierarchical MiT encoder (Mix-FFN with 3×3 conv, overlapping patch merging) + All-MLP decoder | "can easily adapt to arbitrary test resolutions without impacting performance"; 51.8% mIoU ADE20K (B5), 84.0% Cityscapes | Architecture (trained from scratch); not a pos-embed patch for an existing model — https://arxiv.org/html/2105.15203v2 |
| ResFormer (CVPR 2023) | Multi-resolution training on replicated images + scale-consistency loss + global-local positional embeddings conditioned on input size | ResFormer-B-MR 75.86% @96 and 81.72% @640 (+48% and +7.49% over DeiT-B); also segmentation/detection/video | **Requires training**; arch change is in how pos embeddings are generated — https://openaccess.thecvf.com/content/CVPR2023/html/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.html |
| NaViT (2023) | Patch n' Pack sequence packing; masked attention/pooling; factorized & fractional positional embeddings; aspect-ratio-preserving resolution sampling | matches top ViT with 4× less compute; works across resolutions; transfers to classification, detection, semantic segmentation | **Requires (pre)training** from scratch/native-resolution — https://arxiv.org/html/2307.06304v1 |
| FlexiViT (CVPR 2023) | Random patch size during training + adaptive resize of patch and position embedding parameters | one weight set matches/outperforms fixed-patch ViTs across patch sizes (detection, panoptic, semantic seg.) | **Requires training** — https://arxiv.org/html/2212.08013v2 |
| VisionLLaMA (2024) | 2D RoPE + AS2DRoPE anchor-resolution auto-scaled interpolation | arbitrary-resolution capability; 1D RoPE fell to zero at 448² vs 81.5% at 224²; plain/pyramid variants competitive | **Architecture + training** (RoPE inside blocks, no input pos emb) — https://arxiv.org/html/2403.00522v2 |
| RoPE-ViT (Heo et al. 2024) | Axial 2D RoPE vs learned-frequency RoPE-Mixed | maintains precision while increasing inference resolution; gains in IN-1k multi-res, COCO, ADE20k | **Architecture + training** — https://arxiv.org/html/2403.13298v2 |
| Swin Transformer V2 (2022) | Log-spaced continuous relative position bias (Log-CPB) via meta network on log-spaced coords | transfer across window sizes, up to 1536×1536 training, SOTA at the time | **Architecture + training** — https://arxiv.org/html/2111.09883v2 |
| HieraDet / "absolute win" (2023–24) | Absolute window-aware pos embedding (tiled window + interpolated global) fixing interpolation under window attention | 61.7 box mAP COCO (ImageNet-1k only); ViTDet up to 43% faster while higher mAP | Requires code change + fine-tuning (pos embedding structure) — https://arxiv.org/html/2311.05613v1 |
| Any-resolution depth/saliency-specific paper (2020–2026) | — | **NON VÉRIFIÉ — à confirmer** (no dedicated saliency/depth "any-resolution" paper was verified in this session) | — |

Additional pointers cited inside the fetched SPAR related-work (not individually fetched here): Pix2Struct (aspect-preserving, fixed token count), SigLIP2 NaFlex, ViTAR/UniViTAR, OryxMLLM — https://arxiv.org/html/2604.02252v1

---

## 5. Synthesis: what would work for MSI-Net / TranSalNet

### 5.1 No retraining (inference-side levers)
| Lever | MSI-Net | TranSalNet |
|---|---|---|
| Run at the model's trained box (resize/letterbox + unpad) | Works: pretrained models are trained on the config dims; README says it resizes and warns of padding — https://github.com/alexanderkroner/saliency | Works: README states input spatial size should be 384×288 — https://github.com/LJOVO/TranSalNet |
| Pad/crop to divisibility constraint and crop output back | Required: dims "must be divisible by 8 due to the model's downsampling operations" — https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py | Not needed for div-by-8, but pos-embed token count is hard-coded (9*12, 18*24, 36*48) — any H×W other than 384×288 breaks `x + position_embeddings` — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py |
| Tiling / sliding window with overlap fusion for large or very wide images | Applicable: fully conv with same padding; tiling each tile at a config-legal size — https://https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py (U-Net/SAHI/SPAR precedents: https://ar5iv.labs.arxiv.org/html/1505.04597 , https://arxiv.org/html/2202.06934v5 , https://arxiv.org/html/2604.02252v1) | **This is the only no-retraining route to a different size/aspect**: each tile is 384×288 so the fixed embedding grid matches — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py , https://arxiv.org/html/2202.06934v5 |
| Multi-scale TTA + flip ensembling | Applicable (plausible from MMCV recipe); no saliency measurement in fetched sources — https://mmcv.readthedocs.io/en/2.x/api/generated/mmcv.transforms.MultiScaleFlipAug.html | Applicable, again only at 384×288 per pass — https://mmcv.readthedocs.io/en/2.x/api/generated/mmcv.transforms.MultiScaleFlipAug.html |
| Caution: BatchNorm running stats at other frame sizes | Not verified whether MSI-Net has BN in the encoder as implemented (fetched code shows plain `tf.layers.conv2d` without BN) — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py | Decoder uses `BatchNorm2d(..., track_running_stats=True)`; resolution shifts change statistics (FixRes) — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py , https://ar5iv.labs.arxiv.org/html/1906.06423 |

### 5.2 Fine-tuning (weights/recipe change, no architecture replacement)
- **Position-embedding interpolation for TranSalNet**: add a grid view per level (12×9 → H_i×W_i) and bicubic/bilinear interpolate the learned `position_embeddings` (ViT/DeiT recipe; FlexiViT; VisionLLaMA note on DeiT) — https://arxiv.org/html/2212.08013v2 , https://arxiv.org/html/2403.00522v2
- **Multi-resolution / aspect-ratio training**: expose the model to multiple shapes/aspects during fine-tuning (ResFormer/NaViT/SPAR evidence), fixing the semantic mismatch of relative object scale — https://openaccess.thecvf.com/content/CVPR2023/html/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.html , https://arxiv.org/html/2307.06304v1 , https://arxiv.org/html/2604.02252v1
- **BN recalibration at the target resolutions** (FixRes: cheap fine-tuning of the layers that absorb the statistics shift) — https://ar5iv.labs.arxiv.org/html/1906.06423
- **MSI-Net global context branch**: the ASPP's global-average branch is resolution-shape sensitive; fine-tuning with varied shapes is the low-risk lever (no fetched paper measures this for MSI-Net specifically — **NON VÉRIFIÉ — à confirmer** for the numeric benefit) — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py
- **SLiding-window feature distillation à la SPAR** (student = existing model, teacher = sliding-window inference at small stride, feature regression) is a training-time way to get single-pass arbitrary-resolution inference without architecture change — https://arxiv.org/html/2604.02252v1

### 5.3 Architectural replacement (requires retraining, from-scratch/large-scale)
- Replace TranSalNet's learned absolute `position_embeddings` + additive injection by **2D RoPE in attention** (VisionLLaMA AS2DRoPE; EVA-02 2D RoPE; RoPE-ViT axial/Mixed; DINOv3 uses RoPE): removes the fixed grid entirely — https://arxiv.org/html/2403.00522v2 , https://arxiv.org/html/2303.11331v2 , https://arxiv.org/html/2403.13298v2 , https://huggingface.co/docs/transformers/en/model_doc/eomt_dinov3
- Or **no positional encoding** with conv-based conditional encoding (CPVT / SegFormer Mix-FFN / SegFormer's pos-encoding-free encoder) — https://arxiv.org/html/2105.15203v2 , https://arxiv.org/html/2403.00522v2
- Or **continuous/relative bias** (Swin V2 Log-CPB) or **absolute window-aware embedding** if window attention is added (HieraDet "absolute win") — https://arxiv.org/html/2111.09883v2 , https://arxiv.org/html/2311.05613v1
- For MSI-Net, architecture is already fully convolutional with no positional table; the only architectural candidates are (a) replacing global-average ASPP branch with something shape-invariant (**NON VÉRIFIÉ**: no fetched source shows a replacement that preserves pretrained ASPP behaviour), (b) A/B with dilated conv stack only — https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py , https://ar5iv.labs.arxiv.org/html/1706.05587

### 5.4 Caveats
- Pos-embed interpolation degrades with large gaps and is outright wrong under window attention without the "absolute win" adjustment — https://arxiv.org/html/2311.05613v1 , https://arxiv.org/html/2212.08013v2
- 1D RoPE collapses on resolution change (81.5% → 0 at 2×) — https://arxiv.org/html/2403.00522v2
- ALiBi extrapolation peaks around 2× training length in LM — https://arxiv.org/html/2108.12409v2
- Padding/resize tradeoff: resizing harms performance, padding wastes compute — https://arxiv.org/html/2307.06304v1
- Patch-size limits / per-level spatial_size hard-coding are the concrete blockers for TranSalNet — https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py

---

## Sources (grouped by fetch_urls call)

**Call 1 (10 URLs)**
1. https://github.com/alexanderkroner/saliency
2. https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py
3. https://arxiv.org/abs/1902.06634 (FAILED — no extractable content)
4. https://arxiv.org/pdf/2110.03593 (binary PDF saved, no text)
5. https://github.com/LJOVO/TranSalNet
6. https://arxiv.org/abs/2203.16527 (FAILED)
7. https://arxiv.org/abs/1411.4038 (FAILED)
8. https://arxiv.org/abs/1505.04597 (FAILED)
9. https://arxiv.org/abs/1706.05587 (FAILED)
10. https://arxiv.org/abs/2201.03545 (FAILED)

**Call 2 (10 URLs)**
1. https://arxiv.org/abs/2307.06304 (FAILED)
2. https://arxiv.org/abs/2212.08013 (FAILED)
3. https://arxiv.org/abs/2202.06934 (FAILED)
4. https://arxiv.org/abs/2108.12409 (FAILED)
5. https://huggingface.co/docs/transformers/en/model_doc/eomt_dinov3
6. https://arxiv.org/html/2105.15203v2
7. https://openaccess.thecvf.com/content/CVPR2023/papers/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.pdf (FAILED)
8. https://proceedings.iclr.cc/paper_files/paper/2024/file/15d45097f9806983f0629a77e93ee60f-Paper-Conference.pdf (binary PDF saved, no text)
9. https://arxiv.org/abs/2604.02252 (FAILED)
10. https://arxiv.org/abs/2111.09883 (FAILED)

**Call 3 (10 URLs — arXiv HTML versions)**
1. https://arxiv.org/html/2203.16527v2
2. https://arxiv.org/html/2307.06304v1
3. https://arxiv.org/html/2212.08013v2
4. https://arxiv.org/html/2202.06934v5
5. https://arxiv.org/html/2108.12409v2
6. https://arxiv.org/html/2111.09883v2
7. https://arxiv.org/html/2403.00522v2
8. https://arxiv.org/html/2303.11331v2
9. https://arxiv.org/html/2604.02252v1
10. https://arxiv.org/html/2508.10104v1

**Call 4 (10 URLs)**
1. https://arxiv.org/html/2403.00522v2 (re-fetch, larger budget)
2. https://arxiv.org/html/2303.11331v2
3. https://arxiv.org/html/2604.02252v1
4. https://ar5iv.labs.arxiv.org/html/2110.03593
5. https://www.alphaxiv.org/abs/2311.05613 (rendered page returned stub only)
6. https://iclr-blogposts.github.io/2025/blog/positional-embedding/
7. https://openaccess.thecvf.com/content/CVPR2023/html/Tian_ResFormer_Scaling_ViTs_With_Multi-Resolution_Training_CVPR_2023_paper.html
8. https://ar5iv.labs.arxiv.org/html/1906.06423
9. https://ar5iv.labs.arxiv.org/html/1706.05587
10. https://ar5iv.labs.arxiv.org/html/1411.4038

**Call 5 (10 URLs)**
1. https://raw.githubusercontent.com/alexanderkroner/saliency/master/model.py
2. https://raw.githubusercontent.com/LJOVO/TranSalNet/master/TranSalNet_Res.py
3. https://ar5iv.labs.arxiv.org/html/1706.05587
4. https://ar5iv.labs.arxiv.org/html/1411.4038
5. https://ar5iv.labs.arxiv.org/html/1505.04597
6. https://ar5iv.labs.arxiv.org/html/2201.03545
7. https://ar5iv.labs.arxiv.org/html/2012.12877
8. https://mmcv.readthedocs.io/en/2.x/api/generated/mmcv.transforms.MultiScaleFlipAug.html
9. https://docs.ultralytics.com/modes/predict
10. https://huggingface.co/docs/transformers/en/model_doc/dinov2

**Call 6 (5 URLs)**
1. https://ar5iv.labs.arxiv.org/html/2012.12877
2. https://mmcv.readthedocs.io/en/2.x/api/generated/mmcv.transforms.MultiScaleFlipAug.html
3. https://docs.ultralytics.com/modes/predict
4. https://github.com/NovelAI/novelai-aspect-ratio-bucketing
5. https://huggingface.co/docs/transformers/en/model_doc/dinov2

**Call 7 (3 URLs, larger budget)**
1. https://arxiv.org/html/2403.00522v2
2. https://iclr-blogposts.github.io/2025/blog/positional-embedding/
3. https://arxiv.org/html/2111.09883v2

**Call 8 (2 URLs)**
1. https://arxiv.org/html/2311.05613v1
2. https://arxiv.org/html/2403.13298v2

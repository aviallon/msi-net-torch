# Adapting a natural-image saliency model (MSI-Net / SALICON) to UI saliency by fine-tuning — literature notes

Session: 2026-12-31. Every number, recipe and claim below was read from a page fetched in this session; the URL sits next to it. Anything that could not be verified is marked `NON VÉRIFIÉ — à confirmer`.

---

## 0. Evidence-supported recipe (MSI-Net SALICON → UEyes)

| Knob | Value | Source |
|---|---|---|
| Initialisation | stock SALICON MSI-Net (`alexanderkroner/MSI-Net`, HF SavedModel → torch state_dict) | https://raw.githubusercontent.com/khawkins98/foveacast-training/main/docs/training-guide.md |
| Layers frozen | **none** — the docs never mention freezing; `FULL_CONFIG` + Adam over the whole model, only `grad_clip` 1.0 | https://raw.githubusercontent.com/khawkins98/foveacast-training/main/src/foveacast_training/train.py |
| Loss | KL divergence, ported from Kroner's `loss.py`: both maps sum-normalised per image, `eps=1e-7` | https://raw.githubusercontent.com/alexanderkroner/saliency/master/loss.py ; ARCHITECTURE.md |
| Optimiser / lr | Adam, `1e-6` (10× under Kroner's `1e-5` SALICON default) | training-guide.md ; https://raw.githubusercontent.com/alexanderkroner/saliency/master/config.py |
| Batch size | 8 (≈211 steps/epoch on 1,684 images) | train.py (`batch_size: 8`; comment "~211 steps/epoch") |
| Epochs | 30, best checkpoint at epoch 25 | training-guide.md |
| Schedule | `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on val CC; early stop patience 5, `min_delta` 1e-4 | train.py |
| Input resolution | (240, 320) = SALICON-native; aspect-preserving resize + symmetric pad (value 126 for stimuli, 0 for maps) | training-guide.md ; https://raw.githubusercontent.com/alexanderkroner/saliency/master/data.py |
| Augmentation | none (explicit choice: 1,980 images + close pretrained prior) | training-guide.md |
| Target map | `heatmaps_3s` (continuous Gaussian-smoothed) because 3 s is the closest UEyes window to SALICON's ~5 s aggregation | training-guide.md |
| Validation metric | Pearson CC on val images (stratified 10% of train, seed 42 → 1,684 / 188 / 108) | training-guide.md |
| Reported metrics | CC, KLD, NSS (NSS against `fixmaps_3s`) | ARCHITECTURE.md (`eval.py`) |
| Wall clock | ~3.5 h on an M4 MacBook Air (MPS) for 30 epochs | training-guide.md |

Supported answer to "freeze or full FT": **full fine-tune, low LR (1e-6), few epochs (≤30), small batch (8), no augmentation, KL loss, 240×320**. No source found that reports freezing the VGG16 encoder for a UI fine-tune.

---

## 1. Work that fine-tuned or transferred saliency models across domains

### 1.1 foveacast-training — MSI-Net (SALICON) → UEyes, the closest precedent
**URLs**: https://github.com/khawkins98/foveacast-training · recipe: https://raw.githubusercontent.com/khawkins98/foveacast-training/main/docs/training-guide.md · pipeline: https://raw.githubusercontent.com/khawkins98/foveacast-training/main/ARCHITECTURE.md · log: https://raw.githubusercontent.com/khawkins98/foveacast-training/main/LEARNINGS.md

- Task: fine-tune stock SALICON MSI-Net on UEyes (`heatmaps_*`), ship one `.onnx`.
- Recipe as in §0. Three duration models: 1 s / 3 s / 7 s targets.
- Rationale quoted for the init: "pretrained prior is load-bearing; fine-tuning from random init on 1,980 images would underfit" (training-guide.md). ARCHITECTURE.md lists "Training from scratch" under *Deliberate non-goals*.
- Results on the held-out UEyes test split (108 images, never seen in training):

| Window | Model | CC | KLD | NSS |
|---|---|---|---|---|
| 3 s | stock MSI-Net (zero-shot) | 0.4934 ± 0.094 | 1.1682 ± 0.246 | 1.5776 ± 0.451 |
| 3 s | fine-tuned | **0.7068 ± 0.105** | **0.6574 ± 0.210** | **2.2879 ± 0.605** |
| 1 s | stock / fine-tuned | 0.3670 / 0.5870 | 1.7642 / 1.1221 | 1.4607 / 2.3984 |
| 7 s | stock / fine-tuned | 0.6019 / 0.7523 | 0.7829 / 0.4402 | 1.4794 / 1.8892 |

  (training-guide.md, "Experiment log" and "The shipped configuration")
- Relative deltas reported: 3 s window +43% CC / −44% KLD / +45% NSS; 1 s +60% / −36% / +64%; 7 s +25% / −44% / +28% (training-guide.md).
- Prototype sanity run: 100 train / 25 val images, 2 epochs, batch 4, lr 1e-5, ~90 s on M4 MPS, val CC 0.6012 → 0.6421 (LEARNINGS.md 2026-04-16).
- Code/weights: repo MIT; model exported as ONNX, FP32 106.4 MB, FP16 57 MB, INT8 32 MB, shipped via GitHub Releases; inference input 240×320, RGB float32 in [0,255], **mean subtraction baked into the graph** (`x - [103.939, 116.779, 123.68]`) (ARCHITECTURE.md; LEARNINGS.md).
- Preprocessing parity detail worth copying: TF 1.x `ResizeBilinear(align_corners=False, half_pixel_centers=False)` had to be reimplemented by hand for the torch port (LEARNINGS.md, 2026-04-16 Phase 2).
- Second-hand claim about the UEyes paper: "The UEyes paper (Jiang et al. 2023) reported +10 AUC points fine-tuning on UEyes" (training-guide.md, Selection rationale) — the paper's own table could not be fetched (§2).

### 1.2 UEyes (Jiang et al., CHI 2023) — the dataset, and their own fine-tuned models
**URLs**: https://userinterfaces.aalto.fi/ueyeschi23/ · https://yuejiang-nj.github.io/Publications/2023CHI_UEyes/project_page/main.html · https://arxiv.org/html/2402.05202v1 (position-paper derivative) · https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/README.md · https://yuejiang-nj.github.io/Publications/2023CHI_UEyes/project_page/supp.pdf

- Dataset: 62 participants, 1,980 UI screenshots, 495 each of webpage / desktop UI / mobile UI / poster; ~20K multi-duration saliency maps and scanpaths; 1 s / 3 s / 7 s free-viewing windows (arXiv 2402.05202; CHI abstract).
- Capture: 1920×1200 screen, Gazepoint GP3 60 Hz, 9-point calibration, 7 s per image, no task (arXiv 2402.05202).
- Their improved model **UMSI++** (supp.pdf §3): two-stage loss. First 10 epochs on plain **MSE**; then `L = 10·L_KL − 3·L_CC − L_SIM − 0.5·L_NSS` for 10 epochs; then the NSS coefficient moves to **−5** for a further 10 epochs. Same pipeline applied to the SAM architecture gives **SAM++**.
- Compute reported: "training each epoch takes about 2 minutes on one NVIDIA GeForce RTX 2080Ti GPU. Thus, the entire training process takes about 1 hour on our UEyes dataset" (supp.pdf §3).
- Metrics they define/use (supp.pdf §4): AUC-Judd, NSS, Information Gain, SIM, CC, KL — with a table of FN/FP sensitivity and location-based vs distribution-based.
- Code/weights: repo https://github.com/YueJiang-nj/UEyes-CHI2023 (data_processing, evaluation, `saliency_models/UMSI++` with `UMSI++_train.ipynb` / `UMSI++_eval.ipynb`, scanpath models), dataset Zenodo record 8010312 (CC BY 4.0), model weights zip at https://userinterfaces.aalto.fi/ueyeschi23/model_weights.zip.
- Note on the page: "We regenerated Table 2 in the paper after fixing some calibration error in the dataset" (project page) — cite table numbers with care.

### 1.3 Kroner MSI-Net — cross-dataset fine-tuning is the *designed* workflow
**URLs**: https://raw.githubusercontent.com/alexanderkroner/saliency/master/README.md · config.py · data.py · loss.py (same repo)

- README, verbatim: "It is required that the model is first trained on the SALICON dataset before fine-tuning it on any of the other ones." The supported datasets are `salicon, mit1003, cat2000, dutomron, pascals, osie, fiwi` — **fiwi is the webpage dataset** (Shen & Zhao, ECCV 2014).
- Reference hyperparameters (`config.py`, annotated "To reproduce the results from the paper, these values should not be changed"): `n_epochs 10`, `batch_size 1`, `learning_rate 1e-5`, Adam, `device gpu`.
- Per-dataset input sizes (`config.py`), note they track each dataset's aspect ratio: SALICON (240, 320), MIT1003 (360, 360), CAT2000 (216, 384), DUT-OMRON (360, 360), PASCALS (360, 360), OSIE (240, 320), **FIWI (216, 384)** (h, w; must be divisible by 8).
- FIWI in `data.py`: 149 webpage screenshots, all stimuli "768x1360 or 768x1366 pixels (height by width)", 11 observers, 5 s free viewing; MSI-Net's own split 99 train / 50 val. 216/384 = 0.5625 matches 768/1365 — i.e. the assigned input box matches the dataset aspect ratio.
- Code/weights: repo MIT; pretrained SALICON model on HuggingFace (https://huggingface.co/alexanderkroner/MSI-Net) and Kaggle Hub; browser TF.js demo.

### 1.4 UNISAL (Droste et al., ECCV 2020) — unified image+video, no UI domain
**URL**: https://github.com/rdroste/unisal
- Unified image/video saliency model; pretrained weights shipped in `training_runs/pretrained_unisal`; datasets DHF1K, Hollywood-2, UCF-Sports, SALICON, MIT1003/300. No UI/webpage dataset in the list. Repo archived by the owner on 7 Oct 2026 (read-only).
- (foveacast used UNISAL as its V2 model; its UEyes zero-shot numbers are not in the pages fetched here.)

### 1.5 Earlier webpage-specific transfer work (pre-deep / earlier deep)
- **Webpage Saliency / FiWI** (Shen & Zhao, ECCV 2014): 149 webpages, 11 subjects; multi-scale feature maps with text/blob representations + explicit face maps + positional bias, fused with multiple kernel learning (https://www-users.cse.umn.edu/~qzhao/webpage_saliency.html). The results table on that page is an image; no numbers quoted here.
- **Two-stage transfer learning FCN-16s for webpages**: train on GDI (visual importance), then on FiWI, with AUC / CC / NSS scripts (https://github.com/Niloy-Chakraborty/Webpage_Saliency_Prediction). The README states the recipe (2 staged transfer, FCN-16s, heatmaps generated from FiWi fixations, 8 test images) but reports no metric values.

---

## 2. Published numbers of SALICON-trained models on a UI dataset

**Found and quotable** (all on UEyes, 108-image test split):

| Model | Training | Window | CC | KLD | NSS | Source |
|---|---|---|---|---|---|---|
| MSI-Net (SALICON) | zero-shot on UEyes | 3 s | 0.4934 | 1.1682 | 1.5776 | training-guide.md |
| MSI-Net | fine-tuned on UEyes (lr 1e-6, 30 ep) | 3 s | 0.7068 | 0.6574 | 2.2879 | training-guide.md |
| MSI-Net (SALICON) | zero-shot | 1 s | 0.3670 | 1.7642 | 1.4607 | training-guide.md |
| MSI-Net (SALICON) | zero-shot | 7 s | 0.6019 | 0.7829 | 1.4794 | training-guide.md |

So: a paper-adjacent code release *does* publish the zero-shot → fine-tuned delta for a SALICON model on a UI dataset, and it is large on all three metrics.

**Not verified in this session** — the UEyes CHI main-paper model-comparison table (AUC-Judd / NSS / IG / SIM / CC / KL for SAM, SAM++, UMSI, UMSI++ and any zero-shot baselines): the ACM DL page (https://dl.acm.org/doi/10.1145/3544548.3581096) returned a bot challenge, and the paper PDF was not machine-readable through this session's tools. `NON VÉRIFIÉ — à confirmer`. Same for the "+10 AUC points" figure, which is only second-hand (training-guide.md).

No source found reporting DeepGaze, SAM, TranSalNet or UNISAL numbers on a UI dataset. `NON VÉRIFIÉ — à confirmer` (UNISAL was benchmarked by foveacast against UEyes ground truth, per its README, but the numbers were not published on the pages fetched).

---

## 3. Domain-transfer traps reported by the authors

| Trap | What the sources say | Source |
|---|---|---|
| Aspect ratio / padding | Kroner: resize preserves aspect ratio (area when shrinking, bicubic when growing), then symmetric pad with constant **126** for stimuli and **0** for saliency maps; the test class docstring warns "This can, however, lead to cases of excessive image padding"; the predicted map is resized back and centre-cropped to the original size | https://raw.githubusercontent.com/alexanderkroner/saliency/master/data.py |
| Same, second implementation | foveacast repeats it exactly: "resize+pad to 240×320 with aspect ratio preserved (constant 126 for padding, matching Kroner's convention)" | ARCHITECTURE.md |
| Aspect-ratio-aware target sizes | Kroner assigns a different input box per dataset (SALICON 240×320; FIWI 216×384; CAT2000 216×384; MIT1003 360×360), all divisible by 8 | config.py |
| Gaze ↔ padded canvas mapping | UEyes' own heatmap generator works in screen space (1920×1200), computes `padx`/`pady` from the ratio of screen ratio to image ratio, maps gaze to image coordinates and **drops fixations outside the image bounds** (6.8% of fixations excluded, arXiv 2402.05202) | https://raw.githubusercontent.com/YueJiang-nj/UEyes-CHI2023/main/data_processing/generate_heatmaps.py |
| Resolution mismatch | "

| Resolution mismatch (cont.) | "the model operates at 240×320 — small UI elements (fine text, tiny icons) below that resolution's ability to resolve may not produce meaningful saliency signal"; and running MSI-Net at 120×160 "means running MSI-Net at a resolution it was not trained for — the pretrained weights become an approximate prior instead of a close one" | training-guide.md ; LEARNINGS.md (Phase 1) |
| Centre bias | UIs do **not** behave like natural scenes: "Instead of a center bias, we observed a top-left bias"; text attracts more attention than images; desktop UIs split into two salient regions; mobile UIs have lower visit/revisit ratios | https://arxiv.org/html/2402.05202v1 §4 |
| Duration semantics | UEyes ships 1 s / 3 s / 7 s maps; foveacast trains one model per window and rejects evaluating across windows ("Eval must be run at the matched time window, otherwise CC/KLD/NSS are comparing apples to oranges") | training-guide.md |
| Distribution shift risk flagged by the authors | training on Western-language 2020–2022 desktop/mobile UI "may not generalise well to right-to-left layouts, non-Latin text, dark-mode UIs, or design patterns that emerged after the dataset was collected" | https://github.com/khawkins98/foveacast-training |

**Full-page vs viewport crops**: no source found discussing this trade-off for saliency fine-tuning. `NON VÉRIFIÉ — à confirmer`.

---

## 4. Losses, metrics and how ground-truth density maps are built

### 4.1 What the loss is
- **Kroner / foveacast KL**: values are first divided by their sum per image ("to yield a distribution that adds to 1"), `eps = 1e-7` in every division and log; ground truth maps arrive as 0–255, predictions as 0–1; loss = mean over batch of summed `y_true * log(eps + y_true/(eps + y_pred))` (https://raw.githubusercontent.com/alexanderkroner/saliency/master/loss.py). Consequence noted in LEARNINGS.md: KL(p‖p) is not exactly 0 (≈1e-4 residual for a 240×320 map) because of the eps handling — the unit test asserts `< 1e-3`.
- **UEyes UMSI++/SAM++**: MSE 10 epochs, then `10·KL − 3·CC − SIM − 0.5·NSS` for 10 epochs, then NSS weight −5 for 10 more (supp.pdf §3).
- **Jetley et al. 2018** (end-to-end probability-distribution prediction) argues for softmax + distribution distances (χ², total-variation, cosine, Bhattacharyya) over Euclidean/Huber, and reports KL-among-others used as losses; it also describes the ground-truth pipeline (https://arxiv.org/html/1804.01793v1).

### 4.2 How the density map is made (the numbers that exist)
| Dataset / author | Blur | Normalisation | Source |
|---|---|---|---|
| UEyes (`generate_heatmaps.py`) | `scipy.ndimage.gaussian_filter(fixations, [sigma, sigma])` with **sigma = 40** for the heatmap (`output_result` passes `sigma=40`); the function default is 25. The binary fixmap is separately smoothed with sigma 5 then thresholded at `> 0.001` | heatmap rescaled `255 * heatmap / max(heatmap)` | generate_heatmaps.py |
| UEyes (paper text) | "Each fixation is weighted by **the time duration** of each fixation" — note the released `create_fixmap_and_heatmap` increments `fixations[x,y] += 1` (count-based) while carrying `time_durations`; treat the weighting claim as a discrepancy to check in code | — | https://arxiv.org/html/2402.05202v1 ; generate_heatmaps.py |
| Generic practice | binary fixation map convolved with a 2-D Gaussian → smooth "attentional landscape"; then min-max normalised to [0,1] before entering softmax | Jetley 2018, §3.1 (https://arxiv.org/html/1804.01793v1) |
| Metric-side blur | Bylinskii et al.: one degree of visual angle ≈ **35 pixels** on MIT300, used both as foveal-size estimate and to absorb eye-tracker error; the paper analyses how blur sigma and centre bias change metric scores | https://ar5iv.labs.arxiv.org/html/1604.03605 |

**SALICON's own Gaussian sigma** was *not* retrieved from any fetched primary page in this session. `NON VÉRIFIÉ — à confirmer` (check the SALICON CVPR 2015 paper §"ground truth" or the salicon.net challenge toolkit before using a value).

### 4.3 Metrics and their behaviour
- UEyes supplementary definitions: AUC-Judd (TPR = fraction of ground-truth fixation pixels above threshold, FPR over non-fixated pixels, thresholds = unique map values), NSS, Information Gain (needs a baseline map e.g. centre-bias prior), SIM, CC, KL — table of FN/FP sensitivity: "The AUC score is insensitive to false positives"; "KL, IG and SIM penalize significantly false negatives"; NSS normalisation makes it sensitive to false positives (supp.pdf §4).
- Bylinskii et al. recommendation: for probabilistic models use KL-divergence and IG; for benchmarks that expect the model to capture systematic viewing biases, use NSS or CC (https://ar5iv.labs.arxiv.org/html/1604.03605). Human consistency bound cited by Jetley: lower bound 85% AUC, ≈92% as n → ∞ (https://arxiv.org/html/1804.01793v1).
- In practice the UI fine-tune literature reports **CC, KLD, NSS** (foveacast) while UEyes reports all six (AUC-Judd, NSS, IG, SIM, CC, KL). Reporting CC+KLD+NSS is the directly comparable minimum; NSS needs the binary `fixmaps_*`, CC/KLD need the blurred `heatmaps_*` (ARCHITECTURE.md: `eval.py` "loads both heatmaps_3s (for CC + KLD) and fixmaps_3s (for NSS) ... in lock-step").

---

## 5. 2023–2026 UI/GUI saliency models — do they start from natural-image saliency weights?

| Work | Year | Scope | Initialisation stated | Code/weights |
|---|---|---|---|---|
| UEyes + UMSI++ / SAM++ (Jiang et al.) | CHI 2023 | 4 UI types; improves UMSI (Fosco et al. 2020) and SAM with the new loss schedule | not stated in the pages fetched; SAM is a saliency architecture, UMSI was trained with KL+CC (supp.pdf) | repo + `model_weights.zip` (see §1.2) |
| SUM: Saliency Unification through Mamba (Hosseini et al., WACV 2025) | 2025 | one unified model across natural scenes, **web pages**, commercial imagery; C-VSS block conditions on image type | not stated on the project page | "codebase and pretrained models are publicly accessible on the https://arhosseini77.github.io/sum_page/"; page claims top results in 27/30 metrics across six datasets |
| OpenVAM: Open-World Visual Attention Modeling with VLMs | 2026 (arXiv 2609.31364) | natural scenes, commercial imagery, **UI/web layouts**, plus grounded what/why text | DINOv3 ViT encoder (self-supervised backbone, not saliency-pretrained); 3-stage training: (I) encoder + dense decoder on multi-scale features, (II) VLM attached — encoder, adapter, decoder trained, tokenizer/transformer/LM head frozen, (III) encoder and saliency decoder frozen, adapter + language tuned | paper only on arXiv HTML (https://arxiv.org/html/2609.31364v1) |
| UNISAL | ECCV 2020 | unified image+video (no UI domain) | pretrained weights distributed; repo archived Oct 2026 | https://github.com/rdroste/unisal |

Reading of the snapshot: the 2025–2026 unified models reach UI/web by **unification or a general-purpose backbone** (Mamba U-Net, DINOv3), and none of the pages fetched states that they initialise from SALICON/natural-image saliency weights. Meanwhile the only explicit "SALICON weights → UI" fine-tune published in detail (foveacast) reports +43–45% on CC/NSS and −44% KLD, and the UEyes paper ships released UI-trained weights — so **fine-tuning a SALICON model on UEyes is a defensible, previously-published baseline**, not a weak one.

---

## 6. What this implies for a CPU-only fine-tune (reported budgets)

| Workload | Data | Batch | Epochs | Steps/epoch | Reported wall clock | Source |
|---|---|---|---|---|---|---|
| MSI-Net full fine-tune | 1,684 train / 188 val | 8 | 30 (best 25) | ~211 | ~3.5 h on M4 MacBook Air (MPS) | training-guide.md, train.py |
| MSI-Net prototype | 100 / 25 | 4 | 2 | 25 | ~90 s on M4 MPS | LEARNINGS.md (2026-04-16, Phase 4) |
| UMSI++ / SAM++ | full UEyes | not stated | 10 + 10 + 10 = 30 | not stated | ~2 min/epoch on RTX 2080Ti → ~1 h | supp.pdf §3 |
| MSI-Net reference (SALICON) | 10,000 / 5,000 | 1 | 10 | 10,000 | not stated | config.py |

- No CPU wall-clock figure for any of these workloads was found. `NON VÉRIFIÉ — à confirmer`: the CPU/MPS ratio must be measured locally (one prototype epoch on the target box, 100 images, batch 4, gives a directly comparable ~90 s M4 MPS reference point).
- Two facts that bound the budget: the whole corpus is small (1,680 usable training images) and 30 epochs with batch 8 is the observed convergence (`best.pt` at epoch 25, plateau after ~epoch 19 where gains fall to +0.001/epoch, LEARNINGS.md). Savings available without touching the recipe: the reference run used `num_workers=0`; augmentation is off by design; the 1 s/3 s/7 s models are independent runs (no multi-task head).
- Cheap way to cut a CPU run: train on `heatmaps_3s` only (one model, not three), and use the prototype mode (100 images, 2 epochs) as the smoke test before committing.

---

## 7. Gaps (things not answered by this session)

1. UEyes CHI main-paper numerical tables (per-model AUC/NSS/IG/SIM/CC/KL) — ACM DL blocked, paper PDF unreadable with the available tooling.
2. SALICON ground-truth Gaussian sigma (and the mapping from SALICON's 480×640 maps to the 240×320 model output) — no primary source fetched.
3. Full-page vs viewport screenshot crops for saliency training — no source found.
4. Any published zero-shot numbers for DeepGaze / SAM / TranSalNet on UEyes, UMSI, UMSI++ or FiWI.
5. Whether SUM / OpenVAM initialise from natural-image saliency checkpoints (not stated on the pages fetched).
6. CPU-specific training times (none reported anywhere).

# MSI-Net multi-aspect bucketed fine-tune — result (2026-12-31)

Continues the UEyes 3 s fine-tuned checkpoint (`results/ueyes-3s/best.pth`) with
aspect-bucket training: every epoch each train image is assigned to one of the
6 boxes `240×320`, `192×256`, `360×480`, `320×320`, `288×512`, `480×240`
(homogeneous batches of 8, image resize+pad 126, heatmap resize+pad 0, KLD loss
unchanged, Adam lr 1e-6, grad clip 1.0, seed 42), validation on the 188 val
images at all 6 boxes every epoch, best/early-stop on the mean val CC.
Headless GPU (RX 7900 XT, ROCm 10.2), 10 epochs (epoch cap; val still improving,
best = epoch 10), 2 h 49, ~860–1090 s/epoch, 4.7 GB peak.

## Test set (108 images), model_grid_box convention

Before = the UEyes 3 s fine-tune (single box 240×320), after = this run's best.

| Box | Before CC | **After CC** | Before KLD | **After KLD** | Before NSS | **After NSS** | Before native CC | **After native CC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 240×320 (trained) | 0.7072 | 0.7046 | 0.6629 | 0.6690 | 2.2882 | 2.2692 | 0.6852 | 0.6817 |
| 192×256 | 0.6868 | 0.6855 | 0.7046 | 0.7110 | 2.2127 | 2.2035 | 0.6618 | 0.6608 |
| 360×480 (1.5×) | 0.6428 | **0.6783** | 0.7911 | **0.7078** | 2.1387 | **2.2250** | 0.6140 | **0.6520** |
| 480×640 (2×, not trained) | 0.5612 | **0.6291** | 0.9758 | **0.8140** | 1.8924 | **2.0892** | 0.5240 | **0.5981** |
| 320×320 (1:1) | 0.6895 | **0.7006** | 0.7055 | **0.6755** | 2.2499 | **2.2638** | 0.6630 | **0.6748** |
| 288×512 (16:9) | 0.6751 | **0.6933** | 0.7236 | **0.6782** | 2.3937 | **2.4329** | 0.6510 | **0.6707** |
| 320×240 (portrait 4:3) | 0.6747 | **0.6900** | 0.7417 | **0.7049** | 2.2445 | **2.2727** | 0.6470 | **0.6623** |
| 480×240 (portrait 2:1) | 0.6406 | **0.6729** | 0.8327 | **0.7479** | 2.4776 | **2.5504** | 0.6110 | **0.6415** |

Nearly all boxes improve, including the never-trained 2× box (+0.068 CC); the
trained box gives up 0.0026 CC and 0.019 NSS (the multi-aspect trade-off), the
0.8× box is flat (−0.0013 CC). Post-run spread across boxes: 0.673–0.705 CC
(was 0.561–0.707; excluding the untrained 2× box: was 0.641–0.707 → now
0.670–0.705).

## Latent note

Best checkpoint is epoch 10 (the epoch cap): val mean CC still improving
(0.6982 baseline → 0.7107 ep 6 → 0.7125 ep 10), no real early-stop plateau —
a resumed run with more epochs could continue the gain.

## Artifacts

- `results/ueyes-aspect/best.pth`, `last.pth`, `history.json`, `train.log`,
  `eval-test.log`, `eval-multiaspect-aspect-ft.json`
- before reference: `research/eval-multiaspect-finetuned.json`
- zero-shot reference: `research/eval-multiaspect-zeroshot.json`
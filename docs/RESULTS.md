# Field-photo upgrade: measured results

Everything below was run on one shared CPU machine (no GPU, 4 to 6 threads). Each number is copied from a JSON file under [`results/`](../results/); the tables are printed by `python scripts/results_tables.py`. Where a run was cut down to fit the CPU budget, the section says so.

## Data

| Set | Use | Images | Source |
| --- | --- | ---: | --- |
| PlantVillage leaf-grouped subset | train / val / test | 1,824 / 456 / 608 | `geraldmc/plantvillage-full` v0.1.0, same manifest as the lab run (`results/split_manifest.json`) |
| PlantDoc train split | train (85%) / val (15%), stratified, seed 42 | 1,991 / 351 | `geraldmc/plantdoc-full` v0.1.0, CC BY 4.0 |
| PlantDoc test split | final scoring only | 236 | same mirror, upstream test split, full-resolution pixels |
| PlantSeg | lesion segmentation train / val / test | 7,916 / 1,247 / 2,295 available | `LFTTim/plantseg_disease_segmentation` (Wei et al., 2024), CC BY-NC-ND 4.0, original split kept |
| Healthy negatives | lesion fine-tune only (empty masks) | 1,222 | 576 healthy leaves from the PlantVillage train subset + 646 healthy leaves from the PlantDoc training slice |
| Imagenette 160 px val | out-of-distribution check (no plants) | 3,925 | Imagenette (Jeremy Howard) |
| PlantSeg test, uncovered crops | near out-of-distribution check | 1,076 | PlantSeg test photos of 19 crops with no PlantVillage class |

### PlantDoc → PlantVillage class map

All 28 PlantDoc labels map onto 28 distinct PlantVillage classes (`PLANTDOC_TO_PLANTVILLAGE` in [`src/leaflens/field_eval.py`](../src/leaflens/field_eval.py)). The PlantDoc test split contains 27 of them. PlantDoc macro-F1 is averaged over the classes present in the test labels, the same definition as `results/plantdoc_eval.json`. Cherry leaves and bell-pepper leaf spot are approximate matches.

Images for training are cached once by `leaflens prepare-data` (PlantDoc train photos shrunk to a 288-pixel short side, PlantSeg photos and masks resized to 256×256). PlantDoc test photos are stored losslessly at full resolution, so the re-scored baseline accuracy (0.3305) matches the earlier `field-eval` figure exactly. Its macro-F1 re-scores at 0.3029 against 0.3018 in `results/plantdoc_eval.json`; two misclassified photos land in different wrong classes in this environment.

## 1–2. Field photos and backbone fine-tuning

Every run uses seed 42, 224-pixel inputs, batch 16, AdamW, at most 12 epochs with early stopping on validation macro-F1 (patience 4). "Last 2 stages trained" unfreezes the last two trunk stages and the final 1×1 convolution at learning rate 1e-4, with the head at 1e-3; BatchNorm statistics stay frozen. Validation for PlantVillage-only runs is PlantVillage val; mixed runs use PlantVillage val plus the PlantDoc validation slice.

| Run | Backbone | Train data | Trunk | Trainable params | PV test acc | PV test macro-F1 | PlantDoc test acc | PlantDoc test macro-F1 | Epochs | Train time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_frozen_mnv3` | MobileNetV3-Small | PlantVillage | frozen | head only | 0.8438 | 0.8445 | 0.2161 | 0.2071 | 12 | see README |
| `baseline_frozen_b0` | EfficientNet-B0 | PlantVillage | frozen | head only | 0.8586 | 0.8566 | 0.3305 | 0.3029 | 12 | see README |
| `pv_finetune_mnv3` | MobileNetV3-Small | PlantVillage | last 2 stages trained | 1,358,798 | 0.8997 | 0.8980 | 0.1653 | 0.1519 | 12 | 407 s |
| `pv_finetune_b0` | EfficientNet-B0 | PlantVillage | last 2 stages trained | 3,178,562 | 0.9178 | 0.9165 | 0.2839 | 0.2666 | 12 | 566 s |
| `plantdoc_finetune_b0` | EfficientNet-B0 | PlantDoc | last 2 stages trained | 3,178,562 | 0.3289 | 0.2845 | 0.6102 | 0.6028 | 12 | 789 s |
| `mixed_frozen_b0` | EfficientNet-B0 | PlantVillage + PlantDoc | frozen | 48,678 | 0.8355 | 0.8341 | 0.5678 | 0.5565 | 12 | 1173 s |
| `mixed_finetune_mnv3` | MobileNetV3-Small | PlantVillage + PlantDoc | last 2 stages trained | 1,358,798 | 0.8898 | 0.8893 | 0.5212 | 0.5109 | 12 | 453 s |
| `mixed_finetune_b0` | EfficientNet-B0 | PlantVillage + PlantDoc | last 2 stages trained | 3,178,562 | 0.8898 | 0.8905 | 0.5763 | 0.5696 | 12 | 1530 s |

Train time is wall-clock on the shared machine while other jobs were running, so treat it as rough.

What the table shows:

- **Fine-tuning the trunk on lab photos** (`pv_finetune_b0`) lifts PlantVillage test accuracy from 0.8586 to 0.9178, but PlantDoc accuracy falls from 0.3305 to 0.2839. The model fits the plain-background look more tightly.
- **Adding PlantDoc training photos** is what moves field accuracy. With the trunk still frozen, PlantDoc accuracy rises to 0.5678 (`mixed_frozen_b0`).
- **Both together** (`mixed_finetune_b0`) gives the best balance: 0.5763 on PlantDoc and 0.8898 on PlantVillage. This is the checkpoint the app now loads (`models/leaflens_field.pt`).
- `plantdoc_finetune_b0` scores highest on PlantDoc (0.6102) but drops to 0.3289 on PlantVillage, so it was not deployed.
- MobileNetV3-Small follows the same pattern at lower field accuracy (0.5212 for the mixed fine-tune).

### Train/test overlap check

PlantDoc photos were collected from the web, so the same picture can appear in both splits. A 64-bit difference hash finds **16** of the 236 test photos within 4 bits of a training photo (5 of them with the same label) ([`results/field/plantdoc_overlap.json`](../results/field/plantdoc_overlap.json)). Without those 16 photos the deployed model scores 0.5864 accuracy and 0.5680 macro-F1 on the remaining 220, and the frozen baseline 0.3364 / 0.3096, so the gain does not come from duplicates.

## 3. Lesion segmentation instead of the HSV rule

A small U-Net (ImageNet MobileNetV3-Large encoder, 4.58 M parameters) predicts lesion pixels. All 115 PlantSeg disease ids are merged into one lesion class. Scores are on the full PlantSeg test split (2,295 photos) at 256×256, threshold 0.5. "Pixel-pooled" sums true and false positives over all test pixels; "per image" averages the score of each photo (a photo with no lesion in either mask counts as 1).

| Method | Test images | Dice (pixel-pooled) | IoU (pixel-pooled) | Mean Dice per image | Mean IoU per image | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HSV colour rule (old) | 2295 | 0.2740 | 0.1587 | 0.2451 | 0.1656 | 0.2634 | 0.2855 |
| U-Net v1, PlantSeg only (not shipped) | 2295 | 0.7626 | 0.6163 | 0.6687 | 0.5516 | 0.7441 | 0.7821 |
| U-Net v2, + healthy negatives (shipped, fp16) | 2295 | 0.7603 | 0.6133 | 0.6723 | 0.5559 | 0.7091 | 0.8194 |

- **v1** trained from ImageNet weights on a random 4,000 of the 7,916 PlantSeg training photos for 5 epochs (4,292 s). Best validation Dice 0.7601.
- PlantSeg contains only diseased photos, and v1 marked most of every healthy leaf as lesion (table below). **v2** starts from v1 and trains 3 more epochs (753 s) on 2,000 other PlantSeg training photos plus the 1,222 healthy leaves with empty masks. Best validation Dice 0.7544. Test Dice moves from 0.7626 to 0.7603 while healthy leaves stop being flagged.
- The shipped file stores v2 in float16 (9.3 MB). The test row above was measured with those float16 weights; the float32 weights scored 0.7603 Dice as well.

### Healthy PlantVillage test leaves

The 192 healthy-class images in the PlantVillage test subset should have a severity near zero ([`results/lesion/plantvillage_healthy_check.json`](../results/lesion/plantvillage_healthy_check.json)).

| Method | Healthy test leaves | Mean severity | Median | Share < 5% | Share > 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| HSV colour rule (old) | 192 | 12.53% | 5.39% | 46.4% | 15.1% |
| U-Net v1 (not shipped) | 192 | 64.15% | 75.72% | 6.8% | 83.9% |
| U-Net v2 (shipped) | 192 | 0.19% | 0.00% | 99.5% | 0.0% |

**Severity** in the app is lesion pixels ÷ leaf pixels. PlantSeg has no leaf outlines, so the leaf mask is the old colour leaf mask joined with the predicted lesion pixels. The percentage is still an estimate: there is no ground-truth severity to score it against, only the lesion masks above.

## 4. Calibration and rejection

A single temperature T is fitted by minimising negative log-likelihood on the validation logits (PlantVillage val plus the PlantDoc validation slice, 807 images) and applied unchanged to the test logits. Expected calibration error uses 15 equal-width bins on the top-class probability ([`results/reliability.json`](../results/reliability.json)).

| Run | T | ECE PV test before → after | ECE PlantDoc test before → after | ECE both before → after | NLL both before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_frozen_mnv3` | 1.759 | 0.0298 → 0.1982 | 0.3699 → 0.1455 | 0.1007 → 0.1085 | 1.4403 → 1.3332 |
| `baseline_frozen_b0` | 1.533 | 0.0454 → 0.1792 | 0.2250 → 0.1063 | 0.0379 → 0.1123 | 1.1949 → 1.1773 |
| `pv_finetune_mnv3` | 3.013 | 0.0533 → 0.2200 | 0.6014 → 0.1862 | 0.1965 → 0.1140 | 2.0080 → 1.2973 |
| `pv_finetune_b0` | 2.255 | 0.0278 → 0.1356 | 0.3974 → 0.1364 | 0.1259 → 0.0773 | 1.3886 → 1.0690 |
| `plantdoc_finetune_b0` | 2.966 | 0.3902 → 0.0696 | 0.2201 → 0.1500 | 0.3417 → 0.0589 | 4.5765 → 2.5961 |
| `mixed_frozen_b0` | 0.962 | 0.0453 → 0.0362 | 0.1034 → 0.1128 | 0.0353 → 0.0379 | 0.8120 → 0.8135 |
| `mixed_finetune_mnv3` | 1.596 | 0.0445 → 0.0203 | 0.2502 → 0.1700 | 0.1008 → 0.0375 | 0.8184 → 0.6825 |
| `mixed_finetune_b0` | 1.486 | 0.0460 → 0.0194 | 0.2472 → 0.1607 | 0.1010 → 0.0470 | 0.7008 → 0.5985 |

For the deployed model, ECE over both test sets falls from 0.1010 to 0.0470, and NLL from 0.7008 to 0.5985. Temperature scaling does not help every model: the PlantVillage-only baselines are well calibrated on lab photos and badly over-confident on field photos, and one T fitted on a mix of both makes the lab side worse (ECE on both test sets 0.0379 → 0.1123 for the frozen EfficientNet baseline). A single temperature cannot fix a model that is wrong in two different ways.

<p align="center">
  <img src="../results/field/mixed_finetune_b0/reliability.png" alt="Reliability diagram of the deployed model before and after temperature scaling" width="720">
</p>

### Rejection threshold

The app now rejects a photo when the temperature-scaled top probability is below a threshold chosen to keep 95% of validation images. For the deployed model that is **0.3486** (T = 1.486). Both values are stored inside `models/leaflens_field.pt` and read by the app and API.

| Run | Threshold | Set | Images | Accepted | Accuracy (all) | Accuracy (accepted) | Rejected | AUROC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_finetune_b0` | 0.3486 | pv_test | 608 | 97.7% | 0.8898 | 0.9024 | 14 | |
| `mixed_finetune_b0` | 0.3486 | pd_test | 236 | 90.7% | 0.5763 | 0.6215 | 22 | |
| `mixed_finetune_b0` | 0.3486 | both_tests | 844 | 95.7% | 0.8021 | 0.8280 | 36 | |
| `mixed_finetune_b0` | 0.3486 | imagenette_val (OOD) | 3925 | 13.9% | | | 3381 (86.1%) | 0.9801 |
| `mixed_finetune_b0` | 0.3486 | plantseg_uncovered_crops (OOD) | 1076 | 74.1% | | | 279 (25.9%) | 0.8151 |
| `baseline_frozen_b0` | 0.1631 | pv_test | 608 | 98.5% | 0.8586 | 0.8715 | 9 | |
| `baseline_frozen_b0` | 0.1631 | pd_test | 236 | 91.9% | 0.3305 | 0.3502 | 19 | |
| `baseline_frozen_b0` | 0.1631 | both_tests | 844 | 96.7% | 0.7109 | 0.7328 | 28 | |
| `baseline_frozen_b0` | 0.1631 | imagenette_val (OOD) | 3925 | 49.7% | | | 1974 (50.3%) | 0.9088 |
| `baseline_frozen_b0` | 0.1631 | plantseg_uncovered_crops (OOD) | 1076 | 87.5% | | | 134 (12.5%) | 0.7785 |

AUROC is the probability that a test photo of a covered crop gets a higher calibrated confidence than the out-of-distribution photo. The far set (Imagenette, no plants) is mostly rejected: 86.1% for the deployed model against 50.3% for the baseline at its own 95%-coverage threshold. Photos of other crops are harder: only 25.9% are rejected, so a diseased banana or wheat leaf will often still get a confident PlantVillage label. The leaf-area check in the app is a second, separate gate.

For comparison, the old rule (raw softmax below a hand-set 0.40, frozen baseline) kept 93.4% of PlantVillage test photos and 69.5% of PlantDoc test photos, and rejected 71.5% of Imagenette and 38.1% of the uncovered crops (`old_app_rule` in `results/reliability.json`). Its PlantDoc accuracy on accepted photos was 0.3841.

## 5. Running the app for real

- `pytest`: 27 tests pass offline; `ruff check src tests app.py scripts` is clean.
- Local run: `uvicorn leaflens.api:app` and `python app.py`, exercised by [`scripts/smoke_test.py`](../scripts/smoke_test.py) with real HTTP requests: `GET /health`, `/classes`, `/docs`, `/openapi.json`; `POST /predict` for the 8 example leaves, 4 PlantDoc test photos, 1 Imagenette photo, a text file (400) and an empty upload (400); and a Gradio "Diagnose" call through `gradio_client`. 21 of 21 checks passed.
- Docker: `docker build -t leaflens .` succeeded (2.17 GB image, CPU PyTorch wheels). One container ran the Gradio app on port 7860 and a second ran `uvicorn` on port 8000 from the same image. The same smoke test passed 21 of 21 against the containers ([`results/app_smoke_docker.json`](../results/app_smoke_docker.json)); `/health` reported both the classifier and the lesion network loaded. The daemon ran with the `vfs` storage driver and host networking.
- Not done: a live webcam session in a browser, and a deployment to a hosted service.

### CPU latency of the new models

Batch 1, 4 threads, measured on the training machine after training finished ([`results/field/latency.json`](../results/field/latency.json)). The classifier has the same architecture as before; the different number reflects a different machine load, not a slower model.

| Model | Runtime | Mean | p50 | p95 |
| --- | --- | ---: | ---: | ---: |
| EfficientNet-B0 field classifier | ONNX Runtime | 4.20 ms | 3.62 ms | 5.83 ms |
| EfficientNet-B0 field classifier | PyTorch | 10.80 ms | 10.21 ms | 13.83 ms |
| Lesion U-Net (256×256) | PyTorch | 22.36 ms | 21.32 ms | 32.06 ms |

## What was scaled down or not done

- CPU only. Fine-tuning covers the last two trunk stages, not the whole network, for at most 12 epochs, on the same 1,824-image PlantVillage subset.
- One seed per configuration. No confidence intervals; PlantDoc test classes have 4 to 12 photos each, so differences of a few points are within noise.
- The lesion network used 4,000 (v1) and then 2,000 (v2) of the 7,916 PlantSeg training photos, at 256×256.
- No ground-truth leaf masks, so severity itself is not scored; only lesion masks are.
- PlantSeg is CC BY-NC-ND 4.0. The lesion weights are shared for non-commercial, educational use.
- No webcam test and no hosted deployment.

## Reproduce

```bash
leaflens prepare-data                      # PlantDoc, PlantSeg, healthy negatives
leaflens field-score --checkpoint models/efficientnet_b0.pt --config configs/field/base.yaml --output results/field/baseline_frozen_b0
leaflens field-train --config configs/field/mixed_finetune_b0.yaml   # and the other configs/field/*.yaml
leaflens lesion-baseline
leaflens train-lesion --epochs 5 --threads 4 --train-limit 4000 --checkpoint runs/lesion/lesion_unet_v1_fp32.pt --out-dir results/lesion_v1
leaflens train-lesion --epochs 3 --train-limit 2000 --train-seed 7 --healthy-negatives \
  --init-checkpoint runs/lesion/lesion_unet_v1_fp32.pt --lr 3e-4 --encoder-lr 1e-4 --checkpoint runs/lesion/lesion_unet_v2.pt
leaflens reliability --deploy mixed_finetune_b0
python scripts/package_field_model.py --experiment mixed_finetune_b0
python scripts/plantdoc_overlap.py
python scripts/lesion_healthy_check.py --checkpoint models/lesion_unet.pt
python scripts/results_tables.py
```

The PlantVillage-only and MobileNetV3 field runs need `results/split_manifest.json`, which is committed. The Imagenette check expects `imagenette2-160/val` under `$LEAFLENS_DATA`.

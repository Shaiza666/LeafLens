# LeafLens

**Snap a leaf, get a diagnosis:** deep learning plant disease detection with heatmaps showing the infected area, a severity estimate, and treatment advice in English and Urdu.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![checks](https://img.shields.io/badge/checks-ruff%20%2B%20pytest-2F6F4E)](.github/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-8A9A5B)](LICENSE)

LeafLens is a small, runnable plant-pathology demo. You upload one leaf. A transfer-learned classifier returns the top three of 38 PlantVillage classes, a Grad-CAM heatmap, a colour-based estimate of how much of the leaf looks unlike healthy green, and a treatment card in English or Urdu. A PDF report packages the same reading. Every number in the tables below is rounded from a file in [`results/`](results/) produced by the training and export commands in this repo.

<p align="center">
  <img src="docs/images/app_diagnosis.png" alt="LeafLens diagnosis for cedar apple rust, with a Grad-CAM overlay and an English treatment card" width="860">
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Short capture of the app: upload, diagnosis, Urdu card, and a rejected grey frame" width="640">
</p>

## What you get

- Two ImageNet backbones, MobileNetV3-Small and EfficientNet-B0, with the trunk frozen and only the head trained. The machine used for the published run has no GPU.
- A fixed, leaf-grouped train/validation/test split. No `leaf_id` is shared across the three subsets, and test rows are taken only from the mirror's held-out split.
- Grad-CAM on the last convolutional map, drawn in red on the strongest regions.
- A severity percentage from a fixed HSV rule, described in the app as a heuristic.
- Rejection of low-confidence scores and of frames that do not contain enough leaf-like colour.
- 38 disease cards with symptoms, cause, organic steps, chemical options, and prevention, in English and in Urdu script. Doses are omitted. The card tells you to confirm with a local agriculture extension officer.
- Gradio UI (upload and webcam), FastAPI `POST /predict`, ONNX export, a PDF report, and a Dockerfile.
- An offline pytest suite that uses a tiny random network and does not download the dataset.

## Architecture

```mermaid
flowchart LR
  photo[Leaf photo] --> app[Gradio or FastAPI]
  app --> gate[Leaf-area and confidence checks]
  app --> net[Frozen ImageNet trunk plus trained head]
  net --> top3[Top 3 of 38 classes]
  net --> cam[Grad-CAM]
  app --> sev[HSV severity heuristic]
  top3 --> kb[English and Urdu cards]
  top3 --> pdf[PDF report]
  cam --> pdf
  sev --> pdf
```

## Results

Published run: CPU, CUDA unavailable, mixed precision off, seed 42, input 224 pixels, 12 epochs, AdamW at learning rate 0.001. The convolutional trunk and batch-norm layers stayed at their ImageNet initialization (`freeze_backbone: true` in the configs). Only the classification head was trained: 48,678 parameters for EfficientNet-B0 and 38,950 for MobileNetV3-Small.

The subset is stratified and leaf-grouped: **1,824 train / 456 val / 608 test** images, capped at 48 / 12 / 16 images per class and at 3 images per leaf. The source mirror has **54,304** images. These scores are for that subset, on the held-out leaves.

| Backbone | Parameters | Test accuracy | Test macro-F1 | Best val macro-F1 | Train time |
| --- | ---: | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 4,056,226 | 0.8586 | 0.8566 | 0.9159 | 331 s |
| MobileNetV3-Small | 1,556,806 | 0.8438 | 0.8445 | 0.8757 | 141 s |

Accuracy and macro-F1 are rounded to 4 decimal places from [`results/comparison.json`](results/comparison.json). EfficientNet-B0 is the checkpoint the app loads. Every test class has support 16. The lowest per-class F1 in [`results/efficientnet_b0/classification_report.json`](results/efficientnet_b0/classification_report.json) is tomato early blight at 0.500.

<p align="center">
  <img src="results/efficientnet_b0/training_curves.png" alt="EfficientNet-B0 training loss and validation accuracy and macro-F1 across 12 epochs" width="720">
</p>

<p align="center">
  <img src="results/efficientnet_b0/confusion_matrix.png" alt="Confusion matrix on the 608-image test subset" width="640">
</p>

### CPU latency

Batch 1, 224×224, after warmup. ONNX Runtime `CPUExecutionProvider`, 10 warmup runs and 40 timed runs. PyTorch timings use 5 warmup runs and 20 timed runs. Values are rounded to 2 decimal places from [`results/latency.json`](results/latency.json).

| Backbone | ONNX mean | ONNX p50 | ONNX p95 | PyTorch mean |
| --- | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | 3.24 ms | 3.18 ms | 3.57 ms | 8.33 ms |
| MobileNetV3-Small | 0.83 ms | 0.82 ms | 0.88 ms | 3.45 ms |

On one standard-normal input (seed 0), the EfficientNet ONNX logits match PyTorch with a maximum absolute error of 2.98e-6 ([`results/onnx_agreement.json`](results/onnx_agreement.json)).

### Field photos (PlantDoc)

The same EfficientNet head, with no further training, was scored on the PlantDoc test split from `geraldmc/plantdoc-full` at revision `v0.1.0`. All 28 PlantDoc labels were mapped by hand onto PlantVillage classes. **236** images were scored. Accuracy **0.3305**, macro-F1 **0.3018** ([`results/plantdoc_eval.json`](results/plantdoc_eval.json)). Cherry leaves and bell-pepper leaf spots are approximate matches. Per-class PlantDoc test counts are small, so treat 0.3305 as a domain-shift check on field photos, alongside the lab-subset table above.

## Grad-CAM examples

Red marks the regions that most influenced the top class. These eight leaves are test-split images the EfficientNet head classified correctly. Captions and confidences are in [`docs/images/gradcam_captions.json`](docs/images/gradcam_captions.json).

<p align="center">
  <img src="docs/images/gradcam_02_apple_cedar_apple_rust.jpg" alt="Cedar apple rust leaf with Grad-CAM in red over the lesions" width="280">
  <img src="docs/images/gradcam_01_apple_black_rot.jpg" alt="Apple black rot leaf with Grad-CAM" width="280">
  <img src="docs/images/gradcam_05_cherry_powdery_mildew.jpg" alt="Cherry powdery mildew leaf with Grad-CAM" width="280">
</p>

On the cherry powdery-mildew example the classifier confidence in that file is 0.998, while the colour heuristic reports 1.72% of the leaf unlike healthy green. White mildew often stays inside the green hue band, so the percentage and the class name can disagree. That disagreement is why the app prints the method next to the number.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python app.py
```

The app listens on [http://127.0.0.1:7860](http://127.0.0.1:7860). Example leaves ship in `examples/`. Weights ship in `models/`, so a clone can diagnose without training.

Train again on the same manifest (the first run writes `results/split_manifest.json`; later runs reuse it):

```bash
leaflens download-data
leaflens train --config configs/mobilenetv3_small.yaml
leaflens train --config configs/efficientnet_b0.yaml
leaflens export --checkpoint models/efficientnet_b0.pt --output models/efficientnet_b0.onnx
leaflens predict --image examples/02_apple_cedar_apple_rust.jpg
```

`make test` runs the offline suite. `make lint` runs Ruff.

## API

```bash
uvicorn leaflens.api:app --host 0.0.0.0 --port 8000
curl -F "file=@examples/02_apple_cedar_apple_rust.jpg" http://127.0.0.1:8000/predict
```

| Method | Path | Behaviour |
| --- | --- | --- |
| `GET` | `/health` | Reports whether a checkpoint loaded. |
| `GET` | `/classes` | The 38 class names, in model order. |
| `POST` | `/predict` | Multipart field `file`. Top-3, severity, both languages, and a base64 Grad-CAM PNG. |

Missing weights return HTTP 503 with a plain explanation. An unreadable upload returns HTTP 400.

## Docker

```bash
docker build -t leaflens .
docker run --rm -p 7860:7860 leaflens
```

The image is large because it installs PyTorch. This environment has no Docker daemon, so the image was not built here. The Dockerfile copies `app.py`, the package, the fonts, the example leaves, and `models/`.

## Project layout

```text
app.py                 Hugging Face Spaces entry. Exposes `demo`.
configs/               YAML for the two backbones. Same data split.
src/leaflens/          Package: data, training, Grad-CAM, UI, API, CLI.
src/leaflens/knowledge/diseases.json
models/                Committed checkpoints and the EfficientNet ONNX file.
results/               Metrics, curves, confusion matrix, manifest, PlantDoc.
examples/              Leaves the app offers as examples.
docs/images/           Grad-CAM stills and screenshots of the running app.
tests/                 Offline pytest. No dataset download.
```

CLI commands: `train`, `evaluate`, `predict`, `export`, `download-data`, `field-eval`, `app`, `serve`.

## Dataset

Training images are the color PlantVillage set as released by [geraldmc/plantvillage-full](https://huggingface.co/datasets/geraldmc/plantvillage-full) at revision `v0.1.0` (54,304 images, 38 classes, CC0 1.0). That release repackages `spMohanty/PlantVillage-Dataset` and adds a leaf-grouped 80/20 split. Cite the original paper:

> Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

The upstream folder count is 54,304, one image more than the 54,303 reported in the paper. Leaf grouping does not cover every class: the mirror's card notes that tomato target spot is effectively ungrouped. This project's split still refuses to place one `leaf_id` in two subsets.

Field images are [geraldmc/plantdoc-full](https://huggingface.co/datasets/geraldmc/plantdoc-full) revision `v0.1.0`, CC BY 4.0, a mirror of the PlantDoc classification set (Singh et al., 2020).

PlantVillage leaves were photographed on plain backgrounds in controlled light. A high score there is a score on that setup.

## Limitations

- The published models saw 1,824 training images, with the trunk frozen. A GPU fine-tune on all 43,356 training rows of the mirror would be a different model.
- Under the hand-made label map, PlantDoc accuracy is 0.3305. That is the field-photo measurement for this checkpoint.
- Severity is the share of leaf-like pixels outside a fixed green hue band. Veins, gloss, shadow, yellow cultivars, and white mildew all move it. It is not a measured lesion area.
- Grad-CAM shows where this network looked. It is not a clinician's outline of infected tissue.
- The cards name organisms and the kinds of products extension services discuss. They are educational. They are not a spray prescription, and they leave the rate on the product label.
- Several tomato leaf diseases remain easy to confuse at 16 test images per class. Early blight's F1 on this subset is 0.5.
- Urdu in the PDF is shaped with a Naskh font so it can be embedded offline. The in-app card uses the browser's Urdu text layout.

## Possible extensions

- Unfreeze the trunk and train on the full leaf-grouped split with a GPU.
- Fine-tune on field photographs and report that split separately.
- Replace the HSV percentage with a segmentation model, and keep the heuristic as a baseline.
- Calibrate the softmax so the rejection threshold is a measured false-accept rate.
- Export a smaller mobile graph once the field accuracy is worth deploying.

## Hugging Face Spaces

The root `app.py` builds a Gradio `demo`. A Space needs that file, `requirements.txt`, and the committed `models/` weights. In the Space settings choose the Gradio SDK. The app reads `results/comparison.json` and loads `models/efficientnet_b0.pt`. Startup without that file still renders the UI and tells the visitor that diagnosis is off.

```text
sdk: gradio
app_file: app.py
```

## License

Code is MIT. See [LICENSE](LICENSE).

The bundled Noto Sans and Noto Naskh Arabic fonts are under the SIL Open Font License 1.1 ([`assets/fonts/OFL.txt`](assets/fonts/OFL.txt)). PlantVillage images in the mirror used here are CC0. PlantDoc images are CC BY 4.0 and are not redistributed in this repository; only the evaluation summary is stored.

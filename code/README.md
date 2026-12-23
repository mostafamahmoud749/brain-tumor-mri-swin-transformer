# Brain Tumor Classification from MRI Scans (Swin Transformer + BDNeuro-MRI)

PyTorch implementation of transfer learning with a **Hierarchical Vision Transformer (Swin Transformer)** for 4-class clinical brain tumor classification (**Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**) trained and evaluated on the deduplicated **BDNeuro-MRI** dataset.

## Highlights

- **98.31% held-out test accuracy** (`874 / 889` scans), **0.9808 Macro-F1** (**0.9831 Weighted F1**), and **0.9978 Macro-AUROC** using fine-tuned **Swin-Tiny (`swin_t`, 27.5M parameters)** — matching fine-tuned DenseNet121 and approaching Swin-Base (`98.54%`) with a 3× smaller backbone.
- **100.0% recall on Pituitary Tumor** (`222 / 222` test scans).
- **5 / 5 correct** on completely unseen external clinical MRI scans from Wikimedia Commons (`input_images/`).
- Supports **`swin_t` (Swin-Tiny)**, **`swin_s` (Swin-Small)**, and **`swin_b` (Swin-Base)** out of the box.

---

## Methodology & Pipeline

1. **Preprocessing & Augmentation** ([`src/dataset.py`](src/dataset.py)):
   - Consistent 3-channel RGB conversion (handles grayscale `L`, `RGB`, and `RGBA` slices).
   - Bicubic resize to `224×224` and ImageNet channel-wise normalization.
   - Training-only augmentations: random horizontal flip (`p=0.5`), mild rotation (`±15°`), and affine translation/scale (`±8%` shift, `0.95–1.05` scale); validation and test splits remain completely untouched.
2. **Architecture Adaptation** ([`src/model.py`](src/model.py)):
   - ImageNet-1K pretrained Swin Transformer (`torchvision.models`).
   - Classification head replaced with `Dropout(p=0.2) -> Linear(in_features, 4)`.
3. **Optimization & Regularization** ([`train.py`](train.py)):
   - `AdamW` with differential learning rates (`1e-4` backbone / `5e-4` head for `swin_t`), `weight_decay=0.05` (excluded on biases, normalization layers, and relative position bias tables).
   - 2-epoch linear warmup + cosine learning-rate decay down to `1e-6`, gradient norm clipping (`1.0`), and label-smoothed cross-entropy (`label_smoothing=0.1`).
   - Automatic precision selection (`FP32` on Pascal `sm_61` GPUs without Tensor Cores; `FP16 AMP` on Volta+ `sm_70+`).

---

## Held-Out Test Set Results (`swin_t`, `n = 889`)

Trained on an NVIDIA Quadro P4000 (20 epochs, 33.2 min; best validation epoch 20 with **98.65%** val accuracy / **0.9857** val Macro-F1):

| Metric | Held-Out Test Score |
| :--- | ---: |
| **Test Accuracy** | **98.31%** (`874 / 889`) |
| **Macro Precision** | **0.9791** |
| **Macro Recall** | **0.9827** |
| **Macro F1-Score** | **0.9808** |
| **Weighted F1-Score** | **0.9831** |
| **Macro AUROC (OvR)** | **0.9978** |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | AUROC | Support |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Glioma** | 0.9938 | 0.9787 | 0.9862 | 0.9949 | 328 |
| **Meningioma** | 0.9818 | 0.9774 | 0.9796 | 0.9984 | 221 |
| **No Tumor** | 0.9583 | 0.9746 | 0.9664 | 0.9984 | 118 |
| **Pituitary Tumor** | 0.9823 | 1.0000 | 0.9911 | 0.9995 | 222 |

### Visualizations

![Training Curves](outputs/swin_t_bdneuro/training_curves.png)

| 4×4 Confusion Matrix | Multi-Class ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](outputs/swin_t_bdneuro/confusion_matrix.png) | ![ROC Curves](outputs/swin_t_bdneuro/roc_curves.png) |

![Benchmark Comparison](outputs/swin_t_bdneuro/benchmark_comparison.png)

<details>
<summary><strong>Error Analysis — All 15 Misclassified Held-Out Test Scans</strong></summary>

![Error Analysis Grid](outputs/swin_t_bdneuro/error_analysis_grid.png)

</details>

### External Unseen Scan Check (`input_images/`)

Tested on 5 clean, unannotated clinical brain MRI scans from Wikimedia Commons (completely external to BDNeuro-MRI):

| Image | Source Diagnosis | Prediction | Confidence |
| :--- | :--- | :--- | ---: |
| `01_glioma_axial.jpg` | Glioblastoma (T1+contrast, axial) | **Glioma** | 89.62% |
| `02_glioma_sagittal.jpg` | Glioblastoma (T1+contrast, sagittal) | **Glioma** | 89.60% |
| `03_meningioma_axial.jpg` | Sphenoid wing meningioma (T1+contrast, axial) | **Meningioma** | 93.00% |
| `04_normal_brain_sagittal.jpg` | Healthy brain (sagittal) | **No Tumor** | 93.59% |
| `05_normal_brain_axial.jpg` | Healthy brain (T1, axial) | **No Tumor** | 93.34% |

---

## Setup

### 1. Create Environment & Install Dependencies (Python 3.15)

Using standard `pip`:

```bash
python -m pip install -r requirements.txt
```

Or using `uv` with a local virtual environment:

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

*(Uses Python 3.15 with PyTorch ≥ 2.15 and torchvision ≥ 0.29. On Linux machines without a CUDA 13–compatible GPU — including legacy Pascal `sm_61` GPUs — install CPU wheels with `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision` and then install the remaining packages from `requirements.txt`.)*

### 2. Download the Trained Checkpoint (`v1.0` Release)

Because the trained model checkpoint (`best_model.pt`, 105 MB) exceeds GitHub's 100 MB per-file git limit, it is hosted on the [**v1.0 GitHub Release**](https://github.com/mostafamahmoud749/brain-tumor-mri-swin-transformer/releases/tag/v1.0):

```bash
mkdir -p outputs/swin_t_bdneuro
curl -L -o outputs/swin_t_bdneuro/best_model.pt \
  https://github.com/mostafamahmoud749/brain-tumor-mri-swin-transformer/releases/download/v1.0/best_model.pt
```

### 3. Download the Dataset (Required Only for Evaluation / Retraining)

Download **BDNeuro-MRI (Version 9)** from Mendeley Data:
- URL: https://data.mendeley.com/datasets/zwr4ntf94j
- DOI: `10.17632/zwr4ntf94j.9` (License: CC BY 4.0)

Extract it so the split directories are located at:
```text
BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI/
└── Brain_Tumor_MRI_Dataset_Final/
    ├── train/  (glioma, meningioma, no_tumor, pituitary — 4,160 images)
    ├── val/    (892 images)
    └── test/   (889 images)
```
*(Or pass `--data-dir /path/to/Brain_Tumor_MRI_Dataset_Final` to `train.py` / `evaluate.py`.)*

---

## Quick Commands (`./run.sh`)

Drop any MRI scan(s) (`.jpg`, `.png`, etc.) into `input_images/` and run:

```bash
./run.sh predict              # Predict on every image inside input_images/
./run.sh predict scan.jpg     # Predict on a specific image
./run.sh test                 # Evaluate on the 889-scan held-out test set
./run.sh train                # Retrain Swin-Tiny (~33 min on Quadro P4000)
./run.sh train-base           # Train Swin-Base (~1.7 hr on Quadro P4000)
```

## Advanced CLI Usage

```bash
# Train Swin-Tiny or Swin-Base with custom hyperparameters
.venv/bin/python train.py --model swin_t --run-name swin_t_bdneuro --epochs 20 --batch-size 32 --grad-accum 1 --lr 1e-4
.venv/bin/python train.py --model swin_b --run-name swin_b_bdneuro --epochs 20 --batch-size 16 --grad-accum 2 --lr 5e-5

# Evaluate a checkpoint (add --tta for horizontal-flip test-time augmentation)
.venv/bin/python evaluate.py --checkpoint outputs/swin_t_bdneuro/best_model.pt --split test

# Predict on specific image(s) or a folder with optional JSON output
.venv/bin/python predict.py --checkpoint outputs/swin_t_bdneuro/best_model.pt input_images/ --json-out predictions.json
```

---

## Project Structure

```text
.
├── src/
│   ├── config.py        # Paths, constants, published benchmarks, TrainConfig
│   ├── dataset.py       # Transforms, RGB loader, deterministic DataLoaders
│   ├── model.py         # Swin-Tiny / Swin-Small / Swin-Base + Dropout-Linear head
│   ├── metrics.py       # Accuracy, Macro-F1, Macro-AUROC, confusion matrix, error tables
│   └── visualize.py     # Training curves, CM heatmap, ROC curves, error grid, benchmarks
├── input_images/        # Drop MRI scans here for `./run.sh predict` (5 sample scans included)
├── outputs/
│   └── swin_t_bdneuro/  # Saved plots, training history, and held-out test metrics
├── train.py             # End-to-end fine-tuning + held-out test evaluation
├── evaluate.py          # Standalone checkpoint evaluation & error analysis
├── predict.py           # Inference on single MRI scan(s) or a folder
├── run.sh               # Short command wrapper
└── requirements.txt
```

## References

- **BDNeuro-MRI Dataset**: Hira, M. I. K. et al. (2026), *BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification*, Mendeley Data, V9, DOI: `10.17632/zwr4ntf94j.9`.
- **Swin Transformer**: Liu, Z. et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021 ([arXiv:2103.14030](https://arxiv.org/abs/2103.14030)).
- **Sample external MRI scans** in `input_images/`: Open-license clinical MRI scans from Wikimedia Commons (Dr. Martin Hellerhoff et al.).

# Brain Tumor Classification from MRI Scans (Swin Transformer + BDNeuro-MRI)

PyTorch implementation of transfer learning with a **Hierarchical Vision Transformer (Swin Transformer)** for 4-class clinical brain tumor classification (**Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**) trained and evaluated on the deduplicated **BDNeuro-MRI** dataset.

**Reports:** [Full Technical Report (PDF)](Brain_Tumor_MRI_Swin_Transformer_Report.pdf) · [Report Supplement (PDF)](Brain_Tumor_MRI_Swin_Transformer_Report_Supplement.pdf) · [Trained Checkpoint (`v1.0` Release)](https://github.com/mostafamahmoud749/brain-tumor-mri-swin-transformer/releases/tag/v1.0)

## Highlights

- **98.31% held-out test accuracy** (`874 / 889` scans), **0.9808 Macro-F1** (**0.9831 Weighted F1**), and **0.9978 Macro-AUROC** using fine-tuned **Swin-Tiny (`swin_t`, 27.5M parameters)** — matching fine-tuned DenseNet121 and approaching Swin-Base (`98.54%`) with a 3× smaller backbone.
- **100.0% recall on Pituitary Tumor** (`222 / 222` held-out test scans).
- **5 / 5 correct** on completely unseen external clinical MRI scans from Wikimedia Commons (`code/input_images/`).
- Supports **`swin_t` (Swin-Tiny)**, **`swin_s` (Swin-Small)**, and **`swin_b` (Swin-Base)** out of the box.

---

## Methodology & Pipeline

1. **Preprocessing & Augmentation** ([`code/src/dataset.py`](code/src/dataset.py)):
   - Consistent 3-channel RGB conversion (handles grayscale `L`, `RGB`, and `RGBA` slices).
   - Bicubic resize to `224×224` and ImageNet channel-wise normalization.
   - Training-only augmentations: random horizontal flip (`p=0.5`), mild rotation (`±15°`), and affine translation/scale (`±8%` shift, `0.95–1.05` scale); validation and test splits remain completely untouched.
2. **Architecture Adaptation** ([`code/src/model.py`](code/src/model.py)):
   - ImageNet-1K pretrained Swin Transformer (`torchvision.models`).
   - Classification head replaced with `Dropout(p=0.2) -> Linear(in_features, 4)`.
3. **Optimization & Regularization** ([`code/train.py`](code/train.py)):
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

![Training Curves](code/outputs/swin_t_bdneuro/training_curves.png)

| 4×4 Confusion Matrix | Multi-Class ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](code/outputs/swin_t_bdneuro/confusion_matrix.png) | ![ROC Curves](code/outputs/swin_t_bdneuro/roc_curves.png) |

![Benchmark Comparison](code/outputs/swin_t_bdneuro/benchmark_comparison.png)

<details>
<summary><strong>Error Analysis — All 15 Misclassified Held-Out Test Scans</strong></summary>

![Error Analysis Grid](code/outputs/swin_t_bdneuro/error_analysis_grid.png)

</details>

### External Unseen Scan Check (`code/input_images/`)

Tested on 5 unannotated clinical brain MRI scans from Wikimedia Commons (completely external to BDNeuro-MRI):

| Image | Source Diagnosis | Prediction | Confidence |
| :--- | :--- | :--- | ---: |
| `01_glioma_axial.jpg` | Glioblastoma (T1+contrast, axial) | **Glioma** | 89.62% |
| `02_glioma_sagittal.jpg` | Glioblastoma (T1+contrast, sagittal) | **Glioma** | 89.60% |
| `03_meningioma_axial.jpg` | Sphenoid wing meningioma (T1+contrast, axial) | **Meningioma** | 93.00% |
| `04_normal_brain_sagittal.jpg` | Healthy brain (sagittal) | **No Tumor** | 93.59% |
| `05_normal_brain_axial.jpg` | Healthy brain (T1, axial) | **No Tumor** | 93.34% |

---

## Setup & Usage

### 1. Install Dependencies (Python 3.15)

```bash
python -m pip install -r code/requirements.txt
```

Or with `uv`:

```bash
cd code
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

*(Requires PyTorch ≥ 2.15 and TorchVision ≥ 0.29 on Python 3.15. For CPU-only installs on Linux, install CPU wheels via `--index-url https://download.pytorch.org/whl/cpu` first.)*

### 2. Download the Trained Checkpoint (`v1.0` Release)

The trained checkpoint (`best_model.pt`, 105 MB) is hosted on the [**v1.0 GitHub Release**](https://github.com/mostafamahmoud749/brain-tumor-mri-swin-transformer/releases/tag/v1.0):

```bash
mkdir -p code/outputs/swin_t_bdneuro
curl -L -o code/outputs/swin_t_bdneuro/best_model.pt \
  https://github.com/mostafamahmoud749/brain-tumor-mri-swin-transformer/releases/download/v1.0/best_model.pt
```

### 3. Download the Dataset (Required Only for Evaluation / Retraining)

Download **BDNeuro-MRI (Version 9)** from Mendeley Data (`DOI: 10.17632/zwr4ntf94j.9`, CC BY 4.0): https://data.mendeley.com/datasets/zwr4ntf94j

Extract so the splits live at:

```text
BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI/
└── Brain_Tumor_MRI_Dataset_Final/
    ├── train/  (glioma, meningioma, no_tumor, pituitary — 4,160 images)
    ├── val/    (892 images)
    └── test/   (889 images)
```

*(Or pass `--data-dir /path/to/Brain_Tumor_MRI_Dataset_Final` to `code/train.py` / `code/evaluate.py`.)*

### 4. Run Inference, Evaluation, or Retraining

From the repository root:

```bash
# Predict on all MRI scans in code/input_images/
python code/predict.py

# Predict on a single MRI scan
python code/predict.py code/input_images/01_glioma_axial.jpg

# Evaluate on the held-out test set (889 scans; add --tta for flip TTA)
python code/evaluate.py

# Retrain Swin-Tiny
python code/train.py --model swin_t --run-name swin_t_bdneuro --epochs 20 --batch-size 32 --grad-accum 1 --lr 1e-4
```

Or using the helper wrapper inside `code/`:

```bash
cd code
./run.sh predict              # Predict on every image in input_images/
./run.sh predict scan.jpg     # Predict on a specific image
./run.sh test                 # Evaluate on the 889-scan test set
./run.sh train                # Retrain Swin-Tiny
./run.sh train-base           # Train Swin-Base
```

---

## Repository Structure

```text
.
├── Brain_Tumor_MRI_Swin_Transformer_Report.pdf
├── Brain_Tumor_MRI_Swin_Transformer_Report_Supplement.pdf
├── Brain_Tumor_MRI_Swin_Transformer_Report.docx
└── code/
    ├── src/
    │   ├── config.py        # Paths, constants, published benchmarks, TrainConfig
    │   ├── dataset.py       # Transforms, RGB loader, deterministic DataLoaders
    │   ├── model.py         # Swin-Tiny / Swin-Small / Swin-Base + Dropout-Linear head
    │   ├── metrics.py       # Accuracy, Macro-F1, Macro-AUROC, confusion matrix, error tables
    │   └── visualize.py     # Training curves, CM heatmap, ROC curves, error grid, benchmarks
    ├── input_images/        # 5 external clinical MRI scans for inference demos
    ├── outputs/
    │   └── swin_t_bdneuro/  # Saved plots, training history, and held-out test metrics
    ├── train.py             # End-to-end fine-tuning + held-out test evaluation
    ├── evaluate.py          # Standalone checkpoint evaluation & error analysis
    ├── predict.py           # Inference on single MRI scan(s) or a folder
    ├── run.sh               # Command wrapper
    └── requirements.txt
```

## References

- **BDNeuro-MRI Dataset:** Hira, M. I. K. et al. (2026), *BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification*, Mendeley Data, V9, DOI: `10.17632/zwr4ntf94j.9`.
- **Swin Transformer:** Liu, Z. et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021 ([arXiv:2103.14030](https://arxiv.org/abs/2103.14030)).
- **Sample external MRI scans** in `code/input_images/`: Open-license clinical MRI scans from Wikimedia Commons (Dr. Martin Hellerhoff et al.).

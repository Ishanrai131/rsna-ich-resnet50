# RSNA Intracranial Hemorrhage Detection — Multi-Label ResNet-50

A complete, reproducible pipeline for detecting intracranial hemorrhage (ICH)
and its five subtypes on non-contrast head CT slices from the
[RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection)
dataset (25,000+ exams, 750,000+ labelled slices).

Each CT slice is converted to a 3-channel image with three standard CT
windows and classified by an ImageNet-pretrained 2D ResNet-50 with six
independent sigmoid outputs:

| Label | Meaning |
| --- | --- |
| `any` | any intracranial hemorrhage |
| `epidural` | epidural hemorrhage |
| `intraparenchymal` | intraparenchymal hemorrhage |
| `intraventricular` | intraventricular hemorrhage |
| `subarachnoid` | subarachnoid hemorrhage |
| `subdural` | subdural hemorrhage |

Highlights:

- **Strict patient-level split.** Slices are grouped by the DICOM `PatientID`
  and a patient (and all of their studies) goes to exactly one split. The
  training command refuses to run if any patient, study, series or slice
  appears in both sets.
- **Stratified by subtype.** Patients are stratified on their rarest
  hemorrhage subtype, so rare classes (e.g. epidural) are present in every
  split.
- **Reliability metrics.** Log loss (`any`, weighted and mean), per-label
  ROC-AUC and PR-AUC, Brier score, and **patient-level bootstrap 95%
  confidence intervals** for log loss and AUC.
- **Reproducible.** Fixed seeds, saved resolved config, saved split files,
  atomic checkpoints, resumable training.

## Status

This repository contains the code, unit tests, an end-to-end smoke test and a
Google Colab notebook ([`notebooks/colab_rsna_ich_resnet50.ipynb`](notebooks/colab_rsna_ich_resnet50.ipynb)).
It does **not** contain the dataset, trained weights, or metrics from the real
RSNA data. Run the five commands below on a machine with the DICOMs: build the
manifest, create the patient-level split, train, evaluate and predict. The
evaluation command writes `metrics.json`, `report.md` and `predictions.csv`
to the output folder.

The Colab notebook runs the same five commands on a free Colab GPU. It uses a
1.2 GB public subset of 33,825 RSNA slices with brain-windowed images, because
the full dataset (hundreds of GB) does not fit on a free Colab disk.

## Dataset setup

The data comes from the Kaggle competition *RSNA Intracranial Hemorrhage
Detection* (see the [RSNA data card](https://github.com/RSNA/AI-Challenge-Data)
for terms: non-commercial research use only). Because the files are large,
verify download on the original Kaggle page or an official RSNA mirror.

Expected layout (DICOMs can be in one flat folder or in nested
sub-folders; the manifest builder searches recursively for `*.dcm`):

```
data/
├── stage_2_train.csv            # columns: ID,Label  (6 rows per slice)
└── stage_2_train_images/        # DICOM slices, e.g. ID_000012eaf.dcm
```

`ID` in `stage_2_train.csv` is `<SOPInstanceUID>_<subtype>`; the manifest
builder joins it with the `SOPInstanceUID` of each DICOM file, and reads
`PatientID`, `StudyInstanceUID` and `SeriesInstanceUID` from the DICOM
headers. Duplicate rows are dropped and `any` is repaired to be true whenever
a subtype is true (the challenge definition).

## Install

Python 3.9+ is required. PyTorch with CUDA is strongly recommended for
training (CPU works for the smoke test only).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

The ImageNet-1K V2 weights of ResNet-50 (~100 MB) are downloaded by
`torchvision` on the first training run. Use `--no-pretrained` for offline runs.

## Run on Google Colab (free GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishanrai131/rsna-ich-resnet50/blob/main/notebooks/colab_rsna_ich_resnet50.ipynb)

Open [`notebooks/colab_rsna_ich_resnet50.ipynb`](notebooks/colab_rsna_ich_resnet50.ipynb) in
Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**.
A full run usually takes about 30–60 minutes and about 10 GB of disk. The notebook:

1. clones this repository and installs it;
2. downloads a public **1.2 GB subset of 33,825 real RSNA slices**
   (`toufiqmusah/rsna-medcial-imaging-subsets` on Hugging Face) and joins it
   with the original RSNA patient/study IDs (`ianpan/rsna-intracranial-hemorrhage-16bit-png`,
   file `slice_labels.csv`);
3. writes the slices as DICOM + `stage_2_train.csv` in the layout above;
4. runs the five commands (`manifest`, `split`, `train`, `evaluate`, `predict`)
   on the T4 GPU and prints the validation log loss and per-subtype ROC-AUC
   with 95% confidence intervals.

The full dataset (hundreds of GB) does not fit on a free Colab disk, and the
public subset has only **brain-windowed** 8-bit PNG images. The notebook
stores them as HU in `[0, 80]` and trains with the brain window on all three
channels (`--set data.windows=[[40,80],[40,80],[40,80]]`). Use your own full
DICOMs (for example from Google Drive) and the default three windows for the
full-quality model; the notebook has a short note on how.

## Pipeline

All commands are sub-commands of `python -m rsna_ich`.

```bash
# 1. Join DICOM headers with labels -> data/manifest.csv
python -m rsna_ich manifest \
  --image-root data/stage_2_train_images \
  --labels-csv data/stage_2_train.csv \
  --out-csv data/manifest.csv --workers 8

# 2. Patient-level stratified split -> data/splits/train.csv, val.csv
python -m rsna_ich split --manifest data/manifest.csv --out-dir data/splits \
  --val-fraction 0.15 --seed 42

# 3. Train (ResNet-50, ImageNet weights, AdamW + cosine, AMP)
python -m rsna_ich train --config configs/resnet50.yaml \
  --train-csv data/splits/train.csv --val-csv data/splits/val.csv \
  --image-root data/stage_2_train_images --out-dir runs/resnet50

# 4. Evaluate the best checkpoint on the held-out patients
python -m rsna_ich evaluate --checkpoint runs/resnet50/best.pt \
  --csv data/splits/val.csv --image-root data/stage_2_train_images \
  --out-dir runs/resnet50/eval --bootstrap 200

# 5. Predict on new DICOMs (folder or a CSV with a path column)
python -m rsna_ich predict --checkpoint runs/resnet50/best.pt \
  --input new_dicoms --out-csv predictions.csv
```

Cross-validation instead of a single holdout:

```bash
python -m rsna_ich split --manifest data/manifest.csv --out-dir data/splits --n-folds 5 --seed 42
python -m rsna_ich train --train-csv data/splits/fold0_train.csv --val-csv data/splits/fold0_val.csv --out-dir runs/fold0
```

Any config value can be changed on the command line, e.g.
`--set data.image_size=512 --set train.batch_size=32 --set train.pos_weight=[1,15,4,8,4,3]`.

## How it works

### Preprocessing (`src/rsna_ich/dicom_io.py`)

Stored pixel values are converted to Hounsfield Units
(`HU = pixel * RescaleSlope + RescaleIntercept`) and clipped/scaled to
`[0, 1]` through three windows that become the three image channels:

| Channel | Window | Center HU | Width HU |
| --- | --- | ---: | ---: |
| R | brain | 40 | 80 |
| G | subdural | 80 | 200 |
| B | bone | 600 | 2800 |

`MONOCHROME1` images are inverted. Images are resized to `data.image_size`
(default 256; use 512 for best accuracy if memory allows) and normalized with
ImageNet mean/std. Training adds a random horizontal flip (p=0.5) and a small
random affine transform (±10°, ±5% translation, 0.9–1.1 scale).

### Patient-level split (`src/rsna_ich/splits.py`)

- Grouping key: `patient_id` from the DICOM `PatientID` header (falls back to
  `StudyInstanceUID`, then `SOPInstanceUID` if missing). All slices, series
  and studies of a patient stay together.
- Each patient gets a stratum: the rarest subtype found in any of their
  slices, or `none`. Patients are shuffled within each stratum (seeded) and a
  proportional number goes to validation, so every subtype appears in both
  sets.
- `split` writes `train.csv`, `val.csv` and `split_summary.json`, and checks
  that `patient_id`, `study_instance_uid`, `series_instance_uid` and
  `sop_instance_uid` are all disjoint between the two files.
- `train` repeats the same leakage check before training and raises
  `Data leakage: ...` on any overlap.

### Model and training (`src/rsna_ich/model.py`, `train.py`)

- `torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`;
  the final layer is replaced by `Linear(2048, 6)` (optional dropout).
- Loss: `BCEWithLogitsLoss` (multi-label; optional `train.pos_weight`).
- Optimizer: AdamW (`lr 3e-4`, `weight_decay 1e-4`), one-epoch linear warm-up
  + cosine decay, gradient clipping at 1.0.
- Mixed precision (FP16) on CUDA, configurable; device is chosen
  automatically (`cuda` → `mps` → `cpu`).
- The best checkpoint is selected by `train.monitor` (default
  `log_loss_weighted`) and early stopping uses `train.patience`.
- Outputs: `best.pt`, `last.pt`, `history.csv`, `config.yaml`,
  `val_metrics.json`, `report.md`.

### Metrics (`src/rsna_ich/metrics.py`)

Probabilities are clipped to `[1e-7, 1 - 1e-7]` before taking logarithms.

- `log_loss_any` — binary log loss on `any` (primary metric).
- `log_loss_weighted` — `(w * LL_any + Σ LL_subtype) / (w + 5)` with `w = 2`,
  the RSNA weighting where `any` counts twice (`eval.any_weight`).
- `log_loss_mean` — mean over all six labels.
- `roc_auc` per label and `auc_macro_subtypes` (mean over the five subtypes).
  A label with only one class in the evaluated set gets `null`, not zero.
- `average_precision` (PR-AUC) per label, `brier_any`.
- 95% confidence intervals from a **patient-level cluster bootstrap**
  (`eval.bootstrap_reps`, default 200): whole patients are resampled with
  replacement so slices of the same scan are never treated as independent.

`evaluate` writes `metrics.json`, `report.md` (tables with CIs) and
`predictions.csv` (per-slice true labels and predicted probabilities).

## Smoke test and unit tests

The smoke test creates synthetic DICOMs in a temporary folder and runs every
command (manifest → split → 1 training epoch → evaluate → predict) on CPU with
a randomly initialized ResNet-50. It needs no data, GPU or network:

```bash
python scripts/smoke_test.py
```

Unit tests (labels, windowing, manifest, split leakage checks, metrics against
scikit-learn, bootstrap, config):

```bash
pytest -q
```

## Repository layout

```
configs/resnet50.yaml        Hyperparameters and defaults
src/rsna_ich/
  __main__.py                CLI: manifest | split | train | evaluate | predict
  dicom_io.py                DICOM header reading, HU conversion, 3-window image
  labels.py                  Label order and stage_2_train.csv parsing
  manifest.py                Recursive DICOM scan + label join -> manifest.csv
  splits.py                  Patient-level holdout / K-fold, leakage checks
  dataset.py                 PyTorch Dataset, augmentation, DataLoader
  model.py                   ResNet-50 with 6 outputs
  metrics.py                 Log loss, AUC, PR-AUC, patient bootstrap, reports
  engine.py                  Train epoch, prediction loop
  train.py                   Training CLI
  evaluate.py                Evaluation CLI
  predict.py                 Inference CLI
  config.py / utils.py       Config merge/validation, seeding, safe I/O
scripts/smoke_test.py        Synthetic end-to-end test
notebooks/colab_rsna_ich_resnet50.ipynb   Colab notebook: full pipeline on a free GPU with a public 1.2 GB RSNA subset
tests/                       Pytest unit tests
```

## Limitations and notes

- The model sees single 2D slices. It does not use neighbouring slices or 3D
  context; slice-level labels are the native RSNA label granularity.
- RSNA is de-identified and has no explicit patient identifier guaranteed to
  be unique across sites. Grouping on `PatientID` (the strictest identifier
  in the headers) avoids leakage whenever a patient has several studies.
  Check your data's headers when you mirror the dataset.
- The default training recipe (256 px, 12 epochs) is a strong, practical
  baseline. Longer training, 512 px inputs, test-time augmentation
  (`--tta`), positive-class weighting and multi-slice models can improve
  results.
- The Colab notebook trains on a public 33,825-slice subset (1.2 GB). That
  subset has only brain-windowed images, so the notebook uses the brain
  window on all three channels. The full original DICOMs give the three
  windows (brain, subdural, bone) and all 25,000+ exams.
- This is a research/education project, not a medical device. Do not use it
  for clinical decisions.

## Data citation

Flanders AE, Prevedello LM, Shih G, et al. *Construction of a Machine Learning
Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge.*
Radiology: Artificial Intelligence 2020;2(3):e190211. Dataset: “Brain CT
Hemorrhage Dataset, Copyright RSNA, 2019.”

Code license: [MIT](LICENSE). The dataset has its own RSNA license and is not
redistributed here.

# Training Guide

Training takes ~25-40 minutes and produces a `classifier.pkl` file used for all WSI segmentation. Train once per dataset.

## Quick Training

```bash
bash scripts/download_nct.sh

python scripts/train_classifier.py \
    --data-dir data/NCT-CRC-HE-100K \
    --output-dir models/classifier \
    --max-per-class 2000
```

## Arguments

- `--data-dir`: Path to folder-per-class dataset
- `--output-dir`: Where to save the model
- `--max-per-class`: Max samples per class (default 2000)

## Dataset Structure

```
data/NCT-CRC-HE-100K/
├── ADI/
├── BACK/
├── DEB/
├── LYM/
├── MUC/
├── MUS/
├── NORM/
├── STR/
└── TUM/
```

Each folder contains 224×224 PNG patches.

## Pipeline Stages

1. **Feature extraction** (~15 min): Extract 60 features per tile after Macenko normalization
2. **Cross-validation** (~5 min on GPU): 5-fold CV with stratified splits
3. **Final training** (~3 min on GPU): Train on all data, save model

## Expected Results

```
CV Accuracy: ~0.91

Per-class F1: all >0.87
```

The model and standardizer are saved together in `classifier.pkl`.

## Using Other Datasets

You can train on any dataset with the same folder structure. For HMU-CRC-Hist550K (8 classes, no BACK), the script will skip the missing class.

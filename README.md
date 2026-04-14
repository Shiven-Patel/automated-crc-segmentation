# Automated CRC Segmentation

Tissue segmentation for colorectal cancer H&E whole slide images. Outputs an interactive viewer you can launch locally.

## What It Does

Classifies every region of a CRC whole slide image into one of 8 tissue types:

- Tumor
- Stroma (includes mucin)
- Lymphocytes
- Smooth Muscle
- Normal Colon
- Debris
- Adipose
- Background

Output is a DeepZoom tile pyramid + a local HTML viewer for pan/zoom exploration.

## Quick Start

```bash
# Install
git clone https://github.com/YOUR_USERNAME/automated-crc-segmentation.git
cd automated-crc-segmentation
conda create -n crc python=3.10 -y && conda activate crc
pip install -r requirements.txt

# Get training data
bash scripts/download_nct.sh

# Train classifier (~25 min)
python scripts/train_classifier.py \
    --data-dir data/NCT-CRC-HE-100K \
    --output-dir models/classifier

# Segment your WSI (~3-5 hours)
python scripts/segment_wsi.py \
    --wsi path/to/your.svs \
    --model-dir models/classifier \
    --output-dir output

# Launch viewer
cd output && python -m http.server 8080
# Open http://localhost:8080/viewer.html
```

## How It Works

1. **Train**: Extracts 60 features per tile from NCT-CRC-HE-100K, trains XGBoost classifier
2. **Segment**: Slides 128×128 window across full WSI at native 40x, classifies each window
3. **Generate**: Builds DeepZoom tile pyramid (multi-resolution, like Google Maps)
4. **View**: Local HTML viewer with H&E, segmentation, and overlay views

## Why Handcrafted Features

Deep learning models trained on public datasets often fail when applied to different scanners due to domain shift. This pipeline uses Macenko stain normalization + 60 biology-based features (color ratios, texture, morphology) that generalize across scanners.

## Repository Structure

```
automated-crc-segmentation/
├── scripts/
│   ├── train_classifier.py       # Train on NCT
│   ├── segment_wsi.py            # Full WSI pipeline
│   ├── feature_extractor.py      # 60-feature module
│   ├── stain_normalization.py    # Macenko
│   └── download_nct.sh           # Get training data
├── viewer/
│   └── viewer.html               # OpenSeadragon viewer
├── docs/
│   ├── INSTALLATION.md
│   ├── ARCHITECTURE.md
│   ├── TRAINING.md
│   └── VIEWER.md
├── requirements.txt
└── LICENSE
```

## Requirements

- Python 3.10+
- 16GB+ RAM
- GPU recommended for training (CPU works for inference)
- ~50GB disk space for full WSI output

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Training Guide](docs/TRAINING.md)
- [Viewer Guide](docs/VIEWER.md)

## Citations

- Kather, J.N. et al. (2019). NCT-CRC-HE-100K dataset. *PLOS Medicine*.

## License

MIT

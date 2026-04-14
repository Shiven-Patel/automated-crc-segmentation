# Installation

## Requirements

- Python 3.10+
- 16GB+ RAM
- ~50GB disk space for full WSI output
- GPU optional (CPU works for inference)

## Setup

### 1. System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt-get install -y python3.10 python3-pip openslide-tools libopenslide-dev
```

**macOS:**
```bash
brew install python@3.10 openslide
```

### 2. Clone and Install

```bash
git clone https://github.com/YOUR_USERNAME/automated-crc-segmentation.git
cd automated-crc-segmentation

conda create -n crc python=3.10 -y
conda activate crc

pip install -r requirements.txt
```

### 3. Verify

```bash
python -c "
import openslide, cv2, xgboost, sklearn
from scripts.feature_extractor import TissueFeatureExtractor
print('Setup OK')
print(f'Features: {TissueFeatureExtractor.NUM_FEATURES}')
"
```

## GPU Support (Optional)

For faster training on CUDA GPU:
```bash
pip install xgboost --upgrade
python -c "import xgboost as xgb; print(xgb.build_info())"
```

If GPU isn't available, edit `train_classifier.py` and change `device='cuda'` to `device='cpu'`.

## Common Issues

**OpenSlide import error:** Install system library (see step 1 above).

**XGBoost GPU error:** Either install CUDA toolkit or use CPU mode.

**Memory errors on large WSIs:** Reduce parallel workers:
```bash
python scripts/segment_wsi.py --wsi slide.svs --model-dir models/classifier --output-dir output --workers 4
```

#!/usr/bin/env python3
"""
Train CRC Tissue Classifier
=============================
Trains an XGBoost classifier on NCT-CRC-HE-100K using 60 domain-invariant features.

Usage:
    python train_classifier.py \
        --data-dir data/NCT-CRC-HE-100K \
        --output-dir models/classifier \
        --max-per-class 2000
"""

import argparse
import logging
import pickle
import random
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, accuracy_score

import xgboost as xgb

from feature_extractor import TissueFeatureExtractor


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


CLASS_MAP = {
    'ADI': 0, 'BACK': 1, 'DEB': 2, 'LYM': 3, 'MUC': 4,
    'MUS': 5, 'NORM': 6, 'STR': 7, 'TUM': 8
}
CLASS_NAMES = list(CLASS_MAP.keys())
NUM_CLASSES = len(CLASS_MAP)


def extract_features_from_dataset(data_dir: Path, max_per_class: int = 2000):
    """Extract features from all tiles in a folder-per-class dataset."""
    extractor = TissueFeatureExtractor()
    random.seed(42)

    X_all, y_all = [], []

    for cls_name, cls_idx in CLASS_MAP.items():
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            logger.warning(f"  {cls_name}: directory not found, skipping")
            continue

        files = [f for f in sorted(cls_dir.iterdir())
                 if f.suffix.lower() in ('.tif', '.png', '.jpg')
                 and not f.name.startswith('._')]

        if max_per_class and len(files) > max_per_class:
            files = random.sample(files, max_per_class)

        count = 0
        for f in files:
            try:
                img = np.array(Image.open(f).convert('RGB'))
                feat = extractor.extract(img, normalize=True)
                X_all.append(feat)
                y_all.append(cls_idx)
                count += 1
            except Exception:
                continue

        logger.info(f"  {cls_name:>6s}: {count} tiles processed")

    return np.array(X_all), np.array(y_all)


def train_model(X: np.ndarray, y: np.ndarray, output_dir: Path):
    """Train XGBoost with 5-fold cross-validation."""

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # XGBoost with GPU support
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.05,
        tree_method='hist',
        device='cuda',
        num_class=NUM_CLASSES,
        objective='multi:softprob',
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
    )

    # 5-fold cross-validation
    logger.info("\nRunning 5-fold cross-validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X_scaled, y, cv=skf)

    cv_acc = accuracy_score(y, y_pred)
    logger.info(f"\nCV Accuracy: {cv_acc:.4f}")

    present = sorted(np.unique(y))
    report = classification_report(
        y, y_pred,
        target_names=[CLASS_NAMES[i] for i in present],
        zero_division=0
    )
    logger.info(f"\n{report}")

    # Train final model on all data
    logger.info("\nTraining final model on all data...")
    model.fit(X_scaled, y)

    # Feature importance
    imp = model.feature_importances_
    names = TissueFeatureExtractor.FEATURE_NAMES
    top_idx = np.argsort(imp)[::-1][:15]
    logger.info("\nTop 15 features:")
    for idx in top_idx:
        logger.info(f"  {names[idx]:>30s}: {imp[idx]:.4f}")

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'classifier.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump({'xgb': model, 'scaler': scaler}, f)

    logger.info(f"\nModel saved to {model_path}")

    return model, scaler


def main():
    parser = argparse.ArgumentParser(description="Train CRC tissue classifier")
    parser.add_argument('--data-dir', required=True, help='Path to NCT-CRC-HE-100K')
    parser.add_argument('--output-dir', required=True, help='Output directory for model')
    parser.add_argument('--max-per-class', type=int, default=2000,
                        help='Max samples per class (default 2000)')

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    logger.info("=" * 60)
    logger.info("CRC Tissue Classifier Training")
    logger.info("=" * 60)

    # Extract features
    logger.info("\nStep 1: Extracting features from training tiles...")
    X, y = extract_features_from_dataset(data_dir, max_per_class=args.max_per_class)
    logger.info(f"\nFeature matrix: {X.shape[0]} samples × {X.shape[1]} features")

    # Train
    logger.info("\nStep 2: Training XGBoost classifier...")
    train_model(X, y, output_dir)

    logger.info("\n" + "=" * 60)
    logger.info("Training complete!")
    logger.info(f"Model saved to: {output_dir / 'classifier.pkl'}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()

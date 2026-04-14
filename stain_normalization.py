"""
Macenko Stain Normalization
=============================
Normalizes H&E images to a standard reference distribution,
making color features scanner-independent.

Reference: Macenko et al. 2009 "A method for normalizing histology slides"
"""

import numpy as np


class MacenkoNormalizer:
    """
    Normalizes H&E images to a fixed reference stain distribution.
    This makes color-based features consistent across different scanners,
    stain protocols, and laboratories.
    """

    # Reference H&E stain vectors (from Macenko 2009)
    HE_REFERENCE = np.array([
        [0.5626, 0.2159],
        [0.7201, 0.8012],
        [0.4062, 0.5581]
    ])
    MAX_C_REFERENCE = np.array([1.9705, 1.0308])

    def __init__(self):
        self.HERef = self.HE_REFERENCE
        self.maxCRef = self.MAX_C_REFERENCE

    def normalize(self, img: np.ndarray) -> np.ndarray:
        """
        Normalize a single RGB image.

        Args:
            img: (H, W, 3) uint8 RGB image

        Returns:
            Normalized (H, W, 3) uint8 RGB image
        """
        if img.ndim != 3 or img.shape[2] != 3:
            return img

        h, w, _ = img.shape
        img_flat = img.reshape(-1, 3).astype(np.float64) + 1

        # Optical density transform
        OD = -np.log(img_flat / 255.0)
        ODhat = OD[~np.any(OD < 0.15, axis=1)]

        if ODhat.shape[0] < 100:
            return img

        try:
            # PCA on non-background pixels
            _, V = np.linalg.eigh(np.cov(ODhat.T))
            V = V[:, [1, 2]]

            # Project onto top 2 eigenvectors
            proj = ODhat @ V
            phi = np.arctan2(proj[:, 1], proj[:, 0])

            # Stain vector extremes
            minPhi = np.percentile(phi, 1)
            maxPhi = np.percentile(phi, 99)
            vMin = V @ np.array([np.cos(minPhi), np.sin(minPhi)])
            vMax = V @ np.array([np.cos(maxPhi), np.sin(maxPhi)])

            # Hematoxylin first, Eosin second
            if vMin[0] > vMax[0]:
                HE = np.array([vMin, vMax]).T
            else:
                HE = np.array([vMax, vMin]).T

            HE = HE / np.linalg.norm(HE, axis=0)

            # Stain concentration
            C = np.linalg.lstsq(HE, OD.T, rcond=None)[0]
            maxC = np.maximum(np.percentile(C, 99, axis=1), 1e-6)

            # Rescale to reference
            C = C / maxC[:, None] * self.maxCRef[:, None]

            # Transform back
            result = 255 * np.exp(-self.HERef @ C)
            return np.clip(result, 0, 255).T.reshape(h, w, 3).astype(np.uint8)

        except Exception:
            # Fall back to original if normalization fails
            return img

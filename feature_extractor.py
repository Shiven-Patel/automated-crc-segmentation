"""
Tissue Feature Extractor
==========================
Extracts 60 domain-invariant features from each H&E patch.

Features are organized into five groups:
  1. Color (15):       RGB/HSV/Lab statistics + eosinophilia/basophilia
  2. Texture (20):     GLCM properties at 4 angles
  3. Morphology (9):   nuclear/tissue/edge density + basic shape
  4. MUS-specific (8): fiber coherence, bright pink ratio, elongated nuclei
  5. DEB-specific (8): cellularity, pale background, fragmentation

After Macenko stain normalization, these features describe tissue biology
rather than scanner artifacts, making them robust to domain shift.
"""

import numpy as np
import cv2
from scripts.stain_normalization import MacenkoNormalizer


class TissueFeatureExtractor:
    """Extracts 60 features per 128×128 tile after stain normalization."""

    NUM_FEATURES = 60

    FEATURE_NAMES = [
        # Color (15)
        'R_mean', 'R_std', 'G_mean', 'G_std', 'B_mean', 'B_std',
        'H_mean', 'S_mean', 'V_mean', 'S_std',
        'Lab_L', 'Lab_a', 'Lab_b',
        'eosinophilia', 'basophilia',
        # Texture (20): 4 angles × 5 GLCM properties
        'GLCM_contrast_0', 'GLCM_dissim_0', 'GLCM_homog_0', 'GLCM_energy_0', 'GLCM_corr_0',
        'GLCM_contrast_45', 'GLCM_dissim_45', 'GLCM_homog_45', 'GLCM_energy_45', 'GLCM_corr_45',
        'GLCM_contrast_90', 'GLCM_dissim_90', 'GLCM_homog_90', 'GLCM_energy_90', 'GLCM_corr_90',
        'GLCM_contrast_135', 'GLCM_dissim_135', 'GLCM_homog_135', 'GLCM_energy_135', 'GLCM_corr_135',
        # Morphology (9)
        'nuclear_density', 'tissue_density', 'edge_density',
        'hf_energy', 'brightness_uniformity', 'saturation_raw',
        'white_ratio', 'pink_ratio', 'fiber_entropy',
        # MUS-specific (8) — smooth muscle detection
        'MUS_fiber_coherence', 'MUS_dom_angle', 'MUS_very_bright_pink',
        'MUS_pink_fiber', 'MUS_elongated_nuclei', 'MUS_direction_consistency',
        'MUS_eosin_bright', 'MUS_organized_edges',
        # DEB-specific (8) — debris detection refinement
        'DEB_cellularity', 'DEB_pale_pink', 'DEB_fragmentation', 'DEB_texture_disorder',
        'DEB_color_uniformity', 'DEB_circular_structures', 'DEB_edge_sharpness', 'DEB_hematoxylin',
    ]

    def __init__(self):
        self.normalizer = MacenkoNormalizer()

    def extract(self, img: np.ndarray, normalize: bool = True) -> np.ndarray:
        """
        Extract feature vector from a single tile.

        Args:
            img: (H, W, 3) uint8 RGB image (typically 128×128)
            normalize: whether to apply Macenko normalization first

        Returns:
            (60,) float32 feature vector
        """
        if normalize:
            img = self.normalizer.normalize(img)

        features = []
        h, w = img.shape[:2]

        # Color channels (float for math)
        r = img[:, :, 0].astype(float)
        g = img[:, :, 1].astype(float)
        b = img[:, :, 2].astype(float)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

        # === COLOR FEATURES (15) ===
        for ch in range(3):
            features.append(float(img[:, :, ch].mean()))
            features.append(float(img[:, :, ch].std()))

        features.append(float(hsv[:, :, 0].mean()))   # Hue
        features.append(float(hsv[:, :, 1].mean()))   # Saturation
        features.append(float(hsv[:, :, 2].mean()))   # Value
        features.append(float(hsv[:, :, 1].std()))

        features.append(float(lab[:, :, 0].mean()))   # L
        features.append(float(lab[:, :, 1].mean()))   # a
        features.append(float(lab[:, :, 2].mean()))   # b

        eosinophilia = float((r - b).mean())
        basophilia = float((b - r).mean())
        features.append(eosinophilia)
        features.append(basophilia)

        # === TEXTURE FEATURES (20) ===
        gray_small = cv2.resize(gray, (64, 64))
        for angle in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
            dx = int(np.round(np.cos(angle)))
            dy = int(np.round(np.sin(angle)))
            glcm = self._glcm(gray_small, dx, dy)
            features.append(self._contrast(glcm))
            features.append(self._dissimilarity(glcm))
            features.append(self._homogeneity(glcm))
            features.append(self._energy(glcm))
            features.append(self._correlation(glcm))

        # === MORPHOLOGY FEATURES (9) ===
        nuclear_mask = (gray < 120) & (hsv[:, :, 1] > 30)
        features.append(float(nuclear_mask.sum()) / nuclear_mask.size)

        tissue_mask = hsv[:, :, 1] > 15
        features.append(float(tissue_mask.sum()) / tissue_mask.size)

        edges = cv2.Canny(gray, 50, 150)
        features.append(float(edges.sum()) / (edges.size * 255))

        # High-frequency FFT energy
        f_shift = np.fft.fftshift(np.fft.fft2(gray.astype(float)))
        mag = np.abs(f_shift)
        cy, cx = h//2, w//2
        r_cut = min(h, w) // 4
        hf_mask = np.ones_like(mag, dtype=bool)
        hf_mask[cy-r_cut:cy+r_cut, cx-r_cut:cx+r_cut] = False
        features.append(float(mag[hf_mask].sum()) / (mag.sum() + 1e-10))

        patches = [gray[i:i+32, j:j+32].mean()
                   for i in range(0, h-32, 32) for j in range(0, w-32, 32)]
        features.append(float(np.std(patches)) if patches else 0.0)

        features.append(float(hsv[:, :, 1].mean()))

        white = (gray > 220) & (hsv[:, :, 1] < 20)
        features.append(float(white.sum()) / white.size)

        bright_pink = (r > 180) & ((r - b) > 40) & (hsv[:, :, 1] > 40)
        features.append(float(bright_pink.sum()) / bright_pink.size)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        angles = np.arctan2(sobely, sobelx)
        hist, _ = np.histogram(angles, bins=36, range=(-np.pi, np.pi))
        hist = hist.astype(float) / (hist.sum() + 1e-10)
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        features.append(float(entropy))

        # === SMOOTH MUSCLE SPECIFIC (8) ===

        # 1. Fiber coherence: are gradients aligned? (organized fibers = high)
        gx = sobelx.flatten()
        gy = sobely.flatten()
        mag_flat = np.sqrt(gx**2 + gy**2)
        strong = mag_flat > np.percentile(mag_flat, 50)
        if strong.sum() > 10:
            gx_s, gy_s = gx[strong], gy[strong]
            avg_x = (gx_s / (mag_flat[strong] + 1e-10)).mean()
            avg_y = (gy_s / (mag_flat[strong] + 1e-10)).mean()
            coherence = np.sqrt(avg_x**2 + avg_y**2)
            dom_angle = float(np.arctan2(avg_y, avg_x))
        else:
            coherence = 0.0
            dom_angle = 0.0
        features.append(float(coherence))
        features.append(dom_angle)

        # 3. Very bright pink (strict MUS threshold)
        very_bright_pink = (r > 200) & ((r - b) > 60) & (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 170)
        features.append(float(very_bright_pink.sum()) / very_bright_pink.size)

        # 4. Pink with fiber structure
        pink_fiber = very_bright_pink & (edges > 0)
        features.append(float(pink_fiber.sum()) / (pink_fiber.size + 1e-10))

        # 5. Elongated nuclei ratio (MUS has spindle nuclei)
        dark_nuclei = (gray < 100) & (hsv[:, :, 1] > 20)
        dark_nuclei_u8 = dark_nuclei.astype(np.uint8) * 255
        contours, _ = cv2.findContours(dark_nuclei_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        elongated = 0
        total_nuclei = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 20 or area > 2000:
                continue
            total_nuclei += 1
            if len(cnt) >= 5:
                _, (ma, MA), _ = cv2.fitEllipse(cnt)
                if MA > 0 and ma/MA < 0.5:
                    elongated += 1
        features.append(float(elongated) / max(total_nuclei, 1))

        # 6. Direction consistency across patches
        patch_angles = []
        ps = 64
        for py in range(0, h-ps, ps):
            for px in range(0, w-ps, ps):
                patch_gx = sobelx[py:py+ps, px:px+ps]
                patch_gy = sobely[py:py+ps, px:px+ps]
                pmag = np.sqrt(patch_gx**2 + patch_gy**2)
                pstrong = pmag > np.percentile(pmag, 60)
                if pstrong.sum() > 5:
                    ax = (patch_gx[pstrong] / (pmag[pstrong] + 1e-10)).mean()
                    ay = (patch_gy[pstrong] / (pmag[pstrong] + 1e-10)).mean()
                    patch_angles.append(np.arctan2(ay, ax))
        angle_std = float(np.std(patch_angles)) if len(patch_angles) > 2 else np.pi
        features.append(angle_std)

        # 7. Eosinophilia in bright regions
        bright = hsv[:, :, 2] > 170
        eosin_bright = float((r[bright] - b[bright]).mean()) if bright.sum() > 100 else 0.0
        features.append(eosin_bright)

        # 8. Organized edge ratio
        dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        n_components, _ = cv2.connectedComponents(dilated)
        edge_pct = edges.sum() / (edges.size * 255 + 1e-10)
        features.append(float(n_components) / (edge_pct * 1000 + 1e-10))

        # === DEBRIS SPECIFIC (8) ===

        # 1. Cellularity: intact nuclei count
        features.append(float(total_nuclei) / (h * w / 10000))

        # 2. Pale eosinophilic background (debris hallmark)
        pale_pink = (r > 190) & (g > 170) & (b > 160) & (hsv[:, :, 1] < 40)
        features.append(float(pale_pink.sum()) / pale_pink.size)

        # 3. Nuclear fragmentation
        fragments = sum(1 for cnt in contours if 5 < cv2.contourArea(cnt) < 30)
        features.append(float(fragments) / max(total_nuclei, 1))

        # 4. Texture disorder
        local_entropies = []
        for py in range(0, h-32, 32):
            for px in range(0, w-32, 32):
                patch = gray[py:py+32, px:px+32]
                phist, _ = np.histogram(patch, bins=32, range=(0, 256))
                phist = phist.astype(float) / (phist.sum() + 1e-10)
                local_entropies.append(-np.sum(phist * np.log2(phist + 1e-10)))
        features.append(float(np.mean(local_entropies)) if local_entropies else 0)

        # 5. Color uniformity
        features.append(float(np.std([r.mean(), g.mean(), b.mean()])))

        # 6. Circular gland structures
        circular = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            peri = cv2.arcLength(cnt, True)
            if peri > 0 and area > 100:
                circularity = 4 * np.pi * area / (peri * peri)
                if circularity > 0.6:
                    circular += 1
        features.append(float(circular) / max(total_nuclei, 1))

        # 7. Edge sharpness
        edge_mag = np.sqrt(sobelx**2 + sobely**2)
        features.append(float(np.percentile(edge_mag, 95)))

        # 8. Hematoxylin channel proxy
        hema_approx = np.clip(b - 0.5*r - 0.5*g, 0, 255)
        features.append(float(hema_approx.mean()))

        return np.array(features, dtype=np.float32)

    # ============================================================
    # GLCM helper functions
    # ============================================================

    def _glcm(self, gray, dx, dy, levels=32):
        """Compute gray-level co-occurrence matrix."""
        img_q = (gray // (256 // levels)).astype(int)
        glcm = np.zeros((levels, levels), dtype=float)
        h, w = img_q.shape
        for y in range(max(0, -dy), min(h, h-dy)):
            for x in range(max(0, -dx), min(w, w-dx)):
                glcm[img_q[y, x], img_q[y+dy, x+dx]] += 1
        return glcm / (glcm.sum() + 1e-10)

    def _contrast(self, g):
        n = g.shape[0]
        i, j = np.meshgrid(range(n), range(n), indexing='ij')
        return float(np.sum(g * (i - j)**2))

    def _dissimilarity(self, g):
        n = g.shape[0]
        i, j = np.meshgrid(range(n), range(n), indexing='ij')
        return float(np.sum(g * np.abs(i - j)))

    def _homogeneity(self, g):
        n = g.shape[0]
        i, j = np.meshgrid(range(n), range(n), indexing='ij')
        return float(np.sum(g / (1 + (i - j)**2)))

    def _energy(self, g):
        return float(np.sum(g**2))

    def _correlation(self, g):
        n = g.shape[0]
        i, j = np.meshgrid(range(n), range(n), indexing='ij')
        mi = np.sum(i * g)
        mj = np.sum(j * g)
        si = np.sqrt(np.sum(g * (i - mi)**2) + 1e-10)
        sj = np.sqrt(np.sum(g * (j - mj)**2) + 1e-10)
        return float(np.sum(g * (i - mi) * (j - mj)) / (si * sj + 1e-10))

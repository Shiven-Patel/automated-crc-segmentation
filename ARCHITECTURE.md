# Architecture

## Pipeline Flow

```
WSI (.svs) → Sliding window @ 40x → 60-feature extraction → XGBoost
                                                                 ↓
                                          Probability blending + smoothing
                                                                 ↓
                                              DeepZoom tile pyramid
                                                                 ↓
                                            Local HTML viewer (OpenSeadragon)
```

## The 60 Features

Extracted from each 128×128 window after Macenko stain normalization.

### Color (15)
RGB/HSV/Lab statistics, eosinophilia (R-B), basophilia (B-R)

### Texture (20)
GLCM contrast, dissimilarity, homogeneity, energy, correlation at 4 angles (0°, 45°, 90°, 135°)

### Morphology (9)
Nuclear density, tissue density, edge density, FFT high-frequency energy, brightness uniformity, saturation, white ratio, pink ratio, fiber entropy

### Smooth Muscle Specific (8)
Fiber coherence, dominant angle, very bright pink ratio, pink+fiber overlap, elongated nuclei ratio, direction consistency, eosinophilia in bright regions, organized edge ratio

### Debris Specific (8)
Cellularity score, pale eosinophilic background, nuclear fragmentation, texture disorder, color uniformity, circular gland structures, edge sharpness, hematoxylin channel intensity

## Why This Approach

Deep learning models trained on public datasets like NCT-CRC-HE-100K often fail to transfer to different scanners due to domain shift. They learn scanner-specific texture patterns rather than universal tissue biology.

This pipeline uses domain-invariant features that measure what tissue IS rather than how it appears on a specific scanner:
- Macenko normalization standardizes stain colors across scanners
- Color ratios measure staining biology, not raw pixel values
- GLCM texture measures spatial relationships, not absolute intensities
- Morphological features count nuclei and biological structures

## Classifier

XGBoost gradient boosted decision trees:
- 500 trees, max depth 7, learning rate 0.05
- GPU-accelerated training
- Cross-validated accuracy: ~91% on NCT-CRC-HE-100K

## Post-Processing

1. **Merge MUC → STR**: Mucin and stroma are spatially adjacent and difficult to separate reliably
2. **Background gating**: >50% white pixels → forced to BACK class
3. **DEB confidence threshold**: Only assign debris when probability > 65%
4. **Boundary smoothing**: Gaussian filter + morphological open/close

## DeepZoom Output

Multi-resolution tile pyramid (DZI format):
- Tile size: 256×256 with 1-pixel overlap
- H&E + overlay: JPEG quality 95
- Segmentation masks: PNG (lossless)
- Pyramid levels: log2(max_dimension)

Three pyramids generated: H&E, segmentation, overlay.

## Performance

For ~140k × 57k WSI on RTX 3090 with 8-core CPU:
- Classification: ~3 hours
- Boundary smoothing: ~5 minutes
- DeepZoom generation: ~1 hour
- **Total: ~4-5 hours**

Output size: 2-4 GB per WSI.

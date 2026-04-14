#!/usr/bin/env python3
"""
Full WSI Segmentation Pipeline
================================
Processes an entire whole slide image at native 40x resolution,
generates a DeepZoom tile pyramid, and creates an interactive HTML viewer.

Usage:
    python segment_wsi.py \
        --wsi path/to/slide.svs \
        --model-dir models/classifier \
        --output-dir output/wsi_deepzoom
"""

import argparse
import json
import logging
import math
import multiprocessing as mp
import pickle
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image
from scipy.ndimage import gaussian_filter

# Add scripts dir to path
sys.path.insert(0, str(Path(__file__).parent))
from feature_extractor import TissueFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# Class definitions
CLASS_NAMES = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
NUM_CLASSES = len(CLASS_NAMES)

COLORS = {
    0: (255, 255, 0),    # ADI   - yellow
    1: (255, 255, 255),  # BACK  - white
    2: (139, 90, 43),    # DEB   - brown
    3: (128, 0, 128),    # LYM   - purple
    4: (255, 165, 0),    # MUC   - merged to STR color
    5: (0, 255, 255),    # MUS   - cyan
    6: (0, 255, 0),      # NORM  - green
    7: (255, 165, 0),    # STR   - orange
    8: (255, 0, 0),      # TUM   - red
}

TILE_SIZE = 256
OVERLAP = 1


# ============================================================
# Classification helpers
# ============================================================

def is_background(window: np.ndarray) -> bool:
    """Detect background tiles (mostly white, low saturation)."""
    hsv = cv2.cvtColor(window, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 20) & (hsv[:, :, 2] > 210)
    return float(white.sum()) / white.size > 0.5


def clean_probs(prob: np.ndarray) -> np.ndarray:
    """
    Apply post-classification rules:
      1. Merge MUC probability into STR
      2. Require high confidence for DEB (redistribute if < 65%)
    """
    p = prob.copy()
    # Merge MUC → STR
    p[7] += p[4]
    p[4] = 0
    # Restrict low-confidence DEB
    if p[2] > 0 and p[2] < 0.65:
        second = np.argsort(p)[-2]
        if second != 2:
            p[second] += p[2] * 0.5
            p[2] *= 0.5
    return p / (p.sum() + 1e-10)


# ============================================================
# Parallel strip processing
# ============================================================

def process_strip(args):
    """Process one horizontal strip of the WSI (worker function)."""
    strip_y, strip_h, wsi_path, model_path, window, stride, W = args

    slide = openslide.OpenSlide(wsi_path)
    extractor = TissueFeatureExtractor()

    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    model, scaler = data['xgb'], data['scaler']

    read_h = min(strip_h + window, slide.dimensions[1] - strip_y)
    read_w = min(W, slide.dimensions[0])

    if read_w <= window or read_h <= window:
        slide.close()
        return strip_y, np.ones((strip_h, W), dtype=np.uint8)

    grid_h = max(1, strip_h // stride)
    grid_w = max(1, (read_w - window) // stride + 1)
    grid_probs = np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float32)

    chunk_w = 4096
    for cx in range(0, read_w, chunk_w):
        cx_end = min(cx + chunk_w + window, read_w)
        actual_w = cx_end - cx

        try:
            chunk = np.array(
                slide.read_region((cx, strip_y), 0, (actual_w, read_h)).convert('RGB')
            )
        except Exception:
            continue

        batch_feats = []
        batch_pos = []

        for wy in range(0, min(strip_h, chunk.shape[0] - window + 1), stride):
            for wx in range(0, chunk.shape[1] - window + 1, stride):
                win = chunk[wy:wy+window, wx:wx+window]
                gx_idx = (cx + wx) // stride
                gy_idx = wy // stride

                if gy_idx >= grid_h or gx_idx >= grid_w:
                    continue

                if is_background(win):
                    grid_probs[gy_idx, gx_idx, 1] = 1.0
                    continue

                try:
                    feat = extractor.extract(win, normalize=True)
                    batch_feats.append(feat)
                    batch_pos.append((gy_idx, gx_idx))
                except Exception:
                    continue

        if batch_feats:
            X = np.array(batch_feats)
            X_scaled = scaler.transform(X)
            probs = model.predict_proba(X_scaled)

            for (gy, gx), prob in zip(batch_pos, probs):
                grid_probs[gy, gx] = clean_probs(prob)

    # Convert grid to class map, upscale to pixel resolution
    class_grid = grid_probs.argmax(axis=2).astype(np.uint8)
    class_grid[class_grid == 4] = 7  # any MUC → STR
    class_strip = cv2.resize(class_grid, (W, strip_h), interpolation=cv2.INTER_NEAREST)

    slide.close()
    return strip_y, class_strip


def classify_full_wsi(wsi_path: str, model_path: str, output_dir: Path,
                      window=128, stride=64, n_workers=8):
    """Classify entire WSI using multiprocessing."""
    slide = openslide.OpenSlide(wsi_path)
    W, H = slide.dimensions
    slide.close()

    logger.info(f"WSI: {W} × {H}")
    logger.info(f"Window: {window}px, Stride: {stride}px, Workers: {n_workers}")

    strip_height = 2048
    strips = []
    for y in range(0, H, strip_height):
        sh = min(strip_height, H - y)
        strips.append((y, sh, wsi_path, model_path, window, stride, W))

    logger.info(f"Processing {len(strips)} strips in parallel...")
    t0 = time.time()

    full_class_map = np.ones((H, W), dtype=np.uint8)

    try:
        with mp.Pool(n_workers) as pool:
            for i, (strip_y, class_strip) in enumerate(pool.imap(process_strip, strips)):
                h = class_strip.shape[0]
                full_class_map[strip_y:strip_y+h, :class_strip.shape[1]] = class_strip
                if (i + 1) % 5 == 0:
                    logger.info(f"  Completed {i+1}/{len(strips)} strips")
    except Exception as e:
        logger.warning(f"Parallel failed: {e}, falling back to sequential")
        for i, strip_args in enumerate(strips):
            strip_y, class_strip = process_strip(strip_args)
            h = class_strip.shape[0]
            full_class_map[strip_y:strip_y+h, :class_strip.shape[1]] = class_strip

    elapsed = time.time() - t0
    logger.info(f"Classification complete in {elapsed/60:.1f} minutes")

    # Smooth boundaries at reduced resolution
    logger.info("Smoothing class boundaries...")
    scale = 4
    small_h, small_w = H // scale, W // scale
    small_map = cv2.resize(full_class_map, (small_w, small_h), interpolation=cv2.INTER_NEAREST)

    prob_small = np.zeros((small_h, small_w, NUM_CLASSES), dtype=np.float32)
    for c in range(NUM_CLASSES):
        prob_small[:, :, c] = (small_map == c).astype(np.float32)
        prob_small[:, :, c] = gaussian_filter(prob_small[:, :, c], sigma=3)

    small_map_smooth = prob_small.argmax(axis=2).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for ci in [0, 2, 3, 5, 6, 7, 8]:
        m = (small_map_smooth == ci).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    full_class_map = cv2.resize(small_map_smooth, (W, H), interpolation=cv2.INTER_NEAREST)

    # Save class map
    class_map_path = output_dir / 'full_class_map.npy'
    np.save(str(class_map_path), full_class_map)
    logger.info(f"Class map saved: {class_map_path}")

    return full_class_map


# ============================================================
# DeepZoom pyramid generation
# ============================================================

def generate_deepzoom(wsi_path: str, class_map: np.ndarray, output_dir: Path):
    """Generate DeepZoom tile pyramids for H&E, segmentation, and overlay."""
    slide = openslide.OpenSlide(wsi_path)
    W, H = slide.dimensions

    dz_dir = output_dir / 'deepzoom'
    he_dir = dz_dir / 'he_files'
    seg_dir = dz_dir / 'seg_files'
    overlay_dir = dz_dir / 'overlay_files'

    max_dim = max(W, H)
    max_level = int(math.ceil(math.log2(max_dim)))

    logger.info(f"Generating DeepZoom: {max_level + 1} levels")

    for level in range(max_level, -1, -1):
        scale = 2 ** (max_level - level)
        level_w = max(1, int(math.ceil(W / scale)))
        level_h = max(1, int(math.ceil(H / scale)))

        n_tx = int(math.ceil(level_w / TILE_SIZE))
        n_ty = int(math.ceil(level_h / TILE_SIZE))

        he_level = he_dir / str(level)
        seg_level = seg_dir / str(level)
        ov_level = overlay_dir / str(level)
        he_level.mkdir(parents=True, exist_ok=True)
        seg_level.mkdir(parents=True, exist_ok=True)
        ov_level.mkdir(parents=True, exist_ok=True)

        if n_tx * n_ty > 50000:
            logger.info(f"  Level {level}: {level_w}×{level_h} — skipping (too many tiles)")
            continue

        # Handle tiny levels with a single tile
        if level_w < 2 or level_h < 2:
            thumb = np.array(slide.get_thumbnail((max(1, level_w), max(1, level_h))).convert('RGB'))
            cm_small = cv2.resize(class_map, (thumb.shape[1], thumb.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)

            seg_img = np.zeros_like(thumb)
            for idx, color in COLORS.items():
                seg_img[cm_small == idx] = color

            overlay_img = cv2.addWeighted(thumb, 0.55, seg_img, 0.45, 0)
            overlay_img[cm_small == 1] = thumb[cm_small == 1]

            cv2.imwrite(str(he_level / '0_0.jpg'),
                        cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(seg_level / '0_0.png'),
                        cv2.cvtColor(seg_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(ov_level / '0_0.jpg'),
                        cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            continue

        logger.info(f"  Level {level}: {level_w}×{level_h} ({n_tx}×{n_ty} tiles)")

        # Find best openslide level
        best_os_level = 0
        for ol in range(slide.level_count):
            if slide.level_downsamples[ol] <= scale:
                best_os_level = ol
        os_ds = slide.level_downsamples[best_os_level]
        add_scale = scale / os_ds

        for ty in range(n_ty):
            for tx in range(n_tx):
                x0_l = tx * TILE_SIZE
                y0_l = ty * TILE_SIZE
                tw = min(TILE_SIZE + OVERLAP, level_w - x0_l)
                th = min(TILE_SIZE + OVERLAP, level_h - y0_l)

                if tw <= 0 or th <= 0:
                    continue

                x0_l0 = int(x0_l * scale)
                y0_l0 = int(y0_l * scale)

                read_w = max(1, int(tw * add_scale))
                read_h = max(1, int(th * add_scale))
                read_w = min(read_w, slide.level_dimensions[best_os_level][0] - int(x0_l0/os_ds))
                read_h = min(read_h, slide.level_dimensions[best_os_level][1] - int(y0_l0/os_ds))

                try:
                    tile_img = np.array(
                        slide.read_region((x0_l0, y0_l0), best_os_level,
                                          (read_w, read_h)).convert('RGB')
                    )
                    if tile_img.shape[0] != th or tile_img.shape[1] != tw:
                        tile_img = cv2.resize(tile_img, (tw, th), interpolation=cv2.INTER_AREA)
                except Exception:
                    tile_img = np.ones((th, tw, 3), dtype=np.uint8) * 255

                # Get class map region
                cm_x0 = min(x0_l0, class_map.shape[1] - 1)
                cm_y0 = min(y0_l0, class_map.shape[0] - 1)
                cm_x1 = min(cm_x0 + int(tw * scale), class_map.shape[1])
                cm_y1 = min(cm_y0 + int(th * scale), class_map.shape[0])

                cm_region = class_map[cm_y0:cm_y1, cm_x0:cm_x1]
                if cm_region.size == 0:
                    cm_tile = np.ones((th, tw), dtype=np.uint8)
                else:
                    cm_tile = cv2.resize(cm_region, (tw, th), interpolation=cv2.INTER_NEAREST)

                seg_tile = np.zeros((th, tw, 3), dtype=np.uint8)
                for idx, color in COLORS.items():
                    seg_tile[cm_tile == idx] = color

                overlay_tile = cv2.addWeighted(tile_img, 0.55, seg_tile, 0.45, 0)
                overlay_tile[cm_tile == 1] = tile_img[cm_tile == 1]

                cv2.imwrite(str(he_level / f'{tx}_{ty}.jpg'),
                            cv2.cvtColor(tile_img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(seg_level / f'{tx}_{ty}.png'),
                            cv2.cvtColor(seg_tile, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(ov_level / f'{tx}_{ty}.jpg'),
                            cv2.cvtColor(overlay_tile, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])

    slide.close()

    # DZI descriptors
    for name, fmt in [('he', 'jpg'), ('seg', 'png'), ('overlay', 'jpg')]:
        dzi = f"""<?xml version="1.0" encoding="UTF-8"?>
<Image xmlns="http://schemas.microsoft.com/deepzoom/2008"
       Format="{fmt}"
       Overlap="{OVERLAP}"
       TileSize="{TILE_SIZE}">
    <Size Width="{W}" Height="{H}"/>
</Image>"""
        with open(dz_dir / f'{name}.dzi', 'w') as f:
            f.write(dzi)

    logger.info("DeepZoom pyramids generated")


# ============================================================
# HTML viewer
# ============================================================

def copy_viewer(output_dir: Path, W: int, H: int):
    """Copy the HTML viewer into the output directory."""
    viewer_src = Path(__file__).parent.parent / 'viewer' / 'viewer.html'

    if not viewer_src.exists():
        # Create inline if viewer source doesn't exist
        create_default_viewer(output_dir, W, H)
        return

    content = viewer_src.read_text()
    # Fill in WSI dimensions
    content = content.replace('{{WIDTH}}', f'{W:,}')
    content = content.replace('{{HEIGHT}}', f'{H:,}')

    (output_dir / 'viewer.html').write_text(content)
    logger.info(f"Viewer: {output_dir / 'viewer.html'}")


def create_default_viewer(output_dir: Path, W: int, H: int):
    """Create viewer.html if template not available."""
    html = generate_viewer_html(W, H)
    (output_dir / 'viewer.html').write_text(html)
    logger.info(f"Viewer (inline): {output_dir / 'viewer.html'}")


def generate_viewer_html(W: int, H: int) -> str:
    """Generate the OpenSeadragon viewer HTML."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CRC Tissue Segmentation Viewer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/openseadragon.min.js"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #1a1a2e; color: #eee; font-family: -apple-system, sans-serif; }}
.header {{ background: #16213e; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #e94560; }}
.header h1 {{ font-size: 18px; color: #e94560; }}
.controls {{ display: flex; gap: 10px; align-items: center; }}
.controls button {{ padding: 8px 16px; border: none; border-radius: 4px; cursor: pointer; font-size: 13px; }}
.controls button.active {{ background: #e94560; color: white; }}
.controls button:not(.active) {{ background: #0f3460; color: #eee; }}
.viewer-container {{ display: flex; height: calc(100vh - 100px); }}
.viewer-panel {{ flex: 1; position: relative; border: 1px solid #333; }}
.viewer-panel .label {{ position: absolute; top: 10px; left: 10px; z-index: 100; background: rgba(0,0,0,0.7); padding: 5px 12px; border-radius: 4px; font-size: 13px; font-weight: bold; }}
#viewer-1, #viewer-2, #viewer-3 {{ width: 100%; height: 100%; }}
.legend {{ width: 180px; background: #16213e; padding: 15px; border-left: 1px solid #333; }}
.legend h3 {{ margin-bottom: 15px; font-size: 14px; color: #e94560; }}
.legend-item {{ display: flex; align-items: center; margin-bottom: 8px; }}
.legend-swatch {{ width: 20px; height: 20px; border-radius: 3px; margin-right: 8px; border: 1px solid #555; }}
.mode-single .viewer-panel:nth-child(2), .mode-single .viewer-panel:nth-child(3) {{ display: none; }}
.mode-sidebyside .viewer-panel:nth-child(3) {{ display: none; }}
.stats {{ background: #0f3460; padding: 8px 20px; font-size: 12px; display: flex; gap: 20px; }}
</style>
</head>
<body>
<div class="header">
    <h1>CRC Tissue Segmentation Viewer</h1>
    <div class="controls">
        <button id="btn-overlay" class="active" onclick="setMode('single','overlay')">Overlay</button>
        <button id="btn-he" onclick="setMode('single','he')">H&amp;E</button>
        <button id="btn-seg" onclick="setMode('single','seg')">Segmentation</button>
        <button id="btn-side" onclick="setMode('sidebyside')">Side by Side</button>
        <button id="btn-triple" onclick="setMode('triple')">All Three</button>
    </div>
</div>
<div class="stats">
    <span>WSI: {W:,} × {H:,} pixels</span>
    <span>40× native resolution (0.2525 µm/px)</span>
    <span>Classification: 128px window, 64px stride</span>
</div>
<div class="viewer-container mode-single" id="container">
    <div class="viewer-panel"><div class="label" id="label-1">Overlay</div><div id="viewer-1"></div></div>
    <div class="viewer-panel"><div class="label" id="label-2">H&amp;E</div><div id="viewer-2"></div></div>
    <div class="viewer-panel"><div class="label" id="label-3">Segmentation</div><div id="viewer-3"></div></div>
    <div class="legend">
        <h3>Tissue Classes</h3>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(255,0,0)"></div>Tumor</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(255,165,0)"></div>Stroma</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(128,0,128)"></div>Lymphocytes</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(0,255,255)"></div>Smooth Muscle</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(0,255,0)"></div>Normal Colon</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(139,90,43)"></div>Debris</div>
        <div class="legend-item"><div class="legend-swatch" style="background:rgb(255,255,0)"></div>Adipose</div>
        <div class="legend-item"><div class="legend-swatch" style="background:#fff;border:1px solid #999"></div>Background</div>
    </div>
</div>
<script>
var viewers = {{}};
window.viewers = viewers;

function initViewers() {{
    var opts = {{
        showNavigator: true,
        navigatorPosition: 'BOTTOM_RIGHT',
        prefixUrl: 'https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/images/',
        maxZoomPixelRatio: 4,
        minZoomLevel: 0,
        defaultZoomLevel: 0,
        visibilityRatio: 1.0,
        constrainDuringPan: true,
    }};
    viewers[1] = OpenSeadragon(Object.assign({{id:'viewer-1'}}, opts));
    viewers[2] = OpenSeadragon(Object.assign({{id:'viewer-2', showNavigator: false}}, opts));
    viewers[3] = OpenSeadragon(Object.assign({{id:'viewer-3', showNavigator: false}}, opts));

    viewers[1].addHandler('open', function() {{ viewers[1].viewport.goHome(true); }});
    viewers[1].addHandler('zoom', syncViewers);
    viewers[1].addHandler('pan', syncViewers);
}}

function syncViewers() {{
    var center = viewers[1].viewport.getCenter();
    var zoom = viewers[1].viewport.getZoom();
    [2,3].forEach(function(id) {{
        if(viewers[id].viewport) {{
            viewers[id].viewport.zoomTo(zoom, null, true);
            viewers[id].viewport.panTo(center, true);
        }}
    }});
}}

function setSource(id, type) {{
    viewers[id].open('deepzoom/' + type + '.dzi');
}}

function setMode(mode, source) {{
    document.getElementById('container').className = 'viewer-container mode-' + mode;
    document.querySelectorAll('.controls button').forEach(function(b) {{ b.classList.remove('active'); }});

    if (mode === 'single') {{
        document.getElementById('btn-' + source).classList.add('active');
        setSource(1, source);
        document.getElementById('label-1').textContent = source === 'overlay' ? 'Overlay' : source === 'he' ? 'H&E' : 'Segmentation';
    }} else if (mode === 'sidebyside') {{
        document.getElementById('btn-side').classList.add('active');
        setSource(1, 'he');
        setSource(2, 'overlay');
        document.getElementById('label-1').textContent = 'H&E';
        document.getElementById('label-2').textContent = 'Overlay';
    }} else if (mode === 'triple') {{
        document.getElementById('btn-triple').classList.add('active');
        setSource(1, 'he');
        setSource(2, 'overlay');
        setSource(3, 'seg');
        document.getElementById('label-1').textContent = 'H&E';
        document.getElementById('label-2').textContent = 'Overlay';
        document.getElementById('label-3').textContent = 'Segmentation';
    }}
}}

initViewers();
setMode('single', 'overlay');
</script>
</body>
</html>"""


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Full WSI segmentation pipeline")
    parser.add_argument('--wsi', required=True, help='Path to WSI file (.svs)')
    parser.add_argument('--model-dir', required=True, help='Directory with classifier.pkl')
    parser.add_argument('--output-dir', required=True, help='Output directory for DeepZoom')
    parser.add_argument('--window', type=int, default=128, help='Classification window size')
    parser.add_argument('--stride', type=int, default=64, help='Classification stride')
    parser.add_argument('--workers', type=int, default=None, help='Parallel workers (default: CPU count)')

    args = parser.parse_args()

    wsi_path = args.wsi
    model_path = str(Path(args.model_dir) / 'classifier.pkl')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(model_path).exists():
        logger.error(f"Model not found: {model_path}")
        logger.error("Train the classifier first with train_classifier.py")
        sys.exit(1)

    n_workers = args.workers if args.workers else min(mp.cpu_count(), 12)

    slide = openslide.OpenSlide(wsi_path)
    W, H = slide.dimensions
    slide.close()

    # Step 1: Classify
    logger.info("=" * 60)
    logger.info("STEP 1: Full WSI Classification")
    logger.info("=" * 60)

    class_map_path = output_dir / 'full_class_map.npy'
    if class_map_path.exists():
        logger.info("Loading existing class map...")
        class_map = np.load(str(class_map_path))
    else:
        class_map = classify_full_wsi(
            wsi_path, model_path, output_dir,
            window=args.window, stride=args.stride, n_workers=n_workers
        )

    # Step 2: DeepZoom
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: DeepZoom Pyramid Generation")
    logger.info("=" * 60)
    generate_deepzoom(wsi_path, class_map, output_dir)

    # Step 3: Viewer
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: HTML Viewer")
    logger.info("=" * 60)
    copy_viewer(output_dir, W, H)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Output: {output_dir}")
    logger.info("\nTo view:")
    logger.info(f"  cd {output_dir}")
    logger.info(f"  python -m http.server 8080")
    logger.info(f"  Open http://localhost:8080/viewer.html")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()

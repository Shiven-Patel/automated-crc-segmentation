# Viewer Guide

The viewer runs entirely locally on your laptop. No hosting required.

## Launching

After `segment_wsi.py` finishes:

```bash
cd output
python -m http.server 8080
```

Open in browser: **http://localhost:8080/viewer.html**

⚠️ Don't open the HTML file directly with `file://` — modern browsers block local file requests for security. The Python HTTP server avoids this.

To stop the server: `Ctrl+C` in the terminal.

## View Modes

Top toolbar buttons:

- **Overlay** — segmentation colors painted over H&E (default)
- **H&E Only** — raw slide without classifications
- **Segmentation** — pure colors only
- **Side by Side** — H&E and overlay synced
- **All Three** — H&E, overlay, and segmentation all synced

When viewers are synced, panning or zooming one moves the others to the same location.

## Controls

- **Mouse wheel** — zoom
- **Click and drag** — pan
- **Double-click** — zoom in
- **Home button** (bottom right) — reset view

## Class Colors

| Color | Class |
|-------|-------|
| Red | Tumor |
| Orange | Stroma (includes mucin) |
| Purple | Lymphocytes |
| Cyan | Smooth Muscle |
| Green | Normal Colon |
| Brown | Debris |
| Yellow | Adipose |
| White | Background |

## Common Issues

**Black screen on load:** Press the Home button (bottom right) or run in browser console:
```javascript
window.viewers[1].viewport.goHome()
```

**Tiles loading slowly:** Try a faster server:
```bash
npm install -g http-server
http-server -p 8080
```

**CORS errors:** You opened the HTML file directly. Always use the HTTP server.

**Port 8080 already in use:** Use a different port:
```bash
python -m http.server 8081
```

## Sharing Output

The entire `output/` folder is portable. Send it to anyone and they can launch the viewer locally with the same `python -m http.server` command.

To compress for sharing:
```bash
zip -r viewer_output.zip output/
```

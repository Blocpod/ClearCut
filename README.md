# ClearCut — On-Device Background Remover

Studio-grade background removal that runs **entirely in the browser**. No uploads, no accounts, no paywalled resolution.

## Run

```
node clearcut/serve.mjs   # http://localhost:4950
```

Or via the workspace launcher: server name `clearcut`, port **4950**.

## How it works

- Segmentation: **ISNet** running on ONNX Runtime Web (WASM), via `@imgly/background-removal` 1.7.0 loaded from jsdelivr.
- Model + WASM assets stream from img.ly's asset CDN (`staticimgly.com`) on first use, then live in the browser cache. The npm data package is >150 MB, so jsdelivr can't serve it — don't point `publicPath` there.
- The app requests the raw **mask** from the model and does all compositing locally, which is what enables feather / erode–dilate / background replacement without re-running inference.
- `serve.mjs` sends COOP/COEP headers so the page is cross-origin isolated → ONNX gets **multithreaded WASM** (large speedup). Keep those headers if you swap servers.

## Features

- Drag & drop, file picker, and clipboard paste in; PNG / WebP / JPEG download and clipboard copy out — always at full source resolution.
- Backgrounds: transparent, solid colors + custom picker, gradient presets, blurred original, custom image.
- Edge controls: feather (mask blur) and erode ↔ dilate (mask levels).
- Before/after compare slider, batch queue with per-image settings, model quality selector (Fast / Balanced / Best).
- Test hook for automation: `window.__clearcut.addBlob(blob, name)`.

Zero build step, zero npm dependencies — three static files plus a static server.

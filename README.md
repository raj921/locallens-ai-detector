# LocalLens

Local, offline AI-image detection for Chrome. No server, uploads, API, telemetry, or hash lookup.

[▶ Watch the 17-second showcase](docs/media/showcase.mp4)

[Rajkumar on X](https://x.com/qilua02/status/2088676262353236292)

## Features

- Scans normal, lazy-loaded, and infinite-scroll images.
- Shows an AI score on every analyzed image.
- Blurs images at the selected threshold.
- Updates immediately when settings change.
- Uses image pixels only.

## Install the release

1. Download `locallens-chrome-v1.0.0.zip` from the [latest GitHub release](https://github.com/raj921/locallens-ai-detector/releases/latest).
2. Extract the archive.
3. Open `chrome://extensions` in Chrome 121 or newer.
4. Enable **Developer mode**.
5. Choose **Load unpacked** and select the extracted folder.
6. Open any image-heavy page. LocalLens begins scoring visible and near-viewport images automatically.

The archive includes all weights.

## Use it

The popup has:

- an on/off switch; and
- an AI-confidence slider (65% by default).

The 65% default maps to the model's published decision cutoff. A score is not proof of authorship.

## Benchmark showcase

Open [benchmark.html](benchmark.html) through a static web server for the infinite-scroll mixed gallery used in the demo:

```bash
npx serve . -l 4173
# then open http://127.0.0.1:4173/benchmark.html
```

Labels stay in [`benchmark/ground-truth.json`](benchmark/ground-truth.json), which the page never loads. The gallery is a demo. See [model evidence](docs/MODEL.md).

Public evidence: 95.0% validation balanced accuracy; 98.2% / 87.8% AI recall on never-trained generator families (Wukong, VQDM); 93.6% real recall on an unseen COCO real-image holdout; 93.3% balanced accuracy on the combined unseen holdout. See [model evidence](docs/MODEL.md) and [`../eval/summary.json`](../eval/summary.json). Private results are not guaranteed.

## Build from source

Node 20+ builds the extension. Python exports the model once. Neither is needed at runtime.

```bash
npm ci
# train the head once (see ../eval/README.md for the full pipeline), then:
python3 -m venv .venv
.venv/bin/pip install -r tools/model-requirements.txt
.venv/bin/python tools/export_siglip_model.py --head ../eval/head.npz
.venv/bin/python tools/evaluate_candidate.py   # optional: showcase numbers
node tools/parity_check.mjs                    # proves JS == Python pipeline
npm run check
npm run build
npm run test:e2e
npm run package
```

Set `E2E_SAVE_VIDEO=0` when FFmpeg is unavailable; the browser assertions still run and the recording step is skipped.

The exporter verifies pinned hashes and ONNX parity and bakes the trained head into a single ONNX graph. The final ZIP is written to `release/`.

`npm run build:lean` omits the model and cannot perform inference.

## Architecture

```mermaid
flowchart LR
  P["Ordinary web page"] -->|"new and visible img elements"| C["MV3 content script"]
  C -->|"image URL only"| B["Extension service worker"]
  B -->|"deduplicated job"| O["Bundled offscreen document"]
  O -->|"fetch under declared host permission"| I["Pixels in browser memory"]
  I --> M["Bundled ViT-B/16 ONNX"]
  M -->|"WebGPU; Wasm fallback"| S["Normalized AI confidence score"]
  S --> C
  C --> V["Badge + reversible blur"]
  U["Popup: on/off + threshold"] -->|"chrome.storage.local"| C
```

See [privacy](PRIVACY.md), [security](SECURITY.md), and [bounty compliance](docs/COMPLIANCE.md).

## Tests

```bash
npm run check       # strict TypeScript + unit tests
npm run test:e2e    # real Chromium extension, popup controls, gallery, offline replay
```

E2E output is written to `output/playwright/`.

## License

LocalLens is [MIT licensed](LICENSE). Third-party terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

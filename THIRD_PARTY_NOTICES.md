# Third-party notices

## Detector

- Backbone: [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224)
- Revision: `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`
- License: Apache-2.0
- Source weight SHA-256: `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`
- The classification head is trained by this project on public datasets (GenImage, FLUX.1-schnell, Defactify, picsum/Unsplash); training code and data recipe are in the repository.

## Runtime

- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), Microsoft Corporation, MIT.
- The build writes exact bundled dependency licenses to `RUNTIME_LICENSES.txt` inside the extension.

## Showcase images

Per-file sources are in [`benchmark/ground-truth.json`](benchmark/ground-truth.json). Unsplash fixtures retain the Unsplash License. Model-card examples retain their upstream terms. Showcase images are excluded from the extension ZIP.

# Model export

The extension packages a browser-ready ONNX conversion of
`google/siglip-base-patch16-224` with the trained LocalLens classification head.
The source revision and SHA-256 are pinned in `tools/export_siglip_model.py`.

Python is used only to produce the static ONNX artifact. It is not installed,
started, or contacted by the extension at runtime.

```sh
python3.12 -m venv .venv-model
.venv-model/bin/pip install -r tools/model-requirements.txt
.venv-model/bin/python tools/export_siglip_model.py --head ../eval/head.npz
```

The float32 exporter checks the ONNX graph and numerical parity with PyTorch. Outputs:

- `.model/detector.onnx`
- `.model/model-metadata.json`

The packaged extension needs no Python runtime.

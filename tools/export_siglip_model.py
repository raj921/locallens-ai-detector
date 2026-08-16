#!/usr/bin/env python3
"""Export the LocalLens detector: frozen SigLIP-B/16 backbone plus trained head."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1]
MODEL = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
SOURCE_SHA256 = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"
DEFAULT_HEAD = ROOT.parent / "eval" / "head.npz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Detector(torch.nn.Module):
    def __init__(self, vision: SiglipVisionModel, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.vision = vision
        self.weight = weight.view(1, -1)
        self.bias = bias.view(1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.vision(pixel_values).pooler_output
        features = features / (features.norm(dim=-1, keepdim=True) + 1e-9)
        ai_logit = (features * self.weight).sum(dim=-1, keepdim=True) + self.bias
        return torch.cat([torch.zeros_like(ai_logit), ai_logit], dim=-1)


def cap512(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    if max(w, h) > 512:
        r = 512 / max(w, h)
        image = image.resize((max(224, round(w * r)), max(224, round(h * r))), Image.BILINEAR)
    return image


def parity_images(limit: int) -> list[Path]:
    return sorted((ROOT / "benchmark" / "assets").glob("*"))[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", type=Path, default=DEFAULT_HEAD, help="head.npz with w, b, thr")
    parser.add_argument("--parity-count", type=int, default=8, help="benchmark images baked into the parity reference (0 disables)")
    args = parser.parse_args()

    head = np.load(args.head)
    weight = torch.from_numpy(head["w"].astype(np.float32))
    bias = torch.from_numpy(np.asarray(head["b"], dtype=np.float32))
    threshold = float(head["thr"])

    source = Path(hf_hub_download(MODEL, "model.safetensors", revision=REVISION))
    if sha256(source) != SOURCE_SHA256:
        raise RuntimeError("Pinned source weight hash mismatch.")
    vision = SiglipVisionModel.from_pretrained(MODEL, revision=REVISION).eval()
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION)
    model = Detector(vision, weight, bias).eval()

    output = ROOT / ".model" / "detector.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.onnx")

    def run(torch_module: torch.nn.Module, pixels: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            return torch_module(pixels).numpy()

    sample = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    torch.onnx.export(
        model,
        (sample,),
        str(temporary),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(str(temporary))
    onnx.checker.check_model(graph, full_check=True)
    session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])

    error = float(np.max(np.abs(run(model, sample) - session.run(None, {"pixel_values": sample.numpy()})[0])))
    if error > 1e-4:
        raise RuntimeError(f"ONNX parity failed: {error}")

    references: list[dict] = []
    images = parity_images(args.parity_count)
    for path in images:
        image = cap512(Image.open(path).convert("RGB"))
        array = np.asarray(image)
        pixels = processor(image, return_tensors="np")["pixel_values"].astype(np.float32)
        logits = run(model, torch.from_numpy(pixels))
        references.append({
            "name": path.name,
            "width": int(array.shape[1]),
            "height": int(array.shape[0]),
            "rgb_base64": base64.b64encode(array.tobytes()).decode(),
            "pixels_base64": base64.b64encode(pixels.reshape(-1).tobytes()).decode(),
            "logits": [float(logits[0, 0]), float(logits[0, 1])],
        })

    temporary.replace(output)
    (ROOT / ".model" / "parity-reference.json").write_text(json.dumps({
        "model": MODEL, "revision": REVISION, "images": references,
    }) + "\n")
    (ROOT / ".model" / "model-metadata.json").write_text(json.dumps({
        "model": MODEL,
        "revision": REVISION,
        "license": "Apache-2.0",
        "source_sha256": SOURCE_SHA256,
        "head_source": str(args.head),
        "decision_threshold": threshold,
        "artifact_bytes": output.stat().st_size,
        "artifact_sha256": sha256(output),
        "input": {"name": "pixel_values", "shape": [1, 3, 224, 224], "mean": processor.image_mean, "std": processor.image_std},
        "output": {"name": "logits", "labels": {"0": "real", "1": "ai_generated"}},
        "maximum_absolute_logit_error": error,
    }, indent=2) + "\n")
    print(json.dumps({"output": str(output), "bytes": output.stat().st_size, "logit_error": error, "threshold": threshold, "parity_images": len(images)}))


if __name__ == "__main__":
    main()

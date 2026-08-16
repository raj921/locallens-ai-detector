#!/usr/bin/env python3
"""Evaluate the exported detector on independent local/URL samples.

Scores flow through the exact browser pipeline: Pillow bicubic 224x224
preprocessing (parity-tested against the extension's JS implementation) and
the packaged ONNX artifact, decided at the model's tuned threshold.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / ".model" / "detector.onnx"
METADATA_PATH = ROOT / ".model" / "model-metadata.json"


def open_image(source: str) -> Image.Image:
    if source.startswith("http"):
        request = urllib.request.Request(source, headers={"User-Agent": "LocalLens-evaluation/1.0"})
        with urllib.request.urlopen(request, timeout=45) as response:
            return Image.open(BytesIO(response.read())).convert("RGB")
    return Image.open(ROOT / source).convert("RGB")


def pixels(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    w, h = image.size
    if max(w, h) > 512:
        r = 512 / max(w, h)
        image = image.resize((max(224, round(w * r)), max(224, round(h * r))), Image.BILINEAR)
    resized = image.resize((224, 224), Image.BICUBIC)
    array = np.asarray(resized).astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return array.transpose(2, 0, 1)[None]


def main() -> int:
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    threshold = float(json.loads(METADATA_PATH.read_text())["decision_threshold"])
    ground_truth = json.loads((ROOT / "benchmark" / "ground-truth.json").read_text())
    samples = [
        {"id": row["file"], "label": row["label"], "source": f"benchmark/assets/{row['file']}"}
        for row in ground_truth["samples"]
    ]
    external_path = ROOT / "output" / "external-gallery" / "manifest.json"
    if external_path.exists():
        external = json.loads(external_path.read_text())
        samples.extend({"id": row["id"], "label": row["label"], "source": row["url"]} for row in external["samples"])

    rows = []
    batch: list[dict] = []
    images: list[np.ndarray] = []
    for row in samples:
        try:
            images.append(pixels(open_image(row["source"])))
            batch.append(row)
        except Exception as error:
            print(f"skip {row['id']}: {error}", file=sys.stderr)
    for start in range(0, len(images), 8):
        chunk = batch[start:start + 8]
        logits = np.concatenate([session.run(None, {"pixel_values": images[start + i]})[0] for i in range(len(chunk))])
        for row, logit in zip(chunk, logits):
            probability = float(1 / (1 + np.exp(-(logit[1] - logit[0]))))
            rows.extend([{**row, "ai_probability": probability, "prediction": "ai" if probability >= threshold else "real"}])

    def metrics(selected: list[dict]) -> dict:
        real = [row for row in selected if row["label"] == "real"]
        ai = [row for row in selected if row["label"] == "ai"]
        tnr = sum(row["prediction"] == "real" for row in real) / len(real)
        tpr = sum(row["prediction"] == "ai" for row in ai) / len(ai)
        return {"count": len(selected), "real_recall": tnr, "ai_recall": tpr, "balanced_accuracy": (tnr + tpr) / 2}

    report = {
        "model": json.loads(METADATA_PATH.read_text())["model"],
        "artifact_sha256": json.loads(METADATA_PATH.read_text())["artifact_sha256"],
        "threshold": threshold,
        "showcase": metrics([row for row in rows if row["id"].startswith("frame-")]),
        "external": metrics([row for row in rows if not row["id"].startswith("frame-")]) if any(not row["id"].startswith("frame-") for row in rows) else None,
        "combined": metrics(rows),
        "results": rows,
    }
    output = ROOT / "output" / "candidate-evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["model", "threshold", "showcase", "external", "combined"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

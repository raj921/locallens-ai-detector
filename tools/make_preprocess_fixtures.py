#!/usr/bin/env python3
"""Regenerate tests/fixtures-preprocess.json.

The fixtures pin the extension's JS preprocessing (512px bilinear cap +
Pillow BICUBIC 224x224, see src/preprocess.ts) to byte-level Pillow output.
Run with the Pillow from tools/model-requirements.txt and commit the result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)


def cap512(img: Image.Image) -> Image.Image:
    w, h = img.size
    if max(w, h) > 512:
        r = 512 / max(w, h)
        img = img.resize((max(224, round(w * r)), max(224, round(h * r))), Image.BILINEAR)
    return img


cases = [
    ("noise_512x384_nocap", rng.integers(0, 256, (384, 512, 3), dtype=np.uint8)),
    ("noise_1024x768_capped", rng.integers(0, 256, (768, 1024, 3), dtype=np.uint8)),
]
smooth = rng.integers(0, 256, (900, 700, 3), dtype=np.uint8)
cases.append(("smooth_700x900_capped", np.asarray(Image.fromarray(smooth).filter(ImageFilter.GaussianBlur(4)))))
cases.append(("upscale_160x140_nocap", rng.integers(0, 256, (160, 140, 3), dtype=np.uint8)))

out = {}
for name, arr in cases:
    ref = np.asarray(cap512(Image.fromarray(arr)).resize((224, 224), Image.BICUBIC))
    out[name] = {"w": int(arr.shape[1]), "h": int(arr.shape[0]), "rgb": arr.reshape(-1).tolist(), "expect": ref.reshape(-1).tolist()}

path = ROOT / "tests" / "fixtures-preprocess.json"
path.write_text(json.dumps(out) + "\n")
print(f"wrote {path} ({path.stat().st_size} bytes)")

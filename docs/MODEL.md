# Model evidence

## Pinned detector

LocalLens bundles a frozen [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224) backbone at revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` with a logistic-regression head trained by this project (the UnivFD recipe: L2-normalized pooled feature, linear probe). Both are fused into a single ONNX graph whose `[real, ai]` logits keep the extension's sigmoid scoring unchanged.

- source weight SHA-256: `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`
- ONNX SHA-256: see [`model-artifact.json`](model-artifact.json)
- input: RGB, 512px long-side bilinear cap, then Pillow-equivalent bicubic 224×224, mean/std `[0.5, 0.5, 0.5]`
- preprocessing parity: the JS pipeline reproduces Pillow output to 1–2 LSB and the packaged ONNX to ≤2.5 percentage points of AI probability (byte-level fixtures in `tests/`, model-level harness in `tools/parity_check.mjs`)

The previous pinned ViT detector was replaced after a bake-off ([`../eval/bakeoff.py`](../eval/bakeoff.py), [`results.json`](../eval/results.json)) showed it collapses from its author-reported 92.5% balanced accuracy to 60.7% on out-of-distribution generators.

## Training data

Public datasets, each image embedded clean and degraded (random JPEG q45–85 or 3× rescale): GenImage (ADM, glide, MidJourney), Stable Diffusion 1.4 (DiffusionDB), FLUX.1-schnell, Defactify (AI + real), picsum/Unsplash web photography, and 3,008 COCO real images (~43,300 train images). Wukong and VQDM are held out entirely as unseen-generator probes; a separate 1,024-image COCO real holdout measures false positives on unseen photography.

## Results (leak-free)

| Estimate | Value |
|---|---:|
| Validation balanced accuracy (tuned threshold) | 95.0% |
| Holdout AI recall, Wukong (never trained) | 98.2% |
| Holdout AI recall, VQDM (never trained) | 87.8% |
| Unseen COCO real recall | 93.6% |
| **Combined unseen holdout balanced accuracy** | **93.3%** |

Full numbers: [`../eval/summary.json`](../eval/summary.json). The previous detector scored 83.33% on a 31-image independent check and 76.73% across 43 images; the 12-image showcase subset is only 58% for this head (2 unique AI images, one of which it misses), a reminder that small curated sets are noisy and that scores are probabilistic.

## 65% threshold calibration

The UI exposes a monotonic normalized score: raw `p(AI)=0` maps to 0%, the head's tuned cutoff `p(AI)=0.46` maps to 65%, and `p(AI)=1` maps to 100%. The default 65% UI threshold therefore preserves the tuned operating point. The display score is not an empirical probability.

## Limitations

- Detection is probabilistic and can produce false positives and false negatives.
- Novel generators, heavy editing, artwork, and stylized studio photography may shift scores; rare real photographs (~0.7% of web photos in validation) still score above 70%.
- The model scores a whole image; it does not localize edited regions.
- Public results do not guarantee the private bounty result.

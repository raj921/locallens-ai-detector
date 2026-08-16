import { build } from "esbuild";
import { readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const reference = JSON.parse(readFileSync(path.join(root, ".model", "parity-reference.json"), "utf8"));

const bundle = path.join(os.tmpdir(), `locallens-parity-${process.pid}.mjs`);
await build({
  stdin: { contents: `export { preprocessImage } from ${JSON.stringify(path.join(root, "src", "preprocess.ts"))};`, resolveDir: root, loader: "ts" },
  bundle: true,
  platform: "node",
  format: "esm",
  outfile: bundle,
  logLevel: "silent",
});
const { preprocessImage } = await import(pathToFileURL(bundle).href);

const SIZE = 224;
function tensorFromRgba(rgba, width, height) {
  const rgb = preprocessImage(rgba, width, height, SIZE);
  const plane = SIZE * SIZE;
  const values = new Float32Array(plane * 3);
  for (let index = 0; index < plane; index += 1) {
    const pixel = index * 3;
    values[index] = ((rgb[pixel] ?? 0) / 255 - 0.5) / 0.5;
    values[plane + index] = ((rgb[pixel + 1] ?? 0) / 255 - 0.5) / 0.5;
    values[plane * 2 + index] = ((rgb[pixel + 2] ?? 0) / 255 - 0.5) / 0.5;
  }
  return values;
}

let failed = false;
let worstPixel = 0;
let worstLogit = 0;
let worstProbability = 0;
let onnxChecked = 0;

let session;
let ort;
try {
  ort = (await import("onnxruntime-web")).default;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = path.join(root, "node_modules", "onnxruntime-web", "dist") + path.sep;
  session = await ort.InferenceSession.create(readFileSync(path.join(root, ".model", "detector.onnx")), { executionProviders: ["wasm"] });
} catch (error) {
  console.warn("onnxruntime-web unavailable in Node; skipping logits check:", error?.message ?? error);
}

for (const image of reference.images) {
  const rgb = Buffer.from(image.rgb_base64, "base64");
  const rgba = new Uint8ClampedArray(image.width * image.height * 4);
  for (let i = 0; i < image.width * image.height; i += 1) {
    rgba[i * 4] = rgb[i * 3] ?? 0;
    rgba[i * 4 + 1] = rgb[i * 3 + 1] ?? 0;
    rgba[i * 4 + 2] = rgb[i * 3 + 2] ?? 0;
    rgba[i * 4 + 3] = 255;
  }
  const values = tensorFromRgba(rgba, image.width, image.height);
  const bytes = Buffer.from(image.pixels_base64, "base64");
  const expected = new Float32Array(bytes.length / 4);
  for (let i = 0; i < expected.length; i += 1) expected[i] = bytes.readFloatLE(i * 4);

  let pixelMax = 0;
  for (let i = 0; i < values.length; i += 1) pixelMax = Math.max(pixelMax, Math.abs(values[i] - expected[i]));
  worstPixel = Math.max(worstPixel, pixelMax);
  if (pixelMax > 0.016) {
    failed = true;
    console.error(`${image.name}: pixel parity failed (max ${pixelMax})`);
  }

  if (session) {
    const tensor = new ort.Tensor("float32", values, [1, 3, SIZE, SIZE]);
    const output = await session.run({ [session.inputNames[0]]: tensor });
    const logits = output[session.outputNames[0]].data;
    const delta = Math.max(Math.abs(logits[0] - image.logits[0]), Math.abs(logits[1] - image.logits[1]));
    const probability = (logit) => 1 / (1 + Math.exp(-logit));
    const probabilityDelta = Math.abs(probability(logits[1] - logits[0]) - probability(image.logits[1] - image.logits[0]));
    worstLogit = Math.max(worstLogit, delta);
    worstProbability = Math.max(worstProbability, probabilityDelta);
    onnxChecked += 1;
    if (probabilityDelta > 0.025) {
      failed = true;
      console.error(`${image.name}: probability parity failed (max ${probabilityDelta})`);
    }
  }
}

console.log(`pixel parity: worst ${worstPixel.toFixed(6)} over ${reference.images.length} images`);
if (session) console.log(`logits parity: worst ${worstLogit.toExponential(2)} over ${onnxChecked} images`);
if (session) console.log(`probability parity: worst ${(worstProbability * 100).toFixed(2)} percentage points over ${onnxChecked} images`);
if (failed) process.exit(1);
console.log("parity OK");

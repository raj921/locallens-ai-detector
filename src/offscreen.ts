import * as ort from "onnxruntime-web/webgpu";
import { probabilitiesFromLogits, type DetectionResult } from "./core";
import { preprocessImage } from "./preprocess";
import type { AnalyzeResponse, RuntimeRequest } from "./protocol";

const IMAGE_SIZE = 224;
const MEAN = [0.5, 0.5, 0.5] as const;
const STD = [0.5, 0.5, 0.5] as const;
const MAX_IMAGE_BYTES = 24 * 1024 * 1024;
const MAX_DECODED_PIXELS = 40 * 1024 * 1024;

let sessionPromise: Promise<ort.InferenceSession> | undefined;
let selectedEngine = "Loading";
let queue = Promise.resolve();

ort.env.logLevel = "warning";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = chrome.runtime.getURL("ort/");
ort.env.webgpu.powerPreference = "high-performance";

async function createSession(): Promise<ort.InferenceSession> {
  const modelUrl = chrome.runtime.getURL("model/detector.onnx");
  try {
    selectedEngine = "WebGPU";
    return await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["webgpu"],
      graphOptimizationLevel: "all",
    });
  } catch (error) {
    console.warn("LocalLens WebGPU unavailable; using Wasm.", error);
    selectedEngine = "Wasm";
    return ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
}

function getSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= createSession();
  return sessionPromise;
}

async function loadBitmap(url: string): Promise<ImageBitmap> {
  if (!/^(https?:|data:|blob:)/i.test(url)) throw new Error("Unsupported image URL.");
  const response = await fetch(url, { cache: "force-cache", credentials: "include" });
  if (!response.ok) throw new Error(`Image fetch failed (${response.status}).`);
  const size = Number(response.headers.get("content-length") ?? 0);
  if (size > MAX_IMAGE_BYTES) throw new Error("Image exceeds the 24 MB safety limit.");
  const blob = await response.blob();
  if (blob.size > MAX_IMAGE_BYTES) throw new Error("Image exceeds the 24 MB safety limit.");
  if (!blob.type.startsWith("image/")) throw new Error("Resource is not an image.");
  return createImageBitmap(blob);
}

async function imageTensor(url: string): Promise<ort.Tensor> {
  const bitmap = await loadBitmap(url);
  try {
    if (bitmap.width * bitmap.height > MAX_DECODED_PIXELS) throw new Error("Image exceeds the decoded pixel safety limit.");
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
    if (!context) throw new Error("Canvas preprocessing is unavailable.");
    context.drawImage(bitmap, 0, 0);
    const pixels = preprocessImage(context.getImageData(0, 0, bitmap.width, bitmap.height).data, bitmap.width, bitmap.height, IMAGE_SIZE);
    const plane = IMAGE_SIZE * IMAGE_SIZE;
    const values = new Float32Array(plane * 3);
    for (let index = 0; index < plane; index += 1) {
      const pixel = index * 3;
      values[index] = ((pixels[pixel] ?? 0) / 255 - MEAN[0]) / STD[0];
      values[plane + index] = ((pixels[pixel + 1] ?? 0) / 255 - MEAN[1]) / STD[1];
      values[plane * 2 + index] = ((pixels[pixel + 2] ?? 0) / 255 - MEAN[2]) / STD[2];
    }
    return new ort.Tensor("float32", values, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  } finally {
    bitmap.close();
  }
}

async function analyze(url: string): Promise<DetectionResult> {
  const started = performance.now();
  const [session, tensor] = await Promise.all([getSession(), imageTensor(url)]);
  const outputs = await session.run({ [session.inputNames[0] as string]: tensor });
  const output = outputs[session.outputNames[0] as string];
  if (!output || output.data.length < 2) throw new Error("Model returned no score.");
  const realLogit = Number(output.data[0]);
  const aiLogit = Number(output.data[1]);
  if (!Number.isFinite(realLogit) || !Number.isFinite(aiLogit)) throw new Error("Model returned an invalid score.");
  return {
    ...probabilitiesFromLogits(realLogit, aiLogit),
    inferenceMs: Math.round(performance.now() - started),
    engine: selectedEngine,
  };
}

function serializedAnalyze(url: string): Promise<DetectionResult> {
  const result = queue.then(() => analyze(url));
  queue = result.then(() => undefined, () => undefined);
  return result;
}

chrome.runtime.onMessage.addListener((message: RuntimeRequest, _sender, sendResponse) => {
  if (!("target" in message) || message.target !== "offscreen") return false;
  if (message.type === "OFFSCREEN_STATUS") {
    sendResponse({ ok: true, engine: selectedEngine });
    return false;
  }
  if (message.type === "OFFSCREEN_ANALYZE") {
    void serializedAnalyze(message.url).then(
      (result): void => sendResponse({ ok: true, result } satisfies AnalyzeResponse),
      (error: unknown): void => sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) } satisfies AnalyzeResponse),
    );
    return true;
  }
  return false;
});

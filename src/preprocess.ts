export interface ResizeCoefficients {
  start: number;
  weights: number[];
}

export type Kernel = (value: number) => number;

const tent: Kernel = (value: number) => Math.max(0, 1 - Math.abs(value));

const catmullRom: Kernel = (value: number) => {
  const a = Math.abs(value);
  if (a < 1) return (1.5 * a - 2.5) * a * a + 1;
  if (a < 2) return (((a - 5) * a + 8) * a - 4) * -0.5;
  return 0;
};

export function resizeCoefficients(inputSize: number, outputSize: number, kernel: Kernel, support: number): ResizeCoefficients[] {
  const scale = inputSize / outputSize;
  const filterScale = Math.max(1, scale);
  const scaledSupport = support * filterScale;
  return Array.from({ length: outputSize }, (_, index) => {
    const center = (index + 0.5) * scale;
    const start = Math.max(0, Math.trunc(center - scaledSupport + 0.5));
    const end = Math.min(inputSize, Math.trunc(center + scaledSupport + 0.5));
    const weights: number[] = [];
    let total = 0;
    for (let source = start; source < end; source += 1) {
      const weight = kernel((source + 0.5 - center) / filterScale);
      weights.push(weight);
      total += weight;
    }
    if (total === 0) return { start, weights: weights.map(() => 0) };
    return { start, weights: weights.map((weight) => weight / total) };
  });
}

function quantize(value: number): number {
  const rounded = Math.round(value);
  return rounded < 0 ? 0 : rounded > 255 ? 255 : rounded;
}

function resize(source: Uint8ClampedArray, sourceWidth: number, sourceHeight: number, outputWidth: number, outputHeight: number, kernel: Kernel, support: number): Uint8ClampedArray {
  const horizontal = resizeCoefficients(sourceWidth, outputWidth, kernel, support);
  const vertical = resizeCoefficients(sourceHeight, outputHeight, kernel, support);
  const intermediate = new Uint8ClampedArray(outputWidth * sourceHeight * 3);

  for (let y = 0; y < sourceHeight; y += 1) {
    for (let x = 0; x < outputWidth; x += 1) {
      const coefficient = horizontal[x] as ResizeCoefficients;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let offset = 0; offset < coefficient.weights.length; offset += 1) {
        const weight = coefficient.weights[offset] as number;
        const pixel = (y * sourceWidth + coefficient.start + offset) * 4;
        r += (source[pixel] ?? 0) * weight;
        g += (source[pixel + 1] ?? 0) * weight;
        b += (source[pixel + 2] ?? 0) * weight;
      }
      const target = (y * outputWidth + x) * 3;
      intermediate[target] = quantize(r);
      intermediate[target + 1] = quantize(g);
      intermediate[target + 2] = quantize(b);
    }
  }

  const output = new Uint8ClampedArray(outputWidth * outputHeight * 3);
  for (let y = 0; y < outputHeight; y += 1) {
    const coefficient = vertical[y] as ResizeCoefficients;
    for (let x = 0; x < outputWidth; x += 1) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let offset = 0; offset < coefficient.weights.length; offset += 1) {
        const weight = coefficient.weights[offset] as number;
        const pixel = ((coefficient.start + offset) * outputWidth + x) * 3;
        r += (intermediate[pixel] ?? 0) * weight;
        g += (intermediate[pixel + 1] ?? 0) * weight;
        b += (intermediate[pixel + 2] ?? 0) * weight;
      }
      const target = (y * outputWidth + x) * 3;
      output[target] = quantize(r);
      output[target + 1] = quantize(g);
      output[target + 2] = quantize(b);
    }
  }
  return output;
}

export function preprocessImage(source: Uint8ClampedArray, width: number, height: number, outputSize = 224): Uint8ClampedArray {
  if (Math.max(width, height) > 512) {
    const ratio = 512 / Math.max(width, height);
    const cappedWidth = Math.max(224, Math.round(width * ratio));
    const cappedHeight = Math.max(224, Math.round(height * ratio));
    const capped = resize(source, width, height, cappedWidth, cappedHeight, tent, 1);
    return resize(cappedToRgba(capped, cappedWidth, cappedHeight), cappedWidth, cappedHeight, outputSize, outputSize, catmullRom, 2);
  }
  return resize(source, width, height, outputSize, outputSize, catmullRom, 2);
}

function cappedToRgba(rgb: Uint8ClampedArray, width: number, height: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    rgba[i * 4] = rgb[i * 3] ?? 0;
    rgba[i * 4 + 1] = rgb[i * 3 + 1] ?? 0;
    rgba[i * 4 + 2] = rgb[i * 3 + 2] ?? 0;
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

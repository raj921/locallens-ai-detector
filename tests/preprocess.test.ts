import { describe, expect, it } from "vitest";
import { preprocessImage } from "../src/preprocess";
import fixtures from "./fixtures-preprocess.json";

interface Fixture {
  w: number;
  h: number;
  rgb: number[];
  expect: number[];
}

// The fixtures were produced by Pillow: the eval pipeline's cap512 (bilinear,
// 512px long side) followed by the SigLIP processor's BICUBIC 224x224 resize.
// Detector scores depend on matching this byte-for-byte.
describe("Pillow bicubic preprocessing parity", () => {
  for (const [name, fixture] of Object.entries(fixtures as Record<string, Fixture>)) {
    it(`matches Pillow resize for ${name}`, () => {
      const rgba = new Uint8ClampedArray(fixture.w * fixture.h * 4);
      for (let i = 0; i < fixture.w * fixture.h; i += 1) {
        rgba[i * 4] = fixture.rgb[i * 3] ?? 0;
        rgba[i * 4 + 1] = fixture.rgb[i * 3 + 1] ?? 0;
        rgba[i * 4 + 2] = fixture.rgb[i * 3 + 2] ?? 0;
        rgba[i * 4 + 3] = 255;
      }
      const mine = preprocessImage(rgba, fixture.w, fixture.h, 224);
      expect(mine.length).toBe(fixture.expect.length);
      let worst = 0;
      let mismatched = 0;
      for (let i = 0; i < mine.length; i += 1) {
        const diff = Math.abs((mine[i] ?? 0) - (fixture.expect[i] ?? 0));
        worst = Math.max(worst, diff);
        if (diff > 0) mismatched += 1;
      }
      // Pillow uses 22-bit fixed-point coefficients; float math may disagree
      // by 1 LSB on rounding boundaries, slightly more when both resize
      // stages compound (capped images).
      expect(worst).toBeLessThanOrEqual(1);
      expect(mismatched / mine.length).toBeLessThan(0.005);
    });
  }
});

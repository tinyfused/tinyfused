// depth_post.js — DepthEstimationPipeline's post-processing for the depth-anything drop-in (tf_depth.js), with the
// bytes and values of transformers.js 4.3.2's. MIT.
// SPDX-License-Identifier: MIT
// The original (src/pipelines/depth-estimation.js) resizes the depth map to the photo with interpolate_4d (ORT-wasm
// Resize, bilinear, half_pixel), then prediction.min(), .max(), .sub(minval).div_(maxval - minval).mul_(255)
// .to('uint8') and RawImage.fromTensor(formatted.unsqueeze(0)). On a 24 MP photo (Chrome, M3 Pro) that is ~390 ms:
// Resize 58, four full-size Float32Array passes and a clone ~110, the permute in fromTensor (a copy, for one
// channel) ~220.
//  - resizeDepth: the same resize, bit for bit, with min / max in the same pass (webgpu_core/wasm/resize_core.mjs,
//    WASM SIMD128, ~16 ms there); null where SIMD128 is missing (the caller keeps interpolate_4d).
//  - depthUint8: per element the original's own expression, u = ToUint8(fround(fround(fround(v − min) / (max − min))
//    · 255)), straight into the RawImage bytes. Its own min / max when not given: four lanes of Math.min / Math.max; a
//    NaN anywhere (which Math.min propagates and the original's `<` scan seeded with element 0 skips, unless it is
//    element 0) → the original's scan. ±0 give the same bytes either way.
import { createResizeCore, resizeSupported } from './webgpu_core/wasm/resize_core.mjs';

const f = Math.fround;

/** [min, max] as transformers.js finds them (utils/maths.js min / max). */
function range(p) {
  const n = p.length;
  let a = p[0], b = a, c = a, d = a, A = a, B = a, C = a, D = a, i = 1;
  for (; i + 4 <= n; i += 4) {
    const w = p[i], x = p[i + 1], y = p[i + 2], z = p[i + 3];
    a = Math.min(a, w); b = Math.min(b, x); c = Math.min(c, y); d = Math.min(d, z);
    A = Math.max(A, w); B = Math.max(B, x); C = Math.max(C, y); D = Math.max(D, z);
  }
  for (; i < n; i++) { a = Math.min(a, p[i]); A = Math.max(A, p[i]); }
  const mn = Math.min(a, b, c, d), mx = Math.max(A, B, C, D);
  if (mn === mn && mx === mx) return [mn, mx];
  let lo = p[0], hi = p[0];
  for (let k = 1; k < n; k++) { if (p[k] < lo) lo = p[k]; if (p[k] > hi) hi = p[k]; }
  return [lo, hi];
}

let core;   // undefined: not loaded yet; null: no WebAssembly SIMD128 here

/** The depth map h × w resized to H × W as interpolate_4d(bilinear) does → { data: Float32Array [H · W], min, max }
 *  (min / max of data as transformers.js's Tensor.min() / .max() give them), or null without WebAssembly SIMD128. */
export function resizeDepth(src, h, w, H, W) {
  if (core === undefined) core = resizeSupported() ? createResizeCore() : null;
  return core ? core.bilinear(src, h, w, H, W) : null;
}

/** The original's uint8 depth image bytes for a depth map (Float32Array, row-major [H, W]) → Uint8Array [H · W].
 *  [min, max]: the map's, as transformers.js finds them (computed when not given). */
export function depthUint8(p, [mn, mx] = range(p)) {
  const n = p.length, u = new Uint8Array(n);
  const den = mx - mn;
  for (let i = 0; i < n; i++) u[i] = f(f(f(p[i] - mn) / den) * 255);
  return u;
}

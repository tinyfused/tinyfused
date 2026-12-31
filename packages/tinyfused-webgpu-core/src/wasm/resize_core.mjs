// SPDX-License-Identifier: MIT
// WASM SIMD128 bilinear resize of one f32 plane, bit for bit ONNX Runtime's Resize (mode linear, coordinate
// transformation half_pixel, antialias 0) — the op transformers.js's interpolate_4d runs on ORT-wasm — and the plane's
// min / max as transformers.js finds them, in the same pass. SIMD128 only: `resizeSupported()` false → use ORT.
//
// ORT's CPU kernel: per output coordinate o of an axis n → N (scale s = f32(N / n)), x = clamp(f32((o + 0.5) / s −
// 0.5), 0, n − 1), x1 = min(trunc(x), n − 1), x2 = min(x1 + 1, n − 1), d1 = |x − x1|, d2 = |x − x2| (0.5 / 0.5 when
// x1 = x2); then out = dx2·dy2·X11 + dx1·dy2·X21 + dx2·dy1·X12 + dx1·dy1·X22, left to right, each step rounded to f32.
// (The upper clamp is left out below: past n − 1 both taps are n − 1 and the weights 0.5 either way.)
// Here the axis tables are built in JS with that arithmetic; the module only gathers, multiplies and adds (no
// division, no FMA). An output row needs the source values at its two source rows and every column's two taps: those
// four rows of W values are gathered once per source row y1 (y2 follows from it; an upscale reuses them for several
// output rows), then each output row is four contiguous f32x4 streams. Rows go through a band of about 1 MiB in the module's
// memory and are copied out, so the memory holds the source and the band, never the whole output.
//
// min / max: f32x4.pmin / pmax (b < a ? b : a, a < b ? b : a) keep transformers.js's `<` / `>` semantics per lane (a
// NaN never replaces the running value); its scan is seeded with element 0, so a NaN first element makes both NaN.
// Padding columns (W up to a multiple of 4) repeat the last column, so they never change min / max.
//
// Exports: wasm `expand(r1, r2, tx1, tx2, e1, e2, e3, e4, nb)`, `row(e1, e2, e3, e4, dx1, dx2, out, nb, dy1, dy2, mm)`
// (byte offsets into the exported memory; nb = padded width · 4).
import { ADD, F32, GEU, I32, V128, VADD, VMUL, get, i32, loop, moduleBytes, set, splat, st, tee, vld, vst, ld } from './encoder.mjs';

const ild = [0x28, 2, 0];
const PMIN = [0xfd, 0xea, 0x01], PMAX = [0xfd, 0xeb, 0x01];
const at = (base, off) => [...get(base), ...get(off), ADD];
const step = (l, by) => [...get(l), ...i32(by), ADD, ...set(l)];

function functions() {
  // expand(r1, r2, tx1, tx2, e1, e2, e3, e4, nb): e1[k] = r1[tx1[k]], e2[k] = r1[tx2[k]], e3[k] = r2[tx1[k]],
  // e4[k] = r2[tx2[k]] (tx: byte offsets into a source row); locals 9 i, 10 o1, 11 o2
  const expand = (() => {
    const r1 = 0, r2 = 1, tx1 = 2, tx2 = 3, e1 = 4, e2 = 5, e3 = 6, e4 = 7, nb = 8, i = 9, o1 = 10, o2 = 11;
    const body = loop([...get(i), ...get(nb), GEU], [
      ...at(tx1, i), ...ild, ...set(o1), ...at(tx2, i), ...ild, ...set(o2),
      ...at(e1, i), ...at(r1, o1), ...ld, ...st,
      ...at(e2, i), ...at(r1, o2), ...ld, ...st,
      ...at(e3, i), ...at(r2, o1), ...ld, ...st,
      ...at(e4, i), ...at(r2, o2), ...ld, ...st,
      ...step(i, 4)]);
    return { type: [[I32, I32, I32, I32, I32, I32, I32, I32, I32], []], name: 'expand', locals: [[3, I32]], body };
  })();
  // row(e1, e2, e3, e4, dx1, dx2, out, nb, dy1, dy2, mm): one output row, 4 columns per step;
  // mm: 4 lane minimums then 4 lane maximums (read, updated, written back); locals 11 i, 12-17 v128
  const row = (() => {
    const e1 = 0, e2 = 1, e3 = 2, e4 = 3, dx1 = 4, dx2 = 5, out = 6, nb = 7, dy1 = 8, dy2 = 9, mm = 10;
    const i = 11, vy1 = 12, vy2 = 13, mn = 14, mx = 15, a = 16, b = 17, v = 18;
    const term = (dx, vy, e) => [...get(dx), ...get(vy), ...VMUL, ...at(e, i), ...vld, ...VMUL];
    const body = [
      ...get(dy1), ...splat, ...set(vy1), ...get(dy2), ...splat, ...set(vy2),
      ...get(mm), ...vld, ...set(mn), ...get(mm), ...i32(16), ADD, ...vld, ...set(mx),
      ...loop([...get(i), ...get(nb), GEU], [
        ...at(dx1, i), ...vld, ...set(a), ...at(dx2, i), ...vld, ...set(b),
        ...at(out, i),
        ...term(b, vy2, e1), ...term(a, vy2, e2), ...VADD, ...term(b, vy1, e3), ...VADD, ...term(a, vy1, e4), ...VADD,
        ...tee(v), ...vst,
        ...get(mn), ...get(v), ...PMIN, ...set(mn), ...get(mx), ...get(v), ...PMAX, ...set(mx),
        ...step(i, 16)]),
      ...get(mm), ...get(mn), ...vst, ...get(mm), ...i32(16), ADD, ...get(mx), ...vst,
    ];
    return { type: [[I32, I32, I32, I32, I32, I32, I32, I32, F32, F32, I32], []], name: 'row', locals: [[1, I32], [7, V128]], body };
  })();
  return [expand, row];
}

/** The module bytes (SIMD128). */
export const resizeCoreBytes = () => moduleBytes(functions());
/** Whether this engine runs the module (WebAssembly SIMD128). */
export const resizeSupported = () => typeof WebAssembly !== 'undefined' && WebAssembly.validate(resizeCoreBytes());

const f = Math.fround;
/** ORT's per-axis tables for n → N, padded to `padded` entries by repeating the last one. */
function axis(n, N, padded = N) {
  const s = f(N / n), i1 = new Int32Array(padded), i2 = new Int32Array(padded), d1 = new Float32Array(padded), d2 = new Float32Array(padded);
  for (let o = 0; o < padded; o++) {
    if (o >= N) { i1[o] = i1[N - 1]; i2[o] = i2[N - 1]; d1[o] = d1[N - 1]; d2[o] = d2[N - 1]; continue; }
    const x = Math.max(0, f(f(f(o + 0.5) / s) - 0.5));
    const a = Math.min(Math.trunc(x), n - 1), b = Math.min(a + 1, n - 1);
    i1[o] = a; i2[o] = b;
    if (a === b) { d1[o] = 0.5; d2[o] = 0.5; } else { d1[o] = f(Math.abs(x - a)); d2[o] = f(Math.abs(x - b)); }
  }
  return { i1, i2, d1, d2 };
}

const BAND_BYTES = 1 << 20;
const align16 = (n) => (n + 15) & ~15;

function wrap(instance) {
  const e = instance.exports, mem = e.memory;
  const ensure = (bytes) => { if (bytes > mem.buffer.byteLength) mem.grow(Math.ceil((bytes - mem.buffer.byteLength) / 65536)); };
  /**
   * src: Float32Array [h, w] row-major → { data: Float32Array [H, W], min, max } (min / max of data as transformers.js's
   * Tensor.min() / max() return them). opts.bandRows: output rows per band (tests).
   */
  function bilinear(src, h, w, H, W, { bandRows } = {}) {
    if (src.length !== h * w) throw new RangeError(`bilinear: ${src.length} source values for ${h} x ${w}`);
    const Wp = (W + 3) & ~3, nb = Wp * 4, Y = axis(h, H), X = axis(w, W, Wp);
    const rows = Math.max(1, Math.min(H, bandRows ?? Math.floor(BAND_BYTES / nb)));
    const mm = 0, tx1 = 32, tx2 = tx1 + nb, dx1 = tx2 + nb, dx2 = dx1 + nb, e1 = dx2 + nb, e2 = e1 + nb, e3 = e2 + nb, e4 = e3 + nb;
    const ps = e4 + nb, band = align16(ps + src.length * 4);
    ensure(band + rows * nb);
    const buf = mem.buffer;
    const ti1 = new Int32Array(buf, tx1, Wp), ti2 = new Int32Array(buf, tx2, Wp);
    for (let k = 0; k < Wp; k++) { ti1[k] = X.i1[k] * 4; ti2[k] = X.i2[k] * 4; }
    new Float32Array(buf, dx1, Wp).set(X.d1); new Float32Array(buf, dx2, Wp).set(X.d2);
    new Float32Array(buf, ps, src.length).set(src);
    new Float32Array(buf, mm, 8).set([Infinity, Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity, -Infinity]);
    const out = new Float32Array(H * W), bandView = new Float32Array(buf, band, rows * Wp);
    let p1 = -1;
    for (let y0 = 0; y0 < H; y0 += rows) {
      const n = Math.min(rows, H - y0);
      for (let r = 0; r < n; r++) {
        const y = y0 + r;
        if (Y.i1[y] !== p1) { p1 = Y.i1[y]; e.expand(ps + p1 * w * 4, ps + Y.i2[y] * w * 4, tx1, tx2, e1, e2, e3, e4, nb); }
        e.row(e1, e2, e3, e4, dx1, dx2, band + r * nb, nb, Y.d1[y], Y.d2[y], mm);
      }
      if (Wp === W) out.set(bandView.subarray(0, n * W), y0 * W);
      else for (let r = 0; r < n; r++) out.set(bandView.subarray(r * Wp, r * Wp + W), (y0 + r) * W);
    }
    const lanes = new Float32Array(buf, mm, 8);
    let min = lanes[0], max = lanes[4];
    for (let k = 1; k < 4; k++) { if (lanes[k] < min) min = lanes[k]; if (lanes[4 + k] > max) max = lanes[4 + k]; }
    if (Number.isNaN(out[0])) { min = NaN; max = NaN; }
    return { data: out, min, max };
  }
  return Object.freeze({ memory: mem, bilinear });
}

/** Synchronous load (the module is well under the main thread's synchronous-compile limit). Throws without SIMD128. */
export function createResizeCore() {
  return wrap(new WebAssembly.Instance(new WebAssembly.Module(resizeCoreBytes()), {}));
}

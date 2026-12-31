// fl_prep.js — Florence-2 load path: GPU preparation of f16 weights read raw from the fp16 ONNX files (E1116 / E1119,
// prototypes web/florence-dec-prep-jg/prep.js and web/florence-emb-prep-jg/mprep.js).
// SPDX-License-Identifier: MIT
// Integer-only kernels (no shader-f16 needed), each checked byte-identical to the JS path it replaces:
//   TR: f16 [K][N] → rows off..off+N of an f16 [*][K] buffer (transpose), optionally × 0.125 on the f16 bits with exact
//       round-to-nearest-even (= Float16Array(f32(x) × 0.125)); exhaustive over all 65536 f16 patterns (E1116).
//   WI: f16 → f32 widen (= the f32 value of each f16, as parseOnnx produces).
//   PA: writes the elements fl_f16_patch.json restores (the values the JS path would produce), after TR / WI.
// Usage: const G = makePrep(dev); … G.tr / G.wi / G.table …; G.submit() once, before any use of the outputs.
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
const TR = `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
struct Pm { K: u32, N: u32, off: u32, sc: u32, }
@group(0) @binding(2) var<uniform> pm: Pm;
fn h(i: u32) -> u32 { let w = src[i >> 1u]; return select(w & 0xffffu, w >> 16u, (i & 1u) == 1u); }
fn s8(x: u32) -> u32 {
  let s = x & 0x8000u; let e = (x >> 10u) & 31u; let m = x & 0x3ffu;
  if (e == 31u) { return x; }
  if (e >= 4u) { return x - (3u << 10u); }
  var sig = m; var sh = 3u;
  if (e != 0u) { sig = m | 0x400u; sh = 4u - e; }
  var q = sig >> sh; let r = sig & ((1u << sh) - 1u); let hf = 1u << (sh - 1u);
  if (r > hf || (r == hf && (q & 1u) == 1u)) { q = q + 1u; }
  return s | q;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let t = g.x + g.y * nw.x * 256u;
  let hk = pm.K / 2u; if (t >= pm.N * hk) { return; }
  let n = t / hk; let k = (t % hk) * 2u;
  var a = h(k * pm.N + n); var b = h((k + 1u) * pm.N + n);
  if (pm.sc == 1u) { a = s8(a); b = s8(b); }
  dst[((pm.off + n) * pm.K + k) / 2u] = a | (b << 16u);
}`;
const WI = `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
struct Pm { K: u32, N: u32, off: u32, sc: u32, }
@group(0) @binding(2) var<uniform> pm: Pm;
fn h(i: u32) -> u32 { let w = src[i >> 1u]; return select(w & 0xffffu, w >> 16u, (i & 1u) == 1u); }
fn wd(x: u32) -> u32 {
  let s = (x & 0x8000u) << 16u; let e = (x >> 10u) & 31u; let m = x & 0x3ffu;
  if (e == 31u) { return s | 0x7f800000u | (m << 13u); }
  if (e != 0u) { return s | ((e + 112u) << 23u) | (m << 13u); }
  if (m == 0u) { return s; }
  let p = firstLeadingBit(m);
  return s | ((p + 103u) << 23u) | ((m << (23u - p)) & 0x7fffffu);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let t = g.x + g.y * nw.x * 256u;
  if (t >= pm.K) { return; }
  dst[t] = wd(h(t));
}`;
const PA = `
@group(0) @binding(0) var<storage, read> pl: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let c = pl[0];
  for (var i = 0u; i < c; i = i + 1u) {
    let w = pl[1u + 3u * i]; let kd = pl[2u + 3u * i]; let v = pl[3u + 3u * i];
    if (kd == 0u) { dst[w] = v; } else if (kd == 1u) { dst[w] = (dst[w] & 0xffff0000u) | v; } else { dst[w] = (dst[w] & 0xffffu) | (v << 16u); }
  }
}`;
const f16bits = (x) => { const h = new Float16Array(1); h[0] = x; return new Uint16Array(h.buffer)[0]; };
const f32of = (b) => new Float32Array(new Uint32Array([b >>> 0]).buffer)[0];
export const isRaw = (...recs) => recs.every((r) => r && r.raw16 instanceof Uint16Array);

export function makePrep(dev) {
  const U = GPUBufferUsage;
  const mk = (code) => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
  const pTR = mk(TR), pWI = mk(WI), pPA = mk(PA);
  const enc = dev.createCommandEncoder(); const pass = enc.beginComputePass();
  const srcs = [], patches = new Map(); let done = false;
  const up = (rec) => { const b = dev.createBuffer({ size: Math.ceil(rec.raw16.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST });
    dev.queue.writeBuffer(b, 0, rec.raw16.buffer, rec.raw16.byteOffset, rec.raw16.byteLength); srcs.push(b); return b; };
  const addP = (dst, w, kd, v) => { if (!patches.has(dst)) patches.set(dst, []); patches.get(dst).push(w >>> 0, kd, v >>> 0); };
  const disp = (pp, src, dst, K, N, off, sc, threads) => {
    const ub = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); dev.queue.writeBuffer(ub, 0, new Uint32Array([K, N, off, sc]));
    pass.setPipeline(pp); pass.setBindGroup(0, bindGroup(dev, 'Florence-2', { layout: pp.getBindGroupLayout(0), entries: [src, dst, ub].map((b, i) => ({ binding: i, resource: { buffer: b } })) }));
    const wg = Math.ceil(threads / 256), x = Math.min(wg, 65535), y = Math.ceil(wg / x); pass.dispatchWorkgroups(x, y);
  };
  const G = {
    // output buffer; same size rounding as the JS path's buffers; COPY_SRC so the gate can read it back
    out: (bytes) => dev.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC }),
    // rec f16 [K][N] (raw16 + fix) → transposed rows off..off+N of dst (f16 [*][K]); sc: × 0.125
    tr(rec, dst, off, sc) { if (done) throw new Error('prep submitted'); const [K, N] = rec.dims; disp(pTR, up(rec), dst, K, N, off, sc ? 1 : 0, N * K / 2);
      if (rec.fix) for (const [i, b] of rec.fix) { const k = Math.floor(i / N), n = i % N, e = (off + n) * K + k;
        addP(dst, e >> 1, 1 + (e & 1), f16bits(sc ? f32of(b) * 0.125 : f32of(b))); } },
    // rec f16 (raw16 + fix) → f32 dst, same element order
    wi(rec, dst) { if (done) throw new Error('prep submitted'); const n = rec.raw16.length; disp(pWI, up(rec), dst, n, 0, 0, 0, n);
      if (rec.fix) for (const [i, b] of rec.fix) addP(dst, i, 0, b); },
    table(rec) { const b = G.out(rec.raw16.length * 4); G.wi(rec, b); return b; },
    // resolves once the submit proved valid
    async submit() { if (done) return; done = true; const work = gpuWork(dev);
      for (const [dst, l] of patches) { const a = new Uint32Array(1 + l.length); a[0] = l.length / 3; a.set(l, 1);
        const pb = dev.createBuffer({ size: Math.ceil(a.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST }); dev.queue.writeBuffer(pb, 0, a); srcs.push(pb);
        pass.setPipeline(pPA); pass.setBindGroup(0, bindGroup(dev, 'Florence-2', { layout: pPA.getBindGroupLayout(0), entries: [pb, dst].map((b, i) => ({ binding: i, resource: { buffer: b } })) })); pass.dispatchWorkgroups(1); }
      pass.end(); work.submit(() => [enc.finish()]);
      dev.queue.onSubmittedWorkDone().then(() => { for (const b of srcs) b.destroy(); srcs.length = 0; }, () => {});
      await work.valid(); },
  };
  return G;
}

// prompt rows of a raw f16 [V][D] table as f32 (exact: the same widen + patch as parseOnnx) — E1119 gatherRaw
let W16 = null;
const w16 = () => { if (!W16) { const u = new Uint16Array(65536); for (let i = 0; i < 65536; i++) u[i] = i; W16 = new Uint32Array(new Float32Array(new Float16Array(u.buffer)).buffer); } return W16; };
export function rawGather(rec, D) {
  const fixByRow = new Map();
  if (rec.fix) for (const [i, b] of rec.fix) { const row = Math.floor(i / D); if (!fixByRow.has(row)) fixByRow.set(row, []); fixByRow.get(row).push([i, b]); }
  return (ids) => { const T = w16(), out = new Uint32Array(ids.length * D), r = rec.raw16;
    ids.forEach((t, j) => { const s = t * D, d = j * D; for (let c = 0; c < D; c++) out[d + c] = T[r[s + c]];
      const f = fixByRow.get(t); if (f) for (const [i, b] of f) out[d + (i - s)] = b >>> 0; });
    return new Float32Array(out.buffer); };
}

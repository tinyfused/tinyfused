// dec_gpu.js — E677 (dev probe): SlimSAM prompt encoder (JS, tiny) + mask decoder in WGSL on the encoder's own device,
// reading the encoder output buffer (bOut, [256][4096]) directly. Semantics = dec_ref.js (pinned against ORT, E676).
// f32 throughout. Per image (setImage): keys0 = bOut^T + no_mask, kpe = pos^T, and block 0's prompt-independent
// projections (token→image K / V, image→token Q). Per click: ≈ 60 dispatches, one command buffer, one readback.
// SPDX-License-Identifier: MIT
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
const gemmSrc = ({ add = false, bias = true, act = 'none', res = false }) => /* wgsl */ `
struct Dm { n: u32, din: u32, dout: u32, p: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> X2: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> Bv: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> d: Dm;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  _ = X2[0]; _ = Bv[0]; // keep every binding in the 'auto' layout
  let m0 = wg.y * 64u; let n0 = wg.x * 64u; let tx = lid.x; let ty = lid.y; let li = ty * 16u + tx;
  var acc: array<f32, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
  for (var k0 = 0u; k0 < d.din; k0 += 16u) {
    for (var e = li; e < 1024u; e += 256u) {
      let r = e / 16u; let k = e % 16u; let gr = m0 + r; let gk = k0 + k; var v = 0.0;
      if (gr < d.n && gk < d.din) { v = X[gr * d.din + gk]${add ? ' + X2[gr * d.din + gk]' : ''}; }
      As[k * 64u + r] = v;
      let kb = e / 64u; let c = e % 64u; let gc = n0 + c; let gkb = k0 + kb; var w = 0.0;
      if (gkb < d.din && gc < d.dout) { w = W[gkb * d.dout + gc]; }
      Bs[kb * 64u + c] = w;
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      var a: array<f32, 4>; var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { a[i] = As[k * 64u + ty * 4u + i]; b[i] = Bs[k * 64u + tx * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] = acc[i * 4u + j] + a[i] * b[j]; } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) {
    let r = m0 + ty * 4u + i; let c = n0 + tx * 4u + j;
    if (r < d.n && c < d.dout) {
      var v = acc[i * 4u + j]${bias ? ' + Bv[c]' : ''};
      ${act === 'relu' ? 'v = max(v, 0.0);' : ''}
      ${res ? 'v = v + Y[r * d.dout + c];' : ''}
      Y[r * d.dout + c] = v;
    }
  } }
}`;
// E678: small-n GEMV-style kernel (n ≤ 16 token rows): workgroup 256 = 64 columns × 4 k-slices, 8 rows per pass,
// k-slices reduced in workgroup memory. Same epilogue flags as gemmSrc. Dispatch (ceil(dout / 64)).
const gemvSrc = ({ add = false, bias = true, act = 'none', res = false }) => /* wgsl */ `
struct Dm { n: u32, din: u32, dout: u32, p: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> X2: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> Bv: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> d: Dm;
var<workgroup> red: array<f32, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  _ = X2[0]; _ = Bv[0];
  let cl = li % 64u; let ks = li / 64u; let c = wg.x * 64u + cl; let cc = min(c, d.dout - 1u);
  let kl = d.din / 4u; let k0 = ks * kl;
  for (var r0 = 0u; r0 < d.n; r0 += 8u) {
    var acc: array<f32, 8>; for (var r = 0u; r < 8u; r++) { acc[r] = 0.0; }
    for (var k = k0; k < k0 + kl; k++) {
      let w = W[k * d.dout + cc];
      for (var r = 0u; r < 8u; r++) { let rr = min(r0 + r, d.n - 1u); acc[r] += (X[rr * d.din + k]${add ? ' + X2[rr * d.din + k]' : ''}) * w; }
    }
    for (var r = 0u; r < 8u; r++) { red[(ks * 8u + r) * 64u + cl] = acc[r]; }
    workgroupBarrier();
    if (ks == 0u && c < d.dout) {
      for (var r = 0u; r < 8u; r++) {
        let rr = r0 + r; if (rr >= d.n) { break; }
        var v = red[r * 64u + cl] + red[(8u + r) * 64u + cl] + red[(16u + r) * 64u + cl] + red[(24u + r) * 64u + cl]${bias ? ' + Bv[c]' : ''};
        ${act === 'relu' ? 'v = max(v, 0.0);' : ''}
        ${res ? 'v = v + Y[rr * d.dout + c];' : ''}
        Y[rr * d.dout + c] = v;
      }
    }
    workgroupBarrier();
  }
}`;
// E680: token GEMM (n ≤ 16) spread over many workgroups: 256 threads = COLS columns × KS k-slices (contiguous slices of
// din / KS), partial sums per (slice, row, col) in workgroup memory (KS·16·COLS = 4096 f32), epilogue parallel over
// (row, col). Dispatch (dout / COLS). din must be divisible by KS (128 / 256 / 2048 with KS ≤ 32).
const splitkSrc = ({ add = false, bias = true, act = 'none', res = false }, COLS) => { const KS = 256 / COLS; return /* wgsl */ `
struct Dm { n: u32, din: u32, dout: u32, p: u32 };
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> X2: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> Bv: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> d: Dm;
var<workgroup> red: array<f32, 4096>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  _ = X2[0]; _ = Bv[0];
  let cl = li % ${COLS}u; let ks = li / ${COLS}u; let c = wg.x * ${COLS}u + cl; let cc = min(c, d.dout - 1u);
  let kl = d.din / ${KS}u; let k0 = ks * kl;
  var acc: array<f32, 16>; for (var r = 0u; r < 16u; r++) { acc[r] = 0.0; }
  for (var k = k0; k < k0 + kl; k++) {
    let w = W[k * d.dout + cc];
    for (var r = 0u; r < d.n; r++) { acc[r] += (X[r * d.din + k]${add ? ' + X2[r * d.din + k]' : ''}) * w; }
  }
  for (var r = 0u; r < d.n; r++) { red[(ks * 16u + r) * ${COLS}u + cl] = acc[r]; }
  workgroupBarrier();
  for (var e = li; e < d.n * ${COLS}u; e += 256u) {
    let r = e / ${COLS}u; let col = e % ${COLS}u; let cg = wg.x * ${COLS}u + col;
    if (cg < d.dout) {
      var v = 0.0; for (var s = 0u; s < ${KS}u; s++) { v += red[(s * 16u + r) * ${COLS}u + col]; }
      ${bias ? 'v = v + Bv[cg];' : ''}
      ${act === 'relu' ? 'v = max(v, 0.0);' : ''}
      ${res ? 'v = v + Y[r * d.dout + cg];' : ''}
      Y[r * d.dout + cg] = v;
    }
  }
}`; };
// LayerNorm over 256 of (A + B) rows (B optional), eps 1e-6. 64 threads × vec4 per row. Dispatch (rows).
const lnSrc = (addB) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> A: array<vec4f>;
@group(0) @binding(1) var<storage, read> Bb: array<vec4f>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<storage, read> Be: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  _ = Bb[0];
  let i = wg.x * 64u + li;
  let x = A[i]${addB ? ' + Bb[i]' : ''};
  red[li] = x.x + x.y + x.z + x.w; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let m = red[0] / 256.0; workgroupBarrier();
  let dd = x - vec4f(m); red[li] = dot(dd, dd); workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / 256.0 + 1e-6);
  Y[i] = dd * inv * G[li] + Be[li];
}`;
// token→image attention: Q [T][128] (pre-projected), K / V [4096][128]; 8 heads × 16; one workgroup (64 threads) per
// (query, head), each thread 64 keys with an online softmax, combined in workgroup memory. Dispatch (T, 8).
const attT2I = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
var<workgroup> wm: array<f32, 64>;
var<workgroup> wl: array<f32, 64>;
var<workgroup> wa: array<f32, 1024>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wg.x; let h = wg.y;
  var q: array<f32, 16>; for (var c = 0u; c < 16u; c++) { q[c] = Q[i * 128u + h * 16u + c] * 0.25; }
  var m = -3.0e38; var l = 0.0; var a: array<f32, 16>; for (var c = 0u; c < 16u; c++) { a[c] = 0.0; }
  for (var t = 0u; t < 64u; t++) {
    let j = t * 64u + li; var s = 0.0;
    for (var c = 0u; c < 16u; c++) { s += q[c] * K[j * 128u + h * 16u + c]; }
    let mn = max(m, s); let f = exp(m - mn); let p = exp(s - mn);
    l = l * f + p; for (var c = 0u; c < 16u; c++) { a[c] = a[c] * f + p * V[j * 128u + h * 16u + c]; }
    m = mn;
  }
  wm[li] = m; wl[li] = l; for (var c = 0u; c < 16u; c++) { wa[li * 16u + c] = a[c]; }
  workgroupBarrier();
  if (li < 16u) {
    var M = -3.0e38; for (var t = 0u; t < 64u; t++) { M = max(M, wm[t]); }
    var L = 0.0; var A = 0.0;
    for (var t = 0u; t < 64u; t++) { let f = exp(wm[t] - M); L += f * wl[t]; A += f * wa[t * 16u + li]; }
    O[i * 128u + h * 16u + li] = A / L;
  }
}`;
// image→token attention: Q [4096][128], K / V [T][128] (T ≤ 16); one thread per (row, head). Dispatch (4096·8 / 64).
const attI2T = /* wgsl */ `
struct Dm { T: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<uniform> d: Dm;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x / 8u; let h = g.x % 8u; if (r >= 4096u) { return; }
  var q: array<f32, 16>; for (var c = 0u; c < 16u; c++) { q[c] = Q[r * 128u + h * 16u + c] * 0.25; }
  var s: array<f32, 16>; var m = -3.0e38;
  for (var j = 0u; j < d.T; j++) { var v = 0.0; for (var c = 0u; c < 16u; c++) { v += q[c] * K[j * 128u + h * 16u + c]; } s[j] = v; m = max(m, v); }
  var l = 0.0; for (var j = 0u; j < d.T; j++) { s[j] = exp(s[j] - m); l += s[j]; }
  for (var c = 0u; c < 16u; c++) { var a = 0.0; for (var j = 0u; j < d.T; j++) { a += s[j] * V[j * 128u + h * 16u + c]; } O[r * 128u + h * 16u + c] = a / l; }
}`;
// token self-attention: Q / K / V [T][256], 8 heads × 32. One thread per (query, head). Dispatch (1).
const attSelf = /* wgsl */ `
struct Dm { T: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<uniform> d: Dm;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32) {
  let i = li / 8u; let h = li % 8u; if (i >= d.T) { return; }
  var s: array<f32, 16>; var m = -3.0e38; let sc = 0.17677669529663687;
  for (var j = 0u; j < d.T; j++) { var v = 0.0; for (var c = 0u; c < 32u; c++) { v += Q[i * 256u + h * 32u + c] * K[j * 256u + h * 32u + c]; } s[j] = v * sc; m = max(m, s[j]); }
  var l = 0.0; for (var j = 0u; j < d.T; j++) { s[j] = exp(s[j] - m); l += s[j]; }
  for (var c = 0u; c < 32u; c++) { var a = 0.0; for (var j = 0u; j < d.T; j++) { a += s[j] * V[j * 256u + h * 32u + c]; } O[i * 256u + h * 32u + c] = a / l; }
}`;
const erfGelu = `fn erf_(x: f32) -> f32 { let s = sign(x); let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  return s * (1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(a * a, 80.0))); }
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.7071067811865476)); }`;
// transpose: keys0[p][c] = E[c][p] + noMask[c]; kpe[p][c] = P[c][p]. Dispatch (4096·256 / 256).
const transp = /* wgsl */ `
@group(0) @binding(0) var<storage, read> E: array<f32>;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> NM: array<f32>;
@group(0) @binding(3) var<storage, read_write> K0: array<f32>;
@group(0) @binding(4) var<storage, read_write> KP: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x / 256u; let c = g.x % 256u;
  K0[p * 256u + c] = E[c * 4096u + p] + NM[c]; KP[p * 256u + c] = P[c * 4096u + p];
}`;
// upscale 1: G1 [4096][256] (col = co·4 + dy·2 + dx) + b1[co] → LN over the 64 co → GELU → U1 [(2y+dy)·128 + 2x+dx][64].
// One workgroup (64 threads = co) per (p, d). Dispatch (4096 · 4).
const upLN = /* wgsl */ `
@group(0) @binding(0) var<storage, read> G1: array<f32>;
@group(0) @binding(1) var<storage, read> B1: array<f32>;
@group(0) @binding(2) var<storage, read> Gm: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> U1: array<f32>;
var<workgroup> red: array<f32, 64>;
${erfGelu}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) co: u32) {
  let p = wg.x / 4u; let dd = wg.x % 4u; let y = p / 64u; let x = p % 64u;
  let v = G1[p * 256u + co * 4u + dd] + B1[co];
  red[co] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (co < s) { red[co] += red[co + s]; } workgroupBarrier(); }
  let m = red[0] / 64.0; workgroupBarrier();
  let t = v - m; red[co] = t * t; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (co < s) { red[co] += red[co + s]; } workgroupBarrier(); }
  let inv = 1.0 / sqrt(red[0] / 64.0 + 1e-6);
  let Y = 2u * y + dd / 2u; let X = 2u * x + dd % 2u;
  U1[(Y * 128u + X) * 64u + co] = gelu(t * inv * Gm[co] + Bt[co]);
}`;
// masks: G2 [16384][128] (col = co·4 + d) + b2[co] → GELU → dot with the 3 hypernetwork vectors H [3][32].
// One thread per (row, d). Dispatch (65536 / 64).
const maskK = /* wgsl */ `
@group(0) @binding(0) var<storage, read> G2: array<f32>;
@group(0) @binding(1) var<storage, read> B2: array<f32>;
@group(0) @binding(2) var<storage, read> H: array<f32>;
@group(0) @binding(3) var<storage, read_write> Mk: array<f32>;
${erfGelu}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x / 4u; let dd = g.x % 4u; let Yy = r / 128u; let Xx = r % 128u;
  var m0 = 0.0; var m1 = 0.0; var m2 = 0.0;
  for (var co = 0u; co < 32u; co++) { let u = gelu(G2[r * 128u + co * 4u + dd] + B2[co]); m0 += H[co] * u; m1 += H[64u + co] * u; m2 += H[128u + co] * u; }
  let o = (2u * Yy + dd / 2u) * 256u + 2u * Xx + dd % 2u;
  Mk[o] = m0; Mk[65536u + o] = m1; Mk[131072u + o] = m2;
}`;

export async function createGpuDecoder(dev, Wt, embBuf, pos, { gemv = false, splitk = true } = {}) { // E678: gemv DROPPED (0.962 > 0.90); E680: splitk KEEP (0.874) → default on
  const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const up = (a) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(a.byteLength / 16) * 16), usage: SB }); dev.queue.writeBuffer(b, 0, a); return b; };
  const mk = (n) => dev.createBuffer({ size: Math.max(16, n * 4), usage: SB });
  const pipe = async (code) => { const mod = dev.createShaderModule({ code }); const ci = await mod.getCompilationInfo(); const er = ci.messages.filter((m) => m.type === 'error'); if (er.length) throw new Error(er.map((m) => m.lineNum + ': ' + m.message).join('\n')); return dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } }); };
  const GV = { plain: {}, add: { add: true }, relu: { act: 'relu' }, res: { res: true }, nob: { bias: false } };
  const P = {}; await Promise.all([...Object.entries(GV).map(async ([k, o]) => { P['g_' + k] = await pipe(gemmSrc(o)); P['v_' + k] = await pipe(gemvSrc(o)); if (splitk) { P['s8_' + k] = await pipe(splitkSrc(o, 8)); P['s32_' + k] = await pipe(splitkSrc(o, 32)); } }),
    pipe(lnSrc(true)).then((p) => { P.lnAdd = p; }), pipe(lnSrc(false)).then((p) => { P.ln = p; }), pipe(attT2I).then((p) => { P.t2i = p; }), pipe(attI2T).then((p) => { P.i2t = p; }), pipe(attSelf).then((p) => { P.self = p; }),
    pipe(transp).then((p) => { P.tr = p; }), pipe(upLN).then((p) => { P.upLN = p; }), pipe(maskK).then((p) => { P.mask = p; })]);
  const dummy = mk(4);
  // weights
  const WB = new Map(); const wb = (a) => { if (!WB.has(a)) WB.set(a, up(a)); return WB.get(a); };
  const posB = up(pos), nm = wb(Wt.noMask);
  const MAXT = 16;
  const A = { keys0: mk(4096 * 256), kpe: mk(4096 * 256), keysA: mk(4096 * 256), keysB: mk(4096 * 256), K0: mk(4096 * 128), V0: mk(4096 * 128), Q0: mk(4096 * 128),
    Ki: mk(4096 * 128), Vi: mk(4096 * 128), Qi: mk(4096 * 128), Oi: mk(4096 * 128), Pimg: mk(4096 * 256),
    tok: mk(MAXT * 256), q: mk(MAXT * 256), q2: mk(MAXT * 256), tq: mk(MAXT * 256), tk: mk(MAXT * 256), tv: mk(MAXT * 256), to: mk(MAXT * 256), th: mk(MAXT * 2048), tp: mk(MAXT * 256),
    G1: mk(4096 * 256), U1: mk(16384 * 64), G2: mk(16384 * 128), H: mk(192), h1: mk(256), h2: mk(256), iou: mk(4), mask: mk(3 * 65536) };
  const rb = dev.createBuffer({ size: (3 * 65536 + 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const up2r = new Float32Array(64 * 128); for (let ci = 0; ci < 64; ci++) for (let co = 0; co < 32; co++) for (let dd = 0; dd < 4; dd++) up2r[ci * 128 + co * 4 + dd] = Wt.up2[(ci * 32 + co) * 4 + dd];
  const W1 = wb(Wt.up1), W2 = up(up2r); // up1 [256][64·4] is already [ci][co·4 + d]
  const uni = (a) => { const b = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, new Uint32Array(a)); return b; };
  const dimsCache = new Map(); const dims = (n, din, dout) => { const k = `${n},${din},${dout}`; if (!dimsCache.has(k)) dimsCache.set(k, uni([n, din, dout, 0])); return dimsCache.get(k); };
  const bg = (p, list) => bindGroup(dev, 'SlimSAM', { layout: p.getBindGroupLayout(0), entries: list.map((b, i) => ({ binding: i, resource: Array.isArray(b) ? { buffer: b[0], offset: b[1] } : { buffer: b } })) });
  // ops record (pipeline, bindgroup, dispatch) into an array; bind groups are cached per call shape (T)
  const gem = (ops, kind, X, X2, W, B, Y, n, din, dout) => {
    if (splitk && n <= 16) { const C = dout >= 1024 ? 32 : 8, p = P[`s${C}_` + kind]; ops.push([p, bg(p, [X, X2 || dummy, W, B || dummy, Y, dims(n, din, dout)]), [Math.ceil(dout / C), 1, 1]]); ops[ops.length - 1].gv = true; return; }
    if (gemv && n <= 16) { const p = P['v_' + kind]; ops.push([p, bg(p, [X, X2 || dummy, W, B || dummy, Y, dims(n, din, dout)]), [Math.ceil(dout / 64), 1, 1]]); ops[ops.length - 1].gv = true; return; }
    const p = P['g_' + kind]; ops.push([p, bg(p, [X, X2 || dummy, W, B || dummy, Y, dims(n, din, dout)]), [Math.ceil(dout / 64), Math.ceil(n / 64), 1]]); };
  const lnA = (ops, Abuf, Bbuf, L, Y, rows) => { const p = Bbuf === dummy ? P.ln : P.lnAdd; ops.push([p, bg(p, [Abuf, Bbuf, wb(L.g), wb(L.b), Y]), [rows, 1, 1]]); };
  const run = (ops, enc) => { const pass = enc.beginComputePass(); for (const [p, g, d] of ops) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...d); } pass.end(); };
  // per image
  const L0 = Wt.layers[0];
  const imgOps = [];
  imgOps.push([P.tr, bg(P.tr, [embBuf, posB, nm, A.keys0, A.kpe]), [4096, 1, 1]]);
  gem(imgOps, 'add', A.keys0, A.kpe, wb(L0.t2i.k), wb(L0.t2i.bk), A.K0, 4096, 256, 128);
  gem(imgOps, 'plain', A.keys0, null, wb(L0.t2i.v), wb(L0.t2i.bv), A.V0, 4096, 256, 128);
  gem(imgOps, 'add', A.keys0, A.kpe, wb(L0.i2t.q), wb(L0.i2t.bq), A.Q0, 4096, 256, 128);
  // E1171: wait = false submits only (queue order puts it after the encoder and before any later decode).
  async function setImage({ wait = true } = {}) { const work = gpuWork(dev); const e = dev.createCommandEncoder(); run(imgOps, e); work.submit(() => [e.finish()]); if (wait) await dev.queue.onSubmittedWorkDone(); await work.valid(); }
  // per click (cached per T)
  const clickOps = new Map();
  function build(T) {
    const ops = [], tU = uni([T, 0, 0, 0]);
    let keys = A.keys0;
    for (let l = 0; l < 2; l++) {
      const L = Wt.layers[l], kOut = l === 0 ? A.keysA : A.keysB;
      // self-attention (block 0: no pe, no residual)
      if (l === 0) { gem(ops, 'plain', A.tok, null, wb(L.sa.q), wb(L.sa.bq), A.tq, T, 256, 256); gem(ops, 'plain', A.tok, null, wb(L.sa.k), wb(L.sa.bk), A.tk, T, 256, 256); gem(ops, 'plain', A.tok, null, wb(L.sa.v), wb(L.sa.bv), A.tv, T, 256, 256);
        ops.push([P.self, bg(P.self, [A.tq, A.tk, A.tv, A.to, tU]), [1, 1, 1]]); gem(ops, 'plain', A.to, null, wb(L.sa.o), wb(L.sa.bo), A.tp, T, 256, 256);
        lnA(ops, A.tp, dummy, L.ln1, A.q, T); }
      else { gem(ops, 'add', A.q, A.tok, wb(L.sa.q), wb(L.sa.bq), A.tq, T, 256, 256); gem(ops, 'add', A.q, A.tok, wb(L.sa.k), wb(L.sa.bk), A.tk, T, 256, 256); gem(ops, 'plain', A.q, null, wb(L.sa.v), wb(L.sa.bv), A.tv, T, 256, 256);
        ops.push([P.self, bg(P.self, [A.tq, A.tk, A.tv, A.to, tU]), [1, 1, 1]]); gem(ops, 'plain', A.to, null, wb(L.sa.o), wb(L.sa.bo), A.tp, T, 256, 256);
        lnA(ops, A.q, A.tp, L.ln1, A.q2, T); ops.push(['copy', A.q2, A.q, T * 256 * 4]); }
      // token → image
      let Kb = A.K0, Vb = A.V0;
      if (l > 0) { gem(ops, 'add', keys, A.kpe, wb(L.t2i.k), wb(L.t2i.bk), A.Ki, 4096, 256, 128); gem(ops, 'plain', keys, null, wb(L.t2i.v), wb(L.t2i.bv), A.Vi, 4096, 256, 128); Kb = A.Ki; Vb = A.Vi; }
      gem(ops, 'add', A.q, A.tok, wb(L.t2i.q), wb(L.t2i.bq), A.tq, T, 256, 128);
      ops.push([P.t2i, bg(P.t2i, [A.tq, Kb, Vb, A.to]), [T, 8, 1]]);
      gem(ops, 'plain', A.to, null, wb(L.t2i.o), wb(L.t2i.bo), A.tp, T, 128, 256);
      lnA(ops, A.q, A.tp, L.ln2, A.q2, T);
      // MLP
      gem(ops, 'relu', A.q2, null, wb(L.l1), wb(L.b1), A.th, T, 256, 2048); gem(ops, 'plain', A.th, null, wb(L.l2), wb(L.b2), A.tp, T, 2048, 256);
      lnA(ops, A.q2, A.tp, L.ln3, A.q, T);
      // image → token
      let Qb = A.Q0; if (l > 0) { gem(ops, 'add', keys, A.kpe, wb(L.i2t.q), wb(L.i2t.bq), A.Qi, 4096, 256, 128); Qb = A.Qi; }
      gem(ops, 'add', A.q, A.tok, wb(L.i2t.k), wb(L.i2t.bk), A.tk, T, 256, 128); gem(ops, 'plain', A.q, null, wb(L.i2t.v), wb(L.i2t.bv), A.tv, T, 256, 128);
      ops.push([P.i2t, bg(P.i2t, [Qb, A.tk, A.tv, A.Oi, tU]), [512, 1, 1]]);
      gem(ops, 'plain', A.Oi, null, wb(L.i2t.o), wb(L.i2t.bo), A.Pimg, 4096, 128, 256);
      lnA(ops, keys, A.Pimg, L.ln4, kOut, 4096);
      keys = kOut;
    }
    // final token → image
    gem(ops, 'add', keys, A.kpe, wb(Wt.fin.k), wb(Wt.fin.bk), A.Ki, 4096, 256, 128); gem(ops, 'plain', keys, null, wb(Wt.fin.v), wb(Wt.fin.bv), A.Vi, 4096, 256, 128);
    gem(ops, 'add', A.q, A.tok, wb(Wt.fin.q), wb(Wt.fin.bq), A.tq, T, 256, 128);
    ops.push([P.t2i, bg(P.t2i, [A.tq, A.Ki, A.Vi, A.to]), [T, 8, 1]]);
    gem(ops, 'plain', A.to, null, wb(Wt.fin.o), wb(Wt.fin.bo), A.tp, T, 128, 256);
    lnA(ops, A.q, A.tp, Wt.lnF, A.q2, T);
    // upscaling + masks
    gem(ops, 'nob', keys, null, W1, null, A.G1, 4096, 256, 256);
    ops.push([P.upLN, bg(P.upLN, [A.G1, wb(Wt.ub1), wb(Wt.ulnG), wb(Wt.ulnB), A.U1]), [16384, 1, 1]]);
    gem(ops, 'nob', A.U1, null, W2, null, A.G2, 16384, 64, 128);
    // hypernetworks (mask tokens 1..3 = rows 2..4 of q2) → H [3][32]; IoU head on row 0
    for (let i = 1; i < 4; i++) { const M = Wt.hyper[i], row = (1 + i) * 256 * 4;
      gem(ops, 'relu', [A.q2, row], null, wb(M.w0), wb(M.b0), A.h1, 1, 256, 256); gem(ops, 'relu', A.h1, null, wb(M.w1), wb(M.b1), A.h2, 1, 256, 256);
      gem(ops, 'plain', A.h2, null, wb(M.w2), wb(M.b2), [A.H, (i - 1) * 256], 1, 256, 32); } // 256-B slots (storage offset alignment)
    { const M = Wt.iou; gem(ops, 'relu', A.q2, null, wb(M.w0), wb(M.b0), A.h1, 1, 256, 256); gem(ops, 'relu', A.h1, null, wb(M.w1), wb(M.b1), A.h2, 1, 256, 256); gem(ops, 'plain', A.h2, null, wb(M.w2), wb(M.b2), A.iou, 1, 256, 4); }
    ops.push([P.mask, bg(P.mask, [A.G2, wb(Wt.ub2), A.H, A.mask]), [1024, 1, 1]]);
    // E677 profiling tags (no effect unless decode() is given a skip set)
    const isG = (p) => Object.keys(GV).some((k) => P['g_' + k] === p);
    for (const o of ops) o.tag = o[0] === 'copy' ? 'copy' : o.gv ? 'gemm_tok' : isG(o[0]) ? (o[2][1] >= 64 ? 'gemm_img' : 'gemm_tok') : (o[0] === P.ln || o[0] === P.lnAdd) ? (o[2][0] >= 4096 ? 'ln_img' : 'ln_tok')
      : o[0] === P.t2i ? 't2i' : o[0] === P.i2t ? 'i2t' : o[0] === P.self ? 'self' : o[0] === P.upLN ? 'upLN' : o[0] === P.mask ? 'mask' : 'other';
    return ops;
  }
  function prompt(points, labels) { // = dec_ref.js prompt encoder
    const n = points.length, np = n + 1, T = 5 + np; if (T > MAXT) throw new Error('too many points');
    const tok = new Float32Array(T * 256); tok.set(Wt.outTok, 0);
    for (let i = 0; i < np; i++) { const lab = i < n ? (labels ? labels[i] : 1) : -1, o = (5 + i) * 256;
      if (lab === -1) { tok.set(Wt.nap, o); continue; } if (lab === -10) continue;
      const x = (points[i][0] + 0.5) / 1024 * 2 - 1, y = (points[i][1] + 0.5) / 1024 * 2 - 1;
      for (let c = 0; c < 128; c++) { const t = 2 * Math.PI * (x * Wt.pe[c] + y * Wt.pe[128 + c]); tok[o + c] = Math.sin(t); tok[o + 128 + c] = Math.cos(t); }
      const e = lab === 0 ? Wt.pt0 : lab === 1 ? Wt.pt1 : null; if (e) for (let c = 0; c < 256; c++) tok[o + c] += e[c]; }
    return { T, tok };
  }
  // E679 (timing only): ops whose tag is in `empty` (or all, with '*') run an empty kernel on the same grid
  const emptyP = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: '@compute @workgroup_size(64) fn main() {}' }), entryPoint: 'main' } });
  async function decode(points, labels, skip = null, empty = null) {
    const { T, tok } = prompt(points, labels);
    if (!clickOps.has(T)) clickOps.set(T, build(T));
    dev.queue.writeBuffer(A.tok, 0, tok); const work = gpuWork(dev);
    const e = dev.createCommandEncoder(), ops = clickOps.get(T);
    let pass = e.beginComputePass();
    for (const o of ops) {
      if (skip && skip.has(o.tag)) continue;
      if (empty && o[0] !== 'copy' && (empty.has('*') || empty.has(o.tag))) { pass.setPipeline(emptyP); pass.dispatchWorkgroups(...o[2]); continue; }
      if (o[0] === 'copy') { pass.end(); e.copyBufferToBuffer(o[1], 0, o[2], 0, o[3]); pass = e.beginComputePass(); continue; }
      pass.setPipeline(o[0]); pass.setBindGroup(0, o[1]); pass.dispatchWorkgroups(...o[2]);
    }
    pass.end();
    e.copyBufferToBuffer(A.mask, 0, rb, 0, 3 * 65536 * 4); e.copyBufferToBuffer(A.iou, 0, rb, 3 * 65536 * 4, 16);
    work.submit(() => [e.finish()]);
    await work.read(rb); const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap();
    return { iou_scores: out.subarray(3 * 65536 + 1, 3 * 65536 + 4), pred_masks: out.subarray(0, 3 * 65536) };
  }
  const tagCounts = (T) => { const c = {}; for (const o of (clickOps.get(T) || build(T))) c[o.tag] = (c[o.tag] || 0) + 1; return c; };
  return { setImage, decode, tagCounts, dispatchesPerClick: (T) => (clickOps.get(T) || build(T)).length };
}

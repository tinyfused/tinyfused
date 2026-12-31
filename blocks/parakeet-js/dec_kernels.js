// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: greedy TDT decoder kernels (prediction net + joint + greedy control).
// SPDX-License-Identifier: MIT
// v0.4: weight type 'i8' (the default) — symmetric int8 per output column, the 4 lanes of a vec4 packed in one u32
// (unpack4xI8), f32 scale per column applied once per thread after its K slice (exact rescaling of the integer-weight
// dot product; only the weight rounding is an approximation). Half the bytes of 'f16'. See dec_kernels_b.js for the
// batched (several utterances per step) form used by transcribeMany().
//
// The whole greedy loop runs on the GPU; the host encodes K predicated steps per command buffer and reads back only a
// small state block per chunk. Greedy rules as NeMo / parakeet.js: emit if not blank; duration > 0 → t += duration;
// else if blank or 10 symbols emitted on this frame → t += 1; else stay on the frame. Bandwidth-oriented layout:
//  - layer-0 input gates precomputed per vocabulary entry, G0[v] = W0·emb[v] + biases (f32), so a token costs one row read;
//  - gate weights unit-major: one vec4 holds a unit's (i, o, f, c) rows; K split over 16 slices per workgroup and the
//    LSTM cell fused into the reduction; h/c double-buffered by token parity (evaluation reads slot n_tokens&1);
//  - joint: 4 output columns per thread, 8 K-slices, 65 workgroups, per-workgroup argmax; Wo padded to 8200 columns;
//  - weights f32 (= the ONNX file), f16 or i8 (WT), always f32 accumulate. tanh/exp arguments clamped (Metal NaN).
export const C2 = { D_ENC: 1024, H: 640, VOCAB: 8193, NDUR: 5, NOUT: 8198, NOUTP: 8200, BLANK: 8192, MAX_SYM: 10, MAX_TOK: 4096, MAX_T: 1024 };
C2.JWG = Math.ceil(C2.NOUTP / 4 / 32);
/* E879 (v2 dev): vocabulary incl. blank (v3 8193, v2 1025) → derived sizes. Kernel sources read C2 when generated, so
   call this before GpuDecoder.create builds its pipelines (one model per page / device). v3 values are unchanged. */
export function setVocab(V) {
  C2.VOCAB = V; C2.BLANK = V - 1; C2.NOUT = V + C2.NDUR; C2.NOUTP = Math.ceil(C2.NOUT / 8) * 8; C2.JWG = Math.ceil(C2.NOUTP / 4 / 32);
  return C2;
}

const act = `fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }
fn th(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }`;
const wty = (WT) => WT === 'f16' ? 'vec4<f16>' : WT === 'i8' ? 'u32' : 'vec4f';
const en = (WT) => WT === 'f16' ? 'enable f16;' : '';
const ld = (WT, e) => WT === 'i8' ? `vec4f(unpack4xI8(${e}))` : `vec4f(${e})`;
const I8 = (WT) => WT === 'i8';

// G0[v][j] = Σ_k emb[v][k]·W0u[k][j] + B0u[j] (load time). Dispatch (10, 8193).
export const g0table = /* wgsl */ `
@group(0) @binding(0) var<storage, read> emb: array<f32>;
@group(0) @binding(1) var<storage, read> W0u: array<vec4f>;
@group(0) @binding(2) var<storage, read> B0u: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> G0: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let j = g.x; let v = g.y;
  if (j >= 640u) { return; }
  var acc = B0u[j];
  for (var k = 0u; k < 640u; k++) { acc += emb[v * 640u + k] * W0u[k * 640u + j]; }
  G0[v * 640u + j] = acc;
}`;

// LSTM layer with fused cell; WG = 16 units × 16 K-slices. Dispatch (40).
// State hc: [2 slots][4][640] = (h0, h1, c0, c1). st: [0] t, [2] n_tokens, [3] done, [4] need_pred, [6] last token.
// i8: binding 5 Sh (scales of Wh), binding 6 Sx (scales of Wx; layer 1 only).
export const lstm = (layer, WT) => /* wgsl */ `
${en(WT)}
const H: u32 = 640u;
@group(0) @binding(0) var<storage, read> Wx: array<${wty(WT)}>;
@group(0) @binding(1) var<storage, read> Wh: array<${wty(WT)}>;
@group(0) @binding(2) var<storage, read> Bx: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> hc: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<i32>;
${I8(WT) ? '@group(0) @binding(5) var<storage, read> Sh: array<vec4f>;' : ''}
${I8(WT) && layer === 1 ? '@group(0) @binding(6) var<storage, read> Sx: array<vec4f>;' : ''}
var<workgroup> xs: array<f32, 640>;
var<workgroup> hs: array<f32, 640>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> skip: u32;
${act}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { skip = select(0u, 1u, st[3] != 0 || st[4] == 0); }
  if (workgroupUniformLoad(&skip) != 0u) { return; }
  let rd = u32(st[2]) & 1u; let wr = 1u - rd;
  let rb = rd * 2560u; let wb = wr * 2560u;
  for (var i = li; i < H; i += 256u) {
    ${layer === 0 ? 'hs[i] = hc[rb + i];' : 'xs[i] = hc[wb + i]; hs[i] = hc[rb + H + i];'}
  }
  workgroupBarrier();
  let u = li % 16u; let s = li / 16u; let j = wg.x * 16u + u;
  var accx = vec4f(0.0); var acch = vec4f(0.0);
  ${layer === 0 ? '_ = Wx[0]; _ = accx;' : `for (var k = s * 40u; k < s * 40u + 40u; k++) { ${I8(WT) ? 'accx' : 'acch'} += xs[k] * ${ld(WT, 'Wx[k * H + j]')}; }`}
  for (var k = s * 40u; k < s * 40u + 40u; k++) { acch += hs[k] * ${ld(WT, 'Wh[k * H + j]')}; }
  part[li] = ${I8(WT) ? (layer === 1 ? 'accx * Sx[j] + acch * Sh[j]' : 'acch * Sh[j]') : 'acch'};
  workgroupBarrier();
  if (s == 0u) {
    var g = ${layer === 0 ? 'Bx[u32(st[6]) * H + j]' : 'Bx[j]'};
    for (var t = 0u; t < 16u; t++) { g += part[t * 16u + u]; }
    let gi = sig(g.x); let go = sig(g.y); let gf = sig(g.z); let gc = th(g.w);
    let c = gf * hc[rb + ${2 + layer}u * H + j] + gi * gc;
    hc[wb + ${2 + layer}u * H + j] = c;
    hc[wb + ${layer}u * H + j] = go * th(c);
  }
}`;

// predp = bp + h1·Wp; WG = 32 vec4 columns × 8 K-slices. Dispatch (5). i8: binding 5 Sp.
export const predProj = (WT) => /* wgsl */ `
${en(WT)}
const H: u32 = 640u;
@group(0) @binding(0) var<storage, read> Wp: array<${wty(WT)}>;
@group(0) @binding(1) var<storage, read> bp: array<vec4f>;
@group(0) @binding(2) var<storage, read> hc: array<f32>;
@group(0) @binding(3) var<storage, read> st: array<i32>;
@group(0) @binding(4) var<storage, read_write> predp: array<vec4f>;
${I8(WT) ? '@group(0) @binding(5) var<storage, read> Sp: array<vec4f>;' : ''}
var<workgroup> hs: array<f32, 640>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> skip: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { skip = select(0u, 1u, st[3] != 0 || st[4] == 0); }
  if (workgroupUniformLoad(&skip) != 0u) { return; }
  let wb = (1u - (u32(st[2]) & 1u)) * 2560u;
  for (var i = li; i < H; i += 256u) { hs[i] = hc[wb + H + i]; }
  workgroupBarrier();
  let c = li % 32u; let s = li / 32u; let j = wg.x * 32u + c;
  var acc = vec4f(0.0);
  for (var k = s * 80u; k < s * 80u + 80u; k++) { acc += hs[k] * ${ld(WT, 'Wp[k * 160u + j]')}; }
  part[li] = acc${I8(WT) ? ' * Sp[j]' : ''};
  workgroupBarrier();
  if (s == 0u) { var v = bp[j]; for (var t = 0u; t < 8u; t++) { v += part[t * 32u + c]; } predp[j] = v; }
}`;

// logits = bo + relu(encp[t] + predp)·Wo; per-workgroup argmax over token columns (ties → lowest index). Dispatch (65).
// i8: binding 7 So.
export const joint = (WT) => /* wgsl */ `
${en(WT)}
const H: u32 = 640u; const NC4: u32 = ${C2.NOUTP / 4}u; const VOCAB: u32 = ${C2.VOCAB}u;
@group(0) @binding(0) var<storage, read> encp: array<f32>;
@group(0) @binding(1) var<storage, read> predp: array<f32>;
@group(0) @binding(2) var<storage, read> Wo: array<${wty(WT)}>;
@group(0) @binding(3) var<storage, read> bo: array<vec4f>;
@group(0) @binding(4) var<storage, read> st: array<i32>;
@group(0) @binding(5) var<storage, read_write> logits: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> pmax: array<u32>;
${I8(WT) ? '@group(0) @binding(7) var<storage, read> So: array<vec4f>;' : ''}
var<workgroup> hs: array<f32, 640>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> rm: array<f32, 32>;
var<workgroup> ra: array<u32, 32>;
var<workgroup> skip: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { skip = select(0u, 1u, st[3] != 0); }
  if (workgroupUniformLoad(&skip) != 0u) { return; }
  let t = u32(st[0]);
  for (var i = li; i < H; i += 256u) { hs[i] = max(encp[t * H + i] + predp[i], 0.0); }
  workgroupBarrier();
  let c = li % 32u; let s = li / 32u; let j = wg.x * 32u + c;
  var acc = vec4f(0.0);
  if (j < NC4) { for (var k = s * 80u; k < s * 80u + 80u; k++) { acc += hs[k] * ${ld(WT, 'Wo[k * NC4 + j]')}; } ${I8(WT) ? 'acc = acc * So[j];' : ''} }
  part[li] = acc;
  workgroupBarrier();
  if (s == 0u) {
    var bm = -3.4e38; var ba = 0u;
    if (j < NC4) {
      var v = bo[j]; for (var q = 0u; q < 8u; q++) { v += part[q * 32u + c]; }
      logits[j] = v;
      for (var e = 0u; e < 4u; e++) { let r = 4u * j + e; if (r < VOCAB && v[e] > bm) { bm = v[e]; ba = r; } }
    }
    rm[c] = bm; ra[c] = ba;
  }
  workgroupBarrier();
  if (li == 0u) {
    var m = rm[0]; var a = ra[0];
    for (var q = 1u; q < 32u; q++) { if (rm[q] > m) { m = rm[q]; a = ra[q]; } }
    pmax[2u * wg.x] = bitcast<u32>(m); pmax[2u * wg.x + 1u] = a;
  }
}`;

// One thread: final argmax, duration argmax, greedy TDT control.
export const reduce = () => /* wgsl */ `
const NWG: u32 = ${C2.JWG}u; const BLANK: u32 = ${C2.BLANK}u; const VOCAB: u32 = ${C2.VOCAB}u;
@group(0) @binding(0) var<storage, read> pmax: array<u32>;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> st: array<i32>;
@group(0) @binding(3) var<storage, read_write> toks: array<u32>;
@compute @workgroup_size(1)
fn main() {
  if (st[3] != 0) { st[4] = 0; return; }
  var m = bitcast<f32>(pmax[0]); var a = pmax[1];
  for (var i = 1u; i < NWG; i++) { let v = bitcast<f32>(pmax[2u * i]); let ai = pmax[2u * i + 1u]; if (v > m || (v == m && ai < a)) { m = v; a = ai; } }
  var dm = logits[VOCAB]; var d = 0;
  for (var j = 1u; j < ${C2.NDUR}u; j++) { let v = logits[VOCAB + j]; if (v > dm) { dm = v; d = i32(j); } }
  st[4] = 0; st[7] += 1;
  if (a != BLANK) {
    let n = u32(st[2]);
    if (n < ${C2.MAX_TOK}u) { toks[3u * n] = a; toks[3u * n + 1u] = u32(st[0]); toks[3u * n + 2u] = u32(d); }
    st[2] = i32(n + 1u);
    st[1] += 1; st[4] = 1; st[6] = i32(a);
  }
  if (d > 0) { st[0] += d; st[1] = 0; }
  else if (a == BLANK || st[1] >= ${C2.MAX_SYM}) { st[0] += 1; st[1] = 0; }
  if (st[0] >= st[5]) { st[3] = 1; }
}`;

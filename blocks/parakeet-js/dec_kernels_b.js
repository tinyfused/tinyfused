// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: BATCHED greedy TDT decoder kernels (v0.4, transcribeMany), int8 weights.
// SPDX-License-Identifier: MIT
//
// B independent utterance streams advance one greedy step per dispatch chain, sharing every weight read: each thread
// loads a weight vec4 once and feeds B accumulators. Per stream the arithmetic is the B = 1 kernel's (dec_kernels.js
// WT 'i8'): same per-thread K slice and order, same scale step, same partial-sum order — the cross-thread reduction is
// done stream by stream through one shared `part` array (2 barriers per stream). Streams that are done (or, for the
// prediction net, have nothing to update) compute but do not write. Measured on the M1: same tokens, frames and
// durations as B = 1, bit for bit.
// Per-stream buffers (stream b): st[b*16 ..] (same fields as B = 1), hc[b*5120 ..], predp[b*640 ..],
// encp[b*MAXT*640 ..], logits[b*NOUTP ..], pmax[b*2*JWG ..], toks[b*3*MAX_TOK ..].
import { C2 } from './dec_kernels.js';

const act = `fn sig(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }
fn th(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }`;
const rep = (B, f) => Array.from({ length: B }, (_, b) => f(b)).join('\n');

export const lstmB = (layer, B) => /* wgsl */ `
const H: u32 = 640u;
@group(0) @binding(0) var<storage, read> Wx: array<u32>;
@group(0) @binding(1) var<storage, read> Wh: array<u32>;
@group(0) @binding(2) var<storage, read> Bx: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> hc: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<i32>;
@group(0) @binding(5) var<storage, read> Sh: array<vec4f>;
${layer === 1 ? '@group(0) @binding(6) var<storage, read> Sx: array<vec4f>;' : ''}
${layer === 1 ? `var<workgroup> xs: array<f32, ${B * 640}>;` : ''}
var<workgroup> hs: array<f32, ${B * 640}>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> live: array<u32, ${B}>;
var<workgroup> anyLive: u32;
${act}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${B}u) { live[li] = select(1u, 0u, st[li * 16u + 3u] != 0 || st[li * 16u + 4u] == 0); }
  workgroupBarrier();
  if (li == 0u) { var a = 0u; for (var b = 0u; b < ${B}u; b++) { a |= live[b]; } anyLive = a; }
  if (workgroupUniformLoad(&anyLive) == 0u) { return; }
  for (var b = 0u; b < ${B}u; b++) {
    let rb = b * 5120u + (u32(st[b * 16u + 2u]) & 1u) * 2560u; let wb = b * 5120u + (1u - (u32(st[b * 16u + 2u]) & 1u)) * 2560u;
    for (var i = li; i < H; i += 256u) {
      ${layer === 0 ? 'hs[b * H + i] = hc[rb + i];' : 'xs[b * H + i] = hc[wb + i]; hs[b * H + i] = hc[rb + H + i];'}
    }
  }
  workgroupBarrier();
  let u = li % 16u; let s = li / 16u; let j = wg.x * 16u + u;
${rep(B, (b) => `  var accx${b} = vec4f(0.0); var acch${b} = vec4f(0.0);`)}
  ${layer === 0 ? `_ = Wx[0];${rep(B, (b) => ` _ = accx${b};`)}` : `for (var k = s * 40u; k < s * 40u + 40u; k++) { let w = vec4f(unpack4xI8(Wx[k * H + j]));${rep(B, (b) => ` accx${b} += xs[${b * 640}u + k] * w;`)} }`}
  for (var k = s * 40u; k < s * 40u + 40u; k++) { let w = vec4f(unpack4xI8(Wh[k * H + j]));${rep(B, (b) => ` acch${b} += hs[${b * 640}u + k] * w;`)} }
${rep(B, (b) => `  part[li] = ${layer === 1 ? `accx${b} * Sx[j] + acch${b} * Sh[j]` : `acch${b} * Sh[j]`};
  workgroupBarrier();
  if (s == 0u && live[${b}u] != 0u) {
    let rb = ${b * 5120}u + (u32(st[${b * 16 + 2}u]) & 1u) * 2560u; let wb = ${b * 5120}u + (1u - (u32(st[${b * 16 + 2}u]) & 1u)) * 2560u;
    var g = ${layer === 0 ? `Bx[u32(st[${b * 16 + 6}u]) * H + j]` : 'Bx[j]'};
    for (var t = 0u; t < 16u; t++) { g += part[t * 16u + u]; }
    let gi = sig(g.x); let go = sig(g.y); let gf = sig(g.z); let gc = th(g.w);
    let c = gf * hc[rb + ${2 + layer}u * H + j] + gi * gc;
    hc[wb + ${2 + layer}u * H + j] = c;
    hc[wb + ${layer}u * H + j] = go * th(c);
  }
  workgroupBarrier();`)}
}`;

export const predProjB = (B) => /* wgsl */ `
const H: u32 = 640u;
@group(0) @binding(0) var<storage, read> Wp: array<u32>;
@group(0) @binding(1) var<storage, read> bp: array<vec4f>;
@group(0) @binding(2) var<storage, read> hc: array<f32>;
@group(0) @binding(3) var<storage, read> st: array<i32>;
@group(0) @binding(4) var<storage, read_write> predp: array<vec4f>;
@group(0) @binding(5) var<storage, read> Sp: array<vec4f>;
var<workgroup> hs: array<f32, ${B * 640}>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> live: array<u32, ${B}>;
var<workgroup> anyLive: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${B}u) { live[li] = select(1u, 0u, st[li * 16u + 3u] != 0 || st[li * 16u + 4u] == 0); }
  workgroupBarrier();
  if (li == 0u) { var a = 0u; for (var b = 0u; b < ${B}u; b++) { a |= live[b]; } anyLive = a; }
  if (workgroupUniformLoad(&anyLive) == 0u) { return; }
  for (var b = 0u; b < ${B}u; b++) {
    let wb = b * 5120u + (1u - (u32(st[b * 16u + 2u]) & 1u)) * 2560u;
    for (var i = li; i < H; i += 256u) { hs[b * H + i] = hc[wb + H + i]; }
  }
  workgroupBarrier();
  let c = li % 32u; let s = li / 32u; let j = wg.x * 32u + c;
${rep(B, (b) => `  var acc${b} = vec4f(0.0);`)}
  for (var k = s * 80u; k < s * 80u + 80u; k++) { let w = vec4f(unpack4xI8(Wp[k * 160u + j]));${rep(B, (b) => ` acc${b} += hs[${b * 640}u + k] * w;`)} }
${rep(B, (b) => `  part[li] = acc${b} * Sp[j];
  workgroupBarrier();
  if (s == 0u && live[${b}u] != 0u) { var v = bp[j]; for (var t = 0u; t < 8u; t++) { v += part[t * 32u + c]; } predp[${b * 160}u + j] = v; }
  workgroupBarrier();`)}
}`;

export const jointB = (B) => /* wgsl */ `
const H: u32 = 640u; const NC4: u32 = ${C2.NOUTP / 4}u; const VOCAB: u32 = ${C2.VOCAB}u;
@group(0) @binding(0) var<storage, read> encp: array<f32>;
@group(0) @binding(1) var<storage, read> predp: array<f32>;
@group(0) @binding(2) var<storage, read> Wo: array<u32>;
@group(0) @binding(3) var<storage, read> bo: array<vec4f>;
@group(0) @binding(4) var<storage, read> st: array<i32>;
@group(0) @binding(5) var<storage, read_write> logits: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> pmax: array<u32>;
@group(0) @binding(7) var<storage, read> So: array<vec4f>;
var<workgroup> hs: array<f32, ${B * 640}>;
var<workgroup> part: array<vec4f, 256>;
var<workgroup> rm: array<f32, 32>;
var<workgroup> ra: array<u32, 32>;
var<workgroup> live: array<u32, ${B}>;
var<workgroup> anyLive: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${B}u) { live[li] = select(1u, 0u, st[li * 16u + 3u] != 0); }
  workgroupBarrier();
  if (li == 0u) { var a = 0u; for (var b = 0u; b < ${B}u; b++) { a |= live[b]; } anyLive = a; }
  if (workgroupUniformLoad(&anyLive) == 0u) { return; }
  for (var b = 0u; b < ${B}u; b++) {
    let t = u32(st[b * 16u]);
    for (var i = li; i < H; i += 256u) { hs[b * H + i] = max(encp[(b * ${C2.MAX_T}u + t) * H + i] + predp[b * H + i], 0.0); }
  }
  workgroupBarrier();
  let c = li % 32u; let s = li / 32u; let j = wg.x * 32u + c;
${rep(B, (b) => `  var acc${b} = vec4f(0.0);`)}
  if (j < NC4) {
    for (var k = s * 80u; k < s * 80u + 80u; k++) { let w = vec4f(unpack4xI8(Wo[k * NC4 + j]));${rep(B, (b) => ` acc${b} += hs[${b * 640}u + k] * w;`)} }
${rep(B, (b) => `    acc${b} = acc${b} * So[j];`)}
  }
${rep(B, (b) => `  part[li] = acc${b};
  workgroupBarrier();
  if (s == 0u) {
    var bm = -3.4e38; var ba = 0u;
    if (j < NC4) {
      var v = bo[j]; for (var q = 0u; q < 8u; q++) { v += part[q * 32u + c]; }
      if (live[${b}u] != 0u) { logits[${b * (C2.NOUTP / 4)}u + j] = v; }
      for (var e = 0u; e < 4u; e++) { let r = 4u * j + e; if (r < VOCAB && v[e] > bm) { bm = v[e]; ba = r; } }
    }
    rm[c] = bm; ra[c] = ba;
  }
  workgroupBarrier();
  if (li == 0u && live[${b}u] != 0u) {
    var m = rm[0]; var a = ra[0];
    for (var q = 1u; q < 32u; q++) { if (rm[q] > m) { m = rm[q]; a = ra[q]; } }
    pmax[${b * 2 * C2.JWG}u + 2u * wg.x] = bitcast<u32>(m); pmax[${b * 2 * C2.JWG}u + 2u * wg.x + 1u] = a;
  }
  workgroupBarrier();`)}
}`;

// thread b = stream b: final argmax, duration argmax, greedy TDT control (B = 1 reduce, offsets per stream).
export const reduceB = (B) => /* wgsl */ `
const NWG: u32 = ${C2.JWG}u; const BLANK: u32 = ${C2.BLANK}u; const VOCAB: u32 = ${C2.VOCAB}u;
@group(0) @binding(0) var<storage, read> pmax: array<u32>;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> st: array<i32>;
@group(0) @binding(3) var<storage, read_write> toks: array<u32>;
@compute @workgroup_size(${B})
fn main(@builtin(local_invocation_index) b: u32) {
  let o = b * 16u; let pm = b * ${2 * C2.JWG}u; let lg = b * ${C2.NOUTP}u; let tk = b * ${3 * C2.MAX_TOK}u;
  if (st[o + 3u] != 0) { st[o + 4u] = 0; return; }
  var m = bitcast<f32>(pmax[pm]); var a = pmax[pm + 1u];
  for (var i = 1u; i < NWG; i++) { let v = bitcast<f32>(pmax[pm + 2u * i]); let ai = pmax[pm + 2u * i + 1u]; if (v > m || (v == m && ai < a)) { m = v; a = ai; } }
  var dm = logits[lg + VOCAB]; var d = 0;
  for (var j = 1u; j < ${C2.NDUR}u; j++) { let v = logits[lg + VOCAB + j]; if (v > dm) { dm = v; d = i32(j); } }
  st[o + 4u] = 0; st[o + 7u] += 1;
  if (a != BLANK) {
    let n = u32(st[o + 2u]);
    if (n < ${C2.MAX_TOK}u) { toks[tk + 3u * n] = a; toks[tk + 3u * n + 1u] = u32(st[o]); toks[tk + 3u * n + 2u] = u32(d); }
    st[o + 2u] = i32(n + 1u);
    st[o + 1u] += 1; st[o + 4u] = 1; st[o + 6u] = i32(a);
  }
  if (d > 0) { st[o] += d; st[o + 1u] = 0; }
  else if (a == BLANK || st[o + 1u] >= ${C2.MAX_SYM}) { st[o] += 1; st[o + 1u] = 0; }
  if (st[o] >= st[o + 5u]) { st[o + 3u] = 1; }
}`;

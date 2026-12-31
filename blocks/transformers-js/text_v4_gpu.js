// SPDX-License-Identifier: MIT
// text_v4_gpu.js — WebGPU post-norm text encoder on webgpu_core (tinyfused, MIT) for the text_v4_weights.js families
// (XLM-R, MPNet, Nomic-BERT, GTE): the host sums the embeddings (word + position + token type, text_v4_weights.embedSum)
// and the plan starts at the embedding LayerNorm; per block fused-qkv GEMM (+ bias) → split heads (Nomic: rotary from
// the export's own cos / sin tables; GTE: its baked tables) → FlashAttention-2 with the key-padding mask (MPNet: + the shared bucket bias
// [H, S, S]) → merge → projection + bias + residual → LayerNorm → GEMM + exact GELU (Nomic / GTE: one [gate | up]
// GEMM → SwiGLU / GEGLU) → GEMM + bias + residual → LayerNorm. The reranker's classifier (CLS row → dense → tanh →
// out_proj, two rows of E × E) and the sentence-transformers pooling (CLS row L2-normalised) run on the host in f64
// from the read-back rows.
//
// Execution as vit_gpu.js: per (B, S bucket) a plan (persistent slots, bind groups and uniforms built once) runs as ONE
// CommandBatch with two writeBuffers (embeddings, mask) and one read-back. S is rounded up to a multiple of 16 and B to
// a power of two with masked padding (a masked key contributes exactly nothing; the rows past the caller's B and S are
// dropped), so ragged batches reuse a handful of plans; the cached plans hold at most planBudget() bytes together, except
// one plan over the budget (up to 4 × it), which is then the only one held (admitPlan). The engine owns a GpuContext: on
// device.lost it drops everything and later calls throw (the caller falls back).
import { gemmKernel, gemmParams } from './webgpu_core/wgsl/gemm.mjs';
import { flashAttnKernel, flashAttnParams } from './webgpu_core/wgsl/flash_attn.mjs';
import { fusedResidualNormKernel, fusedResidualNormParams } from './webgpu_core/wgsl/fusion.mjs';
import { swigluKernel, swigluParams, pickSwigluVec4 } from './webgpu_core/wgsl/norms_rope.mjs';
import { Engine, Plan, gemmTileFor, hostBytes, sgmatFor } from './vit_gpu.js';
import { mergeHeadsKernel, splitHeadsKernel } from './vit_kernels.js';
import { ropeSplitKernel, ropeSplitParams } from './text_v4_kernels.js';
import { embedSum, matF32, mpnetBiasTable, poolHost, ropeTables } from './text_v4_weights.js';

export const S_BUCKET = 16;
export const bucketS = (S) => Math.ceil(S / S_BUCKET) * S_BUCKET;
/** Batch rows rounded up to a power of two (masked pad rows): ragged batch sizes share a few plans. */
export const bucketB = (B) => 2 ** Math.ceil(Math.log2(B));
const MB = (n) => `${(n / 1e6).toFixed(1)} MB`;
/** The device bytes the cached plans may hold together: 1 GiB, or less on a device with a smaller maxBufferSize. */
export const planBudget = (limits) => Math.min(2 ** 30, limits.maxBufferSize);
/**
 * The plan cache policy (pure): `held` = [[key, bytes]] oldest first, a new plan of `bytes` → { evict: keys } (the
 * oldest, until the new plan fits the budget; evicted before it is built). A plan over the budget therefore runs alone
 * (every cached plan evicted), and the next plan evicts it in turn. Over `solo` (4 × the budget) → { reason } (that call →
 * the original): the device's per-buffer limits do not bound a plan's total.
 */
export function admitPlan(held, bytes, budget, solo = 4 * budget) {
  if (bytes > solo) return { reason: `plan of ${MB(bytes)} > the ${MB(solo)} single-plan cap` };
  let total = held.reduce((s, [, b]) => s + b, 0);
  const evict = [];
  for (const [k, b] of held) { if (total + bytes <= budget) break; evict.push(k); total -= b; }
  return { evict };
}
/** [B, S] ids / mask → [Bb, Sb]: pad id and mask 0 past each row's S and on the rows past B. */
export function padBatch(ids, mask, B, S, Bb, Sb, padId) {
  const idb = new Int32Array(Bb * Sb).fill(padId), mb = new Uint32Array(Bb * Sb);
  for (let b = 0; b < B; b++) for (let s = 0; s < S; s++) { idb[b * Sb + s] = Number(ids[b * S + s]); mb[b * Sb + s] = Number(mask[b * S + s]) ? 1 : 0; }
  return { ids: idb, mask: mb };
}

/** Upload a matrix in the kernels' type: f16 bits as they are for f16 kernels, widened for f32 ones. */
function upMat(E_, m) {
  if (E_.T === 'f16' && m.f16) return E_.upload(new Uint32Array(m.data.buffer, m.data.byteOffset, m.data.byteLength / 4));   // raw bits
  return E_.upload(matF32(m));
}
export function uploadText(E_, W) {
  const up = (a) => E_.upload(a);
  for (const b of W.blocks) for (const m of [b.qkv, b.o, b.fc1, b.fc2]) if (m.f16 && m.data.length % 2) throw new Error('odd f16 matrix');
  return {
    embG: up(W.emb.ln.g), embB: up(W.emb.ln.b),
    blocks: W.blocks.map((b) => ({ wqkv: upMat(E_, b.qkv), bqkv: up(b.qkv.b), wo: upMat(E_, b.o), bo: up(b.o.b), ln1g: up(b.ln1.g), ln1b: up(b.ln1.b),
      w1: upMat(E_, b.fc1), b1: up(b.fc1.b), w2: upMat(E_, b.fc2), b2: up(b.fc2.b), ln2g: up(b.ln2.g), ln2b: up(b.ln2.b) })),
  };
}

const GLU_ACT = { swiglu: 'silu', geglu: 'gelu' };
/** The encoder steps for (B, S); `perS` = { cos, sin, bias } buffers for this S (or null). Returns the output slot. */
export function textSteps(E_, W, gpuW, { B, S, slots, steps, perS }) {
  const T = E_.T, { E, heads: H, headDim: D } = W, M = B * S, F = W.ffn;
  const ln = fusedResidualNormKernel({ precision: T, norm: 'layernorm', residual: false, subgroups: E_.subgroups });
  const mm = (Mr, Nc, epi) => { const tile = gemmTileFor(Mr, Nc); return gemmKernel({ precision: T, epilogue: epi, tile, aligned: true, subgroupMatrix: sgmatFor(E_, tile) }); };
  const fa = flashAttnKernel({ headDim: D, precision: T, mask: true, bias: !!W.relBias, maxWorkgroupStorage: E_.maxWG });
  // gated MLPs: one [gate | up] GEMM → SwiGLU (Nomic: silu) or GEGLU (GTE: exact-erf gelu)
  const glu = GLU_ACT[W.act] ?? null;
  if (!glu && W.act !== 'gelu') throw new Error(`activation ${W.act}`);
  slots.push(['emb', M * E], ['mask', B * S, 'u32'], ['x', M * E], ['x2', M * E], ['t', M * E], ['qkv', M * 3 * E], ['q', M * E], ['k', M * E], ['v', M * E], ['o', M * E], ['h', M * F]);
  if (glu) slots.push(['h2', M * 2 * F]);
  steps.push([ln, fusedResidualNormParams({ rows: M, D: E, eps: W.emb.ln.eps }), { x: 'emb', y: 'x', gamma: gpuW.embG, beta: gpuW.embB }]);
  const sw = glu ? swigluKernel({ precision: T, layout: 'concat', vec4: pickSwigluVec4({ M, F, layout: 'concat', precision: T }), act: glu }) : null;
  for (let l = 0; l < W.depth; l++) {
    const L = gpuW.blocks[l], bl = W.blocks[l];
    steps.push([mm(M, 3 * E, 'BIAS'), gemmParams({ M, N: 3 * E, K: E, aligned: true }), { a: 'x', b: L.wqkv, c: 'qkv', bias: L.bqkv }]);
    if (W.rope) steps.push([ropeSplitKernel({ precision: T }), ropeSplitParams({ B, S, H, D, rotDim: W.rope.rotDim }), { qkv: 'qkv', q: 'q', k: 'k', v: 'v', cos: perS.cos, sin: perS.sin }]);
    else steps.push([splitHeadsKernel({ precision: T }), { B, S, H, D4: D / 4 }, { qkv: 'qkv', q: 'q', k: 'k', v: 'v' }]);
    steps.push([fa, flashAttnParams({ S, Hq: H, headDim: D, batch: B, scale: W.scale, hasMask: true }), { q: 'q', k: 'k', v: 'v', o: 'o', keyMask: 'mask', ...(W.relBias ? { attnBias: perS.bias } : {}) }]);
    steps.push([mergeHeadsKernel({ precision: T }), { B, S, H, D4: D / 4 }, { o: 'o', a: 't' }]);
    steps.push([mm(M, E, 'BIAS_RESIDUAL_ADD'), gemmParams({ M, N: E, K: E, aligned: true }), { a: 't', b: L.wo, c: 'x2', bias: L.bo, resid: 'x' }]);
    steps.push([ln, fusedResidualNormParams({ rows: M, D: E, eps: bl.ln1.eps }), { x: 'x2', y: 't', gamma: L.ln1g, beta: L.ln1b }]);
    if (glu) {
      steps.push([mm(M, 2 * F, 'BIAS'), gemmParams({ M, N: 2 * F, K: E, aligned: true }), { a: 't', b: L.w1, c: 'h2', bias: L.b1 }]);
      steps.push([sw, swigluParams({ M, F }), { gateUp: 'h2', out: 'h' }]);
    } else steps.push([mm(M, F, 'BIAS_GELU'), gemmParams({ M, N: F, K: E, aligned: true }), { a: 't', b: L.w1, c: 'h', bias: L.b1 }]);
    steps.push([mm(M, E, 'BIAS_RESIDUAL_ADD'), gemmParams({ M, N: E, K: F, aligned: true }), { a: 'h', b: L.w2, c: 'x2', bias: L.b2, resid: 't' }]);
    steps.push([ln, fusedResidualNormParams({ rows: M, D: E, eps: bl.ln2.eps }), { x: 'x2', y: 'x', gamma: L.ln2g, beta: L.ln2b }]);
  }
  return 'x';
}

/** The classifier head on the host: rows [B, E] (each sequence's CLS row) → logits [B, labels]. */
export function classifierHost(head, cls, B, E) {
  const d = head.dense, o = head.out, Nd = d.N, out = new Float32Array(B * o.N), h = new Float64Array(Nd);
  for (let b = 0; b < B; b++) {
    for (let n = 0; n < Nd; n++) { let a = 0; for (let k = 0; k < E; k++) a += cls[b * E + k] * d.data[k * Nd + n]; h[n] = Math.tanh(a + d.b[n]); }
    for (let n = 0; n < o.N; n++) { let a = 0; for (let k = 0; k < Nd; k++) a += h[k] * o.data[k * o.N + n]; out[b * o.N + n] = a + o.b[n]; }
  }
  return out;
}

/** Every typed array reachable from `o` that views a larger buffer (a weight read from an external data file is a view
 *  of the whole file) replaced by its own copy, so the file's buffer can be collected once the caller drops it. */
export function ownArrays(o, seen = new Set()) {
  if (!o || typeof o !== 'object' || seen.has(o) || ArrayBuffer.isView(o)) return;
  seen.add(o);
  for (const [k, v] of Object.entries(o)) {
    if (ArrayBuffer.isView(v)) { if (v.buffer.byteLength > v.byteLength) o[k] = v.slice(); }
    else ownArrays(v, seen);
  }
}

/**
 * The encoder on a device. `forward(ids, mask, B, S)` → { last_hidden_state: Float32Array [B, S, E], logits? }.
 * `release`: drop the host copies of the uploaded matrices (the word table stays: the host gathers from it) and give
 * every array the host keeps its own buffer (ownArrays).
 */
export class TextV4Gpu {
  constructor(device, W, { precision = device.features.has('shader-f16') ? 'f16' : 'f32', onLost, release = false, budget = planBudget(device.limits) } = {}) {
    if (W.E % 4 || W.ffn % 4 || W.headDim % 4) throw new Error(`width ${W.E} / ffn ${W.ffn} / head ${W.headDim} not a multiple of 4`);
    this.W = W; this.T = precision; this.budget = budget;
    this.engine = new Engine(device, { precision, onLost });
    this.gpuW = uploadText(this.engine, W);
    if (release) { for (const b of W.blocks) for (const m of [b.qkv, b.o, b.fc1, b.fc2]) m.data = null; ownArrays(W); }
    this.plans = new Map();
    let busy = Promise.resolve();
    this.serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
  }
  get device() { return this.engine.device; }
  /** The plan for a (B bucket, S bucket): cached (LRU) within the byte budget. */
  async plan(B, S) {
    const key = `${B}x${S}`;
    let p = this.plans.get(key);
    if (p) { this.plans.delete(key); this.plans.set(key, p); return p; }
    const owned = [], E_ = this.engine, W = this.W;
    const own = (a) => { const b = E_.device.createBuffer({ size: Math.max(16, Math.ceil(a.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true }); owned.push(b); new Uint8Array(b.getMappedRange()).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)); b.unmap(); return b; };
    try {
      const perS = {};
      if (W.rope) { const t = ropeTables(W.rope, S); perS.cos = own(t.cos); perS.sin = own(t.sin); }
      if (W.relBias) perS.bias = own(mpnetBiasTable(W.relBias, S));
      const slots = [], steps = [];
      const out = textSteps(E_, W, this.gpuW, { B, S, slots, steps, perS });
      p = new Plan(E_, { slots, steps, input: 'emb', output: out });   // sizes checked against the device, nothing created
      const bytes = p.bytes + owned.reduce((s, b) => s + b.size, 0);
      const adm = admitPlan([...this.plans].map(([k, q]) => [k, q.held]), bytes, this.budget);
      if (adm.reason) throw new Error(adm.reason);
      for (const k of adm.evict) { this.#drop(this.plans.get(k)); this.plans.delete(k); }
      p = await p.build();
      Object.assign(p, { owned, held: bytes });
    } catch (e) { for (const b of owned) { try { b.destroy(); } catch (_) {} } throw e; }
    this.plans.set(key, p);
    return p;
  }
  #drop(p) { p.destroy(); for (const b of p.owned ?? []) { try { b.destroy(); } catch (_) {} } }
  forward(ids, mask, B, S) { return this.serial(() => this.#forward(ids, mask, B, S)); }
  async #forward(ids, mask, B, S) {
    const W = this.W, E = W.E, Sb = bucketS(S), Bb = bucketB(B);
    if (ids.length !== B * S || mask.length !== B * S) throw new Error(`ids / mask: ${ids.length} / ${mask.length} values for [${B}, ${S}]`);
    const pad = padBatch(ids, mask, B, S, Bb, Sb, W.emb.padId ?? 0);
    const emb = embedSum(W, pad.ids, Bb, Sb);
    const p = await this.plan(Bb, Sb);
    const r = await p.run({ emb: hostBytes(emb, this.T), mask: pad.mask });
    const x = r[p.output], last = new Float32Array(B * S * E);
    for (let b = 0; b < B; b++) last.set(x.subarray(b * Sb * E, (b * Sb + S) * E), b * S * E);
    const out = { last_hidden_state: last };
    if (W.pool) out.sentence_embedding = poolHost(W.pool, last, B, S, E);
    if (W.head) {
      const cls = new Float32Array(B * E);
      for (let b = 0; b < B; b++) cls.set(last.subarray(b * S * E, b * S * E + E), b * E);
      out.logits = classifierHost(W.head, cls, B, E);
    }
    return out;
  }
  destroy() { for (const p of this.plans.values()) this.#drop(p); this.plans.clear(); this.engine.destroy(); }
}

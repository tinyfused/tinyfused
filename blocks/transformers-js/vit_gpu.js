// SPDX-License-Identifier: MIT
// vit_gpu.js — WebGPU ViT encoder on webgpu_core (tinyfused, MIT): patch embedding, class token + position table,
// pre-norm blocks (LayerNorm → fused-qkv GEMM → FlashAttention-2 (reading the qkv rows in place, writing token-major)
// → projection + residual → LayerNorm → GEMM + exact
// GELU → GEMM + residual), final LayerNorm, optional taps (Depth Anything's four block outputs). Weights from
// extractVit(); LayerScale is already folded into the projections.
//
// Execution: per input shape (B, H, W) a plan is built once — every intermediate its own persistent buffer
// (allocated with the plan), one uniform buffer per dispatch (written at creation), every bind group created up front — so
// a warm forward creates no buffer and no bind group: one queue.writeBuffer (pixels), ONE CommandBatch (one
// queue.submit) holding every dispatch and the read-back copy, one mapAsync. The engine owns a GpuContext: on
// device.lost it drops everything and later calls throw DeviceLostError (the caller falls back).
import { GpuContext, acceleratedStatus, hasSubgroupMatrixF32 } from './webgpu_core/runtime.mjs';
import { fromF16Array, toF16Array } from './webgpu_core/common.mjs';
import { gemmKernel, gemmParams, pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { flashAttnKernel, flashAttnParams } from './webgpu_core/wgsl/flash_attn.mjs';
import { fusedResidualNormKernel, fusedResidualNormParams } from './webgpu_core/wgsl/fusion.mjs';
import { patchEmbedKernel, patchEmbedParams, pickPatchEmbedTile } from './webgpu_core/wgsl/vision_conv.mjs';
import { assembleKernel, mergeHeadsKernel, rowGatherKernel, splitKvKernel } from './vit_kernels.js';
import { gridFor, positionTable } from './vit_ref.js';

const U = () => GPUBufferUsage;
/** Host f32 → the bytes of a storage buffer of type T. */
export function hostBytes(data, T) {
  if (T === 'f32') return data instanceof Float32Array ? data : Float32Array.from(data);
  if (typeof Float16Array === 'function') return new Uint16Array(new Float16Array(data).buffer);   // native (Chrome 135+)
  return toF16Array(data);
}
export function fromHost(raw, n, T) {
  if (T === 'f32') return new Float32Array(raw, 0, n).slice();
  if (typeof Float16Array === 'function') return Float32Array.from(new Float16Array(raw, 0, n));
  return fromF16Array(new Uint16Array(raw, 0, n));
}

/**
 * A device, its context and the plumbing shared by the ViT and DPT engines: weight upload, pipelines, and a Plan
 * (named arena slots + steps, bind groups built once) run as one CommandBatch.
 */
export class Engine {
  constructor(device, { precision, status, onLost } = {}) {
    this.device = device;
    // a private status for the context (its own fallback path name); the model's public status is watched by the
    // caller through tf_status.watchDeviceLost
    this.ctx = new GpuContext(device, { status: status ?? acceleratedStatus({}), onLost });
    this.T = precision;
    this.subgroups = device.features.has('subgroups');
    // the f32 8×8×8 subgroup-matrix GEMMs (when the device was created with the feature, see visionDevice)
    this.sgmat = hasSubgroupMatrixF32(device);
    this.maxWG = device.limits.maxComputeWorkgroupStorageSize;
    this.buffers = [];
  }
  upload(data, T = this.T, usage = U().STORAGE) {
    const bytes = data instanceof Uint32Array ? data : hostBytes(data, T);
    const size = Math.max(16, Math.ceil(bytes.byteLength / 16) * 16);
    const b = this.device.createBuffer({ size, usage: usage | U().COPY_DST, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    b.unmap(); this.buffers.push(b); return b;
  }
  pipeline(spec) { return this.ctx.pipelines.get(spec); }
  destroy() { for (const b of this.buffers.splice(0)) { try { b.destroy(); } catch (_) {} } this.ctx.teardown(); }
}

const BYTES = { f16: 2, f32: 4, u32: 4 };
/** The bytes of a typed array, zero-padded to a multiple of 4 (writeBuffer sizes must be). */
function pad4(data) {
  const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength), n = Math.ceil(src.byteLength / 4) * 4;
  if (n === src.byteLength) return src;
  const padded = new Uint8Array(n); padded.set(src); return padded;
}
const MB = (n) => `${(n / 1e6).toFixed(1)} MB`;
export class Plan {
  /** `slots`: [name, elements, T?]; `steps`: [spec, params, { binding: slotName | GPUBuffer }]. Sizes are checked
   *  against the device here (no buffer yet); build() creates every buffer and bind group, or nothing. */
  constructor(engine, { slots, steps, input, output, outputs = [] }) {
    this.engine = engine; this.steps = steps; this.input = input; this.output = output; this.outputs = outputs;
    const T = engine.T, lim = engine.device.limits;
    this.slotT = new Map(slots.map(([n, , t]) => [n, t ?? T]));
    this.count = new Map(slots.map(([n, e]) => [n, e]));
    this.sizes = new Map(slots.map(([n, e, t]) => [n, Math.max(16, Math.ceil((e * BYTES[t ?? T]) / 16) * 16)]));
    // a buffer over the limits is a WebGPU validation error, not an exception: submit would run nothing and the
    // read-back return zeros as if it had — so refuse the plan (that call → the original) before creating anything
    const max = Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize);
    for (const [n, size] of this.sizes) if (size > max) throw new Error(`slot ${n}: ${MB(size)} > device limit ${MB(max)}`);
    this.readSize = [output, ...outputs].reduce((s, n) => s + Math.ceil(this.sizes.get(n) / 256) * 256, 0);
    if (this.readSize > lim.maxBufferSize) throw new Error(`read-back: ${MB(this.readSize)} > device limit ${MB(lim.maxBufferSize)}`);
    /** device bytes the built plan holds (slots + read-back; uniforms are a few bytes per step) */
    this.bytes = [...this.sizes.values()].reduce((a, b) => a + b, this.readSize);
    this.slices = new Map();
    this.readback = null;
    this.uniforms = [];
    this.bound = null;
  }
  /** Every buffer and bind group, inside validation and out-of-memory error scopes; on any failure every buffer made
   *  so far is destroyed and the error thrown (a retry starts from nothing). */
  async build() {
    const dev = this.engine.device;
    try {
      const pipes = [];
      for (const [spec] of this.steps) pipes.push(await this.engine.pipeline(spec));
      dev.pushErrorScope('out-of-memory'); dev.pushErrorScope('validation');
      let errs;
      try { this.#create(pipes); }
      finally { errs = [['validation', await dev.popErrorScope()], ['out-of-memory', await dev.popErrorScope()]]; }
      const bad = errs.find(([, e]) => e);
      if (bad) throw new Error(`WebGPU ${bad[0]} error building the plan: ${bad[1].message}`);
      return this;
    } catch (e) { this.destroy(); throw e; }
  }
  #create(pipes) {
    const dev = this.engine.device;
    // one buffer per slot: a dispatch may not bind one buffer as both read-only and read-write storage, so arena
    // slices of a shared buffer cannot feed a kernel that writes another slice
    for (const [n, size] of this.sizes) this.slices.set(n, { buffer: dev.createBuffer({ size, usage: U().STORAGE | U().COPY_SRC | U().COPY_DST, label: `tf-vit-${n}` }), offset: 0, size });
    this.readback = dev.createBuffer({ size: this.readSize, usage: U().MAP_READ | U().COPY_DST });
    this.bound = [];
    this.steps.forEach(([spec, params, named], k) => {
      const pipe = pipes[k], packed = spec.pack(params);
      const ub = dev.createBuffer({ size: packed.byteLength, usage: U().UNIFORM, mappedAtCreation: true });
      this.uniforms.push(ub); new Uint8Array(ub.getMappedRange()).set(new Uint8Array(packed)); ub.unmap();
      const entries = spec.bindings.map((b, i) => {
        if (i === 0) return { binding: 0, resource: { buffer: ub } };
        const r = named[b.name];
        if (r === undefined) throw new Error(`${spec.name}: no buffer for ${b.name}`);
        if (typeof r === 'string') { const s = this.slices.get(r); if (!s) throw new Error(`no slot ${r}`); return { binding: i, resource: { buffer: s.buffer, offset: s.offset, size: s.size } }; }
        return { binding: i, resource: { buffer: r } };
      });
      this.bound.push({ pipe, group: dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }), grid: spec.dispatch(params) });
    });
  }
  /** One forward: upload `input` (host data, already in the slot's type; or { slot: data } for several inputs), every
   *  dispatch + the read-back copies in one submit; returns { [slot]: Float32Array }. */
  async run(hostInput) {
    const { device } = this.engine;
    const inputs = ArrayBuffer.isView(hostInput) ? [[this.input, hostInput]] : Object.entries(hostInput);
    const reads = [];
    // the writes and the submit inside a validation scope (pushed and popped in this one synchronous block: scopes are
    // per device), so an invalid dispatch rejects here instead of reading back zeros as if it had run
    device.pushErrorScope('validation');
    let scope;
    try { this.#submit(inputs, reads); } finally { scope = device.popErrorScope(); scope.catch(() => {}); }
    const mapped = this.readback.mapAsync(GPUMapMode.READ);
    const err = await scope;
    if (err) {
      await mapped.catch(() => {});
      try { this.readback.unmap(); } catch (_) { /* not mapped */ }
      throw new Error(`WebGPU validation error running the plan: ${err.message}`);
    }
    await mapped;
    try {
      const out = {};
      for (const [n, off, size] of reads) out[n] = fromHost(this.readback.getMappedRange(off, size).slice(0), this.count.get(n), this.slotT.get(n));
      return out;
    } finally { this.readback.unmap(); }
  }
  #submit(inputs, reads) {
    const { device } = this.engine;
    for (const [slot, data] of inputs) {
      const inSlice = this.slices.get(slot);
      if (!inSlice) throw new Error(`no input slot ${slot}`);
      const src = pad4(data);
      if (src.byteLength > inSlice.size) throw new Error(`input of ${src.byteLength} B > slot ${inSlice.size} B`);
      device.queue.writeBuffer(inSlice.buffer, inSlice.offset, src.buffer, src.byteOffset, src.byteLength);
    }
    const batch = this.engine.ctx.batch({ label: 'tf-vit-forward' });
    try {
      for (const b of this.bound) batch.dispatch(b.pipe, b.group, b.grid);
      let off = 0;
      for (const n of [this.output, ...this.outputs]) {
        const s = this.slices.get(n);
        batch.copy(s.buffer, s.offset, this.readback, off, s.size);
        reads.push([n, off, s.size]); off += Math.ceil(s.size / 256) * 256;
      }
      batch.submit();
    } finally { batch.discard(); }
  }
  /** Development profile (needs 'timestamp-query'): every step in its own pass with timestamps → ms per kernel
   *  name, summed. Not used by forward(). */
  async profile(hostInput) {
    const { device } = this.engine, n = this.bound.length;
    const qs = device.createQuerySet({ type: 'timestamp', count: 2 * n });
    const res = device.createBuffer({ size: 16 * n, usage: U().QUERY_RESOLVE | U().COPY_SRC });
    const rd = device.createBuffer({ size: 16 * n, usage: U().MAP_READ | U().COPY_DST });
    const inSlice = this.slices.get(this.input), src = pad4(hostInput);
    device.queue.writeBuffer(inSlice.buffer, 0, src.buffer, src.byteOffset, src.byteLength);
    const enc = device.createCommandEncoder();
    this.bound.forEach((b, i) => {
      const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
      pass.setPipeline(b.pipe); pass.setBindGroup(0, b.group); pass.dispatchWorkgroups(...b.grid); pass.end();
    });
    enc.resolveQuerySet(qs, 0, 2 * n, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, 16 * n);
    device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap();
    const by = {};
    this.steps.forEach(([spec], i) => { const ms = Number(t[2 * i + 1] - t[2 * i]) / 1e6; by[spec.name] = (by[spec.name] ?? 0) + ms; });
    qs.destroy(); res.destroy(); rd.destroy();
    const total = Object.values(by).reduce((a, b) => a + b, 0);
    return { total_ms: total, steps: n, by: Object.fromEntries(Object.entries(by).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, +v.toFixed(3)])) };
  }
  destroy() {
    for (const b of this.uniforms.splice(0)) { try { b.destroy(); } catch (_) {} }
    try { this.readback?.destroy(); } catch (_) {}
    this.readback = null;
    for (const sl of this.slices.values()) { try { sl.buffer.destroy(); } catch (_) {} }
    this.slices.clear(); this.bound = null;
  }
}

/* GEMM occupancy: a ViT's token counts are small (197–1370) and so are its widths, so 64 × 64 tiles leave most of the
   GPU idle (30 workgroups for DINOv2-small at 224 px): take them only when they still give ≥ 128 workgroups.
   (FlashAttention keeps the core's defaults: measured on Chrome / Apple, 32- and 16-row workgroups were 1.1–1.6×
   slower at S = 257 and 1037, since every workgroup streams all keys, and f32 32-key tiles 1.6× slower at S = 1037.) */
export const WG_TARGET = 128;
export const gemmTileFor = (M, N) => (Math.ceil(M / 64) * Math.ceil(N / 64) >= WG_TARGET && pickGemmTile(M, N) === 'large' ? 'large' : 'small');

/* Subgroup matrices (f32 8×8×8) for a GEMM tile: measured on Chrome 158 / Apple M3 Pro at DINOv2-S/B and Depth
   Anything V2-S shapes, the 64 × 64 ('large') subgroup-matrix tiles were 1.3–1.8× faster than the register-tiled ones,
   the 32 × 32 ('small') ones 0.8–1.1× (f16 always slower): use them on large tiles only. */
export const sgmatFor = (E_, tile) => E_.sgmat && tile === 'large';

/* the FFN activation each encoder family uses → the GEMM epilogue that applies it */
const FFN_EPILOGUE = { gelu: 'BIAS_GELU', quick_gelu: 'BIAS_QUICK_GELU', gelu_tanh: 'BIAS_GELU_TANH' };

/** The ViT encoder steps for a shape, appended to `steps` / `slots`; returns the slot names of the output and taps
 *  (and, for CLIP / SigLIP towers, `outputs`: graph output kind → slot). */
export function vitSteps(E_, W, gpuW, { B, H, Wd, slots, steps, input }) {
  const T = E_.T, { E, heads, headDim } = W, g = gridFor(W, H, Wd), c0 = W.cls ? 1 : 0, N = g.gh * g.gw, S = c0 + N, M = B * S;
  const ffnEpi = FFN_EPILOGUE[W.act ?? 'gelu'];
  if (!ffnEpi) throw new Error(`activation ${W.act}`);
  // LayerNorm: the fused kernel without residual (vec4, row in registers, one reduction); same bindings as layerNormKernel
  const lnSpec = fusedResidualNormKernel({ precision: T, norm: 'layernorm', residual: false, subgroups: E_.subgroups });
  const mm = (Mr, Nc, epilogue) => { const tile = gemmTileFor(Mr, Nc); return gemmKernel({ precision: T, epilogue, tile, aligned: true, subgroupMatrix: sgmatFor(E_, tile) }); };
  const peTile = pickPatchEmbedTile({ B, H, W: Wd, E, patch: W.patch.P });
  // attention on the fused-QKV GEMM's output as it is ([B, S, 3E]: q | k | v column blocks, heads inside each) and
  // its output written token-major [B, S, E] for the projection GEMM: no head split / merge copies (24 dispatches)
  const fa = flashAttnKernel({ headDim, precision: T, mask: false, maxWorkgroupStorage: E_.maxWG, layout: 'tokens' });
  const faTok = { qRow: 3 * E, kvRow: 3 * E, oRow: E, qOff: 0, kOff: E, vOff: 2 * E };
  const dummy = gpuW.dummy;
  slots.push(['patches', B * N * E], ['x', M * E], ['x2', M * E], ['t', M * E], ['qkv', M * 3 * E], ['h', M * W.ffn], ['out', M * E]);
  steps.push([patchEmbedKernel({ precision: T, tile: peTile, subgroupMatrix: E_.sgmat && peTile !== 'direct' }), patchEmbedParams({ B, C: W.patch.C, H, W: Wd, E, patch: W.patch.P, hasPos: false }), { x: input, w: gpuW.patchW, bias: gpuW.patchB, posEmbed: dummy, out: 'patches' }]);
  steps.push([assembleKernel({ precision: T, cls: !!W.cls }), { B, S, E, pad0: 0 }, { patches: 'patches', pos: gpuW.posFor(g.gh, g.gw), x: W.preNorm ? 'x2' : 'x' }]);
  if (W.preNorm) steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: W.preNorm.eps }), { x: 'x2', y: 'x', gamma: gpuW.preG, beta: gpuW.preB }]);
  const taps = [];
  for (let l = 0; l < W.depth; l++) {
    const L = gpuW.blocks[l], bl = W.blocks[l];
    steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: bl.ln1.eps }), { x: 'x', y: 't', gamma: L.ln1g, beta: L.ln1b }]);
    steps.push([mm(M, 3 * E, 'BIAS'), gemmParams({ M, N: 3 * E, K: E, aligned: true }), { a: 't', b: L.wqkv, c: 'qkv', bias: L.bqkv }]);
    steps.push([fa, flashAttnParams({ S, Hq: heads, headDim, batch: B, scale: W.scale, tokens: faTok }), { q: 'qkv', k: 'qkv', v: 'qkv', o: 't' }]);
    steps.push([mm(M, E, 'BIAS_RESIDUAL_ADD'), gemmParams({ M, N: E, K: E, aligned: true }), { a: 't', b: L.wo, c: 'x2', bias: L.bo, resid: 'x' }]);
    steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: bl.ln2.eps }), { x: 'x2', y: 't', gamma: L.ln2g, beta: L.ln2b }]);
    steps.push([mm(M, W.ffn, ffnEpi), gemmParams({ M, N: W.ffn, K: E, aligned: true }), { a: 't', b: L.w1, c: 'h', bias: L.b1 }]);
    steps.push([mm(M, E, 'BIAS_RESIDUAL_ADD'), gemmParams({ M, N: E, K: W.ffn, aligned: true }), { a: 'h', b: L.w2, c: 'x', bias: L.b2, resid: 'x2' }]);
    if (W.taps && W.taps.includes(l)) {
      const name = `tap${taps.length}`;
      slots.push([name, M * E]);
      steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: W.norm.eps }), { x: 'x', y: name, gamma: gpuW.normG, beta: gpuW.normB }]);
      taps.push(name);
    }
  }
  if (W.head) return { out: 'out', taps, S, grid: g, outputs: headSteps(E_, W, gpuW, { B, S, M, slots, steps, lnSpec, mm, fa: { headDim } }) };
  if (!W.taps) steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: W.norm.eps }), { x: 'x', y: 'out', gamma: gpuW.normG, beta: gpuW.normB }]);
  return { out: 'out', taps, S, grid: g };
}

/** CLIP: class row → post_layernorm → visual_projection. SigLIP: post_layernorm on every token, then the attention-
 *  pooling head (precomputed probe query against the tokens' keys / values, out_proj, LayerNorm, MLP + residual).
 *  Returns { [output kind]: slot }. */
function headSteps(E_, W, gpuW, { B, S, M, slots, steps, lnSpec, mm }) {
  const T = E_.T, { E, heads, headDim } = W, hd = W.head, G = gpuW.head;
  const small = (Mr, Nc, epi) => gemmKernel({ precision: T, epilogue: epi, tile: 'small', aligned: E % 4 === 0 && Nc % 4 === 0 });
  if (hd.kind === 'clip') {
    slots.push(['cls', B * E], ['pooled', B * E]);
    steps.push([rowGatherKernel({ precision: T }), { B, S, E, row: 0 }, { x: 'x', y: 'cls' }]);
    steps.push([lnSpec, fusedResidualNormParams({ rows: B, D: E, eps: W.norm.eps }), { x: 'cls', y: 'pooled', gamma: gpuW.normG, beta: gpuW.normB }]);
    const out = { pooler_output: 'pooled', last_hidden_state_raw: 'x' };
    if (hd.proj) {
      const Pn = hd.proj.N, al = E % 4 === 0 && Pn % 4 === 0;
      slots.push(['embeds', B * Pn]);
      steps.push([gemmKernel({ precision: T, epilogue: 'NONE', tile: 'small', aligned: al }), gemmParams({ M: B, N: Pn, K: E, aligned: al }), { a: 'pooled', b: G.proj, c: 'embeds' }]);
      out.image_embeds = 'embeds';
    }
    return out;
  }
  const F = hd.ffn, D4 = headDim / 4;
  slots.push(['kv', M * 2 * E], ['k', M * E], ['v', M * E], ['ho', B * E], ['ha', B * E], ['hr', B * E], ['ht', B * E], ['hh', B * F], ['pooled', B * E]);
  steps.push([lnSpec, fusedResidualNormParams({ rows: M, D: E, eps: W.norm.eps }), { x: 'x', y: 'out', gamma: gpuW.normG, beta: gpuW.normB }]);
  steps.push([mm(M, 2 * E, 'BIAS'), gemmParams({ M, N: 2 * E, K: E, aligned: true }), { a: 'out', b: G.wkv, c: 'kv', bias: G.bkv }]);
  steps.push([splitKvKernel({ precision: T }), { B, S, H: heads, D4 }, { kv: 'kv', k: 'k', v: 'v' }]);
  steps.push([flashAttnKernel({ headDim, precision: T, mask: false, maxWorkgroupStorage: E_.maxWG }), flashAttnParams({ S: 1, Skv: S, Hq: heads, headDim, batch: B, scale: hd.scale }), { q: G.qFor(B), k: 'k', v: 'v', o: 'ho' }]);
  steps.push([mergeHeadsKernel({ precision: T }), { B, S: 1, H: heads, D4 }, { o: 'ho', a: 'ha' }]);
  steps.push([small(B, E, 'BIAS'), gemmParams({ M: B, N: E, K: E, aligned: E % 4 === 0 }), { a: 'ha', b: G.wo, c: 'hr', bias: G.bo }]);
  steps.push([lnSpec, fusedResidualNormParams({ rows: B, D: E, eps: hd.ln.eps }), { x: 'hr', y: 'ht', gamma: G.lng, beta: G.lnb }]);
  steps.push([small(B, F, FFN_EPILOGUE[hd.act]), gemmParams({ M: B, N: F, K: E, aligned: E % 4 === 0 && F % 4 === 0 }), { a: 'ht', b: G.w1, c: 'hh', bias: G.b1 }]);
  steps.push([small(B, E, 'BIAS_RESIDUAL_ADD'), gemmParams({ M: B, N: E, K: F, aligned: E % 4 === 0 && F % 4 === 0 }), { a: 'hh', b: G.w2, c: 'pooled', bias: G.b2, resid: 'hr' }]);
  return { last_hidden_state: 'out', pooler_output: 'pooled' };
}

/** Upload an encoder's weights (once per model). `posFor(gh, gw)` uploads the position table of a grid on first use. */
export function uploadVit(E_, W) {
  const up = (a) => E_.upload(a);
  const pos = new Map();
  return {
    patchW: up(W.patch.w), patchB: up(W.patch.b), normG: up(W.norm.g), normB: up(W.norm.b), dummy: up(new Float32Array(4)),
    blocks: W.blocks.map((b) => ({ ln1g: up(b.ln1.g), ln1b: up(b.ln1.b), ln2g: up(b.ln2.g), ln2b: up(b.ln2.b), wqkv: up(b.qkv.w), bqkv: up(b.qkv.b), wo: up(b.o.w), bo: up(b.o.b), w1: up(b.fc1.w), b1: up(b.fc1.b), w2: up(b.fc2.w), b2: up(b.fc2.b) })),
    posFor(gh, gw) {   // row 0 = class token + class position, rows 1.. = the grid's positions (no class row: SigLIP)
      const k = `${gh}x${gw}`;
      if (!pos.has(k)) { const t = positionTable(W, gh, gw); if (W.cls) for (let e = 0; e < W.E; e++) t[e] += W.cls[e]; pos.set(k, up(t)); }
      return pos.get(k);
    },
    ...(W.preNorm ? { preG: up(W.preNorm.g), preB: up(W.preNorm.b) } : {}),
    head: W.head ? uploadHead(E_, W) : null,
  };
}
function uploadHead(E_, W) {
  const up = (a) => E_.upload(a), hd = W.head;
  if (hd.kind === 'clip') return { proj: hd.proj ? up(hd.proj.w) : null };
  const qs = new Map();
  return {
    wkv: up(hd.wkv), bkv: up(hd.bkv), wo: up(hd.wo), bo: up(hd.bo), lng: up(hd.ln.g), lnb: up(hd.ln.b),
    w1: up(hd.fc1.w), b1: up(hd.fc1.b), w2: up(hd.fc2.w), b2: up(hd.fc2.b),
    qFor(B) {   // the probe query for B images: [B, H, 1, D] = the [E] query (head-major already) repeated
      if (!qs.has(B)) { const t = new Float32Array(B * W.E); for (let b = 0; b < B; b++) t.set(hd.q, b * W.E); qs.set(B, up(t)); }
      return qs.get(B);
    },
  };
}

/**
 * The ViT encoder on a device. `forward(pixels, B, H, W)` → { last: Float32Array [B, S, E] } (or { taps } with the
 * tapped encoders). Plans are cached per shape (the two most recent).
 */
export class VitGpu {
  constructor(device, W, { precision = device.features.has('shader-f16') ? 'f16' : 'f32', onLost } = {}) {
    if (W.E % 4 || W.ffn % 4) throw new Error(`width ${W.E} / ffn ${W.ffn} not a multiple of 4`);
    this.W = W; this.engine = new Engine(device, { precision, onLost }); this.T = precision;
    this.gpuW = uploadVit(this.engine, W);
    this.plans = new Map();
    // one forward at a time per engine (the context is single-flight; plans share the read-back buffers)
    let busy = Promise.resolve();
    this.serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
  }
  get device() { return this.engine.device; }
  async plan(B, H, Wd) {
    const key = `${B}x${H}x${Wd}`;
    let p = this.plans.get(key);
    if (p) { this.plans.delete(key); this.plans.set(key, p); return p; }   // LRU order
    const slots = [['pixels', B * this.W.patch.C * H * Wd]], steps = [];
    const r = vitSteps(this.engine, this.W, this.gpuW, { B, H, Wd, slots, steps, input: 'pixels' });
    if (r.outputs) {   // CLIP / SigLIP: exactly the graph's outputs, in its order
      const want = this.W.outputs.map((o) => r.outputs[o.kind]);
      if (want.some((x) => !x)) throw new Error(`outputs ${this.W.outputs.map((o) => o.kind)} not all computed`);
      p = new Plan(this.engine, { slots, steps, input: 'pixels', output: want[0], outputs: [...new Set(want.slice(1))] });
    } else p = this.W.taps ? new Plan(this.engine, { slots, steps, input: 'pixels', output: r.taps[0], outputs: r.taps.slice(1) })
      : new Plan(this.engine, { slots, steps, input: 'pixels', output: 'out' });
    p.meta = r;
    p = await p.build();
    this.plans.set(key, p);
    while (this.plans.size > 2) { const [k, old] = this.plans.entries().next().value; this.plans.delete(k); old.destroy(); }
    return p;
  }
  forward(pixels, B, H, Wd) { return this.serial(() => this.#forward(pixels, B, H, Wd)); }
  async #forward(pixels, B, H, Wd) {
    if (pixels.length !== B * this.W.patch.C * H * Wd) throw new Error(`pixels: ${pixels.length} values for [${B}, ${this.W.patch.C}, ${H}, ${Wd}]`);
    const p = await this.plan(B, H, Wd);
    const out = await p.run(hostBytes(pixels, this.T));
    if (p.meta.outputs) return { outputs: Object.fromEntries(this.W.outputs.map((o) => [o.kind, out[p.meta.outputs[o.kind]]])), S: p.meta.S, grid: p.meta.grid };
    return this.W.taps ? { taps: p.meta.taps.map((n) => out[n]), S: p.meta.S, grid: p.meta.grid } : { last: out.out, S: p.meta.S, grid: p.meta.grid };
  }
  destroy() { for (const p of this.plans.values()) p.destroy(); this.plans.clear(); this.engine.destroy(); }
}

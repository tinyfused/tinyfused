// SPDX-License-Identifier: MIT
// rmbg_gpu.js — RMBG-1.4 (IS-Net) on webgpu_core (tinyfused, MIT): the rmbg_graph.js program for one input size as
// ONE CommandBatch. `conv: 'gemm'` (the f32 default): every 3 × 3 conv (any stride / dilation) is an implicit GEMM
// (exact summation, bias + ReLU in the store). `conv: 'wino'` (the f16 default): the dilation-1 / stride-1 ones (90 of
// 114) run as Winograd F(4×4, 3×3) (input transform → 36 batched GEMMs → output transform + bias, then an in-place
// ReLU), the rest as the implicit GEMM; measured on the real weights (M3 Pro, Chrome) its f32 transform error is
// 1.6-2.1e-5 relative — over the 1e-5 f32 target — while at f16 it is ~3.4e-3 and 1.4× faster at 1024². `conv:
// 'direct'`: one invocation per output pixel × 4 channels (reference timing). MaxPool, channel Concat (plane copies), bilinear Resize (half-
// pixel), Add and the final Sigmoid (written as f32) as their own kernels. Activations live in a few reusable buffers:
// each tensor takes a free buffer when it is produced and returns it after its last reader (liveness), so the 1024²
// plan holds ~10 activation buffers instead of ~240; the Winograd scratch (V, M) is shared by every conv.
import { pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { resizeKernel, resizeParams, winogradKernels, winogradPlan, winogradWeights } from './webgpu_core/wgsl/vision_conv.mjs';
import { f32Of } from './onnx_graph.js';
import { Engine, Plan, hostBytes, sgmatFor } from './vit_gpu.js';
import { planeEpilogueKernel } from './vit_kernels.js';
import { addKernel, convGemmKernel, copyKernel, tapMajorWeights, dilatedConvKernel, dilatedConvParams, maxPoolKernel, maxPoolParams, nParams, sigmoidKernel } from './rmbg_kernels.js';
import { rmbgProgram } from './rmbg_graph.js';

const n3 = (s) => s.C * s.H * s.W;

/** Steps + slots for a program; `taps` = extra tensors to keep and read back (development: pre-sigmoid logits). */
export function rmbgSteps(E_, P, gpuW, { conv = 'gemm', taps = [] } = {}) {
  const T = E_.T, slots = [['input', n3(P.shapes.get(P.input))]], steps = [];
  // liveness: last op index reading each value
  const last = new Map();
  P.ops.forEach((op, i) => { for (const v of op.op === 'concat' ? op.xs : op.op === 'add' ? [op.a, op.b] : [op.x]) last.set(v, i); });
  for (const t of taps) last.set(t, Infinity);
  const sizes = [], free = [], where = new Map([[P.input, 'input']]);
  const take = (v, n) => {
    let best = -1;
    for (let i = 0; i < free.length; i++) if (sizes[free[i]] >= n && (best < 0 || sizes[free[i]] < sizes[free[best]])) best = i;
    if (best < 0) for (let i = 0; i < free.length; i++) if (best < 0 || sizes[free[i]] > sizes[free[best]]) best = i;   // grow the largest free one
    let k;
    if (best >= 0) { k = free.splice(best, 1)[0]; sizes[k] = Math.max(sizes[k], n); } else { k = sizes.length; sizes.push(n); }
    where.set(v, `a${k}`); return `a${k}`;
  };
  // a Set: add(a, a) / concat([a, a]) read one tensor twice and must free its buffer once
  const release = (i, vals) => { for (const v of new Set(vals)) if (last.get(v) === i && where.get(v) !== 'input') free.push(Number(where.get(v).slice(1))); };
  let vMax = 0, mMax = 0;
  P.ops.forEach((op, i) => {
    const sy = P.shapes.get(op.y);
    if (op.op === 'conv') {
      const sx = P.shapes.get(op.x), G = gpuW.get(op.name);
      const y = take(op.y, n3(sy));
      const cp = dilatedConvParams({ C: sx.C, H: sx.H, W: sx.W, Cout: op.Cout, stride: op.stride, dil: op.dil });
      if (isWino(conv, op)) {
        const wp = winogradPlan({ B: 1, C: sx.C, H: sx.H, W: sx.W, Cout: op.Cout });
        const tile = pickGemmTile(op.Cout, wp.T);
        const ks = winogradKernels({ precision: T, tile, aligned: wp.aligned, subgroupMatrix: sgmatFor(E_, tile) });
        vMax = Math.max(vMax, wp.elements.V); mMax = Math.max(mMax, wp.elements.M);
        steps.push([ks.input, wp.input, { x: where.get(op.x), v: 'wV' }]);
        steps.push([ks.gemm, wp.gemm, { a: G.wino, b: 'wV', c: 'wM' }]);
        steps.push([ks.output, wp.output, { m: 'wM', bias: G.b, y }]);
        if (op.relu) steps.push([planeEpilogueKernel({ precision: T, relu: true }), { n: n3(sy), C: sy.C, HW: sy.H * sy.W, pad0: 0 }, { y }]);
      } else {
        const tile = pickGemmTile(op.Cout, cp.Ho * cp.Wo);
        const k = conv === 'direct' ? dilatedConvKernel({ precision: T, relu: op.relu })
          : convGemmKernel({ precision: T, relu: op.relu, tile, subgroupMatrix: sgmatFor(E_, tile), tapMajor: G.tapMajor });
        steps.push([k, cp, { x: where.get(op.x), w: G.w, bias: G.b, y }]);
      }
      release(i, [op.x]);
    } else if (op.op === 'maxpool') {
      const sx = P.shapes.get(op.x), y = take(op.y, n3(sy));
      steps.push([maxPoolKernel({ precision: T }), maxPoolParams({ C: sx.C, H: sx.H, W: sx.W, Ho: sy.H, Wo: sy.W }), { x: where.get(op.x), y }]);
      release(i, [op.x]);
    } else if (op.op === 'concat') {
      const y = take(op.y, n3(sy));
      let off = 0;
      for (const v of op.xs) { const n = n3(P.shapes.get(v)); steps.push([copyKernel({ precision: T }), nParams(n, off), { x: where.get(v), y }]); off += n; }
      release(i, op.xs);
    } else if (op.op === 'resize') {
      const sx = P.shapes.get(op.x), y = take(op.y, n3(sy));
      steps.push([resizeKernel({ precision: T, mode: 'bilinear' }), resizeParams({ planes: sx.C, H: sx.H, W: sx.W, Ho: sy.H, Wo: sy.W }), { x: where.get(op.x), out: y }]);
      release(i, [op.x]);
    } else if (op.op === 'add') {
      const y = take(op.y, n3(sy));
      steps.push([addKernel({ precision: T }), nParams(n3(sy)), { a: where.get(op.a), b: where.get(op.b), y }]);
      release(i, [op.a, op.b]);
    } else if (op.op === 'sigmoid') {
      where.set(op.y, 'output');
      steps.push([sigmoidKernel({ precision: T }), nParams(n3(sy)), { x: where.get(op.x), y: 'output' }]);
      release(i, [op.x]);
    } else if (op.op === 'relu') {
      const y = take(op.y, n3(sy));
      steps.push([copyKernel({ precision: T }), nParams(n3(sy)), { x: where.get(op.x), y }]);
      steps.push([planeEpilogueKernel({ precision: T, relu: true }), { n: n3(sy), C: sy.C, HW: sy.H * sy.W, pad0: 0 }, { y }]);
      release(i, [op.x]);
    } else throw new Error(`op ${op.op}`);
  });
  if (where.get(P.output) !== 'output') throw new Error('the program does not end in its Sigmoid');
  sizes.forEach((n, k) => slots.push([`a${k}`, n]));
  if (vMax) slots.push(['wV', vMax, 'f32'], ['wM', mMax, 'f32']);
  slots.push(['output', n3(P.shapes.get(P.output)), 'f32']);
  return { slots, steps, buffers: sizes.length, where, taps: taps.map((t) => where.get(t)) };
}

const CONVS = ['gemm', 'wino', 'direct'];
const isWino = (conv, op) => conv === 'wino' && op.stride === 1 && op.dil === 1;
const isTapMajor = (conv, op) => conv !== 'direct' && !isWino(conv, op) && op.Cin % 4 === 0;
/** Upload every conv's weights once: Winograd-transformed (f32) for the convs that take it, OIHW otherwise. */
export function uploadRmbg(E_, P, { conv = 'gemm' } = {}) {
  if (!CONVS.includes(conv)) throw new Error(`conv '${conv}': one of ${CONVS.join(', ')}`);
  const m = new Map();
  for (const op of P.ops) {
    if (op.op !== 'conv' || m.has(op.name)) continue;
    const w = f32Of(op.w), useW = isWino(conv, op);
    const tm = isTapMajor(conv, op);
    m.set(op.name, { tapMajor: tm, w: useW ? null : E_.upload(tm ? tapMajorWeights(w, op.Cout, op.Cin) : w), wino: useW ? E_.upload(Float32Array.from(winogradWeights(w, op.Cout, op.Cin)), 'f32') : null, b: E_.upload(op.b) });
  }
  return m;
}

/**
 * The engine: `forward(pixels, H, W)` (one image [3, H, W]) → { output: Float32Array [1, 1, H, W] } (post-sigmoid).
 * The program's shapes depend on (H, W): plans are cached per size (the two most recent).
 */
export class RmbgGpu {
  constructor(device, R, { precision = device.features.has('shader-f16') ? 'f16' : 'f32', onLost, conv, H = 1024, W = 1024, taps = [] } = {}) {
    conv ??= precision === 'f32' ? 'gemm' : 'wino';
    this.R = R; this.T = precision; this.conv = conv; this.taps = taps;
    this.engine = new Engine(device, { precision, onLost });
    this.gpuW = uploadRmbg(this.engine, rmbgProgram(R, H, W), { conv });   // the convs are the same at every size
    this.plans = new Map();
    let busy = Promise.resolve();
    this.serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
  }
  get device() { return this.engine.device; }
  async plan(H, W) {
    const key = `${H}x${W}`;
    let p = this.plans.get(key);
    if (p) { this.plans.delete(key); this.plans.set(key, p); return p; }
    const P = rmbgProgram(this.R, H, W);
    const r = rmbgSteps(this.engine, P, this.gpuW, { conv: this.conv, taps: this.taps });
    p = await new Plan(this.engine, { slots: r.slots, steps: r.steps, input: 'input', output: 'output', outputs: r.taps }).build();
    p.meta = { ...r, P };
    this.plans.set(key, p);
    while (this.plans.size > 2) { const [k, old] = this.plans.entries().next().value; this.plans.delete(k); old.destroy(); }
    return p;
  }
  forward(pixels, H, W) { return this.serial(() => this.#forward(pixels, H, W)); }
  async #forward(pixels, H, W) {
    if (pixels.length !== 3 * H * W) throw new Error(`pixels: ${pixels.length} values for [1, 3, ${H}, ${W}]`);
    const p = await this.plan(H, W);
    const out = await p.run(hostBytes(pixels, this.T));
    // a tap lives in a reused buffer that may be larger than the tensor: its first C·H·W values
    return { output: out.output, taps: p.meta.taps.map((t, i) => out[t].subarray(0, n3(p.meta.P.shapes.get(this.taps[i])))), buffers: p.meta.buffers };
  }
  destroy() { for (const p of this.plans.values()) p.destroy(); this.plans.clear(); this.engine.destroy(); }
}

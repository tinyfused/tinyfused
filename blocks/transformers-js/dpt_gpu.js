// dpt_gpu.js — Depth Anything on WebGPU (tinyfused, MIT): the ViT encoder of vit_gpu.js with its four taps, then the
// DPT head — reassemble (token → planes, 1×1 projections, ConvTranspose ×4 / ×2, identity, 3×3 stride-2 conv),
// layerN_rn, the four fusion blocks (residual conv units, align_corners bilinear upsampling, 1×1 out_conv with the
// next level's residual unit fused in as its residual) and the output head — all in the SAME plan as the encoder: one
// writeBuffer, ONE CommandBatch (one queue.submit), one mapAsync of predicted_depth per forward.
// SPDX-License-Identifier: MIT
import { resizeKernel, resizeParams, winogradKernels, winogradPlan, winogradWeights } from './webgpu_core/wgsl/vision_conv.mjs';
import { gemmKernel, gemmParams, pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { convKernel, convParams, deconvKernel, planeEpilogueKernel, reluCopyKernel, tokensToPlanesKernel } from './vit_kernels.js';
import { Engine, Plan, hostBytes, sgmatFor, uploadVit, vitSteps } from './vit_gpu.js';
import { dptSizes } from './dpt_weights.js';

export function uploadDpt(E_, D) {
  const up = (a) => E_.upload(a);
  // stride-1 3×3 convs run as Winograd F(4×4, 3×3) (U = G g Gᵀ, f32, made here once); 1×1 convs as a GEMM whose A
  // is the [Cout, Cin] weight itself; the rest (stride 2, ConvTranspose) directly
  const cv = (c) => {
    const wino = c.k === 3 && (c.stride ?? 1) === 1 && (c.pad ?? 1) === 1;
    return { ...c, wino, gw: wino ? E_.upload(Float32Array.from(winogradWeights(c.w, c.co, c.ci)), 'f32') : up(c.w), gb: c.b ? up(c.b) : wino ? up(new Float32Array(c.co)) : null };
  };
  const unit = (u) => u && { conv1: cv(u.conv1), conv2: cv(u.conv2) };
  return {   // D with every conv's device buffers (gw / gb) attached
    ...D, projects: D.projects.map(cv), resize: D.resize.map((r) => (r.kind === 'identity' ? r : cv(r))), rn: D.rn.map(cv),
    fusion: D.fusion.map((f) => ({ unit1: unit(f.unit1), unit2: unit(f.unit2), out: cv(f.out) })),
    head: { conv1: cv(D.head.conv1), conv2: cv(D.head.conv2), conv3: cv(D.head.conv3) },
  };
}

/** The head's steps after vitSteps(); `D` = uploadDpt()'s result, `taps` = the four tap slot names. Returns the depth slot and its size. */
export function dptSteps(E_, D, g, { B, gh, gw, taps, slots, steps }) {
  const T = E_.T, N = gh * gw, sz = dptSizes(D, gh, gw);
  let n = 0;
  const slot = (C, H, W) => { const name = `d${n++}`; slots.push([name, B * C * H * W]); return { name, C, H, W }; };
  const slotT = (C, H, W, t) => { const name = `d${n++}`; slots.push([name, B * C * H * W, t]); return { name, C, H, W }; };
  const relu0 = (x) => {   // a ReLU'd copy of x (x itself is still needed as the unit's residual)
    const y = slot(x.C, x.H, x.W);
    steps.push([reluCopyKernel({ precision: T }), { n: B * x.C * x.H * x.W, pad0: 0, pad1: 0, pad2: 0 }, { x: x.name, y: y.name }]);
    return y;
  };
  const epilogue = (y, { bias = null, resid = null, relu = false }) => {
    if (!bias && !resid && !relu) return;
    const bind = { y: y.name };
    if (bias) bind.bias = bias;
    if (resid) bind.resid = resid.name;
    steps.push([planeEpilogueKernel({ precision: T, bias: !!bias, residual: !!resid, relu }), { n: B * y.C * y.H * y.W, C: y.C, HW: y.H * y.W, pad0: 0 }, bind]);
  };
  const conv = (x, c, { preRelu = false, relu = false, resid = null } = {}) => {
    if (c.wino) {
      const src = preRelu ? relu0(x) : x;
      const wp = winogradPlan({ B, C: x.C, H: x.H, W: x.W, Cout: c.co });
      const tile = pickGemmTile(c.co, wp.T);
      const ks = winogradKernels({ precision: T, tile, aligned: wp.aligned, subgroupMatrix: sgmatFor(E_, tile) });
      const V = slotT(36 * x.C, wp.T, 1, 'f32'), Mm = slotT(36 * c.co, wp.T, 1, 'f32'), y = slot(c.co, x.H, x.W);
      steps.push([ks.input, wp.input, { x: src.name, v: V.name }]);
      steps.push([ks.gemm, wp.gemm, { a: c.gw, b: V.name, c: Mm.name }]);
      steps.push([ks.output, wp.output, { m: Mm.name, bias: c.gb, y: y.name }]);
      epilogue(y, { resid, relu });
      return y;
    }
    if (c.k === 1 && !preRelu) {
      const HW = x.H * x.W, y = slot(c.co, x.H, x.W);
      const aligned = x.C % 4 === 0 && HW % 4 === 0;
      const tile = pickGemmTile(c.co, HW);
      steps.push([gemmKernel({ precision: T, epilogue: 'NONE', tile, aligned, subgroupMatrix: sgmatFor(E_, tile) }),
        gemmParams({ M: c.co, N: HW, K: x.C, batch: B, strideA: 0, strideB: x.C * HW, strideC: c.co * HW, aligned }), { a: c.gw, b: x.name, c: y.name }]);
      epilogue(y, { bias: c.gb, resid, relu });
      return y;
    }
    const p = convParams({ B, C: x.C, H: x.H, W: x.W, Cout: c.co, K: c.k, stride: c.stride ?? 1, pad: c.pad ?? (c.k - 1) >> 1 });
    const y = slot(c.co, p.Ho, p.Wo);
    const spec = convKernel({ precision: T, K: c.k, preRelu, relu, residual: !!resid, bias: !!c.gb });
    const bind = { x: x.name, w: c.gw, y: y.name };
    if (c.gb) bind.bias = c.gb;
    if (resid) bind.resid = resid.name;
    steps.push([spec, p, bind]);
    return y;
  };
  const unit = (x, u, extra = null) => conv(conv(x, u.conv1, { preRelu: true }), u.conv2, { preRelu: true, resid: x, ...extra });
  const up = (x, Ho, Wo) => {
    const y = slot(x.C, Ho, Wo);
    steps.push([resizeKernel({ precision: T, mode: 'bilinear_align_corners' }), resizeParams({ planes: B * x.C, H: x.H, W: x.W, Ho, Wo }), { x: x.name, out: y.name }]);
    return y;
  };
  const layers = taps.map((tap, i) => {
    const planes = slot(D.E, gh, gw);
    steps.push([tokensToPlanesKernel({ precision: T }), { B, C: D.E, HW: N, pad0: 0 }, { x: tap, y: planes.name }]);
    let t = conv(planes, D.projects[i]);
    const r = D.resize[i];
    if (r.kind === 'deconv') {
      const y = slot(r.co, t.H * r.s, t.W * r.s);
      steps.push([deconvKernel({ precision: T }), { B, C: t.C, H: t.H, W: t.W, Cout: r.co, s: r.s, pad0: 0, pad1: 0 }, { x: t.name, w: r.gw, bias: r.gb, y: y.name }]);
      t = y;
    } else if (r.kind === 'down') t = conv(t, r);
    const l = conv(t, D.rn[i]);
    if (l.H !== sz.levels[i][0] || l.W !== sz.levels[i][1]) throw new Error(`dpt level ${i}: ${l.H}×${l.W} ≠ ${sz.levels[i]}`);
    return l;
  });
  let x = layers[3];
  for (let i = 3; i >= 0; i--) {
    const f = D.fusion[i];
    const t = unit(x, f.unit2);
    const [Ho, Wo] = i === 0 ? sz.fused : sz.levels[i - 1];
    const u = up(t, Ho, Wo);
    // the next level's input = out_conv(upsampled) + resConfUnit1(layer[i − 1]): the add fused into out_conv
    x = conv(u, f.out, { resid: i > 0 ? unit(layers[i - 1], D.fusion[i - 1].unit1) : null });
  }
  let h = conv(x, D.head.conv1);
  h = up(h, sz.out[0], sz.out[1]);
  h = conv(h, D.head.conv2, { relu: true });
  h = conv(h, D.head.conv3, { relu: true });
  return { depth: h.name, H: h.H, W: h.W };
}

/**
 * Depth Anything on a device. `forward(pixels, B, H, W)` → { depth: Float32Array [B, P·gh, P·gw], H, W }.
 */
export class DepthGpu {
  constructor(device, W, D, { precision = 'f32', onLost } = {}) {
    if (W.E % 4 || W.ffn % 4) throw new Error(`width ${W.E} / ffn ${W.ffn} not a multiple of 4`);
    this.W = W; this.D = D; this.T = precision;
    this.engine = new Engine(device, { precision, onLost });
    this.gpuW = uploadVit(this.engine, W); this.gpuD = uploadDpt(this.engine, D);
    this.plans = new Map();
    let busy = Promise.resolve();
    this.serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
  }
  async plan(B, H, Wd) {
    const key = `${B}x${H}x${Wd}`;
    let p = this.plans.get(key);
    if (p) { this.plans.delete(key); this.plans.set(key, p); return p; }
    const slots = [['pixels', B * this.W.patch.C * H * Wd]], steps = [];
    const v = vitSteps(this.engine, this.W, this.gpuW, { B, H, Wd, slots, steps, input: 'pixels' });
    const d = dptSteps(this.engine, this.gpuD, v.grid, { B, gh: v.grid.gh, gw: v.grid.gw, taps: v.taps, slots, steps });
    p = new Plan(this.engine, { slots, steps, input: 'pixels', output: d.depth });
    p.meta = { ...d, grid: v.grid };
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
    return { depth: out[p.meta.depth], H: p.meta.H, W: p.meta.W, grid: p.meta.grid };
  }
  destroy() { for (const p of this.plans.values()) p.destroy(); this.plans.clear(); this.engine.destroy(); }
}

// SPDX-License-Identifier: MIT
import { ceilDiv, foldGrid, header, kernel, uniformBlock } from './webgpu_core/common.mjs';
import { depthwiseConvKernel, depthwiseConvParams, resizeKernel, resizeParams } from './webgpu_core/wgsl/vision_conv.mjs';
import { flashAttnKernel, flashAttnParams } from './webgpu_core/wgsl/flash_attn.mjs';
import { cacheAttention, createOcrGpuExecution } from './v02_docling_gpu.js';
import { readSuryaDetection, readSuryaRecognition, suryaGeometry } from './v02_doc_ocr_ref.js';

import {
  fusedQkvRopeKernel, fusedQkvRopeParams,
} from './webgpu_core/wgsl/fusion.mjs';

const uv = (names) => names.split(' ').map((name) => [name, 'u32']);

function element(T, name, fields, body, extra) {
  const params = [['count', 'u32'], ...(fields ? uv(fields) : [])];
  return kernel({
    name: `surya_${name}_${T}`, fields: params, workgroupSize: [64, 1, 1],
    code: `${header({ precision: T })}${uniformBlock(params)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
${extra ? `@group(0) @binding(3) var<storage, read> other: array<${T}>;` : ''}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 64u;
  if (i >= P.count) { return; }
  ${body}
}`,
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }, ...(extra ? [{ name: 'other', kind: 'read' }] : [])],
    dispatch: ({ count }) => foldGrid(ceilDiv(count, 64)),
  });
}

function conv(T) {
  return element(T, 'im2col', 'W H Wo C K stride padding', `
  let columns = P.C * P.K * P.K;
  let row = i / columns;
  let col = i % columns;
  let sy = i32(row / P.Wo * P.stride + col / P.K % P.K) - i32(P.padding);
  let sx = i32(row % P.Wo * P.stride + col % P.K) - i32(P.padding);
  var v = ${T}(0.0);
  if (sx >= 0 && sy >= 0 && sx < i32(P.W) && sy < i32(P.H)) {
    v = x[(u32(sy) * P.W + u32(sx)) * P.C + col / (P.K * P.K)];
  }
  y[i] = v;`);
}

const split = (T) => element(T, 'head_major', 'S D stride offset',
  'y[i] = x[(i / P.D % P.S) * P.stride + (i / (P.D * P.S)) * P.D + i % P.D + P.offset];');
const merge = (T) => element(T, 'token_major', 'S H D',
  'y[i] = x[(i / P.D % P.H * P.S + i / (P.H * P.D)) * P.D + i % P.D];');
const concatenate = (T) => element(T, 'fpn_join', 'S C rowWidth offset',
  'y[(i % P.S) * P.rowWidth + P.offset + i / P.S] = x[i];');
const heatmaps = (T) => element(T, 'heatmaps', 'S C',
  `y[i] = ${T}(1.0 / (1.0 + exp(-f32(x[i % P.S * P.C + i / P.S]))));`);
const GELU = `
let x0 = f32(x[i]);
let a = abs(x0) * 0.70710678118;
let t = 1.0 / (1.0 + 0.3275911 * a);
let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
y[i] = T(0.5 * x0 * (1.0 + sign(x0) * e));`;

function planDetection(p, model, geometries, width, height) {
  const { engine } = p, { T, device } = engine;
  const { w: wo, h: ho } = geometries[0], S0 = wo * ho;
  const { projection: P, channels, fusedWidth, mergeWidth, eps } = model;
  const slots = {
    input: 3 * width * height, pixels: 3 * width * height, joined: S0 * mergeWidth,
    fused: S0 * fusedWidth, logits: S0 * channels, heatmaps: S0 * channels,
  };
  p.allocate(slots);
  p.add(merge(T), { count: slots.pixels, S: width * height, H: 3, D: 1 }, { x: 'input', y: 'pixels' });
  let input = 'pixels';
  model.stages.forEach((stage, i) => {
    const { width: Wi, height: Hi, w, h, kw, kh } = geometries[i];
    const { width: C, heads: H, ff: F, stride, size, reduction: sr } = stage;
    const S = w * h, K = kw * kh, D = C / H;
    const scratch = new Map(Object.entries({
      col: Math.max(S * stage.input * size * size, K * C * sr * sr),
      l0: S * C, a: S * C, b: S * C, norm: S * C, red: K * C, redNorm: K * C,
      qr: S * C, kvr: K * 2 * C, q: S * C, k: K * C, v: K * C, att: S * C, attRows: S * C,
      ff: S * F, planes: S * F, dw: S * F, act: S * F,
      post: S * C, proj: S * P, projPlanes: S * P, scaled: S0 * P,
    }).map(([name, count]) => [name, p.slot(`stage${i}-${name}`, count)]));
    const get = (...names) => names.map((name) => scratch.get(name));
    const [col, l0, a, b, norm, red, redNorm, qr, kvr, q, k, v, att, attRows,
      ff, planes, dw, act, post, proj, projPlanes, scaled] = get(...scratch.keys());
    const mm = (x, affine, y, M, N, K0, extra) => p.mm(x, affine.w, y, M, N, K0, { bias: affine.b, ...extra });
    const ln = (x, y, affine, rows = S) => p.norm(x, y, rows, C, affine.g, affine.b, eps);
    p.add(conv(T), { count: S * stage.input * size * size, W: Wi, H: Hi, Wo: w, C: stage.input, K: size, stride, padding: size >> 1 },
      { x: input, y: col });
    mm(col, stage.embed, l0, S, C, stage.input * size * size);
    ln(l0, a, stage.embedNorm);
    const fa = flashAttnKernel({ headDim: D, precision: T, mask: false,
      maxWorkgroupStorage: device.limits.maxComputeWorkgroupStorageSize });
    for (const layer of stage.layers) {
      ln(a, norm, layer.n1);
      mm(norm, layer.query, qr, S, C, C);
      let reduced = norm;
      if (layer.reduce) {
        p.add(conv(T), { count: K * C * sr * sr, W: w, H: h, Wo: kw, C, K: sr, stride: sr, padding: 0 },
          { x: norm, y: col });
        mm(col, layer.reduce, red, K, C, C * sr * sr);
        ln(red, redNorm, layer.reduceNorm, K);
        reduced = redNorm;
      }
      mm(reduced, layer.kv, kvr, K, 2 * C, C);
      p.add(split(T), { count: S * C, S, D, stride: C, offset: 0 }, { x: qr, y: q });
      p.add(split(T), { count: K * C, S: K, D, stride: 2 * C, offset: 0 }, { x: kvr, y: k });
      p.add(split(T), { count: K * C, S: K, D, stride: 2 * C, offset: C }, { x: kvr, y: v });
      p.add(fa, flashAttnParams({ S, Skv: K, Hq: H, headDim: D }), { q, k, v, o: att });
      p.add(merge(T), { count: S * C, S, H, D }, { x: att, y: attRows });
      mm(attRows, layer.out, b, S, C, C, { resid: a });
      ln(b, norm, layer.n2);
      mm(norm, layer.up, ff, S, F, C);
      p.add(split(T), { count: S * F, S, D: 1, stride: F, offset: 0 }, { x: ff, y: planes });
      p.add(depthwiseConvKernel({ precision: T, tiled: true }), depthwiseConvParams({ C: F, H: h, W: w }),
        { x: planes, w: engine.upload(layer.depthwise.w), bias: engine.upload(layer.depthwise.b), out: dw });
      p.add(element(T, 'exact_gelu', 'unused', GELU.replaceAll('T(', `${T}(`)), { count: S * F, unused: 0 },
        { x: dw, y: planes });
      p.add(merge(T), { count: S * F, S, H: F, D: 1 }, { x: planes, y: act });
      mm(act, layer.down, a, S, C, F, { resid: b });
    }
    ln(a, post, stage.post);
    mm(post, stage.project, proj, S, P, C);
    p.add(split(T), { count: S * P, S, D: 1, stride: P, offset: 0 }, { x: proj, y: projPlanes });
    p.add(resizeKernel({ precision: T }), resizeParams({ planes: P, H: h, W: w, Ho: ho, Wo: wo }),
      { x: projPlanes, out: scaled });
    const offset = (model.stages.length - 1 - i) * P;
    p.add(concatenate(T), { count: S0 * P, S: S0, C: P, rowWidth: mergeWidth, offset },
      { x: scaled, y: 'joined' });
    input = post;
  });
  p.mm('joined', model.fuse.w, 'fused', S0, fusedWidth, mergeWidth, { bias: model.fuse.b, relu: true });
  p.mm('fused', model.classifier.w, 'logits', S0, channels, fusedWidth, { bias: model.classifier.b });
  p.add(heatmaps(T), { count: S0 * channels, S: S0, C: channels }, { x: 'logits', y: 'heatmaps' });
  p.outputs(['heatmaps']);
}

/** Produce CHW probability heatmaps from a normalized CHW image using Surya SegFormer. */
export async function createSuryaDetectionGpu(config, tensors, options = {}) {
  const model = readSuryaDetection(config, tensors);
  const engine = await createOcrGpuExecution(options);
  return {
    path: engine.path,
    async detect(pixels, { width, height }) {
      const geometry = suryaGeometry(model, width, height);
      if (!(pixels instanceof Float32Array) || pixels.length !== 3 * width * height) {
        throw new RangeError('Expected normalized RGB in CHW order');
      }
      const heatmaps = await engine.run('surya-heatmaps', `${width}x${height}`,
        (p) => planDetection(p, model, geometry, width, height), pixels);
      return { width: geometry[0].w, height: geometry[0].h, channels: model.channels, heatmaps };
    },
    close() { engine.close(); },
    dispose() { engine.close(); },
  };
}

function swinPartition(T) {
  return element(T, 'window_partition', 'W H C window shift', `
  let area = P.window * P.window;
  let row = i / P.C;
  let tile = row / area;
  let token = row % area;
  let nw = (P.W + P.window - 1u) / P.window;
  let nh = (P.H + P.window - 1u) / P.window;
  let sy = (tile / nw * P.window + token / P.window + P.shift) % (nh * P.window);
  let sx = (tile % nw * P.window + token % P.window + P.shift) % (nw * P.window);
  var v = ${T}(0.0);
  if (sy < P.H && sx < P.W) { v = x[(sy * P.W + sx) * P.C + i % P.C]; }
  y[i] = v;`);
}

function swinRestore(T) {
  return element(T, 'window_reverse', 'W H C window shift', `
  let row = i / P.C;
  let nw = (P.W + P.window - 1u) / P.window;
  let nh = (P.H + P.window - 1u) / P.window;
  let sy = (row / P.W + nh * P.window - P.shift) % (nh * P.window);
  let sx = (row % P.W + nw * P.window - P.shift) % (nw * P.window);
  let tile = sy / P.window * nw + sx / P.window;
  let token = (tile * P.window + sy % P.window) * P.window + sx % P.window;
  y[i] = x[token * P.C + i % P.C];`);
}

function swinAttention(T, D, window) {
  const area = window * window;
  return element(T, `window_attention_d${D}_w${window}`, 'Hq Hkv nw nh shift', `
  let area = ${area}u;
  let head = i % P.Hq;
  let row = i / P.Hq;
  let tile = row / area;
  let token = row % area;
  let tx = token % ${window}u;
  let ty = token / ${window}u;
  let kh = head % P.Hkv;
  let stride = (P.Hq + 2u * P.Hkv) * ${D}u;
  let qb = row * stride + head * ${D}u;
  let regionX = select(0u, select(1u, 2u, tx + ${window}u >= 2u * ${window}u - P.shift), tile % P.nw + 1u == P.nw);
  let regionY = select(0u, select(1u, 2u, ty + ${window}u >= 2u * ${window}u - P.shift), tile / P.nw + 1u == P.nh);
  var acc: array<f32, ${D}>;
  var peak = -3.0e38;
  var den = 0.0;
  for (var s = 0u; s < area; s++) {
    let kx = s % ${window}u;
    let ky = s / ${window}u;
    let sx = select(0u, select(1u, 2u, kx + ${window}u >= 2u * ${window}u - P.shift), tile % P.nw + 1u == P.nw);
    let sy = select(0u, select(1u, 2u, ky + ${window}u >= 2u * ${window}u - P.shift), tile / P.nw + 1u == P.nh);
    let kb = (tile * area + s) * stride + (P.Hq + kh) * ${D}u;
    var score = 0.0;
    for (var d = 0u; d < ${D}u; d++) { score = fma(f32(x[qb + d]), f32(x[kb + d]), score); }
    let rel = ((ty + ${window - 1}u - ky) * ${2 * window - 1}u + tx + ${window - 1}u - kx) * P.Hq + head;
    score = score * ${(1 / Math.sqrt(D)).toPrecision(12)} + f32(other[rel]) -
      select(0.0, 100.0, P.shift != 0u && (sx != regionX || sy != regionY));
    let next = max(peak, score);
    let decay = exp(peak - next);
    let mass = exp(score - next);
    for (var d = 0u; d < ${D}u; d++) {
      acc[d] = fma(acc[d], decay, f32(x[kb + P.Hkv * ${D}u + d]) * mass);
    }
    den = fma(den, decay, mass);
    peak = next;
  }
  for (var d = 0u; d < ${D}u; d++) { y[i * ${D}u + d] = ${T}(acc[d] / den); }`, true);
}

function swinMerge(T) {
  return element(T, 'patch_merge', 'W H C', `
  let row = i / (4u * P.C);
  let j = i / P.C % 4u;
  let step = (P.W + 1u) / 2u;
  let sy = row / step * 2u + j % 2u;
  let sx = row % step * 2u + j / 2u;
  var v = ${T}(0.0);
  if (sy < P.H && sx < P.W) { v = x[(sy * P.W + sx) * P.C + i % P.C]; }
  y[i] = v;`);
}

function add(T) {
  return element(T, 'add', '', `y[i] = ${T}(f32(x[i]) + f32(other[i]));`, true);
}

function stackGelu(T) {
  return element(T, 'geglu', 'F', `
  let a = 2u * P.F * (i / P.F) + i % P.F;
  let g = f32(x[a]);
  let z = 0.5 * g * (1.0 + tanh(0.7978845608 * (g + 0.044715 * g * g * g)));
  y[i] = ${T}(z * f32(x[a + P.F]));`);
}

function visionPlan(p, model) {
  const e = p.engine, { T } = e, { width, height, size, stem, position, visEnd, stages, window, eps } = model;
  const { width: w, height: h, C } = stages[0];
  const S = w * h, cols = 3 * size * size;
  p.allocate({ input: 3 * width * height, pixels: 3 * width * height, stemCols: S * cols,
    stemRows: S * C, stemNorm: S * C, stemOut: S * C });
  p.add(merge(T), { count: 3 * width * height, S: width * height, H: 3, D: 1 }, { x: 'input', y: 'pixels' });
  p.add(conv(T), { count: S * cols, W: width, H: height, Wo: w, C: 3, K: size, stride: size, padding: 0 },
    { x: 'pixels', y: 'stemCols' });
  p.mm('stemCols', stem.w, 'stemRows', S, C, cols, { bias: stem.b });
  p.norm('stemRows', 'stemNorm', S, C, stem.norm.g, stem.norm.b, eps);
  p.add(add(T), { count: S * C }, { x: 'stemNorm', y: 'stemOut', other: e.upload(position) });
  let input = 'stemOut';
  let rows = S;
  stages.forEach((stage, i) => {
    const { width: W, height: H, C, D, heads, kv, ff, layers, downsample } = stage;
    const S = W * H, nw = Math.ceil(W / window), nh = Math.ceil(H / window), M = nw * nh * window * window;
    const qkvWidth = (heads + 2 * kv) * D;
    const scratch = (name, count) => p.slot(`swin${i}-${name}`, count);
    const n = scratch('norm', S * C), sample = scratch('windows', M * C), qkv = scratch('qkv', M * qkvWidth);
    const o = scratch('attention', M * C), restored = scratch('restored', S * C), mid = scratch('mid', S * C);
    const hidden = scratch('hidden', S * ff), dst = scratch('output', S * C);
    for (const l of layers) {
      p.norm(input, n, S, C, l.n1.g, l.n1.b, eps);
      const params = { W, H, C, window, shift: l.shift };
      p.add(swinPartition(T), { count: M * C, ...params }, { x: n, y: sample });
      p.mm(sample, l.qkv.w, qkv, M, qkvWidth, C, { bias: l.qkv.b });
      p.add(swinAttention(T, D, window), { count: M * heads, Hq: heads, Hkv: kv, nw, nh, shift: l.shift },
        { x: qkv, y: o, other: e.upload(l.bias) });
      p.add(swinRestore(T), { count: S * C, ...params }, { x: o, y: restored });
      p.mm(restored, l.out.w, mid, S, C, C, { bias: l.out.b, resid: input });
      p.norm(mid, n, S, C, l.n2.g, l.n2.b, eps);
      p.mm(n, l.up.w, hidden, S, ff, C, { bias: l.up.b, gelu: 'exact' });
      p.mm(hidden, l.down.w, dst, S, C, ff, { bias: l.down.b, resid: mid });
      input = dst;
    }
    rows = S;
    if (downsample) {
      rows = Math.ceil(W / 2) * Math.ceil(H / 2);
      const expanded = scratch('merged', rows * 4 * C), normalized = scratch('mergeNorm', rows * 4 * C);
      const output = scratch('mergeOut', rows * 2 * C);
      p.add(swinMerge(T), { count: rows * 4 * C, W, H, C }, { x: input, y: expanded });
      p.norm(expanded, normalized, rows, 4 * C, downsample.norm.g, downsample.norm.b, eps);
      p.mm(normalized, downsample.reduce.w, output, rows, 2 * C, 4 * C);
      input = output;
    }
  });
  const result = p.slot('vision', rows * stages.at(-1).C);
  p.add(add(T), { count: rows * stages.at(-1).C }, { x: input, y: result, other: e.upload(visEnd) });
  return { memory: result, rows };
}

function cacheBuffers(e, stack, rows, maxSequence) {
  const usage = GPUBufferUsage.STORAGE;
  function make(count) {
    const buffer = e.buffer(count * (e.T === 'f16' ? 2 : 4), usage);
    e.buffers.add(buffer);
    return buffer;
  }
  return stack.layers.map((l) => ({
    cross: l.cross ? Array.from({ length: 2 }, () => make(rows * stack.kv * stack.D)) : [],
    self: l.self ? Array.from({ length: 2 }, () => make(maxSequence * stack.kv * stack.D)) : [],
  }));
}

function stackPlan(p, stack, input, memory, crossRows, S, maxSequence, caches, fixed) {
  const e = p.engine, { T, device } = e;
  const { width, D, h, kv, eps, theta, ff, layers, crossWidth, causal } = stack;
  const KW = kv * D, M = S * width, total = width + 2 * KW;
  const slots = {
    sn: M, raw: M, qRows: M, q: M, o: M, merged: M, tmp: M, tmp2: M, crossResult: M, delta: M,
    qkv: S * total, crossPacked: crossRows * 2 * KW, gateUp: S * 2 * ff, gate: S * ff, result: M,
  };
  p.allocate(slots);
  const posBuffer = p.slot('stackPositions', S, 4);
  p.positions = { buffer: posBuffer, count: S };
  const maxWorkgroupStorage = device.limits.maxComputeWorkgroupStorageSize;
  const options = { headDim: D, precision: T, mask: false, maxWorkgroupStorage };
  const crossFa = flashAttnKernel(options), selfFa = cacheAttention({ ...options, capacity: maxSequence });
  const selfParams = ({ pos }) => fusedQkvRopeParams({ S, Hq: h, Hkv: kv, headDim: D,
    maxSeq: maxSequence, posOffset: pos, theta });
  const liveParams = ({ pos }) => flashAttnParams({ S, Skv: S + pos, Hq: h, Hkv: kv, headDim: D, causal });
  const computeAttnOutput = (fa, params, k, v, out, residual, dest) => {
    p.add(fa, params, { q: 'q', k, v, o: 'o' });
    p.add(merge(T), { count: M, S, H: h, D }, { x: 'o', y: 'merged' });
    p.mm('merged', out.out, dest, S, width, width, { bias: out.bias, resid: residual });
  };
  let x = input;
  layers.forEach((l, i) => {
    const original = x;
    const cache = caches[i];
    if (l.cross) {
      const [k, v] = cache.cross;
      if (fixed) {
        p.mm(memory, l.cross.kv, 'crossPacked', crossRows, 2 * KW, crossWidth);
        p.add(split(T), { count: crossRows * KW, S: crossRows, D, stride: 2 * KW, offset: 0 },
          { x: 'crossPacked', y: k });
        p.add(split(T), { count: crossRows * KW, S: crossRows, D, stride: 2 * KW, offset: KW },
          { x: 'crossPacked', y: v });
      }
      p.norm(x, 'sn', S, width, l.cn, null, eps);
      p.mm('sn', l.cross.q, 'qRows', S, width, width);
      p.add(split(T), { count: M, S, D, stride: width, offset: 0 }, { x: 'qRows', y: 'q' });
      computeAttnOutput(crossFa, flashAttnParams({ S, Skv: crossRows, Hq: h, Hkv: kv, headDim: D }),
        k, v, l.cross, original, 'crossResult');
      x = 'crossResult';
    }
    if (l.self) {
      p.norm(x, 'sn', S, width, l.sn, null, eps);
      p.mm('sn', l.self.qkv, 'qkv', S, total, width);
      const [kCache, vCache] = cache.self;
      p.add(fusedQkvRopeKernel({ precision: T }), selfParams, { qkv: 'qkv', pos: posBuffer, q: 'q', kCache, vCache });
      computeAttnOutput(selfFa, liveParams, kCache, vCache, l.self, original, 'raw');
      x = 'raw';
    }
    p.norm(x, 'sn', S, width, l.rn, null, eps);
    p.mm('sn', l.gu, 'gateUp', S, 2 * ff, width);
    p.add(stackGelu(T), { count: S * ff, F: ff }, { x: 'gateUp', y: 'gate' });
    p.mm('gate', l.down, 'delta', S, width, ff);
    const next = x === 'tmp' ? 'tmp2' : 'tmp';
    p.add(add(T), { count: M }, { x: 'delta', y: next, other: x });
    x = next;
  });
  p.norm(x, 'result', S, width, stack.final, null, eps);
  return 'result';
}

export async function createSuryaRecognitionGpu(config, tensors, { maxSequence = 256, ...options } = {}) {
  const m = readSuryaRecognition(config, tensors);
  if (!Number.isSafeInteger(maxSequence) || maxSequence <= 0) throw new RangeError('Invalid Surya KV capacity');
  const e = await createOcrGpuExecution(options);
  const { learned, language, queries, stages } = m;
  const last = stages.at(-1);
  let learnedCache, decoderCache, head, position = 0;
  try {
    e.dummy = e.upload(Float32Array.of(0));
    learnedCache = cacheBuffers(e, learned, last.width * last.height, queries);
    decoderCache = cacheBuffers(e, language, queries, maxSequence);
    head = [];
    const elements = 8192 * language.width;
    for (let i = 0; i < m.lmHead.length; i += elements) {
      const shard = m.lmHead.subarray(i, i + elements);
      head.push({ size: shard.length / language.width, data: e.upload(shard) });
    }
  } catch (error) {
    e.close();
    throw error;
  }
  async function text(ids, context, pos) {
    e.assertReady();
    if (e.busy) throw new Error('A Surya forward is already active');
    if (!ids?.length || ids.length + pos > maxSequence) throw new RangeError('Surya token count exceeds KV capacity');
    const { width, embed, vocab } = language, S = ids.length;
    const data = new Float32Array(S * width);
    for (let i = 0; i < S; i++) {
      const id = ids[i];
      if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new RangeError('Invalid Surya token ID');
      data.set(embed.subarray(id * width, (id + 1) * width), i * width);
    }
    position = 0;
    const output = await e.run(pos ? 'rec-decode' : 'rec-prefill', S, (p) => {
      p.slot('input', data.length);
      const memory = pos ? null : p.slot('context', queries * learned.width);
      p.context = memory;
      const hidden = stackPlan(p, language, 'input', memory, queries, S, maxSequence, decoderCache, !pos);
      p.slot('last', width);
      p.add(element(e.T, 'last_token', 'S D', 'y[i] = x[(P.S - 1u) * P.D + i];'),
        { count: width, S, D: width }, { x: hidden, y: 'last' });
      const names = head.map(({ size, data }, i) => {
        const name = `logits-${i}`;
        p.slot(name, size);
        p.mv('last', data, name, size, width);
        return name;
      });
      p.outputs(names);
    }, data, { pos, context });
    position = pos + S;
    return output;
  }
  return {
    path: e.path,
    async encodeLine(pixels) {
      if (!(pixels instanceof Float32Array) || pixels.length !== 3 * m.width * m.height) {
        throw new RangeError(`Expected normalized Surya line pixels [3, ${m.height}, ${m.width}]`);
      }
      return e.run('line', 1, (p) => {
        const { memory, rows } = visionPlan(p, m);
        const query = e.upload(learned.embed.subarray(0, queries * learned.width));
        const hidden = stackPlan(p, learned, query, memory, rows, queries, queries, learnedCache, true);
        p.outputs([hidden]);
      }, pixels, { pos: 0 });
    },
    async prefill(ids, context) {
      if (!(context instanceof Float32Array) || context.length !== queries * learned.width) {
        throw new RangeError('Expected Surya learned query states');
      }
      return text(ids, context, 0);
    },
    step(id) {
      if (!position) throw new Error('Call Surya prefill before decode');
      return text([id], null, position);
    },
    close() { e.close(); },
    dispose() { e.close(); },
  };
}

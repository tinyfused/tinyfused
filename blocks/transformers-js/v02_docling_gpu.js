// SPDX-License-Identifier: MIT
import { ceilDiv, foldGrid, header, kernel, uniformBlock } from './webgpu_core/common.mjs';
import { BindGroupCache, GpuContext, ScratchArena, requestCoreDevice } from './webgpu_core/runtime.mjs';
import { HEAD_DIMS, flashAttnKernel, flashAttnParams, pickBc } from './webgpu_core/wgsl/flash_attn.mjs';
import {
  fusedQkvRopeKernel, fusedQkvRopeParams, fusedResidualNormKernel, fusedResidualNormParams,
} from './webgpu_core/wgsl/fusion.mjs';
import { gemmAligned, gemmKernel, gemmParams, pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { gemvKernel, gemvParams } from './webgpu_core/wgsl/gemv.mjs';
import { patchEmbedKernel, patchEmbedParams, pickPatchEmbedTile } from './webgpu_core/wgsl/vision_conv.mjs';
import { fromHost, hostBytes } from './vit_gpu.js';
import { doclingSourceRows, doclingSources, doclingTiles, readDocling } from './v02_doc_ocr_ref.js';

const scalarBytes = (precision) => precision === 'f16' ? 2 : 4;
const pad4 = (bytes) => Math.ceil(bytes / 4) * 4;
const elementFields = [['count', 'u32'], ['S', 'u32'], ['H', 'u32'], ['D', 'u32']];

function transformKernel(name, T, code) {
  return kernel({
    name: `docling_${name}_${T}`,
    code: `${header({ precision: T })}${uniformBlock(elementFields)}
@group(0) @binding(1) var<storage, read> x: array<${T}>;
@group(0) @binding(2) var<storage, read_write> y: array<${T}>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 64u;
  if (i >= P.count) { return; }
  ${code}
}
`,
    fields: elementFields, workgroupSize: [64, 1, 1],
    bindings: [{ name: 'x', kind: 'read' }, { name: 'y', kind: 'storage' }],
    dispatch: ({ count }) => foldGrid(ceilDiv(count, 64)),
  });
}

function sumKernel(T) {
  const spec = transformKernel('add', T, `y[i] = ${T}(f32(x[i]) + f32(other[i]));`);
  return {
    ...spec,
    code: spec.code.replace('@compute', `@group(0) @binding(3) var<storage, read> other: array<${T}>;\n@compute`),
    bindings: [...spec.bindings, { name: 'other', kind: 'read' }],
  };
}

function mergeKernel(T) {
  return transformKernel('merge', T, `
  let d = i % P.D;
  let head = i / P.D % P.H;
  let token = i / (P.D * P.H) % P.S;
  let tile = i / (P.D * P.H * P.S);
  y[i] = x[((tile * P.H + head) * P.S + token) * P.D + d];`);
}

function shuffleKernel(T) {
  return transformKernel('shuffle', T, `
  let smallGrid = P.S / P.H;
  let channels = P.H * P.H * P.D;
  let row = i / channels;
  let cell = row % (smallGrid * smallGrid);
  let tile = row / (smallGrid * smallGrid);
  let offset = i % channels / P.D;
  let sy = cell / smallGrid * P.H + offset / P.H;
  let sx = cell % smallGrid * P.H + offset % P.H;
  y[i] = x[((tile * P.S + sy) * P.S + sx) * P.D + i % P.D];`);
}

function imageRowsKernel(T) {
  const spec = transformKernel('image_rows', T, `
    let src = sourceRows[i / P.D];
    if (src < 0) { y[i] = x[u32(-1 - src) * P.D + i % P.D]; }`);
  return {
    ...spec,
    code: spec.code.replace('@compute', '@group(0) @binding(3) var<storage, read> sourceRows: array<i32>;\n@compute'),
    bindings: [...spec.bindings, { name: 'sourceRows', kind: 'read' }],
  };
}

export function cacheAttention({ headDim, capacity, precision = 'f32', maxWorkgroupStorage = 16384 }) {
  if (!HEAD_DIMS.includes(headDim) || !Number.isSafeInteger(capacity) || capacity < 1) {
    throw new RangeError('Invalid OCR attention cache geometry');
  }
  const br = 64, bc = pickBc(headDim, precision, maxWorkgroupStorage, false);
  const D = headDim / 4, stride = capacity * D, tile = bc * D;
  const fields = [['S', 'u32'], ['Skv', 'u32'], ['Hq', 'u32'], ['Hkv', 'u32'],
    ['scaleLog2', 'f32'], ['causal', 'u32'], ['hasMask', 'u32'], ['pad0', 'u32']];
  const T = precision, half = T === 'f16', sentinel = -3e38;
  const dots = Array.from({ length: 4 }, (_, j) => `dot(vec4<f32>(qr[d]), vec4<f32>(keys[b + ${j * D}u]))`).join(', ');
  const accumulate = [...'xyzw'].map((lane, j) =>
    `if (visible.${lane}) { acc[d] = fma(vec4<f32>(p.${lane}), vec4<f32>(values[b + ${j * D}u]), acc[d]); }`)
    .join('\n            ');
  const code = `${header({ precision })}${uniformBlock(fields)}
@group(0) @binding(1) var<storage, read> q: array<vec4<${T}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<${T}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<${T}>>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4<${T}>>;
const EMPTY: f32 = ${sentinel};
var<workgroup> keys: array<vec4<${T}>, ${tile}>;
var<workgroup> values: array<vec4<${T}>, ${tile}>;
@compute @workgroup_size(${br})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let row = g.x * ${br}u + lane;
  let live = row < P.S;
  let qb = ((g.z * P.Hq + g.y) * P.S + min(row, P.S - 1u)) * ${D}u;
  let head = g.y / (P.Hq / P.Hkv);
  let kb = (g.z * P.Hkv + head) * ${stride}u;
  var qr: array<vec4<${T}>, ${D}>;
  for (var d = 0u; d < ${D}u; d++) {
    qr[d] = ${half ? 'q[qb + d]' : 'q[qb + d] * P.scaleLog2'};
  }
  var acc: array<vec4<f32>, ${D}>;
  var peak = EMPTY;
  var mass = 0.0;
  let offset = P.Skv - min(P.S, P.Skv);
  let rowEnd = select(P.Skv, min(P.Skv, row + 1u + offset), P.causal != 0u);
  let groupEnd = select(P.Skv, min(P.Skv, (g.x + 1u) * ${br}u + offset), P.causal != 0u);

  for (var base = 0u; base < groupEnd; base += ${bc}u) {
    for (var d = lane; d < ${tile}u; d += ${br}u) {
      let key = base + d / ${D}u;
      var kt = vec4<${T}>();
      var vt = vec4<${T}>();
      if (key < P.Skv) {
        let i = kb + key * ${D}u + d % ${D}u;
        kt = k[i];
        vt = v[i];
      }
      keys[d] = kt;
      values[d] = vt;
    }
    workgroupBarrier();
    if (live) {
      for (var c = 0u; c < ${bc}u; c += 4u) {
        let visible = vec4<u32>(base + c) + vec4<u32>(0, 1, 2, 3) < vec4<u32>(rowEnd);
        if (!any(visible)) { break; }
        var scores = vec4<f32>();
        for (var d = 0u; d < ${D}u; d++) {
          let b = c * ${D}u + d;
          scores += vec4<f32>(${dots});
        }
        ${half ? 'scores *= P.scaleLog2;' : ''}
        scores = select(vec4<f32>(EMPTY), scores, visible);
        let next = max(max(scores.x, scores.y), max(scores.z, scores.w));
        if (next > peak) {
          let decay = select(exp2(peak - next), 0.0, peak == EMPTY);
          for (var d = 0u; d < ${D}u; d++) { acc[d] *= decay; }
          mass *= decay;
          peak = next;
        }
        let p = select(vec4<f32>(), exp2(scores - vec4<f32>(peak)), visible);
        mass += dot(p, vec4<f32>(1.0));
        for (var d = 0u; d < ${D}u; d++) {
          let b = c * ${D}u + d;
          // Even a zero weight can propagate a NaN from a masked value.
          ${accumulate}
        }
      }
    }
    workgroupBarrier();
  }
  if (live) {
    let inv = select(0.0, 1.0 / mass, mass > 0.0);
    for (var d = 0u; d < ${D}u; d++) { o[qb + d] = vec4<${T}>(acc[d] * inv); }
  }
}`;
  return kernel({
    name: `ocr_cache_attn_${T}_d${headDim}_bc${bc}_cap${capacity}`,
    code, fields, workgroupSize: [br, 1, 1],
    bindings: [{ name: 'q', kind: 'read' }, { name: 'k', kind: 'read' },
      { name: 'v', kind: 'read' }, { name: 'o', kind: 'storage' }],
    dispatch: ({ S, Skv, Hq, batch = 1, hasMask }) => {
      if (Skv > capacity || hasMask) throw new RangeError('Invalid OCR cache attention parameters');
      return [ceilDiv(S, br), Hq, batch];
    },
  });
}

function transpose(weights, out, input) {
  const data = new Float32Array(input * out);
  for (let n = 0; n < out; n++) for (let k = 0; k < input; k++) data[k * out + n] = weights[n * input + k];
  return data;
}

function createContext(device, listener) {
  // The pending device.lost promise only holds this cell after close.
  return new GpuContext(device, { onLost: () => listener.release?.() });
}

async function validateGpu(device, issue) {
  device.pushErrorScope('validation');
  try {
    issue();
  } finally {
    const error = await device.popErrorScope();
    if (error) throw new Error(`OCR WebGPU validation failed: ${error.message}`, { cause: error });
  }
}

class OcrGpuExecution {
  constructor(device, precision, model, ownsDevice) {
    this.device = device;
    this.lossListener = { release: () => this.release() };
    this.ctx = createContext(device, this.lossListener);
    this.T = precision;
    this.subgroups = this.ctx.features.subgroups;
    this.subgroupMatrix = this.ctx.features.subgroupMatrix;
    this.path = `webgpu-${precision}`;
    this.m = model;
    this.ownsDevice = ownsDevice;
    this.weights = new Map();
    this.buffers = new Set();
    this.plans = new Map();
    this.position = 0;
    this.busy = false;
  }

  buffer(bytes, usage, data) {
    const buffer = this.device.createBuffer({ size: pad4(bytes), usage, mappedAtCreation: !!data });
    if (data) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buffer.unmap();
    }
    return buffer;
  }

  upload(data, type = this.T) {
    if (!this.weights.has(data)) {
      const storage = type === 'u32' ? data : hostBytes(data, type);
      const buffer = this.buffer(storage.byteLength, GPUBufferUsage.STORAGE, storage);
      this.buffers.add(buffer);
      this.weights.set(data, buffer);
    }
    return this.weights.get(data);
  }

  linearWeights(w, N, K, transposed) {
    if (!transposed) return this.upload(w);
    this.transposed ??= new Map();
    if (!this.transposed.has(w)) this.transposed.set(w, this.upload(transpose(w, N, K)));
    return this.transposed.get(w);
  }

  async setup() {
    const { m } = this, bytes = scalarBytes(this.T);
    this.dummy = this.upload(Float32Array.of(0));
    this.noPositions = this.upload(new Uint32Array(1), 'u32');
    const maxRows = Math.min(8192,
      Math.floor(this.device.limits.maxStorageBufferBindingSize / (m.width * bytes)));
    if (!maxRows) throw new RangeError('GPU storage limit is smaller than one embedding row');
    this.head = [];
    for (let i = 0; i < m.vocab; i += maxRows) {
      const n = Math.min(maxRows, m.vocab - i);
      this.head.push([n, this.upload(m.embed.subarray(i * m.width, (i + n) * m.width))]);
    }
    this.cache = m.tb.map(() => Array.from({ length: 2 }, () => {
      const b = this.buffer(m.kv * m.maxSequence * m.headDim * bytes, GPUBufferUsage.STORAGE);
      this.buffers.add(b);
      return b;
    }));
    return this;
  }

  release() {
    for (const plan of this.plans.values()) plan.close();
    this.plans.clear();
    for (const buffer of this.buffers) buffer.destroy();
    this.buffers.clear();
    this.weights.clear();
    this.transposed?.clear();
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.lossListener.release = null;
    this.release();
    this.ctx.teardown();
    if (this.ownsDevice) this.device.destroy();
  }

  assertReady() {
    this.ctx.assertLive();
    if (this.closed) throw new Error('Docling engine is closed');
  }

  assertIdle() {
    this.assertReady();
    if (this.busy) throw new Error('A Docling forward is already active');
  }

  async run(key, shape, build, input, args, nextPosition) {
    this.assertIdle();
    this.busy = true;
    if (nextPosition !== undefined) this.position = 0;
    try {
      let plan = this.plans.get(key);
      if (plan?.shape !== shape) {
        plan?.close();
        plan = new ForwardPlan(this, shape);
        this.plans.set(key, plan);
        try {
          await validateGpu(this.device, () => build(plan));
          await plan.compile();
        } catch (error) {
          this.plans.delete(key);
          plan.close();
          throw error;
        }
      }
      const output = await plan.run(input, args);
      if (nextPosition !== undefined) this.position = nextPosition;
      return output;
    } catch (error) {
      this.ctx.assertLive();
      throw error;
    } finally {
      this.busy = false;
    }
  }

  async encodeImages(pixels) {
    const tiles = doclingTiles(pixels, this.m);
    return this.run('vision', tiles, (p) => this.visionPlan(p, tiles), pixels);
  }

  async prefill(ids, image) {
    return this.text(ids, image, 0);
  }

  async prefillWithImages(ids, pixels) {
    this.assertIdle();
    const { m } = this, B = doclingTiles(pixels, m);
    const rows = B * (m.grid / m.scale) ** 2;
    const source = doclingSourceRows(ids, rows, m);
    const input = this.sourceEmbeddings(source);
    return this.run('image-prefill', `${B}/${source.length}`, (p) => {
      p.withPrefix('vision-', () => this.visionPlan(p, B, false));
      p.slot('image-sources', source.length, 4);
      p.add(imageRowsKernel(this.T), { count: input.length, S: source.length, H: 1, D: m.width },
        { x: 'vision-image', y: 'input', sourceRows: 'image-sources' });
      this.textPlan(p, source.length);
    }, input, {
      pos: 0,
      uploads: [['vision-input', hostBytes(pixels, this.T)], ['image-sources', source]],
    }, source.length);
  }

  async step(id) {
    this.assertIdle();
    if (!this.position) throw new Error('Call prefill before decode');
    return this.text([id], null, this.position);
  }

  sourceEmbeddings(src, image) {
    const { m } = this;
    const input = new Float32Array(src.length * m.width);
    for (let row = 0; row < src.length; row++) {
      const id = src[row], data = id < 0 ? image : m.embed, from = (id < 0 ? -1 - id : id) * m.width;
      if (data) input.set(data.subarray(from, from + m.width), row * m.width);
    }
    return input;
  }

  async text(ids, image, pos) {
    this.assertIdle();
    const src = doclingSources(ids, image, this.m, pos);
    return this.run(pos ? 'decode' : 'prefill', src.length,
      (p) => this.textPlan(p, src.length), this.sourceEmbeddings(src, image), { pos }, pos + src.length);
  }

  visionPlan(p, B, readback = true) {
    const { m, T } = this, { vw, vf, vh, grid, size, patch, scale, width } = m;
    const S = grid * grid, M = B * S, D = vw / vh;
    p.allocate({
      input: B * 3 * size * size,
      x: M * vw, x2: M * vw, norm: M * vw,
      qkv: M * 3 * vw, q: M * vw, k: M * vw, v: M * vw, o: M * vw, merged: M * vw,
      act: M * vf, shuffled: M * vw, image: M / (scale * scale) * width,
    });
    const tile = pickPatchEmbedTile({ B, H: size, W: size, E: vw, patch });
    p.add(patchEmbedKernel({ precision: T, tile, subgroupMatrix: false }),
      patchEmbedParams({ B, C: 3, H: size, W: size, E: vw, patch, hasPos: true }),
      { x: 'input', w: this.upload(m.patchW), bias: this.upload(m.patchB), posEmbed: this.upload(m.pos), out: 'x' });
    const rope = { ...fusedQkvRopeParams({ B, S, Hq: vh, headDim: D, maxSeq: S }), rotDim: 0 };
    const fa = flashAttnKernel({ headDim: D, precision: T, mask: false,
      maxWorkgroupStorage: this.device.limits.maxComputeWorkgroupStorageSize });
    for (const l of m.vb) {
      p.norm('x', 'norm', M, vw, l.n1.g, l.n1.b, m.visionEps);
      p.mm('norm', l.qkv, 'qkv', M, 3 * vw, vw, { bias: l.qkvBias });
      p.add(fusedQkvRopeKernel({ precision: T }), rope,
        { qkv: 'qkv', pos: this.noPositions, q: 'q', kCache: 'k', vCache: 'v' });
      p.add(fa, flashAttnParams({ S, Hq: vh, headDim: D, batch: B }), { q: 'q', k: 'k', v: 'v', o: 'o' });
      p.add(mergeKernel(T), { count: M * vw, S, H: vh, D }, { x: 'o', y: 'merged' });
      p.mm('merged', l.out, 'x2', M, vw, vw, { bias: l.outBias, resid: 'x' });
      p.norm('x2', 'norm', M, vw, l.n2.g, l.n2.b, m.visionEps);
      p.mm('norm', l.up, 'act', M, vf, vw, { bias: l.upBias, gelu: true });
      p.mm('act', l.down, 'x', M, vw, vf, { bias: l.downBias, resid: 'x2' });
    }
    p.norm('x', 'norm', M, vw, m.post.g, m.post.b, m.visionEps);
    p.add(shuffleKernel(T), { count: M * vw, S: grid, H: scale, D: vw }, { x: 'norm', y: 'shuffled' });
    p.mm('shuffled', m.connector, 'image', M / (scale * scale), width, vw * scale * scale);
    if (readback) p.outputs(['image']);
  }

  textPlan(p, S) {
    const { T, m } = this, { width, ff, h, kv, headDim: D, maxSequence, theta, eps } = m;
    const packed = (h + 2 * kv) * D;
    const slots = {
      input: S * width, tmp: S * width, delta: S * width, x2: S * width, norm: S * width,
      qkv: S * packed, q: S * width, o: S * width, merged: S * width, gu: S * 2 * ff,
      act: S * ff, row: width, final: width,
    };
    this.head.forEach(([n], i) => { slots[`logits${i}`] = n; });
    p.allocate(slots);
    const positions = p.slot('positions', S, 4);
    p.positions = { buffer: positions, count: S };
    const rope = fusedQkvRopeKernel({ precision: T });
    const fa = cacheAttention({ headDim: D, precision: T, capacity: maxSequence,
      maxWorkgroupStorage: this.device.limits.maxComputeWorkgroupStorageSize });
    const ropeParams = ({ pos }) => fusedQkvRopeParams({ S, Hq: h, Hkv: kv, headDim: D,
      maxSeq: maxSequence, posOffset: pos, theta });
    const attnParams = ({ pos }) => flashAttnParams({ S, Skv: pos + S, Hq: h, Hkv: kv, headDim: D, causal: true });
    const add = sumKernel(T);
    const cfg = { count: S * width, S, H: h, D };
    const gu = transformKernel('swiglu', T, `
      let j = 2u * P.D * (i / P.D) + i % P.D;
      let gate = f32(x[j]);
      y[i] = ${T}(gate / (1.0 + exp(-gate)) * f32(x[j + P.D]));`);
    let x = 'input';
    m.tb.forEach((l, i) => {
      const [kCache, vCache] = this.cache[i];
      p.norm(x, 'norm', S, width, l.n1, null, eps);
      p.mm('norm', l.qkv, 'qkv', S, packed, width);
      p.add(rope, ropeParams, { qkv: 'qkv', pos: positions, q: 'q', kCache, vCache });
      p.add(fa, attnParams, { q: 'q', k: kCache, v: vCache, o: 'o' });
      p.add(mergeKernel(T), cfg, { x: 'o', y: 'merged' });
      p.mm('merged', l.out, 'delta', S, width, width);
      p.add(add, cfg, { x: 'delta', other: x, y: 'x2' });
      p.norm('x2', 'norm', S, width, l.n2, null, eps);
      p.mm('norm', l.gu, 'gu', S, 2 * ff, width);
      p.add(gu, { count: S * ff, S, H: h, D: ff }, { x: 'gu', y: 'act' });
      p.mm('act', l.down, 'delta', S, width, ff);
      p.add(add, cfg, { x: 'delta', other: 'x2', y: 'tmp' });
      x = 'tmp';
    });
    const take = transformKernel('last', T, 'y[i] = x[(P.S - 1u) * P.D + i];');
    p.add(take, { count: width, S, H: 1, D: width }, { x, y: 'row' });
    p.norm('row', 'final', 1, width, m.final, null, eps);
    const output = this.head.map(([n, weights], i) => {
      const name = `logits${i}`;
      p.mv('final', weights, name, n, width);
      return name;
    });
    p.outputs(output);
  }
}

class ForwardPlan {
  constructor(engine, shape) {
    this.engine = engine;
    this.shape = shape;
    this.steps = [];
    this.scratch = new Map();
    this.uniforms = [];
    this.groups = new BindGroupCache();
    this.bytes = scalarBytes(engine.T);
    this.prefix = '';
  }

  withPrefix(prefix, build) {
    this.prefix = prefix;
    try { build(); }
    finally { this.prefix = ''; }
  }

  allocate(slots) {
    for (const [name, elements] of Object.entries(slots)) this.slot(name, elements);
  }

  slot(name, elements, bytes = this.bytes) {
    name = this.prefix + name;
    // Separate storage allocations allow a dispatch to bind intermediate inputs
    // and outputs with different storage usages.
    const arena = new ScratchArena(this.engine.device, { initialBytes: elements * bytes, label: `docling-${name}` });
    const slice = arena.alloc(elements * bytes);
    this.scratch.set(name, { ...slice, arena, elements });
    return slice.buffer;
  }

  add(spec, params, bindings) {
    if (this.prefix) bindings = Object.fromEntries(Object.entries(bindings).map(([name, value]) =>
      [name, typeof value === 'string' ? this.prefix + value : value]));
    this.steps.push({ spec, params, bindings });
  }

  norm(x, y, rows, D, gamma, beta, eps) {
    const { engine: e } = this;
    const spec = fusedResidualNormKernel({
      precision: e.T, norm: beta ? 'layernorm' : 'rmsnorm', residual: false,
      vectorized: D % 4 === 0, subgroups: e.subgroups, maxD: Math.ceil(D / 4) * 4,
    });
    this.add(spec, fusedResidualNormParams({ rows, D, eps }), {
      x, y, gamma: e.upload(gamma), ...(beta && { beta: e.upload(beta) }),
    });
  }

  mv(x, w, y, N, K, bias) {
    const { engine: e } = this;
    this.add(gemvKernel({ format: e.T, subgroups: e.subgroups }),
      gemvParams({ N, K, format: e.T, hasBias: !!bias }),
      { x, y, w, bias: bias ?? e.dummy });
  }

  mm(a, w, c, M, N, K, { bias, resid, gelu, relu } = {}) {
    const { engine: e } = this;
    const biasBuffer = bias ? e.upload(bias) : null;
    if (M === 1 && K % 4 === 0 && !resid && !gelu && !relu) {
      this.mv(a, e.linearWeights(w, N, K, false), c, N, K, biasBuffer);
      return;
    }
    const epilogue = resid ? 'BIAS_RESIDUAL_ADD' : gelu ? 'BIAS_GELU' : relu ? 'BIAS_RELU' : bias ? 'BIAS' : 'NONE';
    const options = { M, N, K, aligned: gemmAligned({ M, N, K }) };
    const tile = pickGemmTile(M, N);
    let spec = gemmKernel({
      precision: e.T, epilogue, tile, aligned: options.aligned, subgroupMatrix: e.subgroupMatrix && tile === 'large',
    });
    if (gelu && gelu !== 'exact') {
      spec = {
        ...spec, name: spec.name + '_tanh',
        code: spec.code.replace('fn tf_gelu(', 'fn tf_gelu_exact(').replace('@compute',
          'fn tf_gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x))); }\n@compute'),
      };
    }
    this.add(spec, gemmParams(options), { a, b: e.linearWeights(w, N, K, true), c, bias: biasBuffer, resid });
  }

  outputs(names) {
    this.reads = [];
    let start = 0;
    for (const name of names) {
      const slot = this.scratch.get(name);
      this.reads.push({ slot, start });
      start += slot.size;
    }
    this.readback = this.engine.buffer(start, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  }

  async compile() {
    const { device, ctx } = this.engine;
    for (const [index, step] of this.steps.entries()) {
      ctx.assertLive();
      const { spec, params, bindings } = step;
      step.pipe = await ctx.pipelines.get(spec);
      ctx.assertLive();
      const dynamic = typeof params === 'function', initial = dynamic ? params({ pos: 0 }) : params;
      const packed = spec.pack(initial);
      await validateGpu(device, () => {
        step.uniform = this.engine.buffer(packed.byteLength, GPUBufferUsage.UNIFORM |
          (dynamic ? GPUBufferUsage.COPY_DST : 0), new Uint8Array(packed));
        this.uniforms.push(step.uniform);
        step.group = this.groups.get(this.shape, index, 0, () => {
          const entries = spec.bindings.map(({ name }, binding) => {
            const value = binding === 0 ? step.uniform : bindings[name];
            const resource = typeof value === 'string' ? this.scratch.get(value) : { buffer: value };
            return { binding, resource: { buffer: resource.buffer } };
          });
          return device.createBindGroup({ layout: step.pipe.getBindGroupLayout(0), entries });
        });
      });
      step.grid = spec.dispatch(initial);
    }
  }

  upload(name, data) {
    if (data.byteLength % 4) {
      const bytes = new Uint8Array(pad4(data.byteLength));
      bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      data = bytes;
    }
    this.engine.device.queue.writeBuffer(this.scratch.get(name).buffer, 0, data);
  }

  submit(input, args) {
    const { engine: e } = this, { device, ctx } = e;
    const batch = ctx.batch({ label: 'docling-forward' });
    try {
      this.upload('input', hostBytes(input, e.T));
      for (const [name, data] of args?.uploads ?? []) this.upload(name, data);
      if (this.positions) {
        const { buffer, count } = this.positions;
        device.queue.writeBuffer(buffer, 0, Uint32Array.from({ length: count }, (_, i) => args.pos + i));
      }
      if (this.context) device.queue.writeBuffer(this.context, 0, hostBytes(args.context, e.T));
      for (const { spec, params, uniform, pipe, group, grid } of this.steps) {
        if (typeof params === 'function') device.queue.writeBuffer(uniform, 0, spec.pack(params(args)));
        batch.dispatch(pipe, group, grid);
      }
      for (const { slot, start } of this.reads) batch.copy(slot.buffer, 0, this.readback, start, slot.size);
      batch.submit();
    } finally {
      batch.discard();
    }
  }

  async run(input, args) {
    const { engine: e } = this, { device, ctx } = e;
    await validateGpu(device, () => this.submit(input, args));
    await this.readback.mapAsync(GPUMapMode.READ);
    try {
      ctx.assertLive();
      const raw = this.readback.getMappedRange();
      const result = new Float32Array(this.reads.reduce((n, { slot }) => n + slot.elements, 0));
      let at = 0;
      for (const { slot, start } of this.reads) {
        result.set(fromHost(raw.slice(start, start + slot.size), slot.elements, e.T), at);
        at += slot.elements;
      }
      return result;
    } finally {
      this.readback.unmap();
    }
  }

  close() {
    this.groups.clear();
    for (const { arena } of this.scratch.values()) arena.destroy();
    this.scratch.clear();
    for (const buffer of this.uniforms.splice(0)) buffer.destroy();
    this.readback?.destroy();
  }
}

export async function createOcrGpuExecution({ adapter, device, precision } = {}, model) {
  const ownsDevice = !device;
  if (!device) {
    adapter ??= await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    ({ device } = await requestCoreDevice(adapter, { f16: precision !== 'f32', subgroupMatrix: precision !== 'f16' }));
  }
  const type = precision ?? (device.features.has('shader-f16') ? 'f16' : 'f32');
  if (type !== 'f32' && (type !== 'f16' || !device.features.has('shader-f16'))) {
    if (ownsDevice) device.destroy();
    throw new Error(`WebGPU precision ${type} unavailable`);
  }
  return new OcrGpuExecution(device, type, model, ownsDevice);
}

export async function createDoclingGpu(config, tensors, { maxSequence, ...options } = {}) {
  const model = readDocling(config, tensors, maxSequence);
  const engine = await createOcrGpuExecution(options, model);
  try {
    return await engine.setup();
  } catch (error) {
    engine.close();
    throw error;
  }
}

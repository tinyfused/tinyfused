// SPDX-License-Identifier: MIT
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { ACTIVATIONS, ceilDiv, foldGrid, fromF16Array, header, kernel, toF16Array, uniformBlock } from './webgpu_core/common.mjs';
import { GpuContext, ScratchArena } from './webgpu_core/runtime.mjs';
import { gemmAligned, gemmKernel, gemmParams, pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { fusedResidualNormKernel, fusedResidualNormParams } from './webgpu_core/wgsl/fusion.mjs';
import { FA_SENTINEL, HEAD_DIMS, pickBc } from './webgpu_core/wgsl/flash_attn.mjs';
import { lastUses } from './v02_text_guardrails_ref.js';

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
const align4 = (n) => Math.max(4, ceilDiv(n, 4) * 4);
export class TextGpuLimitError extends RangeError {}
const fieldsOf = (p) => Object.entries(p).map(([field, value]) => [field, value]);
const SAFE_TANH = `
fn tf_text_tanh(x: f32) -> f32 {
  // Avoid overflow in backends that lower tanh to an exponential.
  if (x > 10.0) { return 1.0; }
  if (x < -10.0) { return -1.0; }
  return tanh(x);
}
`;
const act = (code, x) => [
  `tf_gelu(${x})`,
  `0.5 * ${x} * (1.0 + tf_text_tanh(0.7978845608 * ${x} * (1.0 + 0.044715 * ${x} * ${x})))`,
  `tf_silu(${x})`, `tf_text_tanh(${x})`,
][code ?? 0];

function shader(name, T, fields, inputs, body, dispatch, width = 64) {
  const sources = [...inputs, ['out', T]];
  const bindings = sources.map(([label], i) => ({ name: label, kind: i === inputs.length ? 'storage' : 'read' }));
  const decl = sources.map(([label, type], i) => {
    const access = i === inputs.length ? 'read_write' : 'read';
    return `@group(0) @binding(${i + 1}) var<storage, ${access}> ${label}: array<${type}>;`;
  });
  return kernel({
    name: `text_${name}_${T}`,
    code: [header({ precision: sources.some(([, type]) => type === 'f16') ? 'f16' : 'f32' }),
      uniformBlock(fieldsOf(fields)), ...decl, body].join('\n'),
    fields: fieldsOf(fields), bindings, dispatch, workgroupSize: [width, 1, 1],
  });
}

function pointwise(node, T, storageType) {
  const { kind, cols, params: p } = node;
  const inputs = node.args.map((x, i) => [`x${i}`, storageType(x)]);
  const fields = { D: 'u32', count: 'u32' }, params = { D: cols, count: node.size };
  const uf = (key, value, type = 'u32') => { fields[key] = type; params[key] = value; };
  let expression;
  let init = 'let r = i / P.D; let d = i % P.D;\n';
  switch (kind) {
    case 'embed': {
      let n = 2;
      if (p.hasPos) {
        uf('maxPos', p.maxPos); uf('offset', p.posOffset);
        init += `let pos = f32(x${n + 1}[min(P.maxPos - 1u, x${n}[r] + P.offset) * P.D + d]);\n`;
        n += 2;
      }
      if (p.hasType) {
        init += `let typ = f32(x${n + 1}[x${n}[r] * P.D + d]);\n`;
        n += 2;
      }
      if (!p.drop) uf('scale', p.scale, 'f32');
      expression = `f32(x1[x0[r] * P.D + d]) * ${p.drop ? `f32(x${n}[r])` : 'P.scale'}`
        + (p.hasPos ? ' + pos' : '') + (p.hasType ? ' + typ' : '');
      break;
    }
    case 'cast': expression = 'x0[i]'; break;
    case 'add': uf('scale', p.scale, 'f32'); expression = '(f32(x0[i]) + f32(x1[i])) * P.scale'; break;
    case 'activate': init += 'let v = f32(x0[i]);'; expression = act(p.code, 'v'); break;
    case 'gate':
      init += 'let base = 2u * r * P.D + d; let v = f32(x0[base + P.D]);';
      expression = `f32(x0[base]) * (${act(p.code, 'v')})`;
      break;
    case 'ple':
      uf('layers', p.layers); uf('layer', p.layer);
      init += 'let v = f32(x0[i]);';
      expression = `(${act(p.code, 'v')}) * f32(x1[(r * P.layers + P.layer) * P.D + d])`;
      break;
    case 'pool':
      init += `let start = x1[r]; let end = ${p.mode === 1 ? 'x1[r + 1u]' : 'start + 1u'};
        var sum = 0.0; for (var j = start; j < end; j++) { sum += f32(x0[j * P.D + d]); }`;
      expression = 'sum / f32(end - start)';
      break;
    case 'l2':
      init += `var sq = 0.0; for (var j = 0u; j < P.D; j++) { let v = f32(x0[r * P.D + j]); sq = fma(v, v, sq); }`;
      expression = 'f32(x0[i]) / max(sqrt(sq), 1e-12)';
      break;
    default: throw new Error(`Unknown pointwise text operator ${kind}`);
  }
  const code = `${ACTIVATIONS}
${SAFE_TANH}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let i = (g.y * 65535u + g.x) * 64u + lane;
  if (i >= P.count) { return; }
  ${init}
  out[i] = ${T}(${expression});
}`;
  return { spec: shader(kind, T, fields, inputs, code, ({ count }) => foldGrid(ceilDiv(count, 64))), params };
}

function qkvShader(node, T) {
  const p = node.params;
  const fields = { M: 'u32', H: 'u32', kv: 'u32', dh: 'u32', eps: 'f32' };
  const inputs = [['qkv', T]];
  if (p.rotate) inputs.push(['positions', 'u32'], ['rope', 'f32']);
  if (p.qk) inputs.push(['qw', T], ['kw', T]);
  const addOne = p.addOne ? ' + 1.0' : '';
  const gain = p.qk ? `
  if (h < P.H) { return f32(qw[wAt])${addOne}; }
  if (h < P.H + P.kv) { return f32(kw[wAt])${addOne}; }` : '';
  const code = `
var<workgroup> squares: array<f32, 64>;
fn gain(h: u32, d: u32) -> f32 {
  let wAt = ${p.qkShared ? 'd' : 'select(h - P.H, h, h < P.H) * P.dh + d'};
  ${gain}
  return 1.0;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let heads = P.H + 2u * P.kv;
  let row = (g.y * 65535u + g.x) / heads;
  let h = (g.y * 65535u + g.x) % heads;
  if (row >= P.M) { return; }
  let base = (row * heads + h) * P.dh;
  let isV = h >= P.H + P.kv;
  var inv = 1.0;
  if (select(${p.qk}, ${p.vNorm}, isV)) {
    var sq = 0.0;
    for (var d = lane; d < P.dh; d += 64u) {
      let v = f32(qkv[base + d]); sq = fma(v, v, sq);
    }
    squares[lane] = sq;
    workgroupBarrier();
    for (var span = 32u; span > 0u; span >>= 1u) {
      if (lane < span) { squares[lane] += squares[lane + span]; }
      workgroupBarrier();
    }
    inv = inverseSqrt(squares[0] / f32(P.dh) + P.eps);
  }
  let halfD = P.dh / 2u;
  for (var d = lane; d < P.dh; d += 64u) {
    let v = f32(qkv[base + d]) * inv * gain(h, d);
    ${p.rotate ? `if (!isV && d < 2u * halfD) {
      let pair = d % halfD;
      let other = select(pair, pair + halfD, d < halfD);
      let theta = f32(positions[row]) * f32(rope[pair]);
      let w = f32(qkv[base + other]) * inv * gain(h, other);
      out[base + d] = ${T}(v * cos(theta) + select(w, -w, d < halfD) * sin(theta));
      continue;
    }` : ''}
    out[base + d] = ${T}(v);
  }
}`;
  return {
    spec: shader('qkv', T, fields, inputs, code, ({ M, H, kv }) => foldGrid(M * (H + 2 * kv))),
    params: { ...p, M: node.rows },
  };
}

/** Packed FlashAttention-2. The worklist maps each query tile to a cu_seqlens
 *  row, so K/V staging and online softmax never visit another sequence. */
function attentionShader(node, T, storage, tiles) {
  const p = node.params, D = p.dh, BR = 32;
  const BC = HEAD_DIMS.includes(D) ? Math.min(32, pickBc(D, T, storage, false))
    : Math.max(1, Math.min(32, Math.floor(storage / (2 * D * (T === 'f16' ? 2 : 4)))));
  const rel = p.relative;
  const inputs = [['qkv', T], ['cu', 'u32']];
  if (rel) inputs.push(['relQk', T], ['relLut', 'u32']);
  if (p.mpnet) inputs.push(['relBias', 'f32'], ['relLut', 'u32']);
  if (p.positioned) inputs.push(['positions', 'u32']);
  inputs.push(['tiles', 'u32']);
  const fields = { H: 'u32', kv: 'u32', scale: 'f32', softcap: 'f32', window: 'u32', relCenter: 'u32', tiles: 'u32' };
  const code = `${SAFE_TANH}
var<workgroup> K: array<${T}, ${BC * D}>;
var<workgroup> V: array<${T}, ${BC * D}>;
@compute @workgroup_size(${BR})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let tile = g.z * 65535u + g.x;
  if (tile >= P.tiles) { return; }
  let b = tiles[2u * tile]; let start = cu[b]; let end = cu[b + 1u];
  let h = g.y; let qFirst = tiles[2u * tile + 1u];
  let row = qFirst + lane;
  let QD = P.H * ${D}u; let KD = P.kv * ${D}u; let stride = QD + 2u * KD;
  let qHead = h * ${D}u; let kHead = (h / (P.H / P.kv)) * ${D}u;
  var q: array<${T}, ${D}>;
  var acc: array<f32, ${D}>;
  for (var d = 0u; d < ${D}u; d++) { q[d] = qkv[min(row, end - 1u) * stride + qHead + d]; }
  var m = ${FA_SENTINEL.toExponential()}; var l = 0.0;
  let first = select(start, u32(max(i32(start), i32(qFirst) - i32(P.window))), P.window != 0u);
  let stop = select(end, min(end, qFirst + ${BR}u + P.window), P.window != 0u);
  for (var j0 = first; j0 < stop; j0 += ${BC}u) {
    for (var k = lane; k < ${BC * D}u; k += ${BR}u) {
      let key = j0 + k / ${D}u; let d = k % ${D}u;
      if (key < stop) {
        let at = key * stride + QD + kHead + d;
        K[k] = qkv[at]; V[k] = qkv[at + KD];
      }
    }
    workgroupBarrier();
    if (row < end) {
      for (var j = 0u; j < ${BC}u && j0 + j < stop; j++) {
        let key = j0 + j;
        let distance = ${p.positioned ? 'i32(positions[row]) - i32(positions[key])' : 'i32(row) - i32(key)'};
        if (P.window != 0u && abs(distance) > i32(P.window)) { continue; }
        ${rel ? 'let rel = relLut[u32(i32(P.relCenter) + distance)]; let relBase = rel * 2u * QD + qHead;' : ''}
        var s = 0.0;
        for (var d = 0u; d < ${D}u; d++) {
          let qv = f32(q[d]); let kv = f32(K[j * ${D}u + d]);
          s = fma(qv, kv, s);
          ${rel ? 's += qv * f32(relQk[relBase + QD + d]) + kv * f32(relQk[relBase + d]);' : ''}
        }
        s *= P.scale;
        if (P.softcap > 0.0) { s = P.softcap * tf_text_tanh(s / P.softcap); }
        ${p.mpnet ? 's += relBias[relLut[u32(128 - clamp(distance, -128, 128))] * P.H + h];' : ''}
        let n = max(m, s);
        let alpha = exp(m - n); let w = exp(s - n);
        for (var d = 0u; d < ${D}u; d++) { acc[d] = fma(alpha, acc[d], w * f32(V[j * ${D}u + d])); }
        l = fma(alpha, l, w); m = n;
      }
    }
    workgroupBarrier();
  }
  if (row < end) {
    for (var d = 0u; d < ${D}u; d++) { out[row * QD + qHead + d] = ${T}(acc[d] / l); }
  }
}`;
  return {
    spec: shader(`varlen_d${D}`, T, fields, inputs, code, ({ tiles, H }) => [Math.min(tiles, 65535), H, ceilDiv(tiles, 65535)], BR),
    params: { ...p, tiles },
  };
}

function tileWorklist(cu) {
  const tiles = [];
  for (let b = 0; b + 1 < cu.length; b++) {
    for (let first = cu[b]; first < cu[b + 1]; first += 32) tiles.push(b, first);
  }
  return Uint32Array.from(tiles);
}

function transpose(data, N, K) {
  const out = new Float32Array(data.length);
  for (let j = 0; j < N; j++) for (let k = 0; k < K; k++) out[k * N + j] = data[j * K + k];
  return out;
}

// Allocate reusable, nonoverlapping views using the last consumer of each intermediate.
function scratchLayout(plan, bytes, aliases) {
  const slots = [], assignments = new Map();
  const usedUntil = lastUses(plan, aliases);
  function alloc(size, at, until) {
    let slot = slots.find((s) => s.until < at && s.size >= size);
    if (!slot) {
      slot = { size, until };
      slots.push(slot);
    }
    slot.until = until;
    return slot;
  }
  for (const [i, node] of plan.nodes.entries()) {
    if (aliases(node)) {
      assignments.set(node, assignments.get(node.args[0]));
      continue;
    }
    assignments.set(node, alloc(bytes(node), i, usedUntil.get(node) ?? i));
  }
  return { slots, assignments };
}

const lossByDevice = new WeakMap();

function subscribeToLoss(device, cleanup) {
  let state = lossByDevice.get(device);
  if (!state) {
    state = { listeners: new Set(), info: null };
    lossByDevice.set(device, state);
    device.lost.then((info) => {
      state.info = info ?? { reason: 'unknown' };
      for (const listener of state.listeners) listener(state.info);
      state.listeners.clear();
    });
  }
  if (state.info) cleanup(state.info);
  else state.listeners.add(cleanup);
  return () => state.listeners.delete(cleanup);
}

export function createTextGpu(device, { precision, subgroupMatrix = true, ownDevice = false } = {}) {
  const f16 = device.features.has('shader-f16');
  const T = precision ?? (f16 ? 'f16' : 'f32');
  if (T !== 'f32' && (T !== 'f16' || !f16)) throw new Error(`Unavailable WebGPU precision ${T}`);
  // Use the shared command machinery with loss managed by the device subscription below.
  const ctx = new GpuContext(new Proxy(device, {
    get(target, key) {
      if (key === 'lost') return undefined;
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  }), { alignment: device.limits.minStorageBufferOffsetAlignment });
  const unit = T === 'f16' ? 2 : 4;
  const bindingLimit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  const alignment = Math.max(device.limits.minUniformBufferOffsetAlignment, device.limits.minStorageBufferOffsetAlignment);
  let uniforms = new ScratchArena(device, { alignment, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  let inputs = new ScratchArena(device, { alignment, usage: STORAGE(), label: 'tf-text-inputs' });
  const weightBuffers = new Map();
  let readback, readbackSize = 0, busy = false, disposed = false, stats;
  let shapeKey = '', generations = '';

  function release() {
    for (const slice of weightBuffers.values()) slice.buffer.destroy();
    weightBuffers.clear();
    uniforms.destroy();
    inputs.destroy();
    readback?.destroy();
    readback = undefined;
    readbackSize = 0;
  }
  const unsubscribe = subscribeToLoss(device, (info) => {
    ctx.lost = info;
    ctx.teardown();
    release();
  });

  const storageType = (item) => item.integer ? 'u32' : item.fullPrecision ? 'f32' : T;
  const bytes = (item) => align4(item.size * (storageType(item) === 'f16' ? 2 : 4));
  const aliases = (node) => node.kind === 'reshape' || (T === 'f32' && node.kind === 'cast');

  function upload(slice, data, type) {
    if (type === 'u32') data = new Uint32Array(data);
    else if (type === 'f16') {
      const converted = new Uint16Array(ceilDiv(data.length, 2) * 2);
      converted.set(toF16Array(data));
      data = converted;
    }
    device.queue.writeBuffer(slice.buffer, slice.offset, data);
    return slice;
  }

  function weight(input, transform = '', conversion = (x) => x) {
    const type = storageType(input);
    const key = `${input.name}:${input.size}:${type}:${transform}`;
    let slice = weightBuffers.get(key);
    if (!slice) {
      const size = bytes(input);
      const buffer = device.createBuffer({ size, usage: STORAGE(), label: input.name });
      slice = { buffer, offset: 0, size };
      try {
        upload(slice, conversion(input.data), type);
      } catch (error) {
        buffer.destroy();
        throw error;
      }
      weightBuffers.set(key, slice);
    }
    return slice;
  }

  function backingBytes(arena, sizes) {
    const needed = sizes.reduce((n, size) => n + ceilDiv(size, arena.alignment) * arena.alignment, 0);
    if (needed > device.limits.maxBufferSize) {
      throw new TextGpuLimitError(`Text encoder ${arena.label} backing buffer exceeds device limits`);
    }
    return needed;
  }

  function reserve(arena, size) {
    if (size <= arena.capacity) return arena;
    const next = new ScratchArena(device, {
      alignment: arena.alignment, label: arena.label, usage: arena.usage, initialBytes: size,
    });
    arena.destroy();
    ctx.bindGroups.clear();
    return next;
  }

  async function forward(plan) {
    if (disposed || busy) throw new Error(disposed ? 'Text encoder is disposed' : 'A text forward is already running');
    ctx.assertLive();
    const worklist = tileWorklist(plan.batch.cu);
    const check = (item) => {
      if (bytes(item) > bindingLimit) {
        throw new TextGpuLimitError(`Text encoder storage binding exceeds device limits: ${item.name ?? item.kind ?? 'input'}`);
      }
    };
    check({ size: worklist.length, integer: true, name: 'worklist' });
    for (const node of plan.nodes) {
      check(node);
      for (const arg of node.args) check(arg);
    }
    busy = true;
    let batch;
    try {
      const key = `${plan.batch.ids.length}:${plan.batch.cu.length}:${worklist.length}:${plan.nodes.length}:${!!plan.batch.positions}`;
      const { slots, assignments } = scratchLayout(plan, bytes, aliases);
      const dynamic = new Map();
      const commands = [];
      let work;
      const value = (arg) => {
        if (assignments.has(arg)) return () => assignments.get(arg).slice;
        if (arg.name) return () => weight(arg);
        if (!dynamic.has(arg)) dynamic.set(arg, null);
        return () => dynamic.get(arg);
      };
      const record = (spec, params, bindings) => commands.push({ spec, params, bindings, packed: spec.pack(params) });

      for (const node of plan.nodes) {
        if (aliases(node)) continue;
        const dst = value(node), p = node.params, type = storageType(node);
        if (node.kind === 'linear') {
          const [x, w, bias] = node.args;
          const params = gemmParams({ M: node.rows, N: node.cols, K: p.K });
          const tile = pickGemmTile(node.rows, node.cols);
          const spec = gemmKernel({
            precision: type, epilogue: bias ? 'BIAS' : 'NONE', tile,
            aligned: gemmAligned(params),
            subgroupMatrix: !node.fullPrecision && tile === 'large' && subgroupMatrix && ctx.features.subgroupMatrix,
          });
          const tw = () => weight(w, `transpose:${node.cols}:${p.K}`, (data) => transpose(data, node.cols, p.K));
          record(spec, params, [value(x), tw, dst, ...(bias ? [value(bias)] : [])]);
        } else if (node.kind === 'norm') {
          const [x, gamma, ...rest] = node.args;
          const scale = p.addOne ? () => weight(gamma, 'plus1', (data) => Float32Array.from(data, (v) => v + 1)) : value(gamma);
          const spec = fusedResidualNormKernel({
            precision: type, norm: p.rms ? 'rmsnorm' : 'layernorm', beta: p.beta,
            residual: p.residual, hOut: false, vectorized: node.cols % 4 === 0,
            subgroups: ctx.features.subgroups,
          });
          const params = fusedResidualNormParams({ rows: node.rows, D: node.cols, eps: p.eps });
          record(spec, params, [value(x), dst, scale, ...rest.map(value)]);
        } else {
          const bindings = node.args.map(value);
          const { spec, params } = node.kind === 'attention'
            ? attentionShader(node, T, ctx.features.limits.maxComputeWorkgroupStorageSize, worklist.length / 2)
            : node.kind === 'qkv' ? qkvShader(node, T) : pointwise(node, type, storageType);
          if (node.kind === 'attention') bindings.push(() => work);
          record(spec, params, [...bindings, dst]);
        }
      }

      const scratchBytes = backingBytes(ctx.arena, slots.map((slot) => slot.size));
      const inputBytes = backingBytes(inputs, [worklist.byteLength, ...Array.from(dynamic.keys(), bytes)]);
      const uniformBytes = backingBytes(uniforms, commands.map(({ packed }) => packed.byteLength));
      const scratch = ctx.arena = reserve(ctx.arena, scratchBytes);
      inputs = reserve(inputs, inputBytes);
      uniforms = reserve(uniforms, uniformBytes);
      batch = ctx.batch();
      inputs.reset();
      uniforms.reset();
      for (const slot of slots) slot.slice = { ...scratch.alloc(slot.size), scratch: true };
      work = upload(inputs.alloc(worklist.byteLength), worklist, 'u32');
      for (const arg of dynamic.keys()) {
        dynamic.set(arg, upload(inputs.alloc(bytes(arg)), arg.data, storageType(arg)));
      }
      const out = assignments.get(plan.output).slice, outBytes = bytes(plan.output);
      if (readbackSize < outBytes) {
        const next = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        readback?.destroy();
        readback = next;
        readbackSize = outBytes;
      }
      for (const command of commands) {
        const uniform = uniforms.alloc(command.packed.byteLength);
        device.queue.writeBuffer(uniform.buffer, uniform.offset, command.packed);
        const bindings = command.bindings.map((get) => get());
        // Scratch ranges share one buffer and must use one access mode in Dawn.
        const code = bindings.reduce((source, resource, i) => resource.scratch
          ? source.replace(`@binding(${i + 1}) var<storage, read>`, `@binding(${i + 1}) var<storage, read_write>`)
          : source, command.spec.code);
        command.spec = { ...command.spec, code };
        command.bindings = [uniform, ...bindings];
      }

      const generation = `${scratch.generation}:${uniforms.generation}:${inputs.generation}`;
      if (shapeKey !== key || generations !== generation) {
        ctx.bindGroups.clear();
        shapeKey = key;
        generations = generation;
      }
      const pipes = await Promise.all(commands.map(({ spec }) => ctx.pipelines.get(spec)));
      ctx.assertLive();
      let slot = 0;
      for (const { spec, params, bindings } of commands) {
        const pipe = pipes[slot];
        const group = ctx.bindGroups.get(key, slot++, generation, () => bindGroup(device, 'Text encoder', {
          layout: pipe.getBindGroupLayout(0),
          entries: bindings.map(({ buffer, offset, size }, binding) => ({ binding, resource: { buffer, offset, size } })),
        }));
        batch.dispatch(pipe, group, spec.dispatch(params));
      }
      batch.copy(out.buffer, out.offset, readback, 0, outBytes);
      const submitted = gpuWork(device);
      stats = submitted.run(() => batch.submit());
      await submitted.read(readback, 0, outBytes);
      try {
        ctx.assertLive();
        const data = readback.getMappedRange(0, outBytes);
        return (storageType(plan.output) === 'f16' ? fromF16Array(new Uint16Array(data)) : new Float32Array(data).slice())
          .subarray(0, plan.output.size);
      } finally {
        readback?.unmap();
      }
    } catch (error) {
      batch?.discard();
      ctx.assertLive();
      throw error;
    } finally {
      busy = false;
    }
  }
  return {
    backend: `webgpu-${T}`, wordLimit: bindingLimit / unit, forward,
    get stats() { return stats; },
    close() {
      if (busy) throw new Error('Cannot close a running text forward');
      if (disposed) return;
      disposed = true;
      unsubscribe();
      release();
      if (ownDevice) ctx.dispose(); else ctx.teardown();
    },
  };
}

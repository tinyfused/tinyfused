// SPDX-License-Identifier: MIT
import { gpuWork } from './webgpu_core/gpu_work.mjs';
import { toF16Array } from './webgpu_core/common.mjs';
import { DeviceLostError, GpuContext, hasSubgroupMatrixF32 } from './webgpu_core/runtime.mjs';
import { gemmAligned, gemmKernel, gemmParams, pickGemmTile } from './webgpu_core/wgsl/gemm.mjs';
import { flashAttnKernel, flashAttnParams, HEAD_DIMS } from './webgpu_core/wgsl/flash_attn.mjs';

import { planOps, validateAudioLength, validatePlan } from './v02_voice_pose_face_ref.js';

function arenaShader(extraBuffers) {
  const buffers = Array.from({ length: extraBuffers }, (_, i) => `extra${i + 1}`);
  const declarations = buffers.map((name, i) => `@group(0) @binding(${i + 3}) var<storage, read_write> ${name}: array<f32>;`);
  const reads = buffers.map((name, i) => `case ${i + 1}u: { return ${name}[slot + u32(at)]; }`);
  return /* wgsl */ `
struct Params { p0: vec4<u32>, p1: vec4<u32>, p2: vec4<u32>, p3: vec4<u32>, refs: vec4<u32>, fields: vec4<u32>, slots: vec4<u32>, extra: vec4<u32> }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> arena: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
${declarations.join("\n")}

fn load_elem(source: u32, at: i32) -> f32 {
  let slot = P.refs[source];
  if ((slot & 0x80000000u) != 0u) { return weights[(slot & 0x7fffffffu) + u32(at)]; }
  ${extraBuffers ? `switch P.slots[source] { ${reads.join(' ')} default: {} }` : ''}
  return arena[slot + u32(at)];
}
fn x(i: i32) -> f32 { return load_elem(0, i); }
fn w(i: i32) -> f32 { return load_elem(1, i); }
fn b(i: i32) -> f32 { return load_elem(2, i); }
fn z(i: i32) -> f32 { return load_elem(3, i); }
fn sig(a: f32) -> f32 { return 1.0 / (1.0 + exp(-a)); }
const udp_gaussian = array<f32, 6>(0.498674597, 0.228309867, 0.021910233, 0.000440741727, 1.85838727e-6, 1.64249156e-9);
fn udp_reflect(i: i32, n: i32) -> i32 {
  let pos = (i % (2 * n) + 2 * n) % (2 * n);
  return min(pos, 2 * n - 1 - pos);
}
fn udp_log(row: i32, col: i32, h: i32, width: i32, channels: i32, ch: i32) -> f32 {
  let y = clamp(row, 0, h - 1);
  let u = clamp(col, 0, width - 1);
  var sum = 0.0;
  for (var dx = -5; dx <= 5; dx++) {
    var vertical = 0.0;
    for (var dy = -5; dy <= 5; dy++) {
      let at = udp_reflect(y + dy, h) * width + udp_reflect(u + dx, width);
      vertical = fma(udp_gaussian[abs(dy)], x(at * channels + ch), vertical);
    }
    sum = fma(udp_gaussian[abs(dx)], vertical, sum);
  }
  return log(clamp(sum, .001, 50.0));
}
fn gelu(a: f32) -> f32 {
  let y = a * 0.7071067811865475;
  let t = 1.0 / (1.0 + 0.3275911 * abs(y));
  let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
             0.284496736) * t + 0.254829592) * t;
  return (0.5 * a) * (1.0 + sign(y) * (1.0 - p * exp(-y * y)));
}
fn rope_val(base: i32, row: i32, dim: i32, rot: i32) -> f32 {
  if (dim >= rot) { return x(base + dim); }
  let half_dim = rot / 2;
  let idx = row * rot + 2 * (dim % half_dim);
  let right = dim >= half_dim;
  let paired = x(base + dim + select(half_dim, -half_dim, right)) * select(-1.0, 1.0, right);
  return fma(x(base + dim), w(idx), paired * w(idx + 1));
}
fn resize_nearest(pos: u32, length: u32, output: u32) -> i32 {
  if (pos <= 0xffffffffu / length) { return i32(pos * length / output); }
  // Long division of pos * length, with 30-bit dimensions validated by
  // the byte extents. Each partial product is less than 2 * output + length.
  var quotient = 0u; var remainder = 0u;
  for (var bit = i32(firstLeadingBit(pos)); bit >= 0; bit--) {
    let partial = 2u * remainder + ((pos >> u32(bit)) & 1u) * length;
    quotient = 2u * quotient + partial / output;
    remainder = partial % output;
  }
  return i32(quotient);
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
  let i = i32(id.x + id.y * grid.x * 128u);
  if (u32(i) >= P.fields.y) { return; }
  let m = i32(P.p0.x); let d = i32(P.p0.y); let c = i32(P.p0.z); let e = i32(P.p0.w);
  let p4 = i32(P.p1.x); let p5 = i32(P.p1.y); let p6 = i32(P.p1.z); let p7 = i32(P.p1.w);
  let p8 = i32(P.p2.x); let p9 = i32(P.p2.y); let p10 = i32(P.p2.z); let p11 = i32(P.p2.w);
  let p12 = i32(P.p3.x); let p13 = i32(P.p3.y);
  let dest = P.fields.z;
  var result = 0.0;
  switch P.fields.x {
    case 0u: {
      var sum = 0.0;
      for (var k = 0; k < m * d; k++) { sum = fma(x(k), w(k % d), sum); }
      result = sig(sum / f32(m) + b(0));
    }
    case 1u: {
      var best = 0;
      let first = x(i);
      var score = first;
      var flat = true;
      for (var j = 0; j < m * d; j++) {
        let sample = x(j * c + i);
        if ((bitcast<u32>(sample) & 0x7fffffffu) >= 0x7f800000u) {
          score = bitcast<f32>(P.fields.w);
          break;
        }
        if (sample > score) { best = j; score = sample; }
        flat = flat && sample == first;
      }
      var px = -1.0; var py = -1.0;
      if (score > 0.0) {
        let col = best % d; let row = best / d;
        px = f32(col); py = f32(row);
        if (!flat) {
          let mid = udp_log(row, col, m, d, c, i);
          let left = udp_log(row, col - 1, m, d, c, i);
          let right = udp_log(row, col + 1, m, d, c, i);
          let top = udp_log(row - 1, col, m, d, c, i);
          let bottom = udp_log(row + 1, col, m, d, c, i);
          let dx = (right - left) * 0.5; let dy = (bottom - top) * 0.5;
          let xx = right + left - 2 * mid + 1.1920929e-7;
          let yy = bottom + top - 2 * mid + 1.1920929e-7;
          let down = udp_log(row + 1, col + 1, m, d, c, i);
          let up = udp_log(row - 1, col - 1, m, d, c, i);
          let xy = ((down - right - bottom + mid) + (up - left - top + mid)) * 0.5;
          let det = xx * yy - xy * xy;
          if (det != 0.0) {
            px += (xy * dy - yy * dx) / det;
            py += (xy * dx - xx * dy) / det;
          }
        }
      }
      arena[dest + u32(i * 3)] = px;
      arena[dest + u32(i * 3 + 1)] = py;
      arena[dest + u32(i * 3 + 2)] = score;
      return;
    }
    case 2u: {
      var sum = 0.0;
      for (var k = 0; k < m; k++) { sum = fma(x(k), x(k), sum); }
      result = x(i) / max(sqrt(sum), 1e-12);
      if ((bitcast<u32>(sum) & 0x7fffffffu) > 0x7f800000u) { result = sum; }
    }
    case 3u: {
      let row = i / c; let col = i % c;
      result = b(col);
      for (var k = 0; k < d; k++) { result = fma(x(row * d + k), w(col * d + k), result); }
    }
    case 5u: { result = x(i) + w(i % m); }
    case 6u: {
      let f = x(i);
      switch m {
        case 0: { result = select(f, 0.0, f < 0); }
        case 1: { result = gelu(f); }
        case 2: { result = f * sig(f) * w(i); }
        case 3: { result = select(f, f * w(i % d), f < 0); }
        case 4: { result = tanh(f); }
        case 5: { result = sig(f); }
        default: {}
      }
    }
    case 7u: {
      let out_c = i % p5; let out_x = i / p5 % e; let out_y = i / (p5 * e) % c;
      let width = p4 / p12; let base = out_c / (p5 / p12) * width;
      result = b(out_c);
      for (var ky = 0; ky < p6; ky++) {
        var iy = out_y * p8 + ky - p10;
        if (p13 != 0) { iy = out_y + p10 - ky; if (iy % p8 != 0) { continue; } iy /= p8; }
        if (iy < 0 || iy >= m) { continue; }
        for (var kx = 0; kx < p7; kx++) {
          var ix = out_x * p9 + kx - p11;
          if (p13 != 0) { ix = out_x + p11 - kx; if (ix % p9 != 0) { continue; } ix /= p9; }
          if (ix < 0 || ix >= d) { continue; }
          let ip = (iy * d + ix) * p4 + base;
          let wp = ((out_c * p6 + ky) * p7 + kx) * width;
          for (var j = 0; j < width; j++) { result = fma(x(ip + j), w(wp + j), result); }
        }
      }
    }
    case 8u: {
      let ox = i / p4 % e; let oy = i / (e * p4); let ch = i % p4;
      if (m == c && d == e) { result = x(i); }
      else if (p5 == 2) {
        let iy = resize_nearest(u32(oy), u32(m), u32(c));
        let ix = resize_nearest(u32(ox), u32(d), u32(e));
        result = x((iy * d + ix) * p4 + ch);
      }
      else {
        let y = select(max(0, (f32(oy) + 0.5) * f32(m) / f32(c) - 0.5),
                       f32(oy) * f32(m - 1) / f32(max(c - 1, 1)), p5 == 1);
        let xx = select(max(0, (f32(ox) + 0.5) * f32(d) / f32(e) - 0.5),
                        f32(ox) * f32(d - 1) / f32(max(e - 1, 1)), p5 == 1);
        let y0 = min(i32(y), m - 1); let x0 = min(i32(xx), d - 1);
        let y1 = min(y0 + 1, m - 1); let x1 = min(x0 + 1, d - 1);
        let top = mix(x((y0 * d + x0) * p4 + ch), x((y0 * d + x1) * p4 + ch), xx - f32(x0));
        let bottom = mix(x((y1 * d + x0) * p4 + ch), x((y1 * d + x1) * p4 + ch), xx - f32(x0));
        result = mix(top, bottom, y - f32(y0));
      }
    }
    case 9u, 23u: {
      let packed = P.fields.x == 23u;
      let all_heads = c + 2 * e;
      let query = i / (c * p4); let qh = i / p4 % c; let dim = i % p4;
      let kh = qh / (c / e);
      let q_off = (query * c + qh) * p4;
      var end = select(d, query + 1, p5 != 0);
      if (!packed && p6 != 0) { end = min(end, i32(z(0))); }
      let scale = inverseSqrt(f32(p4));
      var peak = -3.4e38; var den = 0.0; var value = 0.0;
      for (var j = 0; j < end; j++) {
        let kv = (j * e + kh) * p4; var score = 0.0;
        for (var k = 0; k < p4; k++) {
          if (packed) {
            let qs = (query * all_heads + qh) * p4;
            let ks = (j * all_heads + c + kh) * p4;
            score = fma(rope_val(qs, query, k, p6), rope_val(ks, j, k, p6), score);
          } else {
            score = fma(x(q_off + k), w(kv + k), score);
          }
        }
        score *= scale;
        let next = max(peak, score);
        let previous = exp(peak - next); let current = exp(score - next);
        den = fma(previous, den, current);
        var component: f32;
        if (packed) { component = x((j * all_heads + c + e + kh) * p4 + dim); }
        else { component = b(kv + dim); }
        value = fma(previous, value, current * component);
        peak = next;
      }
      result = value / den;
    }
    case 10u: {
      let dim = i % c;
      result = rope_val(i - dim, i / (c * d), dim, e);
    }
    case 11u: {
      let token = x(i / d);
      let first = P.extra.x;
      let rows = select(u32(c), P.extra.y, P.extra.y != 0u);
      if (token >= 0.0 && token < f32(c) && token == floor(token)) {
        let id = u32(token);
        if (id < first || id - first >= rows) { return; }
        result = w(i32(id - first) * d + i % d);
      } else {
        if (first != 0u) { return; }
        result = bitcast<f32>(P.fields.w);
      }
    }
    case 12u: { result = x(i / d * c + i % d + e); }
    case 13u, 21u: {
      let token = P.fields.x == 21u;
      let start = select(i / m * m, 0, token);
      var peak = -3.4e38; var den = 0.0;
      for (var k = 0; k < m; k++) { peak = max(peak, x(start + k)); }
      for (var k = 0; k < m; k++) { den += exp(x(start + k) - peak); }
      result = exp(x(select(i, d, token)) - peak) / den;
    }
    case 14u: {
      for (var j = 0; j < m; j++) {
        var coefficient = 1.0 / f32(m);
        if (c != 0) { coefficient = w(j); }
        result = fma(x(j * d + i), coefficient, result);
      }
    }
    case 15u: { result = x(i % (m * d) * c + i / (m * d)); }
    case 16u: { result = fma(x(i), w(i % m), b(i % m)); }
    case 17u: { result = x((m - 1) * d + i); }
    case 19u: { result = x(i % c * m * d + i / c); }
    case 20u: {
      if (i < m) { result = x(i); }
      else { result = w(i - m); }
    }
    case 22u: {
      let ox = i / p4 % e; let oy = i / (e * p4);
      result = -3.4e38;
      for (var ky = 0; ky < p5; ky++) {
        let iy = oy * p7 + ky - p9;
        if (iy < 0 || iy >= m) { continue; }
        for (var kx = 0; kx < p6; kx++) {
          let ix = ox * p8 + kx - p10;
          if (ix >= 0 && ix < d) { result = max(result, x((iy * d + ix) * p4 + i % p4)); }
        }
      }
    }
    case 24u: {
      var length = u32(x(0));
      if (m == 0) {
        length = (length * u32(c) + u32(d) - 1u) / u32(d);
      } else {
        let values = array<vec4<u32>, 4>(P.p0, P.p1, P.p2, P.p3);
        for (var layer = 0u; layer < 7u; layer++) {
          let ka = layer + 2u;
          let sa = layer + 9u;
          let kernel = values[ka / 4u][ka % 4u];
          let stride = values[sa / 4u][sa % 4u];
          length = select(0u, (length - kernel) / stride + 1u, length >= kernel);
        }
      }
      result = f32(length);
    }
    case 25u: { result = select(select(0.0, -1e9, d != 0), x(i), f32(i / m) < w(0)); }
    default: {}
  }
  arena[dest + u32(i)] = result;
}

var<workgroup> moments: array<vec2<f32>, 128>;

fn norm_input(i: i32) -> f32 {
  if (P.fields.x == 4u && P.p0.w != 0u) { return x(i) + z(i); }
  return x(i);
}

@compute @workgroup_size(128)
fn reduce_norm(@builtin(workgroup_id) id: vec3<u32>,
               @builtin(num_workgroups) grid: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
  let group = id.x + id.y * grid.x;
  let time = P.fields.x == 18u;
  let channels = P.p0.y;
  let size = select(channels, P.p0.x, time);
  let rows = select(P.p0.x, channels, time);
  if (group >= rows) { return; }
  let rms = !time && P.p0.z != 0u;
  let start = select(group * channels, group, time);
  let stride = select(1u, channels, time);
  var shift = 0.0;
  if (!rms) { shift = norm_input(i32(start)); }
  var stats = vec2<f32>(0.0);
  for (var j = lane; j < size; j += 128u) {
    let val = norm_input(i32(start + j * stride)) - shift;
    stats.x += val;
    stats.y = fma(val, val, stats.y);
  }
  moments[lane] = stats;
  workgroupBarrier();
  for (var half_size = 64u; half_size != 0u; half_size >>= 1u) {
    if (lane < half_size) { moments[lane] += moments[lane + half_size]; }
    workgroupBarrier();
  }
  let mean = select(moments[0].x / f32(size), 0.0, rms);
  let eps = select(bitcast<f32>(P.p1.x), 1e-5, time);
  let variance = fma(-mean, mean, moments[0].y / f32(size));
  let rstd = inverseSqrt(variance + eps);
  for (var j = lane; j < size; j += 128u) {
    let at = start + j * stride;
    let ch = i32(select(j, group, time));
    let centered = fma(norm_input(i32(at)) - shift, rstd, -mean * rstd);
    arena[P.fields.z + at] = fma(centered, w(ch), b(ch));
  }
}
`;
}

const align = (n, to = 256) => Math.ceil(n / to) * to;

function packStep(op, count, params, sources, dest, extra) {
  const uniform = new Uint32Array(32);
  uniform.set(params);
  uniform.set(sources.map(([offset, weight]) => offset / 4 + (weight ? 0x80000000 : 0)), 16);
  uniform.set([planOps.indexOf(op), count, dest / 4, 0x7fc00000], 20);
  uniform.set(sources.map(([, , slot]) => slot), 24);
  uniform.set(extra, 28);
  return uniform;
}

function arenaRegions(inputBytes, steps, layouts, limit) {
  const ranges = [[0, inputBytes], ...steps.map((step, i) => [step[4], step[4] + layouts[i].output * 4])];
  ranges.sort((a, b) => a[0] - b[0]);
  const intervals = [];
  for (const [start, end] of ranges) {
    const last = intervals.at(-1);
    // Aliased logical ranges must stay in the same physical buffer, including
    // partial writes over an older tensor that the plan has retired.
    if (last && start < last[1]) last[1] = Math.max(last[1], end);
    else intervals.push([start, end]);
  }
  const regions = [];
  for (const [start, end] of intervals) {
    if (end - start > limit) throw new RangeError('Activation exceeds the device storage limit');
    const last = regions.at(-1);
    if (last && end - last[0] <= limit) last[1] = end;
    else regions.push([start, end]);
  }
  return regions;
}

export function operationPlan(op, sizes, params, count, outputs = count) {
  const slots = [0];
  for (const n of sizes) slots.push(align(slots.at(-1) + n * 4));
  const dest = slots.at(-1);
  const manifest = { format: 'tinyfused-v02-plan', version: 1, input_shape: [dest / 4],
    output_count: outputs, arena_bytes: align(dest + outputs * 4), total_bytes: 0,
    steps: [[op, count, params, slots.slice(0, -1).map(offset => [offset, false]), dest]] };
  return {
    manifest,
    input(values) {
      if (values.length !== sizes.length || values.some((v, i) => v.length !== sizes[i])) {
        throw new RangeError('Unexpected operation input shape');
      }
      const result = new Float32Array(dest / 4);
      values.forEach((value, i) => result.set(value, slots[i] / 4));
      return result;
    },
  };
}

const lossCallback = subscription => info => subscription.onLost?.(info);

export class GpuPlan {
  #running = false;
  #closed = false;
  #lossSubscription = {};
  #rejectPending = null;
  #buildErrors = [];

  constructor(device, precision) {
    this.device = device;
    this.ctx = new GpuContext(device, { onLost: lossCallback(this.#lossSubscription) });
    this.#lossSubscription.onLost = info => {
      this.#rejectPending?.(new DeviceLostError(info));
      this.#dispose();
    };
    this.precision = precision;
    this.owned = [];
  }

  static async create(device, manifest, weights, { precision = device.features.has('shader-f16') ? 'f16' : 'f32' } = {}) {
    if (!['f16', 'f32'].includes(precision) || precision === 'f16' && !device.features.has('shader-f16')) {
      throw new RangeError(`Unavailable WebGPU precision: ${precision}`);
    }
    const snapshot = validatePlan(manifest, weights);
    // Compilation yields between dispatches. Keep the uploaded bytes stable
    // across those awaits as well as the already validated dispatch table.
    const packed = new Uint8Array(weights);
    const plan = new GpuPlan(device, precision);
    try {
      await plan.#whileLive(plan.#buildChecked(snapshot, packed));
      plan.ctx.assertLive();
      return plan;
    } catch (error) {
      plan.destroy();
      plan.ctx.assertLive();
      throw error;
    }
  }

  async #whileLive(work) {
    try {
      return await Promise.race([work, new Promise((_, reject) => { this.#rejectPending = reject; })]);
    } finally { this.#rejectPending = null; }
  }

  #scoped(create) {
    this.ctx.assertLive();
    this.device.pushErrorScope('out-of-memory');
    this.device.pushErrorScope('validation');
    try {
      return create();
    } finally {
      this.#buildErrors.push(Promise.all([this.device.popErrorScope(), this.device.popErrorScope()]));
    }
  }

  #pipeline(spec) {
    return this.#scoped(() => this.ctx.pipelines.get(spec));
  }

  async #buildChecked(snapshot, weights) {
    try {
      await this.#build(snapshot, weights);
    } finally {
      const errors = await Promise.all(this.#buildErrors.splice(0));
      const error = errors.flat().find(Boolean);
      if (error) throw new Error(`WebGPU plan creation failed: ${error.message}`, { cause: error });
    }
  }

  #buffer(size, usage, data) {
    const b = this.#scoped(() => this.device.createBuffer({ size, usage, mappedAtCreation: !!data }));
    this.owned.push(b);
    if (data) {
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      b.unmap();
    }
    return b;
  }

  #uniform(data) {
    return this.#buffer(data.byteLength, GPUBufferUsage.UNIFORM, data);
  }

  #grid(groups) {
    const x = Math.min(groups, this.device.limits.maxComputeWorkgroupsPerDimension);
    return [x, Math.ceil(groups / x)];
  }

  #activate(at) {
    const { start, buffer } = this.regions.find(region => at >= region.start && at < region.end);
    return { buffer, offset: at - start };
  }

  #bind(pipeline, buffers) {
    return this.#scoped(() => this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
  }

  async #build({ inputCount, outputs, variant, steps, layouts }, weights) {
    this.inputCount = inputCount;
    this.outputCount = outputs;
    this.variant = variant;
    this.bindingLimit = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize ?? Infinity);
    this.regions = arenaRegions(inputCount * 4, steps, layouts, this.bindingLimit).map(([start, end]) => ({
      start, end, buffer: this.#buffer(end - start, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
    }));
    this.input = this.#activate(0);
    this.output = this.#activate(steps.at(-1)[4]);
    this.readback = this.#buffer(this.outputCount * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const dummy = this.#buffer(4, GPUBufferUsage.STORAGE);
    const staticGroups = new Map();
    const makeGroup = (refs, sizes) => {
      const extents = new Map();
      refs.forEach(([at, weight], i) => {
        if (weight) extents.set(at, Math.max(extents.get(at) ?? 0, sizes[i] * 4));
      });
      if (!extents.size) return { buffer: dummy, refs };
      const key = Array.from(extents, ([at, bytes]) => `${at}:${bytes}`).join(',');
      let cached = staticGroups.get(key);
      if (!cached) {
        const offsets = new Map();
        let size = 0;
        for (const [at, bytes] of extents) {
          offsets.set(at, size);
          size += bytes;
        }
        if (size > this.bindingLimit) throw new RangeError('Packed operands exceed the device storage limit');
        if (extents.size === 1) {
          const at = extents.keys().next().value;
          cached = { buffer: this.#buffer(size, GPUBufferUsage.STORAGE, weights.subarray(at, at + size)), offsets };
        } else {
          const joined = new Uint8Array(size);
          for (const [at, offset] of offsets) joined.set(weights.subarray(at, at + extents.get(at)), offset);
          cached = { buffer: this.#buffer(size, GPUBufferUsage.STORAGE, joined), offsets };
        }
        staticGroups.set(key, cached);
      }
      return { buffer: cached.buffer, refs: refs.map(([at, weight]) => [weight ? cached.offsets.get(at) : at, weight]) };
    };
    this.steps = [];
    for (const [index, step] of steps.entries()) {
      const [op, count, params, refs, dest] = step;
      const specialized = await this.#specialize(step, index, weights);
      this.ctx.assertLive();
      if (specialized) {
        this.steps.push(specialized);
        continue;
      }
      const sizes = layouts[index].sizes;
      const reduce = op === 'norm' || op === 'time_norm';
      const workgroups = reduce ? params[op === 'norm' ? 0 : 1] : Math.ceil(count / 128);
      const output = this.#activate(dest);
      const buildDispatch = async (groupRefs, groupSizes, extra = []) => {
        const local = makeGroup(groupRefs, groupSizes);
        const arenas = [output.buffer];
        const sources = local.refs.map(([at, weight]) => {
          if (weight) return [at, true, 0];
          const { buffer, offset } = this.#activate(at);
          let slot = arenas.indexOf(buffer);
          if (slot < 0) slot = arenas.push(buffer) - 1;
          return [offset, false, slot];
        });
        const entryPoint = reduce ? 'reduce_norm' : 'main';
        const tag = arenas.length === 1 ? 'tinyfused-v02' : `tinyfused-v02-${arenas.length}`;
        const pipeline = await this.#pipeline({
          name: tag, key: `${tag}-${entryPoint}`, code: arenaShader(arenas.length - 1), entryPoint,
        });
        const ub = this.#uniform(packStep(op, count, params, sources, output.offset, extra));
        const group = this.#bind(pipeline, [ub, arenas[0], local.buffer, ...arenas.slice(1)]);
        return { pipeline, group, grid: this.#grid(workgroups) };
      };
      if (op === 'embedding' && !refs[0][1] && refs[1][1] && sizes[1] * 4 > this.bindingLimit) {
        const [, width, vocabulary] = params;
        const rowsPerBinding = Math.floor(this.bindingLimit / (width * 4));
        if (!rowsPerBinding) throw new RangeError('Embedding row exceeds the device storage limit');
        const parts = [];
        for (let first = 0; first < vocabulary; first += rowsPerBinding) {
          const rows = Math.min(rowsPerBinding, vocabulary - first);
          parts.push(await buildDispatch([refs[0], [refs[1][0] + first * width * 4, true]],
            [sizes[0], rows * width], [first, rows]));
        }
        this.steps.push(parts);
      } else {
        this.steps.push([await buildDispatch(refs, sizes)]);
      }
    }
  }

  async #specialize(step, index, weights) {
    // Core ops use distinct read/write buffers. Small transfer kernels also
    // change storage precision and transpose [S,H,D] to the core's [H,S,D].
    const [op, count, p, refs, out] = step;
    const T = this.precision;
    const d = this.device;
    const view = (at, count) => new Float32Array(weights.buffer, weights.byteOffset + at, count);
    const bytes = a => T === 'f16' ? toF16Array(a) : a;
    const upload = a => {
      const data = bytes(a);
      return this.#buffer(align(data.byteLength, 4), GPUBufferUsage.STORAGE, data);
    };
    const storage = count => this.#buffer(align(count * (T === 'f16' ? 2 : 4), 4), GPUBufferUsage.STORAGE);
    const dispatch = async (spec, params, bindings, part = 0) => {
      const pipe = await this.#pipeline(spec);
      const ub = this.#uniform(new Uint8Array(spec.pack(params)));
      const group = this.ctx.bindGroups.get(spec.name, `${index}:${part}`, 0, () =>
        this.#bind(pipe, spec.bindings.map((item, binding) => binding === 0 ? ub : bindings[item.name])));
      return { pipeline: pipe, group, grid: spec.dispatch(params) };
    };
    if ((op === 'linear' || op === 'conv' && p[12] === 1) && !refs[0][1] && refs[1][1] && refs[2][1]) {
      const isConv = op === 'conv';
      const [M, K, N] = isConv ? [p[2] * p[3], p[4] * p[6] * p[7], p[5]] : p;
      const limit = this.bindingLimit;
      const elementBytes = T === 'f16' ? 2 : 4;
      const tileCols = K * N * elementBytes > limit ? Math.floor(limit / (K * elementBytes) / 64) * 64 : N;
      if (!tileCols || tileCols < N && M !== 1) return null;
      const tileRows = Math.min(M, Math.floor(limit / (Math.max(K, tileCols) * elementBytes)));
      if (!tileRows) return null;
      const lhs = storage(tileRows * K);
      const dst = storage(tileRows * tileCols);
      const original = view(refs[1][0], K * N);
      const bias = view(refs[2][0], N);
      const dispatches = [];
      let part = 0;
      for (let first = 0; first < N; first += tileCols) {
        const cols = Math.min(tileCols, N - first);
        const rhs = new Float32Array(K * cols);
        for (let n = 0; n < cols; n++) for (let k = 0; k < K; k++) rhs[k * cols + n] = original[(first + n) * K + k];
        const bindings = { a: lhs, b: upload(rhs), c: dst, bias: upload(bias.subarray(first, first + cols)) };
        for (let row = 0; row < M; row += tileRows) {
          const rows = Math.min(tileRows, M - row);
          const tile = pickGemmTile(rows, cols);
          const aligned = gemmAligned({ M: rows, N: cols, K });
          const subgroupMatrix = tile === 'large' && T === 'f32' && hasSubgroupMatrixF32(d);
          dispatches.push(
            isConv ? await this.#convInput(lhs, refs[0][0], p, row, rows)
              : await this.#transfer(lhs, refs[0][0] + row * K * 4, rows, 1, K, false),
            await dispatch(gemmKernel({ precision: T, epilogue: 'BIAS', tile, aligned, subgroupMatrix }),
              gemmParams({ M: rows, N: cols, K, aligned }), bindings, part++),
            await this.#transfer(dst, out + (row * N + first) * 4, rows, 1, cols, true),
          );
        }
      }
      return dispatches;
    }
    if ((op === 'attention' || op === 'qkv_attention') && HEAD_DIMS.includes(p[4]) && !refs[0][1] &&
        (op === 'qkv_attention' || refs.every(([, weight]) => !weight))) {
      const [S, Skv, Hq, Hkv, headDim, causal] = p;
      const hasMask = op === 'attention' && Boolean(p[6]);
      let spec;
      try {
        spec = flashAttnKernel({ headDim, precision: T, mask: hasMask,
          maxWorkgroupStorage: d.limits.maxComputeWorkgroupStorageSize });
      } catch {
        return null;
      }
      const q = storage(count), k = storage(Skv * Hkv * headDim), v = storage(Skv * Hkv * headDim), o = storage(count);
      if (op === 'qkv_attention') {
        return [
          await this.#packedQkv(q, k, v, refs, p, weights),
          await dispatch(spec, flashAttnParams({ S, Skv, Hq, Hkv, headDim, causal: Boolean(causal) }), { q, k, v, o }),
          await this.#transfer(o, out, S, Hq, headDim, true),
        ];
      }
      const mask = hasMask ? storage(Skv * (T === 'f16' ? 2 : 1)) : null;
      const steps = [
        await this.#transfer(q, refs[0][0], S, Hq, headDim, false),
        await this.#transfer(k, refs[1][0], Skv, Hkv, headDim, false),
        await this.#transfer(v, refs[2][0], Skv, Hkv, headDim, false, hasMask ? refs[3][0] : null),
      ];
      if (mask) steps.push(await this.#attentionMask(mask, refs[3][0], Skv));
      steps.push(
        await dispatch(spec, flashAttnParams({ S, Skv, Hq, Hkv, headDim, causal: Boolean(causal), hasMask }),
          { q, k, v, o, keyMask: mask }),
        await this.#transfer(o, out, S, Hq, headDim, true),
      );
      return steps;
    }
    return null;
  }

  async #packedQkv(q, k, v, refs, [seq, , heads, groups, dim, , rotated], weights) {
    const T = this.precision;
    const code = `${T === 'f16' ? 'enable f16;' : ''}
struct Params { shape: vec4<u32>, offsets: vec4<u32> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> packed: array<f32>;
@group(0) @binding(2) var<storage, read> factors: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<${T}>;
@group(0) @binding(4) var<storage, read_write> k: array<${T}>;
@group(0) @binding(5) var<storage, read_write> v: array<${T}>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 128u;
  let seq = p.shape.x; let hq = p.shape.y; let hkv = p.shape.z; let dim = p.shape.w;
  let heads = hq + 2u * hkv; let rot = p.offsets.z;
  let row = i / (heads * dim); let head = i / dim % heads; let d = i % dim;
  if (row >= seq) { return; }
  let src = p.offsets.x + i;
  var a = packed[src];
  if (head < hq + hkv && d < rot) {
    let half_dim = rot / 2u;
    let right = d >= half_dim;
    let other = p.offsets.x + i - d + select(d + half_dim, d - half_dim, right);
    let freq = p.offsets.y + row * rot + 2u * (d % half_dim);
    a = fma(a, factors[freq], packed[other] * select(-1.0, 1.0, right) * factors[freq + 1u]);
  }
  if (head < hq) { q[(head * seq + row) * dim + d] = ${T}(a); }
  else if (head < hq + hkv) { k[((head - hq) * seq + row) * dim + d] = ${T}(a); }
  else { v[((head - hq - hkv) * seq + row) * dim + d] = ${T}(a); }
}`;
    const pipeline = await this.#pipeline({ name: `v02-packed-qkv-${T}`, code, entryPoint: 'main' });
    const x = this.#activate(refs[0][0]);
    const [at, isWeight] = refs[1];
    const bytes = seq * rotated * 4;
    const factors = isWeight ? {
      buffer: this.#buffer(bytes, GPUBufferUsage.STORAGE, weights.subarray(at, at + bytes)), offset: 0,
    } : this.#activate(at);
    const params = this.#uniform(Uint32Array.of(seq, heads, groups, dim, x.offset / 4, factors.offset / 4, rotated, 0));
    return { pipeline, group: this.#bind(pipeline, [params, x.buffer, factors.buffer, q, k, v]),
      grid: this.#grid(Math.ceil(seq * (heads + 2 * groups) * dim / 128)) };
  }

  async #attentionMask(mask, offset, keys) {
    const code = /* wgsl */ `
struct Params { offset: u32, keys: u32, unused: vec2<u32> }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> mask: array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 128u;
  if (i < p.keys) { mask[i] = u32(f32(i) < src[p.offset]); }
}`;
    const pipeline = await this.#pipeline({ name: 'v02-attention-mask', code, entryPoint: 'main' });
    const src = this.#activate(offset);
    const params = this.#uniform(Uint32Array.of(src.offset / 4, keys, 0, 0));
    return { pipeline, group: this.#bind(pipeline, [params, src.buffer, mask]), grid: this.#grid(Math.ceil(keys / 128)) };
  }

  async #convInput(buffer, offset, p, first, rows) {
    const T = this.precision;
    const name = `conv-input-${T}`;
    const code = `${T === 'f16' ? 'enable f16;' : ''}
struct Shape { b: vec4<u32>, c: vec4<u32>, d: vec4<u32>, e: vec4<u32> }
@group(0) @binding(0) var<uniform> P: Shape;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<${T}>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 128u;
  if (i >= P.e.y) { return; }
  let h = i32(P.b.x); let w = i32(P.b.y); let ow = P.b.w;
  let ci = P.c.x; let kh = P.c.z; let kw = P.c.w;
  let sy = i32(P.d.x); let sx = i32(P.d.y); let py = i32(P.d.z); let px = i32(P.d.w);
  let row = P.e.w + i / (ci * kh * kw);
  let oy = i32(row / ow); let ox = i32(row % ow);
  let ky = i32(i / (ci * kw) % kh); let kx = i32(i / ci % kw);
  var iy = oy * sy + ky - py; var ix = ox * sx + kx - px;
  if (P.e.z != 0u) {
    iy = oy + py - ky; ix = ox + px - kx;
    if (iy % sy != 0 || ix % sx != 0) { out[i] = ${T}(0); return; }
    iy /= sy; ix /= sx;
  }
  var a = 0.0;
  if (iy >= 0 && iy < h && ix >= 0 && ix < w) { a = x[P.e.x + u32(iy * w + ix) * ci + i % ci]; }
  out[i] = ${T}(a);
}`;
    const pipeline = await this.#pipeline({ name, code, entryPoint: 'main' });
    const length = rows * p[4] * p[6] * p[7];
    const src = this.#activate(offset);
    const params = this.#uniform(Uint32Array.of(...p.slice(0, 12), src.offset / 4, length, p[13], first));
    return { pipeline, group: this.#bind(pipeline, [params, src.buffer, buffer]), grid: this.#grid(Math.ceil(length / 128)) };
  }

  async #transfer(buffer, offset, seq, heads, width, reverse, limitOffset = null) {
    const T = this.precision;
    const masked = limitOffset !== null;
    const name = `transfer-${T}-${reverse}${masked ? '-masked' : ''}`;
    const code = `${T === 'f16' ? 'enable f16;' : ''}
struct Shape { offset: u32, seq: u32, heads: u32, width: u32, mask: vec4<u32> }
@group(0) @binding(0) var<uniform> p: Shape;
@group(0) @binding(1) var<storage, ${reverse ? 'read_write' : 'read'}> a: array<f32>;
@group(0) @binding(2) var<storage, ${reverse ? 'read' : 'read_write'}> t: array<${T}>;
${masked ? '@group(0) @binding(3) var<storage, read> limit: array<f32>;' : ''}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
  let i = id.x + id.y * grid.x * 128u;
  if (i >= p.seq * p.heads * p.width) { return; }
  let row = i / (p.heads * p.width);
  let head = i / p.width % p.heads;
  let at = (head * p.seq + row) * p.width + i % p.width;
  ${masked ? `if (!(f32(row) < limit[p.mask.x])) { t[at] = ${T}(0); return; }` : ''}
  ${reverse ? 'a[p.offset + i] = f32(t[at]);' : `t[at] = ${T}(a[p.offset + i]);`}
}`;
    const pipeline = await this.#pipeline({ name, code, entryPoint: 'main' });
    const src = this.#activate(offset);
    const limit = masked ? this.#activate(limitOffset) : null;
    const params = this.#uniform(Uint32Array.of(src.offset / 4, seq, heads, width, (limit?.offset ?? 0) / 4, 0, 0, 0));
    const bindings = [params, src.buffer, buffer];
    if (limit) bindings.push(limit.buffer);
    return { pipeline, group: this.#bind(pipeline, bindings),
      grid: this.#grid(Math.ceil(seq * heads * width / 128)) };
  }

  async forward(input) {
    this.ctx.assertLive();
    if (this.#closed || this.#running) throw new Error('Voice/pose/face plan is closed or already running');
    if (!(input instanceof Float32Array) || input.length !== this.inputCount) throw new RangeError('Unexpected input shape');
    validateAudioLength(input, this.variant);
    this.#running = true;
    let batch;
    try {
      batch = this.ctx.batch();
      this.device.queue.writeBuffer(this.input.buffer, this.input.offset, input);
      for (const list of this.steps) for (const step of list) batch.dispatch(step.pipeline, step.group, step.grid);
      batch.copy(this.output.buffer, this.output.offset, this.readback, 0, this.outputCount * 4);
      const work = gpuWork(this.device);
      work.run(() => batch.submit());
      const readback = this.readback;
      await this.#whileLive(work.read(readback));
      this.ctx.assertLive();
      try {
        return new Float32Array(readback.getMappedRange()).slice();
      } finally { readback.unmap(); }
    } catch (error) {
      this.ctx.assertLive();
      throw error;
    } finally {
      batch?.discard();
      this.#running = false;
      if (this.#closed) this.#dispose();
    }
  }

  #dispose() {
    this.#lossSubscription.onLost = null;
    this.steps = this.regions = this.input = this.output = this.readback = null;
    for (const b of this.owned.splice(0)) b.destroy();
  }

  destroy() {
    this.#closed = true;
    if (!this.#running) this.#dispose();
    this.ctx.teardown();
  }
}

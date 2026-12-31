// SPDX-License-Identifier: MIT
import { createSimdCore } from './webgpu_core/wasm/simd_core.mjs';
import { sigmoid, udp, validateAudioLength, validatePlan } from './v02_voice_pose_face_ref.js';

function turnProbability(rows, rowDot, bias) {
  let sum = 0;
  for (let row = 0; row < rows; row++) sum += rowDot(row);
  return sigmoid(sum / rows + bias);
}

function normalize(x, out, squaredNorm) {
  const divisor = Math.max(1e-12, Math.sqrt(squaredNorm));
  for (let i = 0; i < out.length; i++) out[i] = x[i] / divisor;
  return out;
}

export function createWasmTurn(options) {
  const core = createSimdCore(options);
  return Object.freeze({
    path: core.path,
    score(encoded, weight, bias = 0) {
      const width = weight.length;
      const rows = encoded.length / width;
      if (!Number.isInteger(rows) || rows < 1) throw new RangeError('Expected encoded frames [frames, width]');
      const scores = core.gemv(encoded, weight, rows, width);
      return Float32Array.of(turnProbability(rows, row => scores[row], bias));
    },
  });
}

export function createWasmArcFace(options) {
  const core = createSimdCore(options);
  return Object.freeze({
    path: core.path,
    normalize(embedding) {
      if (!(embedding instanceof Float32Array) || embedding.length !== 512) {
        throw new RangeError('Expected a float32 ArcFace embedding of size 512');
      }
      return normalize(embedding, new Float32Array(512), core.dot(embedding, embedding));
    },
  });
}

function gelu(x) {
  const y = x / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * Math.abs(y));
  const erf = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
    0.284496736) * t + 0.254829592) * t) * Math.exp(-y * y);
  return x * 0.5 * (1 + Math.sign(y) * erf);
}

function softmax(x, start, n, out, token) {
  let peak = -Infinity, sum = 0;
  for (let j = 0; j < n; j++) peak = Math.max(peak, x[start + j]);
  for (let j = 0; j < n; j++) sum += Math.exp(x[start + j] - peak);
  if (token !== undefined) out[0] = Math.exp(x[token] - peak) / sum;
  else for (let j = 0; j < n; j++) out[start + j] = Math.exp(x[start + j] - peak) / sum;
}

function convolution(memory, dot, sources, output, params) {
  const [h, w, oh, ow, ci, co, kh, kw, sy, sx, py, px, groups, transposed] = params;
  const [src, weights, bias] = sources;
  const width = ci / groups;
  for (let oy = 0; oy < oh; oy++) for (let ox = 0; ox < ow; ox++) for (let ch = 0; ch < co; ch++) {
    let sum = memory[bias + ch];
    const channelOffset = Math.floor(ch / (co / groups)) * width;
    for (let ky = 0; ky < kh; ky++) {
      const iy = transposed ? (oy + py - ky) / sy : oy * sy + ky - py;
      if (!Number.isInteger(iy) || iy < 0 || iy >= h) continue;
      for (let kx = 0; kx < kw; kx++) {
        const ix = transposed ? (ox + px - kx) / sx : ox * sx + kx - px;
        if (!Number.isInteger(ix) || ix < 0 || ix >= w) continue;
        const a = src + (iy * w + ix) * ci + channelOffset;
        const b = weights + ((ch * kh + ky) * kw + kx) * width;
        sum += dot(a * 4, b * 4, width);
      }
    }
    output[(oy * ow + ox) * co + ch] = sum;
  }
}

function rotatePacked(memory, src, factors, workspace, [seq, , heads, kvHeads, dim, , rotated]) {
  const totalHeads = heads + 2 * kvHeads;
  const half = rotated / 2;
  for (let row = 0; row < seq; row++) {
    for (let head = 0; head < heads + kvHeads; head++) {
      const base = src + (row * totalHeads + head) * dim;
      const out = workspace + (row * (heads + kvHeads) + head) * dim;
      for (let d = 0; d < half; d++) {
        const angle = factors + row * rotated + 2 * d;
        const cs = memory[angle], sn = memory[angle + 1];
        const a = memory[base + d], b = memory[base + d + half];
        memory[out + d] = a * cs - b * sn;
        memory[out + d + half] = b * cs + a * sn;
      }
      for (let d = rotated; d < dim; d++) memory[out + d] = memory[base + d];
    }
  }
}

function attend(memory, dot, sources, output, params, packed, workspace) {
  const [q, k, v, length] = sources;
  const [seq, kvSeq, heads, kvHeads, dim, causal, masked] = params;
  if (packed) rotatePacked(memory, q, k, workspace, params);
  const scale = 1 / Math.sqrt(dim);
  const qStride = (packed ? heads + kvHeads : heads) * dim;
  const kStride = (packed ? heads + kvHeads : kvHeads) * dim;
  const vStride = (packed ? heads + 2 * kvHeads : kvHeads) * dim;
  const qBase = packed ? workspace : q;
  const kBase = packed ? workspace + heads * dim : k;
  const vBase = packed ? q + (heads + kvHeads) * dim : v;
  const limit = !packed && masked ? Math.min(kvSeq, memory[length]) : kvSeq;
  for (let row = 0; row < seq; row++) for (let head = 0; head < heads; head++) {
    const dst = (row * heads + head) * dim;
    const qp = qBase + row * qStride + head * dim;
    const group = Math.floor(head / (heads / kvHeads)) * dim;
    const end = causal ? Math.min(row + 1, limit) : limit;
    let peak = -Infinity, den = 0;
    output.fill(0, dst, dst + dim);
    for (let j = 0; j < end; j++) {
      const kp = kBase + j * kStride + group;
      const score = dot(qp * 4, kp * 4, dim) * scale;
      const next = Math.max(peak, score);
      const old = Math.exp(peak - next), now = Math.exp(score - next);
      const val = vBase + j * vStride + group;
      den = old * den + now;
      for (let d = 0; d < dim; d++) output[dst + d] = output[dst + d] * old + memory[val + d] * now;
      peak = next;
    }
    for (let d = 0; d < dim; d++) output[dst + d] /= den;
  }
}

function audioLength(raw, params) {
  if (!params[0]) return Math.ceil(raw * params[2] / params[1]);
  let frames = raw;
  for (let i = 0; i < 7; i++) {
    frames = frames < params[2 + i] ? 0 : Math.floor((frames - params[2 + i]) / params[9 + i]) + 1;
  }
  return frames;
}

function spatial(x, output, params, pool) {
  const [h, w, oh, ow, channels, mode] = params;
  for (let oy = 0; oy < oh; oy++) for (let ox = 0; ox < ow; ox++) for (let ch = 0; ch < channels; ch++) {
    const out = (oy * ow + ox) * channels + ch;
    const at = (y, col) => x[(y * w + col) * channels + ch];
    if (pool) {
      const [, , , , , kh, kw, sy, sx, py, px] = params;
      let max = -Infinity;
      for (let ky = 0; ky < kh; ky++) {
        const y = oy * sy + ky - py;
        if (y < 0 || y >= h) continue;
        for (let kx = 0; kx < kw; kx++) {
          const col = ox * sx + kx - px;
          if (col >= 0 && col < w) max = Math.max(max, at(y, col));
        }
      }
      output[out] = max;
    } else if (mode === 2) {
      output[out] = at(Math.floor(oy * h / oh), Math.floor(ox * w / ow));
    } else {
      const coord = (i, from, to) => mode === 1 ? i * (from - 1) / Math.max(1, to - 1)
        : Math.max(0, (i + 0.5) * from / to - 0.5);
      const y = coord(oy, h, oh), col = coord(ox, w, ow);
      const y0 = Math.floor(y), x0 = Math.floor(col);
      const y1 = Math.min(h - 1, y0 + 1), x1 = Math.min(w - 1, x0 + 1);
      const v0 = at(y0, x0) + (col - x0) * (at(y0, x1) - at(y0, x0));
      const v1 = at(y1, x0) + (col - x0) * (at(y1, x1) - at(y1, x0));
      output[out] = v0 + (y - y0) * (v1 - v0);
    }
  }
}

function execute(core, memory, workspace, op, count, params, sources, dest) {
  const { dot, gemv_f32: gemv } = core.exports;
  const [a, f, g, residual] = sources;
  const [m, d, c, e, p4] = params;
  const x = memory.subarray(a), w = memory.subarray(f), b = memory.subarray(g), z = memory.subarray(residual);
  const out = memory.subarray(dest, dest + (op === 'udp' ? count * 3 : count));
  switch (op) {
    case 'turn_mean': out[0] = turnProbability(m, row => dot((a + row * d) * 4, f * 4, d), b[0]); break;
    case 'udp': out.set(udp(x, m, d, c)); break;
    case 'l2': normalize(x, out, dot(a * 4, a * 4, m)); break;
    case 'linear':
      for (let row = 0; row < m; row++) {
        gemv(f * 4, (a + row * d) * 4, (dest + row * c) * 4, c, d);
        for (let j = 0; j < c; j++) out[row * c + j] += b[j];
      }
      break;
    case 'norm': {
      const eps = new Float32Array(Uint32Array.of(p4).buffer)[0];
      for (let row = 0; row < m; row++) {
        const base = row * d;
        const h = i => x[base + i] + (e ? z[base + i] : 0);
        const shift = c ? 0 : h(0);
        let mean = 0, sq = 0;
        for (let i = 0; i < d; i++) {
          const delta = h(i) - shift;
          mean += delta; sq += delta * delta;
        }
        mean = c ? 0 : mean / d;
        const inv = 1 / Math.sqrt(sq / d - mean * mean + eps);
        for (let i = 0; i < d; i++) out[base + i] = ((h(i) - shift) * inv - mean * inv) * w[i] + b[i];
      }
      break;
    }
    case 'add': for (let i = 0; i < count; i++) out[i] = x[i] + w[i % m]; break;
    case 'activation':
      for (let i = 0; i < count; i++) {
        const v = x[i];
        if (m === 0) out[i] = Math.max(v, 0);
        if (m === 1) out[i] = gelu(v);
        if (m === 2) out[i] = v * sigmoid(v) * w[i];
        if (m === 3) out[i] = v < 0 ? v * w[i % d] : v;
        if (m === 4) out[i] = Math.tanh(v);
        if (m === 5) out[i] = sigmoid(v);
      }
      break;
    case 'conv': convolution(memory, dot, sources, out, params); break;
    case 'resize': case 'max_pool': spatial(x, out, params, op === 'max_pool'); break;
    case 'attention': case 'qkv_attention':
      attend(memory, dot, sources, out, params, op === 'qkv_attention', workspace);
      break;
    case 'rope':
      for (let i = 0; i < count; i++) {
        const dim = i % c;
        const half = e / 2;
        const right = dim >= half;
        const angle = Math.floor(i / (c * d)) * e + dim % half * 2;
        out[i] = dim >= e ? x[i] : x[i] * w[angle] + (right ? x[i - half] : -x[i + half]) * w[angle + 1];
      }
      break;
    case 'embedding':
      for (let row = 0; row < m; row++) {
        const token = x[row], dst = row * d;
        if (Number.isInteger(token) && token >= 0 && token < c) out.set(w.subarray(token * d, (token + 1) * d), dst);
        else out.fill(NaN, dst, dst + d);
      }
      break;
    case 'slice': for (let i = 0; i < count; i++) out[i] = x[Math.floor(i / d) * c + i % d + e]; break;
    case 'softmax': for (let j = 0; j < count; j += m) softmax(x, j, m, out); break;
    case 'token_probability': softmax(x, 0, m, out, d); break;
    case 'pool':
      for (let i = 0; i < d; i++) {
        let sum = 0;
        for (let j = 0; j < m; j++) sum += x[j * d + i] * (c ? w[j] : 1 / m);
        out[i] = sum;
      }
      break;
    case 'to_nchw': for (let i = 0; i < count; i++) out[i] = x[(i % (m * d)) * c + Math.floor(i / (m * d))]; break;
    case 'to_nhwc': for (let i = 0; i < count; i++) out[i] = x[i % c * m * d + Math.floor(i / c)]; break;
    case 'affine': for (let i = 0; i < count; i++) out[i] = x[i] * w[i % m] + b[i % m]; break;
    case 'last': out.set(x.subarray((m - 1) * d, m * d)); break;
    case 'time_norm':
      for (let ch = 0; ch < d; ch++) {
        let mean = 0, sq = 0;
        for (let j = 0; j < m; j++) mean += x[j * d + ch];
        mean /= m;
        for (let j = 0; j < m; j++) sq += (x[j * d + ch] - mean) ** 2;
        const inv = 1 / Math.sqrt(sq / m + 1e-5);
        for (let j = 0; j < m; j++) out[j * d + ch] = (x[j * d + ch] - mean) * inv * w[ch] + b[ch];
      }
      break;
    case 'concat': out.set(x.subarray(0, m)); out.set(w.subarray(0, d), m); break;
    case 'audio_length': out[0] = audioLength(x[0], params); break;
    case 'mask_tail':
      for (let i = 0; i < count; i++) out[i] = Math.floor(i / m) < w[0] ? x[i] : d ? -1e9 : 0;
      break;
    default: throw new Error(`Unsupported WASM operation ${op}`);
  }
}

// The shared hand-assembled WASM module holds both weights and intermediate
// tensors so SIMD calls can use offsets directly, including odd-width tails.
export function createWasmPlan(manifest, weights, options) {
  const { inputCount: count, variant, arena, size, outputs, steps } = validatePlan(manifest, weights);
  const workspace = (arena + size) / 4;
  let rotated = 0;
  for (const [op, , [seq, , heads, groups, dim]] of steps) {
    if (op === 'qkv_attention') rotated = Math.max(rotated, seq * (heads + groups) * dim);
  }
  const bytes = (workspace + rotated) * 4;
  if (bytes >= 2 ** 32) throw new RangeError('WASM plan exceeds linear memory');
  let core = createSimdCore(options);
  core.memory.grow(Math.max(0, Math.ceil((bytes - core.memory.buffer.byteLength) / 65536)));
  let memory = new Float32Array(core.memory.buffer, 0, bytes / 4);
  new Uint8Array(core.memory.buffer, arena, size).set(weights);
  const start = steps.at(-1)[4] / 4;
  const dispatches = steps.map(([op, work, p, refs, dest]) => [
    op, work, p, refs.map(([at, weight]) => (at + (weight ? arena : 0)) / 4), dest / 4,
  ]);
  return Object.freeze({
    path: core.path,
    forward(input) {
      if (!memory) throw new Error('WASM plan is closed');
      if (!(input instanceof Float32Array) || input.length !== count) throw new RangeError('Unexpected input shape');
      validateAudioLength(input, variant);
      memory.set(input);
      for (const step of dispatches) execute(core, memory, workspace, ...step);
      return memory.slice(start, start + outputs);
    },
    destroy() { core = memory = null; },
  });
}

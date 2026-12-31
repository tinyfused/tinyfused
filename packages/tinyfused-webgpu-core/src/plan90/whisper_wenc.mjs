// SPDX-License-Identifier: MIT
// FP32 Whisper Tiny encoder. Each row owns its CPU activations. Only SIMD
// scratch and the caller's immutable weight reader survive between rows.
import { WasmPlan90Ops, geluExact } from './wasm_ops.mjs';

const DIM = 384, HEAD = 64, CONTEXT = 1500, PANEL = 300;
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const length = Object.getOwnPropertyDescriptor(typedArray, 'length').get;
const tag = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;

function checkArray(x, size, name) {
  if (tag.call(x) !== 'Float32Array' || length.call(x) !== size)
    throw new TypeError(`Whisper encoder requires FP32 ${name} of length ${size}`);
  return x;
}

function checkFinite(x, name) {
  for (let i = 0; i < x.length; ++i)
    if (!Number.isFinite(x[i])) throw new RangeError(`Nonfinite Whisper encoder ${name}`);
  return x;
}

function gelu(x) {
  for (let i = 0; i < x.length; ++i) x[i] = geluExact(x[i]);
  return x;
}

function residual(x, delta) {
  for (let i = 0; i < x.length; ++i) x[i] += delta[i];
}

// Full unmasked keys per query. Reduce the denominator as an FP32 tree,
// carrying odd tails forward (1500 -> 750 -> 375 -> 188 ...).
function normalize(scores, scratch) {
  const size = scratch.length;
  for (let start = 0; start < scores.length; start += size) {
    let max = -Infinity;
    for (let i = 0; i < size; ++i) {
      const value = Math.fround(scores[start + i] * 0.125);
      scores[start + i] = value;
      if (value > max) max = value;
    }
    for (let i = 0; i < size; ++i) {
      const value = Math.exp(Math.fround(scores[start + i] - max));
      scratch[i] = value;
      scores[start + i] = value;
    }
    for (let n = size; n > 1; n = (n + 1) >> 1) {
      let i = 0;
      for (; i + 1 < n; i += 2) scratch[i >> 1] = scratch[i] + scratch[i + 1];
      if (i < n) scratch[i >> 1] = scratch[i];
    }
    for (let i = 0; i < size; ++i) scores[start + i] /= scratch[0];
  }
}

// Internal helpers also exercise the original channel/weight geometry on a
// shorter time axis in offline tests. The stage accepts exactly 3000 frames.
export function whisperEncoderAttention(ops, q, k, v, size) {
  const out = new Float32Array(size * DIM);
  const keys = new Float32Array(size * HEAD);
  const values = new Float32Array(size * HEAD);
  const queries = new Float32Array(Math.min(size, PANEL) * HEAD);
  const scratch = new Float32Array(size);
  for (let h = 0; h < DIM; h += HEAD) {
    for (let t = 0; t < size; ++t) {
      const offset = t * DIM + h;
      keys.set(k.subarray(offset, offset + HEAD), t * HEAD);
      // linear takes [out,in] weights, so store V transposed for P @ V.
      for (let j = 0; j < HEAD; ++j) values[j * size + t] = v[offset + j];
    }
    for (let start = 0; start < size; start += PANEL) {
      const count = Math.min(PANEL, size - start);
      for (let t = 0; t < count; ++t) {
        const offset = (start + t) * DIM + h;
        queries.set(q.subarray(offset, offset + HEAD), t * HEAD);
      }
      const scores = ops.linear(queries, keys, null, count, HEAD, size);
      normalize(scores, scratch);
      const panel = ops.linear(scores, values, null, count, size, HEAD);
      for (let t = 0; t < count; ++t)
        out.set(panel.subarray(t * HEAD, (t + 1) * HEAD), (start + t) * DIM + h);
    }
  }
  return out;
}

export function whisperEncoderRow(ops, get, mel) {
  const size = mel.length / (80 * 2);
  if (!Number.isInteger(size) || size < 4 || size > CONTEXT || size % 4)
    throw new RangeError('Invalid Whisper encoder mel geometry');
  const before = ops.totalDispatches;
  function weight(name, ...shape) {
    const key = 'model.encoder.' + name;
    return checkArray(get(key, shape), shape.reduce((a, b) => a * b), key);
  }
  function conv(x, name, channels, stride) {
    return gelu(ops.conv1dNcl(x, weight(name + '.weight', DIM, channels, 3),
      weight(name + '.bias', DIM), 1, channels, size * 2, DIM, 3, stride, 1).data);
  }
  function norm(x, name) {
    return ops.layerNorm(x, weight(name + '.weight', DIM), weight(name + '.bias', DIM), size, DIM, 1e-5);
  }
  function linear(x, name, input = DIM, output = DIM, bias = true) {
    return ops.linear(x, weight(name + '.weight', output, input),
      bias ? weight(name + '.bias', output) : null, size, input, output);
  }

  const features = conv(conv(mel, 'conv1', 80, 1), 'conv2', DIM, 2);
  const pos = weight('embed_positions.weight', CONTEXT, DIM);
  const x = new Float32Array(size * DIM);
  for (let t = 0; t < size; ++t) for (let j = 0; j < DIM; ++j)
    x[t * DIM + j] = features[j * size + t] + pos[t * DIM + j];

  for (let i = 0; i < 4; ++i) {
    const layer = `layers.${i}.`, attn = layer + 'self_attn.';
    const z = norm(x, layer + 'self_attn_layer_norm');
    const context = whisperEncoderAttention(ops, linear(z, attn + 'q_proj'),
      linear(z, attn + 'k_proj', DIM, DIM, false), linear(z, attn + 'v_proj'), size);
    residual(x, linear(context, attn + 'out_proj'));
    const ffn = gelu(linear(norm(x, layer + 'final_layer_norm'), layer + 'fc1', DIM, 1536));
    residual(x, linear(ffn, layer + 'fc2', 1536, DIM));
  }
  const hidden = norm(x, 'layer_norm');
  // Two convolutions, nine rowwise norms, six projections and twelve
  // QK/PV exports per panel per block. Count actual exports even on failure.
  const expected = 2 + 9 * size + 4 * (6 + 12 * Math.ceil(size / PANEL));
  if (ops.totalDispatches - before !== expected) throw new Error('Whisper encoder dispatch mismatch');
  return checkFinite(checkArray(hidden, size * DIM, 'hidden'), 'hidden');
}

export function createWhisperWasmEncoder(get) {
  if (typeof get !== 'function') throw new TypeError('Whisper encoder requires a weight getter');
  let ops = new WasmPlan90Ops({ batchedGemm: true });
  if (ops.isSimd !== true || ops.path !== 'simd128' ||
      typeof ops.e.gemm_f32 !== 'function' || typeof ops.e.layernorm_f32 !== 'function') {
    ops.destroy();
    throw new Error('Whisper encoder requires WASM SIMD128 GEMM and layer norm');
  }
  let busy = false, saved = 0;
  function release() {
    if (!ops) return;
    saved = ops.totalDispatches;
    ops.destroy();
    ops = get = null;
  }
  return {
    run(mel) {
      if (!ops) throw new Error('Whisper encoder closed');
      if (busy) throw new Error('Whisper encoder busy');
      const row = checkFinite(new Float32Array(checkArray(mel, 80 * 3000, 'mel')), 'mel');
      busy = true;
      try {
        return whisperEncoderRow(ops, get, row);
      } catch (error) {
        release();
        throw error;
      } finally {
        busy = false;
      }
    },
    work() { return { dispatches: ops?.totalDispatches ?? saved, submits: 0 }; },
    close() {
      if (busy) throw new Error('Whisper encoder busy');
      release();
    },
  };
}

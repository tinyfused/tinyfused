// SPDX-License-Identifier: MIT
// SparseStructureFlowModel.forward, patch size one. One row at a time and
// one widened projection at a time, independent of the public batch size.
import { createSimdCore } from '../wasm/simd_core.mjs';
import { PANEL, ssflowAttention } from './ssflow_wasm_attention.mjs';

const f = Math.fround;
const FULL = { queries: 4096, keys: 1374, heads: 16, blocks: 24 };

function fp32(x, n, name) {
  if (!(x instanceof Float32Array) || x.length !== n)
    throw new TypeError('Invalid SSFlow FP32 ' + name);
  return x;
}

function finite(x, name) {
  for (let i = 0; i < x.length; ++i)
    if (!Number.isFinite(x[i])) throw new RangeError('Nonfinite SSFlow ' + name);
  return x;
}

function layout(alloc, s, c, d) {
  const row = s * d, stride = Math.ceil(Math.max(c, s) / 4) * 4;
  return {
    // At most the larger of AdaLN [6D,D] and the first t projection.
    weight: alloc(Math.max(6 * d, 256) * d), gain: alloc(d), bias: alloc(d),
    x: alloc(row), z: alloc(row), delta: alloc(row), spatial: alloc(s * 8), cond: alloc(c * d),
    // QKV, Q + KV and the MLP expansion are never live together.
    wide: alloc(Math.max(4 * s, s + 2 * c) * d),
    phase: alloc(256), hidden: alloc(d), time: alloc(d), mod: alloc(6 * d),
    q: alloc(PANEL * 64), k: alloc(stride * 64), v: alloc(stride * 64),
    scores: alloc(PANEL * stride),
  };
}

function prepare(memory, s, c, d) {
  let words = 0;
  layout(n => { words += n; }, s, c, d);
  const bytes = 4 * words, missing = bytes - memory.buffer.byteLength;
  if (bytes >= 2 ** 32) throw new RangeError('SSFlow exceeds WASM memory32');
  if (missing > 0) memory.grow(Math.ceil(missing / 65536));
  // No growth while any view is live.
  let offset = 0;
  return layout(n => {
    const view = new Float32Array(memory.buffer, offset, n);
    offset += view.byteLength;
    return view;
  }, s, c, d);
}

function silu(x) {
  for (let i = 0; i < x.length; ++i) x[i] *= f(1 / (1 + Math.exp(-x[i])));
}

function geluTanh(x, size) {
  const alpha = f(Math.sqrt(2 / Math.PI)), beta = f(0.044715);
  for (let i = 0; i < size; ++i) {
    const a = x[i], cubic = f(f(a * a) * a);
    const inner = f(alpha * f(a + f(beta * cubic)));
    x[i] = f(a * 0.5) * f(1 + f(Math.tanh(inner)));
  }
}

function bind(core, get, freqs, { queries: s, keys: c, heads, blocks }, counter) {
  const e = core.exports, d = heads * 64;
  if (core.path !== 'simd128' || !core.simd() || core.memory !== e.memory ||
      !['gemm_f32', 'gemv_f32', 'layernorm_f32'].every(key => typeof e[key] === 'function'))
    throw new Error('SSFlow requires WASM SIMD128 GEMM and layer norm');
  const a = prepare(core.memory, s, c, d);
  const { x, z, delta, spatial, wide, cond, time, mod } = a;

  function read(name, ...dims) {
    return fp32(get(name, dims), dims.reduce((a, b) => a * b), name);
  }
  function linear(w, src, dst, m, k, n) {
    // Count each attempted compute export, including a trap. The fixed
    // projections and all attention strides are multiples of four.
    counter.dispatches++;
    if (m === 1) e.gemv_f32(w.byteOffset, src.byteOffset, dst.byteOffset, n, k);
    else e.gemm_f32(w.byteOffset, src.byteOffset, dst.byteOffset, m, k, n);
  }
  function project(name, src, dst, m, k, n) {
    a.weight.set(read(name + '.weight', n, k));
    const bias = read(name + '.bias', n);
    linear(a.weight, src, dst, m, k, n);
    for (let row = 0; row < m * n; row += n)
      for (let j = 0; j < n; ++j) dst[row + j] += bias[j];
  }
  function norm(name = null, epsilon = 1e-6) {
    if (name) {
      a.gain.set(read(name + '.weight', d));
      a.bias.set(read(name + '.bias', d));
    } else {
      a.gain.fill(1);
      a.bias.fill(0);
    }
    for (let off = 0; off < s * d * 4; off += d * 4) {
      counter.dispatches++;
      e.layernorm_f32(x.byteOffset + off, a.gain.byteOffset, a.bias.byteOffset,
        z.byteOffset + off, d, epsilon);
    }
  }
  function adaptive(at) {
    norm();
    for (let off = 0; off < z.length; off += d)
      for (let j = 0; j < d; ++j)
        z[off + j] = f(z[off + j] * f(1 + mod[at + d + j])) + mod[at + j];
  }
  function gated(at) {
    for (let off = 0; off < x.length; off += d)
      for (let j = 0; j < d; ++j) x[off + j] += f(delta[off + j] * mod[at + j]);
  }
  function timestep(t) {
    for (let i = 0; i < 128; ++i) {
      const phase = f(freqs[i] * t);
      a.phase[i] = Math.cos(phase);
      a.phase[128 + i] = Math.sin(phase);
    }
    project('t_embedder.mlp.0', a.phase, a.hidden, 1, 256, d);
    silu(a.hidden);
    project('t_embedder.mlp.2', a.hidden, time, 1, d, d);
    silu(time);
  }
  function block(index) {
    const p = 'blocks.' + index + '.', self = p + 'self_attn.', cross = p + 'cross_attn.';
    project(p + 'adaLN_modulation.1', time, mod, 1, d, 6 * d);
    adaptive(0);
    project(self + 'to_qkv', z, wide, s, d, 3 * d);
    ssflowAttention(linear, a, s, s, d, {
      q: read(self + 'q_rms_norm.gamma', heads, 64),
      k: read(self + 'k_rms_norm.gamma', heads, 64),
    });
    project(self + 'to_out', z, delta, s, d, d);
    gated(2 * d);

    norm(p + 'norm2');
    project(cross + 'to_q', z, wide, s, d, d);
    project(cross + 'to_kv', cond, wide.subarray(s * d), c, d, 2 * d);
    ssflowAttention(linear, a, s, c, d);
    project(cross + 'to_out', z, delta, s, d, d);
    for (let i = 0; i < x.length; ++i) x[i] += delta[i];

    adaptive(3 * d);
    project(p + 'mlp.mlp.0', z, wide, s, d, 4 * d);
    geluTanh(wide, 4 * s * d);
    project(p + 'mlp.mlp.2', wide, delta, s, 4 * d, d);
    gated(5 * d);
  }
  function embed(input, offset) {
    for (let i = 0; i < s; ++i) for (let ch = 0; ch < 8; ++ch)
      spatial[i * 8 + ch] = input[offset + ch * s + i];
    project('input_layer', spatial, x, s, 8, d);
    const pos = read('pos_emb', s, d);
    for (let i = 0; i < x.length; ++i) x[i] += pos[i];
  }
  return input => {
    const output = new Float32Array(input.B * s * 8);
    for (let b = 0; b < input.B; ++b) {
      const offset = b * s * 8;
      embed(input.x, offset);
      timestep(input.t[b]);
      cond.set(input.cond.subarray(b * c * d, (b + 1) * c * d));
      for (let i = 0; i < blocks; ++i) block(i);
      norm(null, 1e-5);
      project('out_layer', z, spatial, s, d, 8);
      for (let ch = 0; ch < 8; ++ch) for (let i = 0; i < s; ++i)
        output[offset + ch * s + i] = spatial[i * 8 + ch];
    }
    return finite(output, 'output');
  };
}

// Internal boundary for synthetic graphs. The package factory fixes all
// dimensions. All live weights and WASM views belong to the run closure.
export function ssflowWasmEngine(core, get, freqs, shape) {
  if (typeof get !== 'function') throw new TypeError('SSFlow requires a weight getter');
  const config = { ...shape };
  for (const [key, limit] of Object.entries(FULL))
    if (!Number.isInteger(config[key]) || config[key] < 1 || config[key] > limit)
      throw new RangeError('Invalid SSFlow ' + key);
  const { queries, keys, heads, blocks } = config;
  const perRow = 4 + queries + blocks * (8 + 3 * queries + 4 * heads * Math.ceil(queries / PANEL));
  const counter = { dispatches: 0, submits: 0 };
  const phases = finite(fp32(freqs, 128, 'frequencies').slice(), 'frequencies');
  let run = bind(core, get, phases, config, counter), busy = false;
  core = get = freqs = null;
  return {
    run(input) {
      if (!run) throw new Error('SSFlow WASM closed');
      if (busy) throw new Error('SSFlow WASM busy');
      const { B, x, t, cond } = input;
      if (![1, 2, 4, 8, 16, 32].includes(B)) throw new RangeError('Invalid SSFlow batch');
      finite(fp32(x, B * 8 * queries, 'x'), 'x');
      finite(fp32(t, B, 't'), 't');
      finite(fp32(cond, B * keys * heads * 64, 'cond'), 'cond');
      const before = counter.dispatches;
      busy = true;
      try {
        const output = run({ B, x, t, cond });
        if (counter.dispatches - before !== B * perRow) throw new Error('SSFlow WASM dispatch mismatch');
        return output;
      } catch (error) {
        run = null;
        throw error;
      } finally {
        busy = false;
      }
    },
    work() { return { ...counter }; },
    close() {
      if (busy) throw new Error('SSFlow WASM busy');
      run = null;
    },
  };
}

export async function createSsflowWasm(get, freqs) {
  return ssflowWasmEngine(createSimdCore({ batchedGemm: true }), get, freqs, FULL);
}

// SPDX-License-Identifier: MIT
import { fromF16Array } from './webgpu_core/common.mjs';
import { createSimdCore } from './webgpu_core/wasm/simd_core.mjs';

export const TOKEN_OUTPUT = 3;

const count = (n, name, limit = 0x7fffffff) => {
  if (!Number.isSafeInteger(n) || n < 1 || n > limit) throw new RangeError(`Invalid ${name}: ${n}`);
  return n;
};

// Both executors consume the same native .tfw layout. Matrix weights are [out, in].
export function weightSource(weights, manifest, config) {
  const cache = new Map();
  const offsets = manifest?.tensors;
  const bytes = weights instanceof ArrayBuffer ? new Uint8Array(weights) : weights;
  const packed = offsets && bytes instanceof Uint8Array;
  function view(name, size, dtype) {
    if (!packed) {
      const value = weights[name];
      if (!ArrayBuffer.isView(value) || value.length !== size) {
        throw new RangeError(`Expected tensor ${name} with ${size} elements`);
      }
      return value;
    }
    const offset = offsets[name], width = dtype === 'u8' ? 1 : dtype === 'f16' ? 2 : 4;
    if (!Number.isSafeInteger(offset) || offset < 0 || offset + width * size > bytes.byteLength) {
      throw new RangeError(`Missing or truncated tensor ${name}`);
    }
    const start = bytes.byteOffset + offset;
    if (start % width) throw new RangeError(`Misaligned tensor ${name}`);
    const ArrayType = { u8: Uint8Array, f16: Uint16Array, u32: Uint32Array, f32: Float32Array }[dtype];
    return new ArrayType(bytes.buffer, start, size);
  }
  const source = {
    has: (name) => packed ? Object.hasOwn(offsets, name) : Object.hasOwn(weights, name),
    get(name, size, dtype) {
      const key = `${name}:${size}:${dtype}`;
      if (cache.has(key)) return cache.get(key);
      let value = view(name, size, dtype);
      if (packed && dtype === 'f16') value = fromF16Array(value);
      cache.set(key, value);
      return value;
    },
    wordRows(vocab, width, ids) {
      const table = view('word_emb', vocab * width, 'f16');
      const rows = new (packed ? Uint16Array : Float32Array)(ids.length * width);
      for (let t = 0; t < ids.length; t++) rows.set(table.subarray(ids[t] * width, (ids[t] + 1) * width), t * width);
      return packed ? fromF16Array(rows) : rows;
    },
  };
  if (config?.pos_mode === 3 && config.num_layers) {
    const span = count(config.relative_span, 'relative span');
    const maxPos = count(config.max_pos ?? config.max_seq_len, 'max position count');
    const validate = (name, size, dtype) => {
      if (packed) {
        const offset = offsets[name], extent = size * (dtype === 'f16' ? 2 : 4);
        const declared = manifest.relative_tensor_bytes;
        if ((declared && declared[name] !== extent) || Object.entries(offsets).some(([other, next]) =>
          other !== name && next >= offset && next < offset + extent)) {
          throw new RangeError(`Invalid DeBERTa relative tensor extent: ${name}`);
        }
      }
      return view(name, size, dtype);
    };
    const name = 'disentangled_lut', size = 2 * maxPos - 1;
    const lut = validate(name, size, 'u32');
    if (lut.some((bucket) => !Number.isInteger(bucket) || bucket < 0 || bucket >= 2 * span)) {
      throw new RangeError(`Invalid DeBERTa relative bucket in ${name}`);
    }
    cache.set(`${name}:${size}:u32`, Uint32Array.from(lut));
    for (let i = 0; i < config.num_layers; i++) {
      const { dh } = layerGeometry(config, i);
      validate(`l${i}.relative_qk`, 4 * span * config.num_heads * dh, 'f16');
    }
  }
  return source;
}

function layerGeometry(c, i) {
  const global = c.layer_is_global?.[i] ?? (
    !c.local_attn_window || !c.global_attn_every_n_layers
    || (i + (c.global_attn_offset ?? 0)) % c.global_attn_every_n_layers === 0
  );
  const dh = count(c.layer_head_dim?.[i] ?? (global ? c.global_head_dim : null) ?? c.head_dim, 'head size', 512);
  const kv = count(c.layer_kv_heads?.[i] ?? (global ? c.global_n_kv_heads : null) ?? c.n_kv_heads ?? c.num_heads, 'key/value heads');
  if (!c.num_heads || c.num_heads % kv) throw new RangeError('Query heads must be a multiple of key/value heads');
  return { global, dh, kv };
}

export function textPlan(c, batch, weights, normalize, wordLimit = Infinity) {
  const M = count(batch.ids.length, 'token count'), B = count(batch.cu.length - 1, 'batch size');
  const D = count(c.hidden_dim, 'hidden size'), F = c.mlp_dim, H = c.num_heads;
  const V = count(c.vocab_size, 'vocabulary size'), L = c.num_layers;
  const tokens = c.pool_mode === TOKEN_OUTPUT;
  const prenorm = !!(c.pre_norm ?? c.is_prenorm);
  const eps = c.ln_eps ?? 1e-5, rms = c.norm_type === 1;
  const weight = (name, size, dtype = 'f32', fullPrecision = false) => ({
    data: weights.get(name, size, dtype), size, name, integer: dtype === 'u32' || dtype === 'u8', fullPrecision,
  });
  const matrix = (name, n, k, dtype = 'f16') => weight(name, n * k, dtype);
  const input = (data, integer = true) => ({ data, size: data.length, integer });
  const nodes = [];
  const op = (kind, rows, cols, args, params = {}, fullPrecision = false) => {
    const node = { kind, rows, cols, size: rows * cols, args, params, fullPrecision };
    nodes.push(node);
    return node;
  };
  const cu = input(batch.cu);
  const positions = batch.positions ?? new Uint32Array(M), typeIds = batch.typeIds ?? new Uint32Array(M);
  const drop = c.mask_token_id >= 0 ? new Float32Array(M) : null;
  const typeVocab = c.has_tt_emb ? count(c.type_vocab_size, 'type vocabulary size') : 0;
  const maxPos = count(c.max_pos ?? c.max_seq_len, 'max position count');
  for (let b = 0; b < B; b++) {
    const start = batch.cu[b], end = batch.cu[b + 1], n = end - start;
    let ordinary = n;
    for (let t = start; t < end; t++) {
      if (!batch.positions) positions[t] = t - start;
      if (batch.ids[t] >= V) throw new RangeError('Token ID exceeds vocabulary');
      if (typeVocab && typeIds[t] >= typeVocab) throw new RangeError('Token type ID exceeds vocabulary');
      if (drop && batch.ids[t] === c.mask_token_id) ordinary--;
    }
    if (drop) for (let t = start; t < end; t++) {
      drop[t] = ordinary === 0 ? NaN : batch.ids[t] === c.mask_token_id ? 0 : 0.88 * n / ordinary;
    }
  }
  const pos = input(positions);
  const gather = V * D > wordLimit;
  const emb = gather
    ? [input(Uint32Array.from(batch.ids, (_, row) => row)), input(weights.wordRows(V, D, batch.ids), false)]
    : [input(batch.ids), matrix('word_emb', V, D)];
  if (c.has_pos_emb) emb.push(pos, matrix('pos_emb', maxPos, D));
  if (typeVocab) emb.push(input(typeIds), matrix('tt_emb', typeVocab, D));
  if (drop) emb.push(input(drop, false));
  let x = op('embed', M, D, emb, {
    hasPos: !!c.has_pos_emb, hasType: !!typeVocab, drop: !!drop,
    posOffset: c.pos_offset ?? 0, maxPos, scale: c.emb_scale ?? 1,
  });

  const linear = (x, name, n, biasName, dtype = 'f16') => {
    const wide = x.fullPrecision;
    const w = weight(name, n * x.cols, dtype, wide);
    return op('linear', x.rows, n, biasName ? [x, w, weight(biasName, n, 'f32', wide)] : [x, w], { K: x.cols }, wide);
  };
  const norm = (x, g, b, opts = {}) => {
    const wide = x.fullPrecision;
    const args = [x, weight(g, x.cols, 'f32', wide)];
    if (b) args.push(weight(b, x.cols, 'f32', wide));
    if (opts.residual) args.push(opts.residual);
    return op('norm', x.rows, x.cols, args, {
      rms: opts.rms ?? rms, beta: !!b, residual: !!opts.residual,
      eps: opts.eps ?? eps, addOne: (opts.rms ?? rms) && !!c.rmsnorm_add_one,
    }, wide);
  };
  const plus = (x, y, scale = 1) => op('add', x.rows, x.cols, [x, y], { scale });
  const acts = (x, code) => op('activate', x.rows, x.cols, [x], { code }, x.fullPrecision);
  const widen = (x) => op('cast', x.rows, x.cols, [x], {}, true);
  const layerNorm = (x, p, idx, residual) => norm(x, p + 'ln' + idx + '_w',
    c.has_norm_bias ? p + 'ln' + idx + '_b' : null, { residual });
  const pool = (x, mode) => op('pool', B, x.cols, [x, cu], { mode });

  const pDim = c.ple_dim;
  const ple = c.has_ple ? norm(
    op('reshape', M * L, pDim, [linear(x, 'ple_proj_w', L * pDim)]),
    'ple_proj_norm_w', null, { rms: true, eps: c.ple_norm_eps ?? eps },
  ) : null;
  if (c.emb_norm) x = norm(x, 'emb_ln_w', c.has_norm_bias ? 'emb_ln_b' : null);

  for (let i = 0; i < L; i++) {
    const p = `l${i}.`;
    const { global, dh, kv } = layerGeometry(c, i);
    const prep = prenorm && (i !== 0 || !c.layer0_skip_attn_norm) ? layerNorm(x, p, 1) : x;
    let qkv = linear(prep, p + 'qkv_w', (H + 2 * kv) * dh, c.has_qkv_bias ? p + 'qkv_b' : null);
    if (c.pos_mode === 2 || c.qk_norm || c.v_norm) {
      const args = [qkv];
      const rotate = c.pos_mode === 2;
      if (rotate) {
        const rope = !global && weights.has('rope_inv_freq_local') ? 'rope_inv_freq_local' : 'rope_inv_freq';
        args.push(pos, weight(rope, Math.floor(dh / 2), 'f32', true));
      }
      if (c.qk_norm) {
        args.push(weight(p + 'q_norm_w', (c.qk_norm_per_head === 0 ? 1 : H) * dh));
        args.push(weight(p + 'k_norm_w', (c.qk_norm_per_head === 0 ? 1 : kv) * dh));
      }
      qkv = op('qkv', M, qkv.cols, args, {
        H, kv, dh, eps, rotate, qk: !!c.qk_norm, vNorm: !!c.v_norm,
        qkShared: c.qk_norm_per_head === 0, addOne: !!c.rmsnorm_add_one,
      });
    }
    const args = [qkv, cu];
    const relative = c.pos_mode === 3;
    const mpnet = c.pos_mode === 1;
    const window = global ? 0 : Math.floor((c.local_attn_window ?? 0) / 2);
    if (relative) {
      if (batch.positions) for (let b = 0; b < B; b++) {
        if (positions[batch.cu[b + 1] - 1] - positions[batch.cu[b]] >= maxPos) {
          throw new RangeError('Packed position distance exceeds the relative position table');
        }
      }
      args.push(matrix(p + 'relative_qk', 2 * c.relative_span, 2 * H * dh));
      args.push(weight('disentangled_lut', 2 * maxPos - 1, 'u32'));
    }
    if (mpnet) args.push(weight('rel_pos_bias', 32 * H, 'f32', true), weight('rel_bucket_lut', 257, 'u8'));
    const positioned = !!batch.positions && (relative || mpnet || window > 0);
    if (positioned) args.push(pos);
    const attn = op('attention', M, H * dh, args, {
      H, kv, dh, scale: c.attn_scale || c.attn_scale_override || 1 / Math.sqrt(dh),
      softcap: c.attn_logit_softcap ?? 0,
      window, relative, mpnet, positioned,
      relCenter: relative ? maxPos - 1 : 0,
    });
    let y = linear(attn, p + 'o_w', D, c.has_o_bias ? p + 'o_b' : null);
    if (c.post_attn_norm) y = norm(y, p + 'post_attn_norm_w');
    x = prenorm ? plus(x, y) : layerNorm(y, p, 1, x);
    const mid = prenorm ? layerNorm(x, p, 2) : x;
    const h = linear(mid, p + 'fc1_w', c.is_gated ? 2 * F : F, c.has_fc1_bias ? p + 'fc1_b' : null);
    const code = c.act_type ?? c.act_mode ?? 0;
    const ff = c.is_gated ? op('gate', M, F, [h], { code }) : acts(h, code);
    let delta = linear(ff, p + 'fc2_w', D, c.has_fc2_bias ? p + 'fc2_b' : null);
    if (c.post_ffn_norm) delta = norm(delta, p + 'post_ffn_norm_w');
    x = prenorm ? plus(x, delta) : layerNorm(delta, p, 2, x);
    if (ple) {
      const gate = linear(x, p + 'ple_gate_w', pDim);
      const gated = op('ple', M, pDim, [gate, ple], { code, layer: i, layers: L });
      const pw = weights.has(p + 'ple_out_w') ? p + 'ple_out_w' : p + 'ple_proj_w';
      x = plus(x, norm(linear(gated, pw, D), p + 'ple_norm_w'), c.layer_scalars?.[i] ?? 1);
    }
  }
  if (c.has_final_norm) x = norm(x, 'final_norm.w', c.has_norm_bias ? 'final_norm.b' : null);
  const labels = c.num_labels;
  if (c.head_mode === 1) {
    if (!tokens) x = pool(x, c.head_pool ?? c.cls_pool_mode ?? 0);
    x = linear(widen(x), 'cls_head.dense_w', D, c.has_cls_dense_bias ? 'cls_head.dense_b' : null, 'f32');
    x = norm(acts(x, c.head_act_type ?? c.cls_act_type ?? 0), 'cls_head.norm_w',
      c.has_norm_bias ? 'cls_head.norm_b' : null);
    x = linear(x, 'cls_head.out_w', labels, 'cls_head.out_b', 'f32');
  } else if (c.head_mode === 3) {
    x = linear(x, 'cls_out_w', labels, 'cls_out_b', 'f32');
  } else if (c.pool_mode === 2) {
    x = linear(widen(pool(x, 0)), 'cls_dense_w', D, 'cls_dense_b', 'f32');
    x = linear(acts(x, c.head_mode === 4 ? c.head_act_type : 3), 'cls_out_w', labels, 'cls_out_b', 'f32');
  } else {
    x = pool(x, c.pool_mode);
    const dim = c.dense1_dim || c.embed_dim || (c.head_mode === 2 ? c.output_dim : 0);
    if (dim) {
      x = linear(x, weights.has('dense1_w') ? 'dense1_w' : 'embed_proj_w', dim, null, 'f32');
      if (c.dense2_dim) x = linear(x, 'dense2_w', c.dense2_dim, null, 'f32');
    }
    if (normalize ?? c.default_l2_norm) x = op('l2', B, x.cols, [x]);
  }
  return { nodes, output: x, batch, shape: [x.rows, x.cols] };
}

function activation(v, mode) {
  if (mode === 3) return Math.tanh(v);
  if (mode === 2) return v / (1 + Math.exp(-v));
  if (mode === 1) return v * 0.5 * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v ** 3)));
  const x = Math.abs(v) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t) * Math.exp(-x * x);
  return v * 0.5 * (1 + Math.sign(v) * erf);
}

function prepareQkv(qkv, y, args, p, M) {
  const { H, kv, dh, eps, qk, vNorm, qkShared, addOne, rotate } = p;
  const [pos, rope] = rotate ? args.slice(1, 3) : [];
  const [qw, kw] = qk ? args.slice(rotate ? 3 : 1) : [];
  const stride = (H + 2 * kv) * dh, half = Math.floor(dh / 2);
  for (let t = 0; t < M; t++) for (let h = 0; h < H + 2 * kv; h++) {
    const base = t * stride + h * dh, isV = h >= H + kv;
    let inv = 1, scale = null;
    if (isV ? vNorm : qk) {
      const offset = qkShared ? 0 : (h < H ? h : h - H) * dh;
      if (!isV) scale = (h < H ? qw : kw).subarray(offset, offset + dh);
      let sq = 0;
      for (let d = 0; d < dh; d++) sq += qkv[base + d] ** 2;
      inv = 1 / Math.sqrt(sq / dh + eps);
    }
    for (let d = 0; d < dh; d++) y[base + d] = qkv[base + d] * inv * (scale ? scale[d] + Number(addOne) : 1);
    if (rotate && !isV) for (let d = 0; d < half; d++) {
      const theta = pos[t] * rope[d], c = Math.cos(theta), s = Math.sin(theta);
      const a = y[base + d], b = y[base + d + half];
      y[base + d] = a * c - b * s;
      y[base + d + half] = b * c + a * s;
    }
  }
}

function referenceAttention(qkv, cu, relative, lut, positions, y, p) {
  const { H, kv, dh, scale, softcap, window, relCenter } = p;
  const qd = H * dh, kd = kv * dh, stride = qd + 2 * kd;
  for (let b = 0; b + 1 < cu.length; b++) for (let t = cu[b]; t < cu[b + 1]; t++) {
    const start = window ? Math.max(cu[b], t - window) : cu[b];
    const end = window ? Math.min(cu[b + 1], t + window + 1) : cu[b + 1];
    const scores = new Float32Array(end - start);
    for (let h = 0; h < H; h++) {
      const q = t * stride + h * dh, head = Math.floor(h / (H / kv)) * dh;
      let max = -Infinity;
      for (let s = start; s < end; s++) {
        const k = s * stride + qd + head;
        const distance = positions ? positions[t] - positions[s] : t - s;
        if (window && Math.abs(distance) > window) {
          scores[s - start] = -Infinity;
          continue;
        }
        const r = p.relative ? lut[relCenter + distance] * 2 * qd + h * dh : 0;
        let dot = 0;
        for (let d = 0; d < dh; d++) {
          const qc = qkv[q + d], kc = qkv[k + d];
          dot += qc * kc;
          if (p.relative) dot += qc * relative[r + qd + d] + kc * relative[r + d];
        }
        let score = dot * scale;
        if (softcap > 0) score = softcap * Math.tanh(score / softcap);
        if (p.mpnet) score += relative[lut[128 - Math.max(-128, Math.min(128, distance))] * H + h];
        scores[s - start] = score;
        max = Math.max(max, score);
      }
      let total = 0;
      for (let s = start; s < end; s++) {
        const prob = Math.exp(scores[s - start] - max);
        scores[s - start] = prob;
        total += prob;
      }
      for (let d = 0; d < dh; d++) {
        let v = 0;
        for (let s = start; s < end; s++) {
          const prob = scores[s - start];
          if (prob !== 0) v += prob * qkv[s * stride + qd + kd + head + d];
        }
        y[t * qd + h * dh + d] = v / total;
      }
    }
  }
}

export function createTextWasm(forceScalar = false) {
  const core = createSimdCore({ forceScalar });
  function linear(x, w, bias, y, M, N, K) {
    const { memory, exports } = core;
    const px = w.length * 4, py = px + x.length * 4;
    const size = py + N * 4;
    if (size > memory.buffer.byteLength) memory.grow(Math.ceil((size - memory.buffer.byteLength) / 65536));
    new Float32Array(memory.buffer, 0, w.length).set(w);
    new Float32Array(memory.buffer, px, x.length).set(x);
    const row = new Float32Array(memory.buffer, py, N);
    for (let i = 0; i < M; i++) {
      exports.gemv_f32(0, px + i * K * 4, py, N, K);
      for (let j = 0; j < N; j++) y[i * N + j] = row[j] + (bias ? bias[j] : 0);
    }
  }
  function evaluate(node, args) {
    const { kind, rows: M, cols: D, params: p } = node;
    const y = new Float32Array(node.size), [x, a, b, c] = args;
    switch (kind) {
      case 'linear': linear(x, a, b, y, M, D, p.K); break;
      case 'qkv': prepareQkv(x, y, args, p, M); break;
      case 'attention': referenceAttention(x, a, b, c, p.positioned ? args.at(-1) : null, y, p); break;
      case 'embed': {
        const pos = p.hasPos ? args.slice(2, 4) : null;
        const typ = p.hasType ? args.slice(pos ? 4 : 2, pos ? 6 : 4) : null;
        const drop = p.drop ? args.at(-1) : null;
        for (let t = 0; t < M; t++) for (let d = 0; d < D; d++) {
          const v = a[x[t] * D + d] * (drop ? drop[t] : p.scale);
          const pv = pos ? pos[1][Math.min(p.maxPos - 1, pos[0][t] + p.posOffset) * D + d] : 0;
          const tv = typ ? typ[1][typ[0][t] * D + d] : 0;
          y[t * D + d] = v + pv + tv;
        }
        break;
      }
      case 'add': for (let i = 0; i < y.length; i++) y[i] = (x[i] + a[i]) * p.scale; break;
      case 'activate': for (let i = 0; i < y.length; i++) y[i] = activation(x[i], p.code); break;
      case 'gate': for (let i = 0; i < M; i++) for (let d = 0; d < D; d++) {
        y[i * D + d] = x[i * 2 * D + d] * activation(x[i * 2 * D + D + d], p.code);
      } break;
      case 'ple': for (let i = 0; i < y.length; i++) {
        const j = (Math.floor(i / D) * p.layers + p.layer) * D + i % D;
        y[i] = activation(x[i], p.code) * a[j];
      } break;
      case 'pool': for (let i = 0; i < M; i++) for (let d = 0; d < D; d++) {
        const start = a[i], end = p.mode === 1 ? a[i + 1] : start + 1;
        let value = 0;
        for (let t = start; t < end; t++) value += x[t * D + d];
        y[i * D + d] = value / (end - start);
      } break;
      case 'norm':
      case 'l2': {
        const r = p.residual ? args.at(-1) : null;
        const row = new Float32Array(D);
        for (let t = 0; t < M; t++) {
          const i = t * D;
          let mean = 0, sq = 0;
          for (let d = 0; d < D; d++) row[d] = x[i + d] + (r ? r[i + d] : 0);
          const shift = p.rms || kind === 'l2' ? 0 : row[0];
          for (let d = 0; d < D; d++) {
            const z = row[d] - shift;
            mean += z;
            sq += z * z;
          }
          mean = p.rms || kind === 'l2' ? 0 : mean / D;
          const inv = kind === 'l2' ? 1 / Math.max(Math.sqrt(sq), 1e-12)
            : 1 / Math.sqrt(Math.max(0, sq / D - mean * mean) + p.eps);
          for (let d = 0; d < D; d++) {
            const g = a ? a[d] + Number(p.addOne) : 1;
            y[i + d] = (row[d] - shift - mean) * inv * g + (p.beta ? b[d] : 0);
          }
        }
        break;
      }
      default: throw new Error(`Unknown text operator ${kind}`);
    }
    return y;
  }
  return {
    backend: `wasm-${core.path}`,
    wordLimit: 0,
    forward(plan) {
      const values = new Map();
      const aliases = (node) => node.kind === 'reshape' || node.kind === 'cast';
      const last = lastUses(plan, aliases);
      for (const [i, node] of plan.nodes.entries()) {
        const args = node.args.map((x) => x.data ?? values.get(x));
        values.set(node, aliases(node) ? args[0] : evaluate(node, args));
        for (const arg of node.args) if (last.get(arg) === i) values.delete(arg);
      }
      return values.get(plan.output);
    },
  };
}

/** An alias holds its input allocation until the last consumer finishes. */
export function lastUses(plan, aliases) {
  const last = new Map([[plan.output, plan.nodes.length]]);
  for (let i = plan.nodes.length - 1; i >= 0; i--) {
    const node = plan.nodes[i];
    for (const arg of node.args) {
      const end = aliases(node) ? (last.get(node) ?? i) : i;
      last.set(arg, Math.max(last.get(arg) ?? 0, end));
    }
  }
  return last;
}

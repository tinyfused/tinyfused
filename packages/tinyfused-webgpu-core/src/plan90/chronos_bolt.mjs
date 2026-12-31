// SPDX-License-Identifier: MIT
// autogluon/chronos-bolt-small, context [B,96] -> quantile_preds [B,9,12].
// The SDK pins the complete graph and weights. Both cores also check the
// physical layout before the first projection, including the direct path's
// unused decoder Q/K matrices.
const D = 512, F = 2048, H = 8, J = 64, S = 7;
const f = Math.fround;
const fail = reason => { throw new RangeError('Chronos Bolt: ' + reason); };

export function markChronosBolt(engine) {
  return Object.defineProperty(engine, 'chronosBolt', { value: true });
}

export function boltLayout() {
  const shapes = { 'shared.weight': [2, D] };
  for (const [prefix, input, output] of [['input', 32, D], ['output', D, 576]]) {
    for (const [layer, n, k] of [['hidden', F, input], ['output', output, F], ['residual', output, input]]) {
      const key = prefix + '_patch_embedding.' + layer + '_layer.';
      shapes[key + 'weight'] = [n, k];
      shapes[key + 'bias'] = [n];
    }
  }
  for (const side of ['encoder', 'decoder']) {
    shapes[side + '.final_layer_norm.weight'] = [D];
    shapes[side + '.block.0.layer.0.SelfAttention.relative_attention_bias.weight'] = [32, H];
    const layers = side === 'encoder' ? 1 : 2;
    for (let i = 0; i < 6; i++) {
      const p = side + '.block.' + i + '.layer.';
      for (let j = 0; j < layers; j++) {
        const name = p + j + (j ? '.EncDecAttention.' : '.SelfAttention.');
        for (const part of ['q', 'k', 'v', 'o']) shapes[name + part + '.weight'] = [D, D];
        shapes[p + j + '.layer_norm.weight'] = [D];
      }
      shapes[p + layers + '.layer_norm.weight'] = [D];
      shapes[p + layers + '.DenseReluDense.wi.weight'] = [F, D];
      shapes[p + layers + '.DenseReluDense.wo.weight'] = [D, F];
    }
  }
  // The pinned safetensors payload is contiguous in sorted name order.
  let offset = 16760;
  return Object.keys(shapes).sort().map(key => {
    const shape = shapes[key], size = shape.reduce((x, y) => x * y);
    const entry = [key, shape, offset, size];
    offset += size * 4;
    return entry;
  });
}
const layout = boltLayout();
const counts = Object.fromEntries(layout.map(([key,,, n]) => [key, n]));

function checkPack(tfw) {
  const m = tfw.manifest, c = tfw.config, t = c?.chronos_config;
  if (m?.model !== 'autogluon/chronos-bolt-small' || m.arch !== 'chronos_bolt' ||
      m.revision !== '494c09911d0cf763e05547b502909872afcaeff2' ||
      m.weights_sha256 !== '06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd' ||
      m.header_sha256 !== '089b8d7a3ab6932465fbda072da2dba0f40fd86604dad7db19ecc4d302620f7e' ||
      m.config_sha256 !== '9ca0ebbe049ccebacb0546361e8aa728f0cf104cd18d1838d78d296aa317bd21' ||
      m.dtype !== 'F32' || m.format !== 'safetensors' || m.parameters !== 47718016 ||
      m.total_bytes !== 190888824 || tfw.bytes?.byteLength !== m.total_bytes || tfw.byteOffset % 4 !== 0 ||
      m.config !== c || c?.d_model !== D || c.d_ff !== F || c.d_kv !== J || c.num_heads !== H ||
      c.num_decoder_layers !== 6 || c.num_layers !== 6 || c.layer_norm_epsilon !== 1e-6 ||
      c.dense_act_fn !== 'relu' || c.is_gated_act !== false || c.decoder_start_token_id !== 0 ||
      c.reg_token_id !== 1 || c.relative_attention_num_buckets !== 32 ||
      t?.input_patch_size !== 16 || t.input_patch_stride !== 16 || t.prediction_length !== 64 ||
      t.use_reg_token !== true || !Array.isArray(t.quantiles) || t.quantiles.length !== 9 ||
      !Array.from({ length: 9 }, (_, i) => (i + 1) / 10).every((v, i) => v === t.quantiles[i]) ||
      tfw.tensors !== m.tensors || Object.keys(m.tensors ?? {}).length !== layout.length ||
      Object.keys(m.shapes ?? {}).length !== layout.length) fail('unsupported FP32 pack');
  for (const [key, shape, offset] of layout) {
    const actual = m.shapes[key];
    if (m.tensors[key] !== offset || !Array.isArray(actual) || actual.length !== shape.length ||
        !shape.every((n, i) => actual[i] === n)) fail('invalid tensor layout: ' + key);
  }
}

function vector(x, n) {
  if (!(x instanceof Float32Array) || x.length !== n) fail('invalid FP32 tensor shape');
  return x;
}

export function prepareBolt(tfw, inputs) {
  checkPack(tfw);
  const { B, context: x } = inputs;
  if (![1, 2, 4, 8, 16, 32].includes(B) || !Object.hasOwn(inputs, 'context') ||
      !Object.hasOwn(inputs, 'B') || Reflect.ownKeys(inputs).length !== 2) fail('unsupported context or batch');
  vector(x, B * 96);
  const loc = new Float32Array(B), scale = new Float32Array(B), patches = new Float32Array(B * 6 * 32);
  for (let i = 0; i < B; i++) {
    let sum = 0, square = 0;
    for (let t = 0; t < 96; t++) {
      const value = x[i * 96 + t];
      // A constant 1e30 can still overflow when ORT rounds its FP32 mean.
      // Bound the squared deviations even for a full row of extreme values.
      // 96 * (2**60)**2 < FLT_MAX, with margin for reduction rounding.
      if (!(Math.abs(value) <= 2 ** 59)) fail('non-finite history or reduction overflow');
      sum += value;
    }
    loc[i] = sum / 96;
    for (let t = 0; t < 96; t++) {
      const d = f(x[i * 96 + t] - loc[i]);
      square += f(d * d);
    }
    if (!Number.isFinite(f(square))) fail('normalization overflow');
    const sd = f(Math.sqrt(f(square / 96)));
    scale[i] = sd === 0 ? 1e-5 : sd;
    for (let t = 0; t < 96; t++) {
      const j = (i * 6 + (t >> 4)) * 32 + t % 16;
      patches[j] = f(x[i * 96 + t] - loc[i]) / scale[i];
      patches[j + 16] = 1;
    }
  }
  return { B, loc, scale, patches };
}

// The compact output has the first twelve steps of each quantile, followed
// by twenty zeros so that both projection kernels can write whole tiles.
const compactRows = 128;
export function restoreBolt(raw, { B, loc, scale }, compact = false) {
  const stride = compact ? compactRows : 576;
  if (!vector(raw, B * stride).every(Number.isFinite)) fail('non-finite prediction');
  const y = new Float32Array(B * 108);
  for (let i = 0; i < B; i++) {
    for (let q = 0; q < 9; q++) for (let t = 0; t < 12; t++)
      y[(i * 9 + q) * 12 + t] = f(raw[i * stride + q * (compact ? 12 : 64) + t] * scale[i]) + loc[i];
    if (compact) for (let j = 108; j < stride; j++)
      if (raw[i * stride + j] !== 0) fail('nonzero prediction padding');
  }
  if (!y.every(Number.isFinite)) fail('non-finite forecast');
  return y;
}

// All distances lie in the exact, non-logarithmic part of the T5 buckets.
const bucket = (q, k) => Math.abs(k - q) + (k > q ? 16 : 0);
export function boltBias(table, s) {
  const out = new Float32Array(H * s * s);
  for (let h = 0; h < H; h++) for (let q = 0; q < s; q++) for (let k = 0; k < s; k++)
    out[(h * s + q) * s + k] = table[bucket(q, k) * H + h];
  return out;
}

// K_h^T q_h changes the dot width to D. A single shared KV head reuses
// the unprojected encoder. Scratch belongs to this call only and is fully
// overwritten for every block, so changes to the caller's K are visible.
export function directCross(ops, q, enc, k, v, scratch, B, s = S, heads = H, d = J) {
  const width = heads * d;
  for (let h = 0; h < heads; h++) for (let a = 0; a < d; a++) for (let c = 0; c < width; c++)
    scratch[(h * width + c) * d + a] = k[(h * d + a) * width + c];
  function project(x, w, n, m) {
    const y = new Float32Array(B * heads * m), rows = new Float32Array(B * n);
    for (let h = 0; h < heads; h++) {
      for (let i = 0; i < B; i++) {
        const a = (i * heads + h) * n;
        rows.set(x.subarray(a, a + n), i * n);
      }
      const matrix = w.subarray(h * m * n, (h + 1) * m * n);
      const out = vector(ops.linear(rows, matrix, null, B, n, m), B * m);
      for (let i = 0; i < B; i++) y.set(out.subarray(i * m, (i + 1) * m), (i * heads + h) * m);
    }
    return y;
  }
  const u = project(q, scratch, d, width);
  const mean = vector(ops.attention(u, enc, enc, B, 1, s, heads, 1, width, 1), B * heads * width);
  return project(mean, v, width, d);
}

// The single-token decoder shortcut assumes the exact pinned architecture
// and finite input. The public session has also verified the weight digest.
function checkFused(c, ops, patches) {
  if (!Array.isArray(c.architectures) || c.architectures.length !== 1 ||
      c.architectures[0] !== 'ChronosBoltModelForForecasting' || c.torch_dtype !== 'float32' ||
      c.vocab_size !== 2 || c.feed_forward_proj !== 'relu' || c.is_encoder_decoder !== true)
    fail('unsupported fused decoder');
  if (typeof ops.boltProject !== 'function' || typeof ops.boltAttend !== 'function' ||
      typeof ops._weight !== 'function') fail('missing fused operations');
  for (const z of patches) if (!(Math.abs(z) <= 16)) fail('patch normalization outside bound');
}

// Pack only on the first upload to this ops instance. _weight consumes the
// bytes synchronously under the caller's GPU error scopes. One staging array
// suffices for all joined projections and is never retained between calls.
function fusedWeights(tfw, ops, read) {
  let scratch;
  function joined(name, enc) {
    const parts = enc ? ['q', 'k', 'v'] : ['k', 'v'];
    const matrix = D * D;
    return ops._weight(tfw, 'bolt:joined:' + name, () => {
      scratch ??= new Float32Array(3 * matrix);
      for (let i = 0; i < parts.length; i++)
        scratch.set(read(name + parts[i] + '.weight'), i * matrix);
      return scratch.subarray(0, parts.length * matrix);
    });
  }
  function head(key, width) {
    return ops._weight(tfw, 'bolt:compact:' + key, () => {
      const source = vector(read(key), 576 * width);
      const selected = new Float32Array(compactRows * width);
      for (let q = 0; q < 9; q++)
        selected.set(source.subarray(q * 64 * width, (q * 64 + 12) * width), q * 12 * width);
      return selected;
    });
  }
  return { joined, head };
}

// Both backends share the graph. The large-batch SIMD schedule moves the
// cross projections across attention. WebGPU can pack the original QKV/KV
// and fuse each residual after the complete projection, including its bias.
function encodeBolt(tfw, { B, patches }, ops, gpu, fused = false, gpuDirect = false, encoder32 = null) {
  const direct = !gpu && B >= 16;
  const scratch = direct ? new Float32Array(D * D) : null;
  const read = key => vector(tfw.f32(key, counts[key]), counts[key]);
  const weight = key => gpu ? ops.wF32(tfw, key, counts[key]) : read(key);
  const packed = fused ? fusedWeights(tfw, ops, read) : null;
  function linear(x, p, m, k, n, hasBias = false, act = 0, residual = null) {
    const compact = fused && n === compactRows;
    const w = compact ? packed.head(p + '.weight', k) : weight(p + '.weight');
    const b = compact ? packed.head(p + '.bias', 1) : hasBias ? weight(p + '.bias') : null;
    if (fused) return ops.boltProject(B, x, w, b, m, k, n, act, residual);
    const y = gpu ? ops.linear(x, w, b, m, k, n, { act })
      : vector(ops.linear(vector(x, m * k), w, b, m, k, n), m * n);
    if (!gpu && act) for (let i = 0; i < y.length; i++) y[i] = y[i] > 0 ? y[i] : 0;
    return residual ? add(residual, y) : y;
  }
  function norm(x, p, m) {
    const w = weight(p + '.weight');
    return gpu ? ops.norm(x, w, null, m, D, true, 1e-6)
      : vector(ops.rmsNorm(vector(x, m * D), w, m, D, 1e-6), m * D);
  }
  function add(x, y) {
    if (gpu) return ops.elem(1, x.len, x, y, null);
    for (let i = 0; i < x.length; i++) x[i] += y[i];
    return x;
  }
  function patch(x, p, m, k, n) {
    const hidden = linear(x, p + '.hidden_layer', m, k, F, true, 1);
    const out = linear(hidden, p + '.output_layer', m, F, n, true);
    return linear(x, p + '.residual_layer', m, k, n, true, 0, out);
  }
  function ffn(x, p, m) {
    const z = norm(x, p + '.layer_norm', m);
    const a = linear(z, p + '.DenseReluDense.wi', m, D, F, false, 1);
    return linear(a, p + '.DenseReluDense.wo', m, F, D, false, 0, x);
  }
  function attention(x, p, s, kv, sk, bias, causal) {
    if (gpuDirect && kv) {
      // Single-token decoder cross attention includes its own RMSNorm.
      // Keep the unnormalized decoder row for the output residual.
      const name = p + '.EncDecAttention.';
      const value = ops.boltCrossDirect({ tfw, b: B, x, enc: kv, scale: weight(p + '.layer_norm.weight'),
        s, sk, name, causal, bias, read });
      return linear(value, name + 'o', B, D, D, false, 0, x);
    }
    const z = norm(x, p + '.layer_norm', B * s);
    const name = p + (kv ? '.EncDecAttention.' : '.SelfAttention.');
    let value;
    if ((direct || fused) && causal) {
      // The decoder has exactly one token, hence softmax always gives 1.
      if (s !== 1 || sk !== 1 || kv !== null || bias !== null) fail('expected single decoder token');
      value = linear(z, name + 'v', B, D, D);
    } else if (fused) {
      const enc = kv === null;
      const w = packed.joined(name, enc);
      const q = enc ? null : linear(z, name + 'q', B * s, D, D);
      const all = ops.boltProject(B, kv ?? z, w, null, B * sk, D, (enc ? 3 : 2) * D, 0, null);
      value = ops.boltAttend({ b: B, s, sk, enc, scale: 1, causal, q: q ?? all, kv: all, bias });
    } else {
      const q = linear(z, name + 'q', B * s, D, D);
      if (direct && kv) {
        value = directCross(ops, q, kv, read(name + 'k.weight'), read(name + 'v.weight'), scratch, B);
      } else {
        const k = linear(kv ?? z, name + 'k', B * sk, D, D);
        const v = linear(kv ?? z, name + 'v', B * sk, D, D);
        const options = gpu ? { bias, causal, biasBatchStride: 0 }
          : { causal, biasFn: bias ? (_i, h, qi, ki) => bias[bucket(qi, ki) * H + h] : null };
        value = ops.attention(q, k, v, B, s, sk, H, H, J, 1, options);
      }
    }
    return linear(value, name + 'o', B * s, D, D, false, 0, x);
  }
  function bias(side, s) {
    const table = read(side + '.block.0.layer.0.SelfAttention.relative_attention_bias.weight');
    return gpu ? ops.wCustom(tfw, 'bolt-bias-' + side, boltBias(table, s), true) : table;
  }
  const embedding = read('shared.weight');
  const reg = new Float32Array(B * D), start = new Float32Array(B * D);
  for (let i = 0; i < B; i++) {
    reg.set(embedding.subarray(D), i * D);
    start.set(embedding.subarray(0, D), i * D);
  }
  const encBias = bias('encoder', S), decBias = direct || fused ? null : bias('decoder', 1);
  if (gpu) ops.begin((fused ? 'chronos-bolt-fused:' : 'chronos-bolt:') + B, { bestFit: true });
  // Upload every host input before reusing a pooled allocation. A residual
  // and its counterpart on the other stack stay live across each sublayer.
  const input = gpu ? ops.upload(patches) : patches;
  const rows = gpu ? ops.upload(reg) : reg;
  let dec = gpu ? ops.upload(start) : start;
  const projected = patch(input, 'input_patch_embedding', B * 6, 32, D);
  let enc;
  if (gpu) {
    enc = ops.spatial(4, B * S * D, projected, rows, 6 * D, D);
  } else {
    enc = new Float32Array(B * S * D);
    for (let i = 0; i < B; i++) {
      enc.set(projected.subarray(i * 6 * D, (i + 1) * 6 * D), i * S * D);
      enc.set(rows.subarray(i * D, (i + 1) * D), (i * S + 6) * D);
    }
  }
  const keep = () => { if (gpu) ops.pool.releaseAll(enc, dec); };
  keep();
  if (gpuDirect && B === 32 && encoder32) {
    enc = encoder32(ops, tfw, enc, dec, encBias, weight, packed.joined);
  } else {
    for (let i = 0; i < 6; i++) {
      const p = 'encoder.block.' + i + '.layer.';
      enc = attention(enc, p + '0', S, null, S, encBias, false);
      keep();
      enc = ffn(enc, p + '1', B * S);
      keep();
    }
  }
  enc = norm(enc, 'encoder.final_layer_norm', B * S);
  keep();
  for (let i = 0; i < 6; i++) {
    const p = 'decoder.block.' + i + '.layer.';
    dec = attention(dec, p + '0', 1, null, 1, decBias, true);
    keep();
    dec = attention(dec, p + '1', 1, enc, S, null, false);
    keep();
    dec = ffn(dec, p + '2', B);
    keep();
  }
  dec = norm(dec, 'decoder.final_layer_norm', B);
  keep();
  return patch(dec, 'output_patch_embedding', B, D, fused ? compactRows : 576);
}

function beforeRun(ops) {
  const before = ops.totalDispatches;
  if (ops.chronosBoltReady !== true || !Number.isSafeInteger(before) || before < 0)
    fail('unsupported operations or dispatch counter');
  return before;
}

function checkDispatches(after, before, expected) {
  if (!Number.isSafeInteger(after) || after - before !== expected) fail('unexpected dispatch count');
}

export function runBoltWasm(tfw, inputs, ops) {
  const before = beforeRun(ops), host = prepareBolt(tfw, inputs);
  const out = encodeBolt(tfw, host, ops, false);
  const expected = host.B < 16 ? 102 + 432 * host.B : 174 + 384 * host.B;
  checkDispatches(ops.totalDispatches, before, expected);
  return restoreBolt(out, host);
}

export async function runBoltGpu(tfw, inputs, ops, encoder32 = null) {
  const before = beforeRun(ops), host = prepareBolt(tfw, inputs);
  const fused = ops.chronosBoltFusedReady === true;
  const gpuDirect = fused && ops.chronosBoltDirectReady === true;
  if (fused) checkFused(tfw.config, ops, host.patches);
  if (gpuDirect && typeof ops.boltCrossDirect !== 'function') fail('missing direct cross attention');
  const out = await ops.flushAndRead(encodeBolt(tfw, host, ops, true, fused, gpuDirect, encoder32));
  checkDispatches(ops.totalDispatches, before, gpuDirect ? 99 : fused ? 117 : 185);
  return restoreBolt(out, host, fused);
}

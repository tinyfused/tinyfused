// SPDX-License-Identifier: MIT
import {
  attentionRef, fusedQkvRopeRef, gelu, gemvRef, layerNormRef, patchEmbedRef, resizeRef, rmsNormRef, silu,
} from './webgpu_core/reference.mjs';

export function tensorReader(tensors) {
  return (key, ...shape) => {
    const tensor = tensors instanceof Map ? tensors.get(key) : tensors[key];
    if (!tensor || !(tensor.data instanceof Float32Array) || tensor.shape?.length !== shape.length ||
        shape.some((d, i) => tensor.shape[i] !== d) || tensor.data.length !== shape.reduce((a, b) => a * b, 1)) {
      throw new RangeError(`Expected ${key} with shape [${shape}]`);
    }
    return tensor.data;
  };
}

export function joinRows(...arrays) {
  const out = new Float32Array(arrays.reduce((n, array) => n + array.length, 0));
  let start = 0;
  for (const array of arrays) {
    out.set(array, start);
    start += array.length;
  }
  return out;
}

function positive(...values) {
  return values.every((n) => Number.isSafeInteger(n) && n > 0);
}

/** Hugging Face Idefics3 tensors. Linear weights remain [out, in], convolution weights OIHW. */
export function readDocling(config, tensors, maxSequence = config.text_config?.max_position_embeddings) {
  const { vision_config: v, text_config: t, scale_factor: scale, image_token_id: imageToken } = config;
  if (config.model_type !== 'idefics3' || t?.model_type !== 'llama' || !t.tie_word_embeddings ||
      t.rope_scaling || t.mlp_bias || t.attention_bias || t.hidden_act !== 'silu' ||
      v?.hidden_act !== 'gelu_pytorch_tanh') {
    throw new TypeError('Expected a tied, unscaled Idefics3 Llama decoder and tanh GELU vision tower');
  }
  const { hidden_size: vw, intermediate_size: vf, num_attention_heads: vh, num_hidden_layers: vl,
    image_size: size, patch_size: patch, num_channels: channels, layer_norm_eps: visionEps } = v;
  const { hidden_size: width, intermediate_size: ff, num_attention_heads: h, num_key_value_heads: kv,
    head_dim: headDim = width / h, num_hidden_layers: layers, vocab_size: vocab, rms_norm_eps: eps,
    rope_theta: theta, max_position_embeddings: capacity } = t;
  if (!positive(vw, vf, vh, vl, size, patch, channels, width, ff, h, kv, headDim, layers, vocab, capacity, scale, maxSequence) ||
      channels !== 3 || vw % vh || headDim % 2 || width !== h * headDim || h % kv ||
      size % (patch * scale) || maxSequence > capacity ||
      ![theta, eps, visionEps].every((n) => Number.isFinite(n) && n > 0) ||
      !Number.isInteger(imageToken) || imageToken < 0 || imageToken >= vocab) {
    throw new RangeError('Invalid Idefics3 geometry, tokenizer, or normalization config');
  }

  const get = tensorReader(tensors);
  const vision = 'model.vision_model.';
  const txt = 'model.text_model.';
  const grid = size / patch;
  const vn = (p) => ({ g: get(p + '.weight', vw), b: get(p + '.bias', vw) });
  const ptr = (p, out, input) => get(p + '.weight', out, input);
  const qkv = (p, input, q, k) => joinRows(
    ptr(p + 'q_proj', q, input), ptr(p + 'k_proj', k, input), ptr(p + 'v_proj', k, input));
  const vb = Array.from({ length: vl }, (_, l) => {
    const p = vision + `encoder.layers.${l}.`, att = p + 'self_attn.';
    return {
      n1: vn(p + 'layer_norm1'), n2: vn(p + 'layer_norm2'),
      qkv: qkv(att, vw, vw, vw),
      qkvBias: joinRows(...['q_proj', 'k_proj', 'v_proj'].map((a) => get(att + a + '.bias', vw))),
      out: ptr(att + 'out_proj', vw, vw), outBias: get(att + 'out_proj.bias', vw),
      up: ptr(p + 'mlp.fc1', vf, vw), upBias: get(p + 'mlp.fc1.bias', vf),
      down: ptr(p + 'mlp.fc2', vw, vf), downBias: get(p + 'mlp.fc2.bias', vw),
    };
  });
  const tb = Array.from({ length: layers }, (_, l) => {
    const p = txt + `layers.${l}.`, att = p + 'self_attn.', mlp = p + 'mlp.';
    return {
      n1: get(p + 'input_layernorm.weight', width), n2: get(p + 'post_attention_layernorm.weight', width),
      qkv: qkv(att, width, width, kv * headDim), out: ptr(att + 'o_proj', width, width),
      gu: joinRows(ptr(mlp + 'gate_proj', ff, width), ptr(mlp + 'up_proj', ff, width)),
      down: ptr(mlp + 'down_proj', width, ff),
    };
  });
  return {
    vw, vf, vh, vb, size, patch, grid, scale, visionEps,
    patchW: get(vision + 'embeddings.patch_embedding.weight', vw, 3, patch, patch),
    patchB: get(vision + 'embeddings.patch_embedding.bias', vw),
    pos: get(vision + 'embeddings.position_embedding.weight', grid * grid, vw),
    post: vn(vision + 'post_layernorm'),
    connector: ptr('model.connector.modality_projection.proj', width, vw * scale * scale),
    width, ff, h, kv, headDim, tb, vocab, eps, theta, maxSequence, imageToken,
    embed: get(txt + 'embed_tokens.weight', vocab, width),
    final: get(txt + 'norm.weight', width),
  };
}

export function doclingConnectorRows(vision, grid, width, scale) {
  if (!positive(grid, width, scale) || !vision.length || grid % scale ||
      vision.length % (grid * grid * width)) throw new RangeError('Invalid connector grid');
  const output = new Float32Array(vision.length);
  const cells = grid / scale;
  let to = 0;
  for (let tile = 0; tile < vision.length / (grid * grid * width); tile++) {
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        for (let dy = 0; dy < scale; dy++) {
          const from = ((tile * grid + y * scale + dy) * grid + x * scale) * width;
          output.set(vision.subarray(from, from + scale * width), to);
          to += scale * width;
        }
      }
    }
  }
  return output;
}

export function doclingSources(ids, image, model, position = 0) {
  if (image && (!(image instanceof Float32Array) || image.length % model.width)) throw new RangeError('Invalid image rows');
  return doclingSourceRows(ids, (image?.length ?? 0) / model.width, model, position);
}

export function doclingSourceRows(ids, imageRows, model, position = 0) {
  const { maxSequence, vocab, imageToken } = model;
  if (!ids?.length || ids.length + position > maxSequence) throw new RangeError('Invalid token count for KV cache');
  let consumed = 0;
  const source = Int32Array.from(ids, (id) => {
    if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new RangeError('Token ID out of range');
    if (!position && id === imageToken) return -1 - consumed++;
    return id;
  });
  if (consumed !== imageRows) throw new RangeError('Image tokens and image rows must agree');
  return source;
}

export function doclingTiles(pixels, model) {
  const stride = 3 * model.size * model.size;
  if (!(pixels instanceof Float32Array) || !pixels.length || pixels.length % stride) {
    throw new RangeError('Expected normalized RGB tiles in NCHW order');
  }
  return pixels.length / stride;
}

export function sampleToken(logits, { temperature = 0, topK = 0, topP = 1, random = Math.random } = {}) {
  if (!logits.length || !Number.isFinite(temperature) || temperature < 0 || !Number.isInteger(topK) || topK < 0 ||
      !(topP > 0 && topP <= 1)) throw new RangeError('Invalid sampling settings');
  if (temperature === 0) {
    let best = -1, score = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (Number.isFinite(logits[i]) && logits[i] > score) {
        best = i;
        score = logits[i];
      }
    }
    return best;
  }
  const ids = Array.from(logits.keys()).filter((i) => Number.isFinite(logits[i]));
  if (!ids.length) return -1;
  ids.sort((a, b) => logits[b] - logits[a]);
  if (topK && topK < ids.length) ids.length = topK;
  const weights = ids.map((i) => Math.exp((logits[i] - logits[ids[0]]) / temperature));
  const total = weights.reduce((s, x) => s + x, 0);
  let kept = 0, count = 0;
  do { kept += weights[count++]; } while (count < ids.length && kept < total * topP);
  let draw = random() * kept;
  for (let i = 0; i < count - 1; i++) {
    draw -= weights[i];
    if (draw < 0) return ids[i];
  }
  return ids[count - 1];
}

const geluTanh = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));

function wasmLinear(wasm, x, w, y, M, N, K) {
  const inputOffset = w.byteLength, outputOffset = inputOffset + x.byteLength;
  const required = outputOffset + y.byteLength;
  const { memory, exports } = wasm;
  if (required > memory.buffer.byteLength) memory.grow(Math.ceil((required - memory.buffer.byteLength) / 65536));
  const buffer = memory.buffer;
  new Float32Array(buffer, 0, w.length).set(w);
  new Float32Array(buffer, inputOffset, x.length).set(x);
  for (let row = 0; row < M; row++) {
    exports.gemv_f32(0, inputOffset + row * K * 4, outputOffset + row * N * 4, N, K);
  }
  y.set(new Float32Array(buffer, outputOffset, y.length));
}

function linear(x, w, M, N, K, { bias, residual, activation, wasm } = {}) {
  const y = new Float32Array(M * N);
  if (M > 1 && wasm?.exports?.gemv_f32) {
    wasmLinear(wasm, x, w, y, M, N, K);
  } else for (let row = 0; row < M; row++) {
    const input = x.subarray(row * K, (row + 1) * K);
    y.set(wasm ? wasm.gemv(w, input, N, K) : gemvRef(w, input, { N, K }), row * N);
  }
  if (bias || residual || activation) {
    for (let i = 0; i < y.length; i++) {
      const value = y[i] + (bias ? bias[i % N] : 0) + (residual ? residual[i] : 0);
      y[i] = activation ? activation(value) : value;
    }
  }
  return y;
}

function mergeHeads(x, B, heads, S, D) {
  const rows = new Float32Array(x.length);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < heads; h++) {
      for (let s = 0; s < S; s++) {
        const from = ((b * heads + h) * S + s) * D;
        rows.set(x.subarray(from, from + D), ((b * S + s) * heads + h) * D);
      }
    }
  }
  return rows;
}

function liveCache(cache, heads, D, maxSequence, length) {
  if (maxSequence === length) return cache;
  const out = new Float32Array(heads * D * length);
  for (let h = 0; h < heads; h++) out.set(cache.subarray(h * maxSequence * D, (h * maxSequence + length) * D), h * length * D);
  return out;
}

export function doclingReference(config, tensors, { maxSequence, wasm } = {}) {
  const m = readDocling(config, tensors, maxSequence);
  const { vw, vf, vh, grid, size, patch, scale, width, ff, headDim, h, kv, eps, theta } = m;
  const caches = new Array(m.tb.length);
  let position = 0;
  const mm = (x, w, M, N, K, args) => linear(x, w, M, N, K, { wasm, ...args });
  const ln = (x, rows, { g, b }) => layerNormRef(x, { rows, D: vw, gamma: g, beta: b, eps: m.visionEps }).y;
  function encodeImages(pixels) {
    const B = doclingTiles(pixels, m), S = grid * grid, M = B * S, D = vw / vh;
    let x = patchEmbedRef(pixels, m.patchW, m.patchB, m.pos, { B, C: 3, H: size, W: size, E: vw, patch });
    for (const l of m.vb) {
      const qkv = mm(ln(x, M, l.n1), l.qkv, M, 3 * vw, vw, { bias: l.qkvBias });
      const { q, kCache, vCache } = fusedQkvRopeRef(qkv, new Uint32Array(M),
        { B, S, Hq: vh, headDim: D, rotDim: 0, maxSeq: S });
      const o = attentionRef(q, kCache, vCache, { B, Hq: vh, S, D });
      x = mm(mergeHeads(o, B, vh, S, D), l.out, M, vw, vw, { bias: l.outBias, residual: x });
      const y = mm(ln(x, M, l.n2), l.up, M, vf, vw, { bias: l.upBias, activation: geluTanh });
      x = mm(y, l.down, M, vw, vf, { bias: l.downBias, residual: x });
    }
    const shuffled = doclingConnectorRows(ln(x, M, m.post), grid, vw, scale);
    return mm(shuffled, m.connector, M / (scale * scale), width, vw * scale * scale);
  }
  function forward(ids, image, pos) {
    const src = doclingSources(ids, image, m, pos), S = src.length, length = pos + S;
    const tokens = Uint32Array.from(src, (_, i) => pos + i);
    let x = new Float32Array(S * width);
    src.forEach((id, row) => {
      const data = id < 0 ? image : m.embed, offset = (id < 0 ? -1 - id : id) * width;
      x.set(data.subarray(offset, offset + width), row * width);
    });
    const rms = (y, gamma, rows = S) => rmsNormRef(y, { rows, D: width, gamma, eps }).y;
    m.tb.forEach((l, i) => {
      const qkv = mm(rms(x, l.n1), l.qkv, S, (h + 2 * kv) * headDim, width);
      const cache = fusedQkvRopeRef(qkv, tokens, {
        S, Hq: h, Hkv: kv, headDim, maxSeq: m.maxSequence, posOffset: pos, theta,
        kCache: pos ? caches[i].kCache : undefined, vCache: pos ? caches[i].vCache : undefined,
      });
      caches[i] = cache;
      const k = liveCache(cache.kCache, kv, headDim, m.maxSequence, length);
      const v = liveCache(cache.vCache, kv, headDim, m.maxSequence, length);
      const o = attentionRef(cache.q, k, v, { S, Skv: length, Hq: h, Hkv: kv, D: headDim, causal: true });
      x = mm(mergeHeads(o, 1, h, S, headDim), l.out, S, width, width, { residual: x });
      const gu = mm(rms(x, l.n2), l.gu, S, 2 * ff, width);
      const act = Float32Array.from({ length: S * ff }, (_, j) => {
        const a = 2 * ff * Math.floor(j / ff) + j % ff;
        return silu(gu[a]) * gu[a + ff];
      });
      x = mm(act, l.down, S, width, ff, { residual: x });
    });
    const out = mm(rms(x.subarray((S - 1) * width), m.final, 1), m.embed, 1, m.vocab, width);
    position = length;
    return out;
  }
  return {
    path: wasm ? `wasm-${wasm.path}` : 'reference',
    encodeImages,
    prefill(ids, image) { return forward(ids, image, 0); },
    step(id) {
      if (!position) throw new Error('Call prefill before decode');
      return forward([id], null, position);
    },
  };
}

/** SegFormer-based Surya checkpoints (surya_det2 and surya_layout2). */
export function readSuryaDetection(config, tensors) {
  const numStages = config.num_encoder_blocks;
  const channels = Object.keys(config.id2label ?? {}).length;
  const { decoder_layer_hidden_size: projection, decoder_hidden_size: fusedWidth, layer_norm_eps: eps } = config;
  const fields = ['hidden_sizes', 'depths', 'mlp_ratios', 'sr_ratios', 'patch_sizes', 'strides', 'num_attention_heads'];
  if (config.model_type !== 'segformer' || !config.architectures?.includes('SegformerForRegressionMask') ||
      config.num_channels !== 3 || config.hidden_act !== 'gelu' || !config.reshape_last_stage ||
      !positive(numStages, channels, projection, fusedWidth) || !Number.isFinite(eps) || eps <= 0 ||
      !fields.every((key) => config[key]?.length === numStages && positive(...config[key]))) {
    throw new RangeError('Unsupported Surya SegFormer configuration');
  }
  const get = tensorReader(tensors);
  const affine = (name, n, ...input) => ({ w: get(name + '.weight', n, ...input), b: get(name + '.bias', n) });
  const norm = (name, width) => ({ g: get(name + '.weight', width), b: get(name + '.bias', width) });
  const prefix = 'segformer.encoder.';
  const stages = config.hidden_sizes.map((width, i) => {
    const input = i ? config.hidden_sizes[i - 1] : 3;
    const heads = config.num_attention_heads[i], ff = config.mlp_ratios[i] * width;
    const stride = config.strides[i], size = config.patch_sizes[i], reduction = config.sr_ratios[i];
    if (width % heads || size % 2 !== 1) throw new RangeError('Unsupported SegFormer stage geometry');
    const emb = prefix + `patch_embeddings.${i}.`;
    const layers = Array.from({ length: config.depths[i] }, (_, j) => {
      const base = prefix + `block.${i}.${j}.`, att = base + 'attention.self.', mlp = base + 'mlp.';
      return {
        n1: norm(base + 'layer_norm_1', width),
        query: affine(att + 'query', width, width),
        kv: {
          w: joinRows(get(att + 'key.weight', width, width), get(att + 'value.weight', width, width)),
          b: joinRows(get(att + 'key.bias', width), get(att + 'value.bias', width)),
        },
        reduce: reduction > 1 ? affine(att + 'sr', width, width, reduction, reduction) : null,
        reduceNorm: reduction > 1 ? norm(att + 'layer_norm', width) : null,
        out: affine(base + 'attention.output.dense', width, width),
        n2: norm(base + 'layer_norm_2', width),
        up: affine(mlp + 'dense1', ff, width),
        depthwise: affine(mlp + 'dwconv.dwconv', ff, 1, 3, 3),
        down: affine(mlp + 'dense2', width, ff),
      };
    });
    return {
      width, input, heads, ff, stride, size, reduction, layers,
      embed: affine(emb + 'proj', width, input, size, size),
      embedNorm: norm(emb + 'layer_norm', width),
      post: norm(prefix + `layer_norm.${i}`, width),
      project: affine(`decode_head.linear_c.${i}.proj`, projection, width),
    };
  });
  const mergeWidth = numStages * projection;
  const fuse = Float32Array.from(get('decode_head.linear_fuse.weight', fusedWidth, mergeWidth, 1, 1));
  const bn = norm('decode_head.batch_norm', fusedWidth);
  const mean = get('decode_head.batch_norm.running_mean', fusedWidth);
  const variance = get('decode_head.batch_norm.running_var', fusedWidth);
  const bias = Float32Array.from(bn.b);
  for (let i = 0; i < fusedWidth; i++) {
    // PyTorch BatchNorm2d uses its own default epsilon, independent of encoder LayerNorm.
    const gain = bn.g[i] / Math.sqrt(variance[i] + 1e-5);
    bias[i] -= mean[i] * gain;
    for (let j = 0; j < mergeWidth; j++) fuse[i * mergeWidth + j] *= gain;
  }
  const classifier = affine('decode_head.classifier', channels, fusedWidth, 1, 1);
  return { stages, eps, projection, fusedWidth, mergeWidth, fuse: { w: fuse, b: bias }, channels, classifier };
}

export function suryaGeometry(m, width, height) {
  if (!positive(width, height)) throw new RangeError('Invalid Surya image size');
  return m.stages.map((s) => {
    const w = Math.ceil(width / s.stride), h = Math.ceil(height / s.stride);
    const kw = Math.floor(w / s.reduction), kh = Math.floor(h / s.reduction);
    if (!kw || !kh) throw new RangeError('Image is smaller than the SegFormer attention reduction');
    const geometry = { width, height, w, h, kw, kh };
    width = w;
    height = h;
    return geometry;
  });
}

function convRows(input, affine, dims, spec) {
  const { width, height, w, h } = dims;
  const { channels, out, size, stride, pad, depthwise = false } = spec;
  const x = new Float32Array(w * h * (depthwise ? out : channels * size * size));
  for (let y = 0; y < h; y++) for (let p = 0; p < w; p++) {
    const row = y * w + p;
    for (let c = 0; c < channels; c++) {
      let sum = depthwise ? affine.b[c] : 0;
      for (let ky = 0; ky < size; ky++) for (let kx = 0; kx < size; kx++) {
        const sy = y * stride + ky - pad, sx = p * stride + kx - pad;
        if (sy < 0 || sx < 0 || sy >= height || sx >= width) continue;
        const k = (c * size + ky) * size + kx;
        const value = input[(sy * width + sx) * channels + c];
        if (depthwise) sum += value * affine.w[k];
        else x[row * channels * size * size + k] = value;
      }
      if (depthwise) x[row * out + c] = gelu(sum);
    }
  }
  return depthwise ? x : linear(x, affine.w, w * h, out, channels * size * size, { bias: affine.b, wasm: spec.wasm });
}

function splitPlane(x, S, H, D, part = 0, stride = H * D) {
  const output = new Float32Array(S * H * D);
  for (let h = 0; h < H; h++) for (let s = 0; s < S; s++) {
    const from = s * stride + part + h * D;
    output.set(x.subarray(from, from + D), (h * S + s) * D);
  }
  return output;
}

function orderChannels(x, S, C) {
  const y = new Float32Array(x.length);
  for (let s = 0; s < S; s++) for (let c = 0; c < C; c++) y[s * C + c] = x[c * S + s];
  return y;
}

export function suryaDetectionReference(config, tensors, { wasm } = {}) {
  const model = readSuryaDetection(config, tensors);
  const mm = (x, a, M, N, K, args) => linear(x, a.w, M, N, K, { wasm, bias: a.b, ...args });
  return (pixels, { width, height }) => {
    const geometries = suryaGeometry(model, width, height);
    if (!(pixels instanceof Float32Array) || pixels.length !== 3 * width * height) throw new RangeError('Expected normalized RGB in CHW order');
    const { w: wo, h: ho } = geometries[0], { projection: P, mergeWidth, fusedWidth, channels, eps } = model;
    const merged = new Float32Array(wo * ho * mergeWidth);
    let x = orderChannels(pixels, width * height, 3);
    model.stages.forEach((stage, i) => {
      const { w, h, kw, kh } = geometries[i];
      const { width: C, heads: H, ff: F, stride, size, reduction: sr } = stage;
      const S = w * h, K = kw * kh, D = C / H;
      const ln = (a, n, rows = S) => layerNormRef(a, { rows, D: C, gamma: n.g, beta: n.b, eps }).y;
      x = ln(convRows(x, stage.embed, geometries[i],
        { channels: stage.input, out: C, size, stride, pad: size >> 1, wasm }), stage.embedNorm);
      for (const layer of stage.layers) {
        const a = ln(x, layer.n1);
        const q = splitPlane(mm(a, layer.query, S, C, C), S, H, D);
        const z = layer.reduce ? ln(convRows(a, layer.reduce, { width: w, height: h, w: kw, h: kh },
          { channels: C, out: C, size: sr, stride: sr, pad: 0, wasm }), layer.reduceNorm, K) : a;
        const packed = mm(z, layer.kv, K, 2 * C, C);
        const k = splitPlane(packed, K, H, D, 0, 2 * C), v = splitPlane(packed, K, H, D, C, 2 * C);
        const o = attentionRef(q, k, v, { S, Skv: K, Hq: H, D });
        x = mm(mergeHeads(o, 1, H, S, D), layer.out, S, C, C, { residual: x });
        const up = mm(ln(x, layer.n2), layer.up, S, F, C);
        const act = convRows(up, layer.depthwise, { width: w, height: h, w, h },
          { channels: F, out: F, size: 3, stride: 1, pad: 1, depthwise: true });
        x = mm(act, layer.down, S, C, F, { residual: x });
      }
      x = ln(x, stage.post);
      const project = mm(x, stage.project, S, P, C);
      const spatial = mergeHeads(project, 1, S, P, 1);
      const scaled = resizeRef(spatial, { H: h, W: w, Ho: ho, Wo: wo, planes: P });
      const offset = (model.stages.length - 1 - i) * P;
      for (let s = 0; s < wo * ho; s++) for (let c = 0; c < P; c++) merged[s * mergeWidth + offset + c] = scaled[c * wo * ho + s];
    });
    const z = mm(merged, model.fuse, wo * ho, fusedWidth, mergeWidth, { activation: (x) => Math.max(0, x) });
    const y = mm(z, model.classifier, wo * ho, channels, fusedWidth, { activation: (x) => 1 / (1 + Math.exp(-x)) });
    return { width: wo, height: ho, channels, heatmaps: mergeHeads(y, 1, wo * ho, channels, 1) };
  };
}

function readSuryaStack(config, prefix, get) {
  const { hidden_size: width, intermediate_size: ff, num_attention_heads: h, num_key_value_heads: kv,
    head_dim: D, encoder_hidden_size: crossWidth, vocab_size: vocab, num_hidden_layers: depth,
    rms_norm_eps: eps, rope_theta: theta, causal } = config;
  if (!positive(width, ff, h, kv, D, crossWidth, vocab, depth) || D % 2 || h % kv || width !== h * D ||
      config.attention_bias || config.hidden_activation !== 'gelu_pytorch_tanh' ||
      ![eps, theta].every((v) => Number.isFinite(v) && v > 0) || typeof causal !== 'boolean') {
    throw new RangeError(`Unsupported Surya ${prefix} configuration`);
  }
  const base = prefix + '.model.';
  const att = (name, input) => ({
    q: get(name + 'q_proj.weight', width, width),
    kv: joinRows(get(name + 'k_proj.weight', kv * D, input), get(name + 'v_proj.weight', kv * D, input)),
    out: get(name + 'o_proj.weight', width, width), bias: get(name + 'o_proj.bias', width),
  });
  const gamma = (name) => get(name + '.weight', width).map((w) => w + 1);
  const layers = Array.from({ length: depth }, (_, i) => {
    const p = base + `layers.${i}.`;
    const cross = config.cross_attn_layers.includes(i), self = config.self_attn_layers.includes(i);
    const attention = self ? att(p + 'temporal_block.', width) : null;
    const mlp = p + 'mlp_block.';
    return {
      cross: cross ? att(p + 'cross_attn_block.', crossWidth) : null,
      cn: cross ? gamma(p + 'cross_pre_norm') : null,
      self: attention ? { ...attention, qkv: joinRows(attention.q, attention.kv) } : null,
      sn: self ? gamma(p + 'temporal_pre_norm') : null,
      rn: gamma(p + 'channel_pre_norm'),
      gu: joinRows(get(mlp + 'gate_proj.weight', ff, width), get(mlp + 'up_proj.weight', ff, width)),
      down: get(mlp + 'down_proj.weight', width, ff),
    };
  });
  return { width, ff, h, kv, D, crossWidth, vocab, eps, theta, layers, causal,
    embed: get(base + 'embed_tokens.weight', vocab, width), final: gamma(base + 'final_norm') };
}

export function readSuryaRecognition(config, tensors) {
  const { encoder: v, decoder, text_encoder: text } = config;
  if (config.model_type !== 'vision-encoder-decoder' || !config.architectures?.includes('OCREncoderDecoderModel') ||
      v?.model_type !== 'donut-swin' || !v.use_absolute_embeddings || v.num_channels !== 3 ||
      v.hidden_act !== 'gelu' || !decoder?.causal || text?.causal ||
      !positive(...(v.image_size ?? []), v.patch_size, v.embed_dim, v.window_size, v.encoder_length, text?.query_token_count) ||
      !v.depths?.length || v.depths.length !== v.num_heads?.length || v.depths.length !== v.num_kv_heads?.length) {
    throw new RangeError('Expected Surya rec2 Donut-Swin and learned-query encoder-decoder');
  }
  const [height, width] = v.image_size, size = v.patch_size, window = v.window_size;
  const get = tensorReader(tensors);
  const conv = 'encoder.embeddings.patch_embeddings.projection';
  const aff = (p, n, k, bias = true) => ({ w: get(p + '.weight', n, k), b: bias ? get(p + '.bias', n) : null });
  const norm = (p, d) => ({ g: get(p + '.weight', d), b: get(p + '.bias', d) });
  const stem = {
    w: get(conv + '.weight', v.embed_dim, 3, size, size),
    b: get(conv + '.bias', v.embed_dim),
    norm: norm('encoder.embeddings.norm', v.embed_dim),
  };
  let sw = Math.ceil(width / size), sh = Math.ceil(height / size);
  const position = get('encoder.embeddings.position_embeddings', 1, sw * sh + 1, v.embed_dim);
  const stages = v.depths.map((depth, i) => {
    const C = v.embed_dim * 2 ** i, heads = v.num_heads[i], kv = v.num_kv_heads[i];
    const D = C / heads, ff = C * v.mlp_ratio, kw = kv * D;
    const stage = `encoder.encoder.layers.${i}.`;
    if (!positive(C, heads, D, kv, ff, depth) || heads % kv || Math.min(sh, sw) < window) {
      throw new RangeError('Unsupported Surya Swin window geometry');
    }
    const layers = Array.from({ length: depth }, (_, j) => {
      const p = stage + `blocks.${j}.`, self = p + 'attention.self.';
      const q = aff(self + 'query', C, C, v.qkv_bias);
      const k = aff(self + 'key', kw, C, v.qkv_bias);
      const val = aff(self + 'value', kw, C, v.qkv_bias);
      return {
        n1: norm(p + 'layernorm_before', C), n2: norm(p + 'layernorm_after', C),
        qkv: { w: joinRows(q.w, k.w, val.w), b: v.qkv_bias ? joinRows(q.b, k.b, val.b) : null },
        bias: get(self + 'relative_position_bias_table', (2 * window - 1) ** 2, heads),
        out: aff(p + 'attention.output.dense', C, C),
        up: aff(p + 'intermediate.dense', ff, C), down: aff(p + 'output.dense', C, ff),
        shift: j % 2 && Math.min(sh, sw) > window ? window >> 1 : 0,
      };
    });
    let downsample;
    const result = { width: sw, height: sh, C, heads, kv, D, ff, layers };
    if (i + 1 < v.depths.length) {
      downsample = { norm: norm(stage + 'downsample.norm', 4 * C),
        reduce: aff(stage + 'downsample.reduction', 2 * C, 4 * C, false) };
      sw = Math.ceil(sw / 2);
      sh = Math.ceil(sh / 2);
    }
    return { ...result, downsample };
  });
  const visEnd = get('encoder.position_embeddings', 1, v.encoder_length, v.hidden_size);
  const learned = readSuryaStack(text, 'text_encoder', get);
  const language = readSuryaStack(decoder, 'decoder', get);
  if (v.hidden_size !== stages.at(-1).C || sw * sh > v.encoder_length ||
      text.query_token_count > learned.vocab || learned.crossWidth !== v.hidden_size ||
      language.crossWidth !== learned.width) throw new RangeError('Incompatible Surya recognition stages');
  return {
    height, width, size, stem, position, visEnd, stages, window, eps: v.layer_norm_eps,
    learned, language, queries: text.query_token_count,
    lmHead: get('decoder.lm_head.weight', language.vocab, language.width),
  };
}

function addPosition(x, weights) {
  return x.map((v, i) => v + weights[i]);
}

function windowRows(x, width, height, C, window, shift) {
  const w = Math.ceil(width / window), h = Math.ceil(height / window);
  const rows = new Float32Array(w * h * window * window * C);
  for (let b = 0; b < w * h; b++) for (let i = 0; i < window * window; i++) {
    const y = (Math.floor(b / w) * window + Math.floor(i / window) + shift) % (h * window);
    const p = (b % w * window + i % window + shift) % (w * window);
    if (y >= height || p >= width) continue;
    const src = (y * width + p) * C;
    rows.set(x.subarray(src, src + C), (b * window * window + i) * C);
  }
  return rows;
}

function restoreWindowRows(x, width, height, C, window, shift) {
  const w = Math.ceil(width / window), h = Math.ceil(height / window);
  const result = new Float32Array(width * height * C);
  for (let y = 0; y < height; y++) for (let p = 0; p < width; p++) {
    const gy = (y + h * window - shift) % (h * window), gx = (p + w * window - shift) % (w * window);
    const win = Math.floor(gy / window) * w + Math.floor(gx / window);
    const src = ((win * window + gy % window) * window + gx % window) * C;
    result.set(x.subarray(src, src + C), (y * width + p) * C);
  }
  return result;
}

function windowAttention(x, stage, window, shift, bias) {
  const { C, heads, kv, D } = stage, K = kv * D, stride = C + 2 * K;
  const S = window * window, w = Math.ceil(stage.width / window), h = Math.ceil(stage.height / window);
  const result = new Float32Array(w * h * S * C);
  const region = (pos, size) => pos < size - window ? 0 : pos < size - shift ? 1 : 2;
  for (let tile = 0; tile < w * h; tile++) {
    const y0 = Math.floor(tile / w) * window, x0 = tile % w * window;
    const patchZone = (t) => 3 * region(y0 + Math.floor(t / window), h * window) + region(x0 + t % window, w * window);
    for (let j = 0; j < heads; j++) for (let t = 0; t < S; t++) {
      const query = (tile * S + t) * stride + j * D;
      const out = (tile * S + t) * C + j * D;
      const kvHead = (j % kv) * D;
      const acc = new Float64Array(D);
      let max = -Infinity, sum = 0;
      for (let s = 0; s < S; s++) {
        const key = (tile * S + s) * stride + C + kvHead;
        let dot = 0;
        for (let d = 0; d < D; d++) dot += x[query + d] * x[key + d];
        const dy = Math.floor(t / window) - Math.floor(s / window) + window - 1;
        const dx = t % window - s % window + window - 1;
        const score = dot / Math.sqrt(D) + bias[(dy * (2 * window - 1) + dx) * heads + j] -
          (shift && patchZone(t) !== patchZone(s) ? 100 : 0);
        const nextMax = Math.max(max, score), decay = Math.exp(max - nextMax), mass = Math.exp(score - nextMax);
        for (let d = 0; d < D; d++) acc[d] = acc[d] * decay + x[key + K + d] * mass;
        max = nextMax;
        sum = sum * decay + mass;
      }
      for (let d = 0; d < D; d++) result[out + d] = acc[d] / sum;
    }
  }
  return result;
}

function mergeSwinPatches(x, width, height, C) {
  const w = Math.ceil(width / 2), h = Math.ceil(height / 2);
  const rows = new Float32Array(w * h * 4 * C);
  for (let y = 0; y < h; y++) for (let p = 0; p < w; p++) for (let i = 0; i < 4; i++) {
    const row = 2 * y + i % 2, col = 2 * p + (i >> 1);
    if (row >= height || col >= width) continue;
    const src = (row * width + col) * C;
    rows.set(x.subarray(src, src + C), ((y * w + p) * 4 + i) * C);
  }
  return rows;
}

function encodeSwin(m, pixels, mm, wasm) {
  const { width, height, size, stem, position, visEnd, stages, window, eps } = m;
  if (!(pixels instanceof Float32Array) || pixels.length !== 3 * width * height) {
    throw new RangeError(`Expected normalized Surya line pixels [3, ${height}, ${width}]`);
  }
  const { width: w, height: h, C } = stages[0];
  const ln = (x, n, D) => layerNormRef(x, { rows: x.length / D, D, gamma: n.g, beta: n.b, eps }).y;
  let x = convRows(orderChannels(pixels, width * height, 3), stem, { width, height, w, h },
    { channels: 3, out: C, size, stride: size, pad: 0, wasm });
  x = addPosition(ln(x, stem.norm, C), position);
  for (const stage of stages) {
    const { width, height, C, D, heads, kv, layers, ff, downsample } = stage;
    const S = width * height;
    for (const l of layers) {
      const rows = windowRows(ln(x, l.n1, C), width, height, C, window, l.shift);
      const qkv = mm(rows, l.qkv, rows.length / C, (heads + 2 * kv) * D, C);
      const attn = windowAttention(qkv, stage, window, l.shift, l.bias);
      x = mm(restoreWindowRows(attn, width, height, C, window, l.shift), l.out, S, C, C, { residual: x });
      const up = mm(ln(x, l.n2, C), l.up, S, ff, C, { activation: gelu });
      x = mm(up, l.down, S, C, ff, { residual: x });
    }
    if (downsample) {
      const packed = mergeSwinPatches(x, width, height, C);
      x = mm(ln(packed, downsample.norm, 4 * C), downsample.reduce, packed.length / (4 * C), 2 * C, 4 * C);
    }
  }
  return addPosition(x, visEnd);
}

function suryaStack(stack, mm, memory, capacity) {
  const { width, D, h, kv, eps, theta, ff, layers, crossWidth, causal } = stack;
  const kWidth = kv * D, crossRows = memory.length / crossWidth;
  const local = [];
  const cross = layers.map(({ cross }) => {
    if (!cross) return null;
    const z = mm(memory, { w: cross.kv }, crossRows, 2 * kWidth, crossWidth);
    return {
      k: splitPlane(z, crossRows, kv, D, 0, 2 * kWidth),
      v: splitPlane(z, crossRows, kv, D, kWidth, 2 * kWidth),
    };
  });
  return (ids, pos) => {
    const S = ids.length, len = pos + S;
    if (!S || len > capacity) throw new RangeError('Surya token count exceeds KV capacity');
    const positions = Uint32Array.from(ids, (_, row) => pos + row);
    const norm = (x, gamma) => rmsNormRef(x, { rows: S, D: width, gamma, eps }).y;
    let x = new Float32Array(S * width);
    for (let row = 0; row < S; row++) {
      const id = ids[row];
      if (!Number.isInteger(id) || id < 0 || id >= stack.vocab) throw new RangeError('Invalid Surya token ID');
      x.set(stack.embed.subarray(id * width, (id + 1) * width), row * width);
    }
    layers.forEach((l, i) => {
      const original = x;
      if (l.cross) {
        const query = mm(norm(x, l.cn), { w: l.cross.q }, S, width, width);
        const att = attentionRef(splitPlane(query, S, h, D), cross[i].k, cross[i].v, { S, Skv: crossRows, Hq: h, Hkv: kv, D });
        x = mm(mergeHeads(att, 1, h, S, D), { w: l.cross.out, b: l.cross.bias }, S, width, width, { residual: original });
      }
      if (l.self) {
        const qkv = mm(norm(x, l.sn), { w: l.self.qkv }, S, width + 2 * kWidth, width);
        const cache = fusedQkvRopeRef(qkv, positions, { S, Hq: h, Hkv: kv, headDim: D, theta,
          maxSeq: capacity, posOffset: pos, kCache: pos ? local[i].kCache : undefined, vCache: pos ? local[i].vCache : undefined });
        local[i] = cache;
        const k = liveCache(cache.kCache, kv, D, capacity, len), v = liveCache(cache.vCache, kv, D, capacity, len);
        const att = attentionRef(cache.q, k, v, { S, Skv: len, Hq: h, Hkv: kv, D, causal });
        x = mm(mergeHeads(att, 1, h, S, D), { w: l.self.out, b: l.self.bias }, S, width, width, { residual: original });
      }
      const gu = mm(norm(x, l.rn), { w: l.gu }, S, 2 * ff, width);
      const act = Float32Array.from({ length: S * ff }, (_, j) => {
        const a = 2 * ff * Math.floor(j / ff) + j % ff;
        return geluTanh(gu[a]) * gu[a + ff];
      });
      x = mm(act, { w: l.down }, S, width, ff, { residual: x });
    });
    return norm(x, stack.final);
  };
}

export function suryaRecognitionReference(config, tensors, { maxSequence = 256, wasm } = {}) {
  const model = readSuryaRecognition(config, tensors);
  if (!positive(maxSequence)) throw new RangeError('Invalid Surya KV capacity');
  const mm = (x, a, M, N, K, options) => linear(x, a.w, M, N, K, { wasm, bias: a.b, ...options });
  let decode, position = 0;
  const logits = (x) => mm(x.subarray(x.length - model.language.width), { w: model.lmHead },
    1, model.language.vocab, model.language.width);
  return {
    path: wasm ? `wasm-${wasm.path}` : 'reference',
    encodeLine(pixels) {
      const vision = encodeSwin(model, pixels, mm, wasm);
      const queries = Uint32Array.from({ length: model.queries }, (_, i) => i);
      return suryaStack(model.learned, mm, vision, model.queries)(queries, 0);
    },
    prefill(ids, image) {
      if (!(image instanceof Float32Array) || image.length !== model.queries * model.learned.width) {
        throw new RangeError('Expected Surya learned query states');
      }
      const next = suryaStack(model.language, mm, image, maxSequence);
      const result = logits(next(ids, 0));
      decode = next;
      position = ids.length;
      return result;
    },
    step(id) {
      if (!decode) throw new Error('Call Surya prefill before decode');
      const result = logits(decode([id], position));
      position++;
      return result;
    },
  };
}

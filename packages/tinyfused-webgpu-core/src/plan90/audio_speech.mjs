// SPDX-License-Identifier: MIT
// Both backends implement the same unmasked encoder graphs.
const positive = n => Number.isSafeInteger(n) && n > 0;
const only = (inputs, keys) => Object.keys(inputs).length === keys.length && keys.every(k => Object.hasOwn(inputs, k));
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const viewType = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const viewLength = Object.getOwnPropertyDescriptor(typedArray, 'length').get;

function exactF32(arr, n) {
  return arr instanceof Float32Array && viewType.call(arr) === 'Float32Array' &&
    arr.length === n && viewLength.call(arr) === n;
}

function validInput(arr, n) {
  if (!exactF32(arr, n)) return false;
  for (let i = 0; i < n; i++) if (!Number.isFinite(arr[i])) return false;
  return true;
}

function encoder(d, heads, dh, mlp, layers, tokens, eps) {
  return [d, heads, dh, mlp, layers, tokens].every(positive) &&
    d === heads * dh && d % 4 === 0 && mlp % 4 === 0 && tokens <= 2048 && Number.isFinite(eps) && eps > 0;
}

function tinyPack(tfw) {
  const c = tfw.config;
  return tfw.manifest?.version === 1 && !('format' in tfw.manifest) &&
    c.n_mels === 80 && c.enc_max_pos === 1500 && c.enc_d === 384 && c.enc_layers === 4 &&
    c.enc_heads === 6 && c.enc_head_dim === 64 && c.enc_mlp_dim === 1536 && c.ln_eps === 1e-5;
}

// Adapters may be newer than their installed core. Bind the limit to each
// actual engine, keeping both the registry and function keys unchanged.
const whisperMaxBatch = 32;
export function markWhisperBatch(engine) {
  return Object.defineProperty(engine, 'whisperMaxBatch', { value: whisperMaxBatch });
}

export function checkWhisper(tfw, inputs, limits) {
  const c = tfw.config;
  const { B, T, mel } = inputs;
  if (tfw.arch !== 'asr_ext_hf_whisper' || c.mode !== 2 ||
      (c.activation_function !== undefined && c.activation_function !== 'gelu') ||
      c.use_weighted_layer_sum || c.pruned_heads || c.has_decoder !== 0 || c.has_lm_head !== 0 || c.has_cls_head !== 0 ||
      !encoder(c.enc_d, c.enc_heads, c.enc_head_dim, c.enc_mlp_dim, c.enc_layers, c.enc_max_pos, c.ln_eps) ||
      c.enc_has_pos !== 1 || !positive(c.n_mels) || c.n_mels % 4 !== 0 || T !== 2 * c.enc_max_pos ||
      !positive(B) || B > whisperMaxBatch || (B !== 1 && !tinyPack(tfw)) ||
      !only(inputs, ['B', 'T', 'mel']) || !validInput(mel, B * c.n_mels * T)) {
    throw new Error('Unsupported Whisper encoder configuration or mel input');
  }

  // Eight Tiny rows use 73,728,000 bytes for the widest MLP activation.
  // Bound scratch on both backends and honor both GPU storage limits.
  const limit = Math.min(limits?.maxBufferSize ?? Infinity, limits?.maxStorageBufferBindingSize ?? Infinity);
  const bytes = c.enc_max_pos * Math.max(c.enc_mlp_dim, 3 * c.enc_d) * 4;
  const rows = Math.min(8, Math.floor(limit / bytes));
  if (!(rows >= 1)) throw new RangeError('Whisper row exceeds device buffer limit');
  if (B <= rows) return;

  // Later chunks must not observe caller mutations during GPU readback
  // or scratch writes to an input view backed by WASM memory.
  const source = new Float32Array(mel);
  const width = c.enc_max_pos * c.enc_d, stride = T * c.n_mels;
  const output = new Float32Array(B * width);
  const chunks = [];
  for (let start = 0; start < B; start += rows) {
    const n = Math.min(rows, B - start);
    chunks.push({
      input: { B: n, T, mel: source.subarray(start * stride, (start + n) * stride) },
      write(values) {
        if (!exactF32(values, n * width)) throw new Error('Invalid Whisper chunk output');
        output.set(values, start * width);
      },
    });
  }
  return { chunks, output };
}

export function checkAst(tfw, inputs) {
  const c = tfw.config;
  const { B, H, W } = inputs;
  // Only the FP32 AudioSet export has a dynamic leading axis. The other
  // mixed packs omit format. Never interpret an unknown tag as FP16.
  const fp32 = tfw.manifest?.format === 'plan90_ast_fp32';
  const batchOK = fp32
    ? tfw.manifest.version === 2 && positive(B) && B <= 32 &&
      H === 128 && W === 1024 && c.patch_h === 16 && c.stride_h === 10 && c.stride_w === 10 &&
      c.d_model === 768 && c.num_layers === 12 && c.num_heads === 12 && c.mlp_dim === 3072 &&
      c.ln_eps === 1e-12 && c.num_classes === 527
    : B === 1 && !('format' in (tfw.manifest ?? {}));
  if (tfw.arch !== 'ast' || c.mode !== 1 || c.model_type !== 'audio-spectrogram-transformer' ||
      c.pruned_heads || c.qkv_bias !== 1 || c.hidden_act !== 'gelu' || c.has_head !== 1 || c.has_head_ln !== 1 ||
      !encoder(c.d_model, c.num_heads, c.head_dim, c.mlp_dim, c.num_layers, c.max_pos, c.ln_eps) ||
      ![H, W, c.patch_h, c.patch_w, c.stride_h, c.stride_w, c.num_classes].every(positive) ||
      c.num_classes_pad !== Math.ceil(c.num_classes / 8) * 8 ||
      H !== c.num_mel_bins || W !== c.max_length || c.patch_h !== c.patch_w || c.patch_h > H || c.patch_w > W ||
      c.max_pos !== 2 + (Math.floor((H - c.patch_h) / c.stride_h) + 1) *
                        (Math.floor((W - c.patch_w) / c.stride_w) + 1) ||
      !batchOK || !only(inputs, ['B', 'H', 'W', 'spec']) || !validInput(inputs.spec, B * H * W)) {
    throw new Error('Unsupported AST classifier configuration or spectrogram input');
  }
}

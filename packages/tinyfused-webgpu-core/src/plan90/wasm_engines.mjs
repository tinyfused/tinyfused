// SPDX-License-Identifier: MIT
import { prepareDetr } from './detr_inputs.mjs';
// All 15 Plan-90 model families running on @tinyfused/webgpu-core's WASM SIMD128 (and scalar) engine,
// consuming the exact same `.tfw` + `.tfw.json` binary weight files shared with CUDA, Metal, and WebGPU.

import { flan16Batches } from '../wasm/encoder.mjs';
import { prepareCnn, snapshotCnnConfig, swinMatrix } from './image_storage.mjs';
import { checkSamBlock0, markSamBlock0, samImageMatrix } from './sam_image.mjs';
import {
  WasmPlan90Ops,
  applyActVal,
  geluExact,
  geluTanh,
  quickGelu,
  relu,
  sigmoid,
  silu,
} from './wasm_ops.mjs';
import { preparePatchTst } from './patchtst.mjs';
import { markChronosBolt, runBoltWasm } from './chronos_bolt.mjs';
import { checkAst, checkWhisper, markWhisperBatch } from './audio_speech.mjs';

import { tryVitPair } from './vit_mlp.mjs';

const actVit = (x, t) => (t === 1 ? quickGelu(x) : t === 2 ? geluTanh(x) : geluExact(x));
const actTe = (x, t) => (t === 3 ? relu(x) : t === 2 ? silu(x) : t === 1 ? geluTanh(x) : geluExact(x));

function splitQKV(qkv, M, D, Dkv = D) {
  const stride = D + 2 * Dkv;
  const q = new Float32Array(M * D);
  const k = new Float32Array(M * Dkv);
  const v = new Float32Array(M * Dkv);
  for (let m = 0; m < M; m++) {
    const s = m * stride;
    q.set(qkv.subarray(s, s + D), m * D);
    k.set(qkv.subarray(s + D, s + D + Dkv), m * Dkv);
    v.set(qkv.subarray(s + D + Dkv, s + stride), m * Dkv);
  }
  return [q, k, v];
}

function addInPlace(dst, src, scale = 1) {
  if (scale === 1) {
    for (let i = 0; i < dst.length; i++) dst[i] += src[i];
  } else {
    for (let i = 0; i < dst.length; i++) dst[i] += src[i] * scale;
  }
}

function addResidualLS(res, delta, ls, M, D) {
  for (let m = 0; m < M; m++) {
    const o = m * D;
    for (let d = 0; d < D; d++) res[o + d] += delta[o + d] * ls[d];
  }
}

function nchwToPatches(pixels, B, H, W, P, Kpad) {
  const Hp = Math.floor(H / P), Wp = Math.floor(W / P), Np = Hp * Wp, Kraw = 3 * P * P;
  const out = new Float32Array(B * Np * Kpad);
  for (let b = 0; b < B; b++) {
    for (let py = 0; py < Hp; py++) {
      for (let px = 0; px < Wp; px++) {
        const dst = ((b * Hp + py) * Wp + px) * Kpad;
        let k = 0;
        for (let c = 0; c < 3; c++) {
          for (let ky = 0; ky < P; ky++) {
            const iy = py * P + ky;
            for (let kx = 0; kx < P; kx++) {
              out[dst + k++] = pixels[((b * 3 + c) * H + iy) * W + (px * P + kx)];
            }
          }
        }
      }
    }
  }
  return { data: out, Hp, Wp, Np, Kraw };
}

function swigluAct(x, M, N) {
  const out = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    const i0 = m * 2 * N, o0 = m * N;
    for (let n = 0; n < N; n++) out[o0 + n] = silu(x[i0 + n]) * x[i0 + N + n];
  }
  return out;
}

function gegluTanhAct(x, M, N) {
  const out = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    const i0 = m * 2 * N, o0 = m * N;
    for (let n = 0; n < N; n++) out[o0 + n] = geluTanh(x[i0 + n]) * x[i0 + N + n];
  }
  return out;
}

function normRow(ops, x, w, b, M, D, isRms, eps) {
  return isRms ? ops.rmsNorm(x, w, M, D, eps) : ops.layerNorm(x, w, b, M, D, eps);
}

// =========================================================================
// 1. ViT Plan-90 (CLIP/SigLIP text towers, ViT cls, DINOv3 2D RoPE + regs + SwiGLU)
// =========================================================================
// The SDK verifies both digests. Restrict the shorter path to the exact
// image layout and CLS-only head, never text, registers or dense outputs.
function vitClsProfile(tfw, { B, H, W, pixel_values }) {
  const c = tfw.config;
  return tfw.arch === 'vit_cls' && tfw.manifest?.format === 'plan90_vit_fp32' &&
    Number.isInteger(B) && B >= 1 && B <= 32 && H === 224 && W === 224 &&
    pixel_values instanceof Float32Array && pixel_values.length === B * 3 * H * W &&
    c.patch_size === 16 && c.patch_k_raw === 768 && c.patch_k_pad === 768 &&
    c.hidden_dim === 768 && c.num_heads === 12 && c.head_dim === 64 && c.num_layers === 12 &&
    c.mlp_dim === 3072 && c.ln_eps === 1e-12 && c.has_cls_token === 1 && c.num_register_tokens === 0 &&
    c.has_pos_embed === 1 && c.has_rope_2d === 0 && c.is_text === 0 && c.is_causal === 0 &&
    c.has_pre_ln === 0 && c.has_post_ln === 1 && c.has_layerscale === 0 && c.use_gated_mlp === 0 &&
    c.act_type === 0 && c.has_patch_bias === 1 && c.head_type === 5 && c.has_visual_proj === 1 &&
    c.has_head_bias === 1 && c.proj_dim === 1000 && c.proj_dim_pad === 1000;
}

function gatherCls(x, B, S, D) {
  const cls = new Float32Array(B * D);
  for (let b = 0; b < B; b++) cls.set(x.subarray(b * S * D, b * S * D + D), b * D);
  return cls;
}

function vitProjection(ops, cls, x, w, bias, rows, k, n) {
  return cls ? ops.linear(x, w, bias, rows, k, n, k, n, false, true)
    : ops.linear(x, w, bias, rows, k, n);
}

export function runVitPlan90(tfw, inputs, ops) {
  const clsOnly = ops.vitFmaReady === true;
  if (clsOnly && !vitClsProfile(tfw, inputs)) throw new RangeError('ViT FMA requires the FP32 CLS profile');
  const c = tfw.config;
  const D = c.hidden_dim, L = c.num_layers, H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim;
  const eps = c.ln_eps ?? 1e-6;
  let B, S, Hp = 0, Wp = 0, Np = 0, x;

  if (c.is_text) {
    const ids = inputs.input_ids;
    B = inputs.B; S = inputs.S;
    const tokW = tfw.f16('tok_embed', c.vocab_size * D);
    const posW = tfw.f32('pos_embed', c.max_pos * D);
    x = new Float32Array(B * S * D);
    for (let b = 0; b < B; b++) {
      for (let s = 0; s < S; s++) {
        const tid = Math.max(0, Math.min(c.vocab_size - 1, ids[b * S + s]));
        const pid = Math.min(s, c.max_pos - 1);
        const dst = (b * S + s) * D;
        for (let d = 0; d < D; d++) x[dst + d] = tokW[tid * D + d] + posW[pid * D + d];
      }
    }
  } else {
    B = inputs.B;
    const { data: patches, Hp: hp, Wp: wp, Np: np } = nchwToPatches(inputs.pixel_values, B, inputs.H, inputs.W, c.patch_size, c.patch_k_pad);
    Hp = hp; Wp = wp; Np = np;
    const pw = tfw.f16('patch.w', D * c.patch_k_pad);
    const pb = c.has_patch_bias ? tfw.f32('patch.b', D) : null;
    const pProj = ops.linear(patches, pw, pb, B * Np, c.patch_k_pad, D);
    const nPref = (c.has_cls_token || 0) + (c.num_register_tokens || 0);
    S = nPref + Np;
    const clsTok = c.has_cls_token ? tfw.f32('cls_token', D) : null;
    const regTok = c.num_register_tokens > 0 ? tfw.f32('reg_tokens', c.num_register_tokens * D) : null;
    const posEmb = c.has_pos_embed ? tfw.f32('pos_embed', S * D) : null;
    x = new Float32Array(B * S * D);
    for (let b = 0; b < B; b++) {
      for (let s = 0; s < S; s++) {
        const dst = (b * S + s) * D;
        if (c.has_cls_token && s === 0) x.set(clsTok, dst);
        else if (s < nPref) x.set(regTok.subarray((s - c.has_cls_token) * D, (s - c.has_cls_token + 1) * D), dst);
        else x.set(pProj.subarray((b * Np + s - nPref) * D, (b * Np + s - nPref + 1) * D), dst);
        if (posEmb) for (let d = 0; d < D; d++) x[dst + d] += posEmb[s * D + d];
      }
    }
    if (c.has_pre_ln) x = ops.layerNorm(x, tfw.f32('pre_ln.w', D), tfw.f32('pre_ln.b', D), B * S, D, eps);
  }

  let ropeCos = null, ropeSin = null;
  if (c.has_rope_2d) {
    const half = Dh >> 1, qtr = Dh >> 2, theta = c.rope_theta ?? 100.0;
    const invF = new Float32Array(qtr);
    for (let i = 0; i < qtr; i++) invF[i] = 1 / Math.pow(theta, (4 * i) / Dh);
    ropeCos = new Float32Array(Np * half);
    ropeSin = new Float32Array(Np * half);
    for (let py = 0; py < Hp; py++) {
      const cy = 2 * (py + 0.5) / Hp - 1;
      for (let px = 0; px < Wp; px++) {
        const cx = 2 * (px + 0.5) / Wp - 1;
        const p = py * Wp + px;
        for (let i = 0; i < qtr; i++) {
          const ay = 2 * Math.PI * cy * invF[i], ax = 2 * Math.PI * cx * invF[i];
          ropeCos[p * half + i] = Math.cos(ay); ropeSin[p * half + i] = Math.sin(ay);
          ropeCos[p * half + qtr + i] = Math.cos(ax); ropeSin[p * half + qtr + i] = Math.sin(ax);
        }
      }
    }
  }

  const M = B * S;
  const nPref = (c.has_cls_token || 0) + (c.num_register_tokens || 0);
  for (let l = 0; l < L; l++) {
    const p = `L${l}.`;
    const xn = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), M, D, eps);
    const qkv = ops.linear(xn, tfw.f16(`${p}qkv.w`, 3 * D * D), tfw.f32(`${p}qkv.b`, 3 * D), M, D, 3 * D);
    const [q, k, v] = splitQKV(qkv, M, D, D);
    if (c.has_rope_2d) {
      const half = Dh >> 1;
      for (let b = 0; b < B; b++) {
        for (let patch = 0; patch < Np; patch++) {
          const s = nPref + patch;
          for (let h = 0; h < H; h++) {
            const base = (b * S + s) * D + h * Dh;
            for (let d = 0; d < half; d++) {
              const cc = ropeCos[patch * half + d], sn = ropeSin[patch * half + d];
              const q0 = q[base + d], q1 = q[base + half + d];
              q[base + d] = q0 * cc - q1 * sn; q[base + half + d] = q1 * cc + q0 * sn;
              const k0 = k[base + d], k1 = k[base + half + d];
              k[base + d] = k0 * cc - k1 * sn; k[base + half + d] = k1 * cc + k0 * sn;
            }
          }
        }
      }
    }
    let attn = ops.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh), { causal: !!c.is_causal });
    // Attention is the last operation mixing tokens. Both sides of the
    // residual must select the same token before the output projection.
    const lastCls = clsOnly && l === L - 1;
    const rows = lastCls ? B : M;
    if (lastCls) {
      x = gatherCls(x, B, S, D);
      attn = gatherCls(attn, B, S, D);
    }
    const ao = vitProjection(ops, lastCls, attn, tfw.f16(`${p}out.w`, D * D), tfw.f32(`${p}out.b`, D), rows, D, D);
    if (c.has_layerscale) addResidualLS(x, ao, tfw.f32(`${p}ls1`, D), M, D);
    else addInPlace(x, ao);

    const xn2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), rows, D, eps);
    if (clsOnly) {
      const paired = tryVitPair(ops, tfw, xn2, p, rows, lastCls);
      if (paired !== null) {
        addInPlace(x, paired);
        continue;
      }
    }
    let hMlp;
    if (c.use_gated_mlp) {
      const g = ops.linear(xn2, tfw.f16(`${p}fc1.w`, 2 * Mlp * D), tfw.f32(`${p}fc1.b`, 2 * Mlp), M, D, 2 * Mlp);
      hMlp = swigluAct(g, M, Mlp);
    } else {
      hMlp = vitProjection(ops, lastCls, xn2, tfw.f16(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), rows, D, Mlp);
      for (let i = 0; i < hMlp.length; i++) hMlp[i] = actVit(hMlp[i], c.act_type);
    }
    const fo = vitProjection(ops, lastCls, hMlp, tfw.f16(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), rows, Mlp, D);
    if (c.has_layerscale) addResidualLS(x, fo, tfw.f32(`${p}ls2`, D), M, D);
    else addInPlace(x, fo);
  }

  const seq = ops.layerNorm(x, tfw.f32('post_ln.w', D), tfw.f32('post_ln.b', D), clsOnly ? B : M, D, eps);
  if (c.head_type === 6) {
    // HEAD_TEXT_POOL
    const ids = inputs.input_ids;
    const pooled = new Float32Array(B * D);
    for (let b = 0; b < B; b++) {
      let idx = 0;
      if (c.text_pool_mode === 1) idx = S - 1;
      else if (c.eos_token_id === 2 || c.eos_token_id < 0) {
        let bv = ids[b * S], bi = 0;
        for (let s = 1; s < S; s++) if (ids[b * S + s] > bv) { bv = ids[b * S + s]; bi = s; }
        idx = bi;
      } else {
        for (let s = 0; s < S; s++) if (ids[b * S + s] === c.eos_token_id) { idx = s; break; }
      }
      pooled.set(seq.subarray((b * S + idx) * D, (b * S + idx + 1) * D), b * D);
    }
    if (c.has_visual_proj) {
      const pw = tfw.f16('head.proj.w', c.proj_dim_pad * D);
      const pb = c.has_head_bias ? tfw.f32('head.proj.b', c.proj_dim) : null;
      return ops.linear(pooled, pw, pb, B, D, c.proj_dim_pad, D, c.proj_dim);
    }
    return pooled;
  }
  const cls = clsOnly ? seq : gatherCls(seq, B, S, D);
  if (c.head_type === 5 || (c.head_type === 0 && c.has_visual_proj)) {
    const pdPad = c.proj_dim_pad ?? c.proj_dim;
    const pw = tfw.f16('head.proj.w', pdPad * D);
    const pb = c.has_head_bias ? tfw.f32('head.proj.b', c.proj_dim) : null;
    return ops.linear(cls, pw, pb, B, D, pdPad, D, c.proj_dim);
  }
  return cls;
}

// =========================================================================
// 2. Wav2Vec2 / HuBERT / WavLM
// =========================================================================
function checkAudio(c, { B, T, audio, attention_mask, attentionMask, lengths }) {
  if (attention_mask != null || attentionMask != null || lengths != null) {
    throw new RangeError('Wav2Vec2 requires unpadded waveforms of equal length');
  }
  if (!Number.isSafeInteger(B) || !Number.isSafeInteger(T) || B < 1 || T < 1 ||
      !(audio instanceof Float32Array) || audio.length !== B * T || !audio.every(Number.isFinite)) {
    throw new RangeError('Wav2Vec2 requires finite Float32 audio with shape [B, T]');
  }
  let samples = T;
  for (let i = 0; i < c.conv_dim.length; i++) {
    samples = Math.floor((samples - c.conv_kernel[i]) / c.conv_stride[i]) + 1;
    if (samples < 1) throw new RangeError('Wav2Vec2 audio is too short for the feature extractor');
  }
}

function useWavTapMajor(tfw, ops) {
  const c = tfw.config;
  return ops.wavTapMajor === true && ops.path === 'simd128' && typeof ops.e?.gemm_f32 === 'function' &&
    tfw.arch === 'wav2vec2' && tfw.manifest?.format === 'plan90_wav_fp32' &&
    c.feat_extract_norm === 0 && c.conv_bias === 0 && c.conv_dim.length === 7 &&
    [10, 3, 3, 3, 3, 2, 2].every((k, i) => c.conv_kernel[i] === k &&
      c.conv_stride[i] === (i ? 2 : 5) && c.conv_dim[i] === 512);
}

// Keep features time-major after the normalized mono stem. A window now
// matches the pack's [tap, channel] order without transposing the filters.
// Only one utterance's window scratch is live, regardless of batch size.
function wavTapFeatures(tfw, ops, x, B, T, C) {
  const kernels = Array.from(tfw.config.conv_kernel).slice(1, tfw.config.conv_dim.length);
  const filters = kernels.map((k, i) => tfw.f16(`conv${i + 1}.w`, C * k * C));
  const frames = (t, k) => Math.floor((t - k) / 2) + 1;
  const outT = kernels.reduce(frames, T);
  const features = new Float32Array(B * outT * C);
  const stem = new Float32Array(T * C);
  const scratch = new Float32Array(frames(T, 3) * 3 * C);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++)
      for (let c = 0; c < C; c++) stem[t * C + c] = x[(b * C + c) * T + t];
    let rows = stem, length = T;
    for (let i = 0; i < kernels.length; i++) {
      const k = kernels[i], depth = k * C;
      length = frames(length, k);
      // K=2 windows are contiguous. K=3 windows overlap by one row.
      const windows = (k === 2 ? rows : scratch).subarray(0, length * depth);
      if (k === 3) {
        for (let t = 0; t < length; t++) {
          const start = 2 * t * C;
          windows.set(rows.subarray(start, start + depth), t * depth);
        }
      }
      rows = ops.linear(windows, filters[i], null, length, depth, C);
      for (let j = 0; j < rows.length; j++) rows[j] = geluExact(rows[j]);
    }
    features.set(rows, b * outT * C);
  }
  return features;
}

export function runWav2Vec2(tfw, inputs, ops) {
  const c = tfw.config;
  const { returnFeatures = false } = inputs;
  if (typeof returnFeatures !== 'boolean') throw new TypeError('Wav2Vec2 returnFeatures must be boolean');
  if (returnFeatures && c.has_lm_head) throw new RangeError('Wav2Vec2 features require a model without a CTC head');
  checkAudio(c, inputs);
  // The current WavLM packer stores per-head GRU constants, unlike the legacy layout below.
  if (c.has_rel_pos && tfw.has('rel_attn_embed')) {
    throw new RangeError('WavLM per-head relative position gates are unsupported on WASM');
  }
  const B = inputs.B;
  let T = inputs.T;
  let x = inputs.audio; // [B, 1, T]
  let ci = 1;
  const tapMajor = useWavTapMajor(tfw, ops);
  const nConv = tapMajor ? 1 : c.conv_dim.length;
  for (let i = 0; i < nConv; i++) {
    const co = c.conv_dim[i], k = c.conv_kernel[i], s = c.conv_stride[i];
    let w;
    if (i === 0) {
      w = tfw.f32('conv0.w', co * k);
    } else {
      // Packed as [Co, K, Ci] -> transpose to [Co, Ci, K] for NCL conv1d
      const wCK = tfw.f16(`conv${i}.w`, co * k * ci);
      w = new Float32Array(co * ci * k);
      for (let o = 0; o < co; o++)
        for (let kk = 0; kk < k; kk++)
          for (let ic = 0; ic < ci; ic++)
            w[(o * ci + ic) * k + kk] = wCK[(o * k + kk) * ci + ic];
    }
    const b = c.conv_bias ? tfw.f32(`conv${i}.b`, co) : null;
    const r = ops.conv1dNcl(x, w, b, B, ci, T, co, k, s, 0);
    x = r.data; T = r.T; ci = co;
    if (c.feat_extract_norm === 0 && i === 0) {
      // GroupNorm(co, co) = InstanceNorm per channel over T
      const g = tfw.f32('conv0.ln.w', co), bt = tfw.f32('conv0.ln.b', co);
      for (let n = 0; n < B; n++) {
        for (let ch = 0; ch < co; ch++) {
          const base = (n * co + ch) * T;
          let sum = 0;
          for (let t = 0; t < T; t++) sum += x[base + t];
          const mn = sum / T;
          let sq = 0;
          for (let t = 0; t < T; t++) { const d = x[base + t] - mn; sq += d * d; }
          const inv = 1 / Math.sqrt(sq / T + 1e-5);
          for (let t = 0; t < T; t++) x[base + t] = (x[base + t] - mn) * inv * g[ch] + bt[ch];
        }
      }
    } else if (c.feat_extract_norm === 1) {
      // LayerNorm over C per time step
      const g = tfw.f32(`conv${i}.ln.w`, co), bt = tfw.f32(`conv${i}.ln.b`, co);
      const btc = new Float32Array(B * T * co);
      for (let n = 0; n < B; n++)
        for (let t = 0; t < T; t++)
          for (let ch = 0; ch < co; ch++) btc[(n * T + t) * co + ch] = x[(n * co + ch) * T + t];
      const normed = ops.layerNorm(btc, g, bt, B * T, co, 1e-5);
      for (let n = 0; n < B; n++)
        for (let t = 0; t < T; t++)
          for (let ch = 0; ch < co; ch++) x[(n * co + ch) * T + t] = normed[(n * T + t) * co + ch];
    }
    for (let idx = 0; idx < x.length; idx++) x[idx] = geluExact(x[idx]);
  }
  if (tapMajor) {
    x = wavTapFeatures(tfw, ops, x, B, T, ci);
    T = x.length / (B * ci);
  } else {
    // Transpose [B, C, T] -> [B, T, C]
    const feat = new Float32Array(B * T * ci);
    for (let n = 0; n < B; n++)
      for (let t = 0; t < T; t++)
        for (let ch = 0; ch < ci; ch++) feat[(n * T + t) * ci + ch] = x[(n * ci + ch) * T + t];
    x = feat;
  }

  const D = c.hidden_dim, M = B * T;
  const fpn = ops.layerNorm(x, tfw.f32('fp.ln.w', ci), tfw.f32('fp.ln.b', ci), M, ci, c.ln_eps);
  let h = ops.linear(fpn, tfw.f16('fp.proj.w', D * ci), tfw.f32('fp.proj.b', D), M, ci, D);

  // Positional grouped Conv1d (pad = k/2, slice [:T] if even k)
  const pk = c.pos_conv_kernel, pg = c.pos_conv_groups, cg = D / pg, pad = pk >> 1;
  const hNcl = new Float32Array(B * D * T);
  for (let n = 0; n < B; n++)
    for (let t = 0; t < T; t++)
      for (let d = 0; d < D; d++) hNcl[(n * D + d) * T + t] = h[(n * T + t) * D + d];
  const pwFull = new Float32Array(D * cg * pk);
  for (let g = 0; g < pg; g++) {
    const wg = tfw.f16(`pos_conv.w.g${g}`, cg * pk * cg);
    for (let o = 0; o < cg; o++)
      for (let kk = 0; kk < pk; kk++)
        for (let ic = 0; ic < cg; ic++)
          pwFull[((g * cg + o) * cg + ic) * pk + kk] = wg[(o * pk + kk) * cg + ic];
  }
  const posOut = ops.conv1dNcl(hNcl, pwFull, tfw.f32('pos_conv.b', D), B, D, T, D, pk, 1, pad, 1, pg);
  for (let n = 0; n < B; n++)
    for (let t = 0; t < T; t++)
      for (let d = 0; d < D; d++) h[(n * T + t) * D + d] += geluExact(posOut.data[(n * D + d) * posOut.T + t]);

  if (!c.do_stable_layer_norm) {
    h = ops.layerNorm(h, tfw.f32('enc.ln.w', D), tfw.f32('enc.ln.b', D), M, D, c.ln_eps);
  }
  const H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim;
  const relEmb = c.has_rel_pos ? tfw.f32('rel_pos_embed', c.num_buckets * H) : null;
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const inp = c.do_stable_layer_norm ? ops.layerNorm(h, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), M, D, c.ln_eps) : h;
    const qkv = ops.linear(inp, tfw.f16(`${p}qkv.w`, 3 * D * D), tfw.f32(`${p}qkv.b`, 3 * D), M, D, 3 * D);
    const [q, k, v] = splitQKV(qkv, M, D, D);
    let biasFn = null;
    if (c.has_rel_pos) {
      const gw = tfw.f32(`${p}gru.w`, 8 * Dh), gb = tfw.f32(`${p}gru.b`, 8), gc = tfw.f32(`${p}gru.c`, 1)[0];
      const gate = new Float32Array(B * T * H);
      for (let m = 0; m < M; m++) {
        for (let hd = 0; hd < H; hd++) {
          let r = 0, u = 0;
          for (let d = 0; d < Dh; d++) {
            const qv = q[m * D + hd * Dh + d];
            r += qv * gw[0 * Dh + d];
            u += qv * gw[1 * Dh + d];
          }
          // Average over 4 pairs matching HF WavLM gated rel-pos (linear out=8 -> [4,2])
          let sGate = 0;
          for (let j = 0; j < 4; j++) {
            let a0 = gb[2 * j], a1 = gb[2 * j + 1];
            for (let d = 0; d < Dh; d++) {
              const qv = q[m * D + hd * Dh + d];
              a0 += qv * gw[(2 * j) * Dh + d];
              a1 += qv * gw[(2 * j + 1) * Dh + d];
            }
            const gg = sigmoid(a0), gr = sigmoid(a1);
            sGate += gg * gr * gc - gg + 1.0;
          }
          gate[m * H + hd] = sGate * 0.25;
        }
      }
      const nb = c.num_buckets, half = nb >> 1, maxExact = half >> 1, maxD = c.max_distance;
      biasFn = (b, hd, qi, ki) => {
        const diff = ki - qi;
        const ad = Math.abs(diff);
        let bkt = diff > 0 ? half : 0;
        if (ad < maxExact) bkt += ad;
        else bkt += Math.min(half - 1, maxExact + Math.floor(Math.log(ad / maxExact) / Math.log(maxD / maxExact) * (half - maxExact)));
        return relEmb[bkt * H + hd] * gate[(b * T + qi) * H + hd];
      };
    }
    const attn = ops.attention(q, k, v, B, T, T, H, H, Dh, 1 / Math.sqrt(Dh), { biasFn });
    const ao = ops.linear(attn, tfw.f16(`${p}out.w`, D * D), tfw.f32(`${p}out.b`, D), M, D, D);
    addInPlace(h, ao);
    if (!c.do_stable_layer_norm) h = ops.layerNorm(h, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), M, D, c.ln_eps);

    const inp2 = c.do_stable_layer_norm ? ops.layerNorm(h, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, c.ln_eps) : h;
    const f1 = ops.linear(inp2, tfw.f16(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), M, D, Mlp);
    for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
    const f2 = ops.linear(f1, tfw.f16(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), M, Mlp, D);
    addInPlace(h, f2);
    if (!c.do_stable_layer_norm) h = ops.layerNorm(h, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, c.ln_eps);
  }
  if (c.do_stable_layer_norm) h = ops.layerNorm(h, tfw.f32('enc.ln.w', D), tfw.f32('enc.ln.b', D), M, D, c.ln_eps);
  if (c.has_lm_head) {
    return ops.linear(h, tfw.f16('lm_head.w', c.vocab_size_pad * D), tfw.f32('lm_head.b', c.vocab_size), M, D, c.vocab_size_pad, D, c.vocab_size);
  }
  return returnFeatures ? { last_hidden_state: h, extract_features: fpn } : h;
}

// =========================================================================
// 3. Text Encoder Plan-90 (DistilBERT, ELECTRA emb_proj, ALBERT shared layers, NER/cls)
// =========================================================================
import { checkTextInputs, checkT5Inputs, flanFP32, flanSuffixHeads } from './text_inputs.mjs';

export function runTextEncPlan90(tfw, inputs, ops) {
  const c = tfw.config;
  const padding = checkTextInputs(tfw, inputs);
  const B = inputs.B, S = inputs.S, M = B * S;
  const biasFn = padding ? (b, h, qi, ki) => padding.mask[b * S + ki] ? 0 : -Infinity : null;
  const D = c.hidden_dim, E = c.has_emb_proj ? c.emb_dim : D;
  const H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim, eps = c.ln_eps;
  const ids = inputs.input_ids;

  const wEmb = tfw.f16('word_emb', c.vocab_size * E);
  const pEmb = c.has_pos_emb ? tfw.f16('pos_emb', c.max_pos * E) : null;
  const tEmb = c.has_tt_emb ? tfw.f16('tt_emb', c.type_vocab_size * E) : null;
  let x = new Float32Array(M * E);
  for (let b = 0; b < B; b++) {
    for (let s = 0; s < S; s++) {
      const m = b * S + s;
      const tid = ids[m], pid = s + (c.pos_offset || 0);
      for (let d = 0; d < E; d++) {
        let v = wEmb[tid * E + d];
        if (pEmb) v += pEmb[pid * E + d];
        if (tEmb) v += tEmb[d];
        x[m * E + d] = v * (c.emb_scale || 1);
      }
    }
  }
  if (c.emb_norm) x = ops.layerNorm(x, tfw.f32('emb_ln_w', E), tfw.f32('emb_ln_b', E), M, E, eps);
  if (c.has_emb_proj) x = ops.linear(x, tfw.f16('emb_proj_w', D * E), tfw.f32('emb_proj_b', D), M, E, D);

  for (let l = 0; l < c.num_layers; l++) {
    const p = `l${l}.`;
    const qkv = ops.linear(x, tfw.f16(`${p}qkv_w`, 3 * D * D), c.has_qkv_bias ? tfw.f32(`${p}qkv_b`, 3 * D) : null, M, D, 3 * D);
    const [q, k, v] = splitQKV(qkv, M, D, D);
    const attn = ops.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh), { biasFn });
    const ao = ops.linear(attn, tfw.f16(`${p}o_w`, D * D), c.has_o_bias ? tfw.f32(`${p}o_b`, D) : null, M, D, D);
    addInPlace(x, ao);
    x = ops.layerNorm(x, tfw.f32(`${p}ln1_w`, D), tfw.f32(`${p}ln1_b`, D), M, D, eps);

    const f1 = ops.linear(x, tfw.f16(`${p}fc1_w`, Mlp * D), c.has_fc1_bias ? tfw.f32(`${p}fc1_b`, Mlp) : null, M, D, Mlp);
    for (let i = 0; i < f1.length; i++) f1[i] = actTe(f1[i], c.act_type);
    const f2 = ops.linear(f1, tfw.f16(`${p}fc2_w`, D * Mlp), c.has_fc2_bias ? tfw.f32(`${p}fc2_b`, D) : null, M, Mlp, D);
    addInPlace(x, f2);
    x = ops.layerNorm(x, tfw.f32(`${p}ln2_w`, D), tfw.f32(`${p}ln2_b`, D), M, D, eps);
  }

  const NL = c.num_labels;
  if (NL === 0) {
    const pooled = new Float32Array(B * D);
    for (let b = 0; b < B; b++) {
      const row = pooled.subarray(b * D, (b + 1) * D);
      for (let s = 0; s < S; s++) {
        const m = b * S + s;
        if (padding && !padding.mask[m]) continue;
        for (let d = 0; d < D; d++) row[d] += x[m * D + d];
      }
      const count = padding ? padding.counts[b] : S;
      for (let d = 0; d < D; d++) row[d] /= count;
      if (c.default_l2_norm) {
        const norm = Math.max(1e-12, Math.sqrt(row.reduce((sum, v) => sum + v * v, 0)));
        for (let d = 0; d < D; d++) row[d] /= norm;
      }
    }
    return pooled;
  }
  if (c.pool_mode === 3) {
    // HEAD_TOKEN (NER)
    return ops.linear(x, tfw.f32('cls_out_w', NL * D), tfw.f32('cls_out_b', NL), M, D, NL);
  }
  const cls = new Float32Array(B * D);
  for (let b = 0; b < B; b++) cls.set(x.subarray(b * S * D, b * S * D + D), b * D);
  const h = ops.linear(cls, tfw.f32('cls_dense_w', D * D), tfw.f32('cls_dense_b', D), B, D, D);
  if (c.head_mode === 4) {
    for (let i = 0; i < h.length; i++) h[i] = actTe(h[i], c.head_act_type);
  } else {
    for (let i = 0; i < h.length; i++) h[i] = Math.tanh(h[i]);
  }
  return ops.linear(h, tfw.f32('cls_out_w', NL * D), tfw.f32('cls_out_b', NL), B, D, NL);
}

// =========================================================================
// 4. T5 / mT5 / UMT5 / BART (Encoder + optional Seq2Seq Decoder)
// =========================================================================
function t5RelBucket(relPos, bidir, numBuckets, maxDist) {
  let n = relPos, ret = 0, nb = numBuckets;
  if (bidir) {
    nb >>= 1;
    if (n > 0) ret += nb;
    n = Math.abs(n);
  } else {
    n = Math.max(-n, 0);
  }
  const maxExact = nb >> 1;
  if (n < maxExact) return ret + n;
  const valLarge = maxExact + Math.floor(Math.log(n / maxExact) / Math.log(maxDist / maxExact) * (nb - maxExact));
  return ret + Math.min(valLarge, nb - 1);
}

function encodeT5(tfw, inputs, ops, matrix) {
  const c = tfw.config;
  const B = inputs.B, S = inputs.S, M = B * S;
  const D = c.d_model, H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim, eps = c.ln_eps;
  const qkvD = H * Dh;
  const tokW = matrix('enc.tok_emb', c.vocab_size * D);
  const posW = c.has_pos_emb ? tfw.f32('enc.pos_emb', c.max_pos * D) : null;
  let x = new Float32Array(M * D);
  for (let b = 0; b < B; b++) {
    for (let s = 0; s < S; s++) {
      const m = b * S + s, tid = inputs.enc_ids[m];
      for (let d = 0; d < D; d++) {
        let v = tokW[tid * D + d] * c.emb_scale;
        if (posW) v += posW[(s + c.pos_offset) * D + d];
        x[m * D + d] = v;
      }
    }
  }
  if (c.has_emb_ln) x = ops.layerNorm(x, tfw.f32('enc.emb_ln.w', D), tfw.f32('enc.emb_ln.b', D), M, D, eps);

  let sharedRel = c.has_rel_pos ? tfw.f32('enc.L0.rel_bias', c.num_buckets * H) : null;
  for (let l = 0; l < c.enc_layers; l++) {
    const p = `enc.L${l}.`;
    const ln1W = tfw.f32(`${p}ln1.w`, D), ln1B = c.is_rms ? null : tfw.f32(`${p}ln1.b`, D);
    const inp = c.is_pre_ln ? normRow(ops, x, ln1W, ln1B, M, D, c.is_rms, eps) : x;
    const qkv = ops.linear(inp, matrix(`${p}qkv.w`, 3 * qkvD * D), c.has_bias ? tfw.f32(`${p}qkv.b`, 3 * qkvD) : null, M, D, 3 * qkvD);
    const [q, k, v] = splitQKV(qkv, M, qkvD, qkvD);
    let biasFn = null;
    if (c.has_rel_pos) {
      const rb = c.per_layer_rel_bias ? tfw.f32(`${p}rel_bias`, c.num_buckets * H) : sharedRel;
      biasFn = (_b, hd, qi, ki) => rb[t5RelBucket(ki - qi, true, c.num_buckets, c.max_distance) * H + hd];
    }
    const attn = ops.attention(q, k, v, B, S, S, H, H, Dh, c.attn_scale, { biasFn });
    const ao = ops.linear(attn, matrix(`${p}out.w`, D * qkvD), c.has_bias ? tfw.f32(`${p}out.b`, D) : null, M, qkvD, D);
    addInPlace(x, ao);
    if (!c.is_pre_ln) x = normRow(ops, x, ln1W, ln1B, M, D, c.is_rms, eps);

    const ln2W = tfw.f32(`${p}ln2.w`, D), ln2B = c.is_rms ? null : tfw.f32(`${p}ln2.b`, D);
    const inp2 = c.is_pre_ln ? normRow(ops, x, ln2W, ln2B, M, D, c.is_rms, eps) : x;
    let ff;
    if (c.act_type === 3) {
      const f1 = ops.linear(inp2, matrix(`${p}fc1.w`, 2 * Mlp * D), null, M, D, 2 * Mlp);
      ff = gegluTanhAct(f1, M, Mlp);
    } else {
      ff = ops.linear(inp2, matrix(`${p}fc1.w`, Mlp * D), c.has_bias ? tfw.f32(`${p}fc1.b`, Mlp) : null, M, D, Mlp);
      for (let i = 0; i < ff.length; i++) ff[i] = c.act_type === 0 ? relu(ff[i]) : c.act_type === 2 ? geluTanh(ff[i]) : geluExact(ff[i]);
    }
    const fo = ops.linear(ff, matrix(`${p}fc2.w`, D * Mlp), c.has_bias ? tfw.f32(`${p}fc2.b`, D) : null, M, Mlp, D);
    addInPlace(x, fo);
    if (!c.is_pre_ln) x = normRow(ops, x, ln2W, ln2B, M, D, c.is_rms, eps);
  }
  if (c.has_enc_final_ln) x = normRow(ops, x, tfw.f32('enc.final_ln.w', D), c.is_rms ? null : tfw.f32('enc.final_ln.b', D), M, D, c.is_rms, eps);
  return x;
}

// Causal attention makes the first differing token the first affected row.
// Keep absolute positions in attention, including the padded rows after EOS.
// Row-wise projections and norms can work on the concatenated suffixes.
function flanSuffixWork(before, ids, width) {
  const spans = [];
  const firstQuery = new Uint8Array(ids.length / width);
  let rows = 0;
  for (let b = 0; b < ids.length; b += width) {
    const end = b + width;
    let first = b;
    while (first < end && before[first] === ids[first]) first++;
    firstQuery[b / width] = first - b;
    if (first === end) continue;
    spans.push({ first, end, packed:rows });
    rows += end - first;
  }
  // An identical request must still do native work.
  if (!rows || rows === ids.length) return null;
  return {
    rows,
    firstQuery,
    pack(full, cols) {
      const out = new Float32Array(rows * cols);
      for (const { first, end, packed } of spans)
        out.set(full.subarray(first * cols, end * cols), packed * cols);
      return out;
    },
    expand(part, cols, full = new Float32Array(ids.length * cols)) {
      for (const { first, end, packed } of spans)
        Float32Array.prototype.set.call(full, part.subarray(packed * cols, (packed + end - first) * cols), first * cols);
      return full;
    },
  };
}

const originalFlanLinear = WasmPlan90Ops.prototype.linear;
const originalFlanAttention = WasmPlan90Ops.prototype.attention;
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const viewBuffer = Object.getOwnPropertyDescriptor(typedArray, 'buffer').get;
const viewLength = Object.getOwnPropertyDescriptor(typedArray, 'length').get;

function privateFloats(data, length, heap) {
  return data instanceof Float32Array && viewLength.call(data) === length &&
    viewBuffer.call(data) !== heap;
}

function checkFlanAttention(q, k, v, rows, keyRows, heap) {
  if (!privateFloats(q, rows * 384, heap) || !privateFloats(k, keyRows * 384, heap) ||
      !privateFloats(v, keyRows * 384, heap))
    throw new RangeError('Invalid FLAN S16 attention shape or scratch alias');
}

function decoderAttention(ops, work, q, k, v, B, Sq, Sk, H, Dh, scale, options) {
  // Resolve once per call. A custom method may ignore the suffix hint
  // and must still see complete Q rows and produce a dense result.
  const fn = ops.attention;
  const packed = work && flanSuffixHeads.get(ops);
  if (packed && fn === originalFlanAttention) {
    checkFlanAttention(q, k, v, work.rows, B * Sk, ops.mem.buffer);
    return packed.attend(q, k, v, B, Sk, scale, options, work.rows);
  }
  // A replacement may edit the hints and restore the built-in method
  // before the next layer. Keep its writes out of the packed layout.
  if (packed) options = { ...options, flanQueryStart:work.firstQuery.slice() };
  const input = work ? work.expand(q, H * Dh) : q;
  const out = Reflect.apply(fn, ops, [input, k, v, B, Sq, Sk, H, H, Dh, scale, options]);
  return work ? work.pack(out, H * Dh) : out;
}

function projectT5Head(ops, y, head, bias, rows, shape, saved) {
  const { linear, D, cols, vocab, total } = shape;
  const packed = shape.work && !bias && linear === originalFlanLinear && flanSuffixHeads.get(ops);
  if (!packed) return Reflect.apply(linear, ops, [y, head, bias, rows, D, cols, D, vocab]);
  if (cols !== 32128 || vocab !== cols || D !== 512) throw Error('Invalid FLAN S16 projection');
  if (!privateFloats(saved, total * 32128, ops.mem.buffer)) throw Error('Invalid FLAN S16 suffix cache');
  return packed.project(y, head, rows);
}

function checkFlanProjection(values, length) {
  if (!(values instanceof Float32Array) || values.length !== length)
    throw Error('Invalid FLAN projection shape');
  // The sum of any finite subset of this FP32 tensor fits in FP64.
  let a = 0, b = 0, i = 0;
  for (; i + 3 < length; i += 4) {
    a += values[i] + values[i + 2];
    b += values[i + 1] + values[i + 3];
  }
  for (; i < length; i++) a += values[i];
  if (!Number.isFinite(a + b)) throw Error('Invalid FLAN projection values');
}

// Only the SDK owns a private, digest-checked snapshot. A storage tag
// alone cannot make caller-owned weights immutable across two calls.
export function runT5Bart(tfw, inputs, ops) {
  const flanSession = Object.hasOwn(tfw, 'flanCrossKvSession') ? tfw.flanCrossKvSession : null;
  const prev = flanSession?.current;
  if (flanSession) flanSession.current = null;
  const c = tfw.config;
  checkT5Inputs(c, inputs);
  const full = flanFP32(tfw);
  if (ops.flan6ResidentReady === true || ops.flan6FmaReady === true) ops._checkFlan6(tfw, inputs, full);
  if (ops.flan16FmaReady === true) {
    const batch = flan16Batches.get(ops);
    if (!batch || batch.value !== 0) throw Error('Invalid or nested FLAN S16 batch');
    // Claim the operator before the weight reader can reenter. Zero is
    // idle, -1 is validating, and only B=1 enables the extra row tiles.
    try {
      batch.value = -1;
      ops._checkFlan16(tfw, inputs, full);
      const B = inputs.B;
      if (!Number.isSafeInteger(B) || B < 1 || B > 32) throw Error('Invalid FLAN S16 batch');
      batch.value = B;
      return t5Layers(tfw, inputs, ops, c, full, flanSession, prev, B);
    } finally { batch.value = 0; }
  }
  return t5Layers(tfw, inputs, ops, c, full, flanSession, prev, inputs.B);
}

function t5Layers(tfw, inputs, ops, c, full, flanSession, prev, B) {
  const matrix = (full ? tfw.f32 : tfw.f16).bind(tfw);
  const S = inputs.S, M = B * S;
  const D = c.d_model, H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim, eps = c.ln_eps;
  const qkvD = H * Dh;
  const reuse = flanSession && full && ops.flanEncoderReuse === true && ops.flanCrossKvReuse === true &&
    S === 12 && inputs.Sd === 16 && B <= 32 && D === 512 && H === 6 && Dh === 64 &&
    Mlp === 1024 && c.enc_layers === 8 && c.dec_layers === 8 && c.vocab_size === 32128;
  // Capture session keys before the first WASM call can overwrite or
  // detach input views. Even without a cache, the decoder reads after
  // the encoder has used scratch.
  if (inputs.dec_ids && (reuse || inputs.dec_ids.buffer === ops.mem?.buffer)) {
    inputs = { B, S, Sd:inputs.Sd, enc_ids:new Int32Array(inputs.enc_ids), dec_ids:new Int32Array(inputs.dec_ids) };
  }
  // A zero decoder starts a new generation even for the same prompt.
  const hit = reuse && prev?.tfw === tfw && prev.ops === ops && prev.B === B &&
    inputs.dec_ids.some(id => id !== 0) && prev.ids.every((id, i) => id === inputs.enc_ids[i]);
  const cross = hit ? prev.cross : [];
  const x = hit ? null : encodeT5(tfw, inputs, ops, matrix);
  if (!inputs.dec_ids || c.dec_layers === 0) return x;

  // Decoder pass on dec_ids [B, Sd] -> logits [B, Sd, vocab_size]
  const Sd = inputs.Sd;
  const suffix = reuse && ops.flanSuffixReuse === true;
  const prior = suffix && hit && prev.suffix;
  const work = prior && flanSuffixWork(prior.ids, inputs.dec_ids, Sd);
  const queryOptions = work ? { flanQueryStart: work.firstQuery } : undefined;
  const self = suffix ? [] : null;
  const Md = work ? work.rows : B * Sd;
  const dTokW = matrix('dec.tok_emb', c.vocab_size * D);
  const dPosW = c.has_pos_emb ? tfw.f32('dec.pos_emb', c.max_pos * D) : null;
  let y = new Float32Array(B * Sd * D);
  for (let b = 0; b < B; b++) {
    for (let s = 0; s < Sd; s++) {
      const m = b * Sd + s, tid = inputs.dec_ids[m];
      for (let d = 0; d < D; d++) {
        let v = dTokW[tid * D + d] * c.emb_scale;
        if (dPosW) v += dPosW[(s + c.pos_offset) * D + d];
        y[m * D + d] = v;
      }
    }
  }
  if (work) y = work.pack(y, D);
  if (c.has_emb_ln) y = ops.layerNorm(y, tfw.f32('dec.emb_ln.w', D), tfw.f32('dec.emb_ln.b', D), Md, D, eps);
  let dSharedRel = c.has_rel_pos ? tfw.f32('dec.L0.rel_bias', c.num_buckets * H) : null;
  for (let l = 0; l < c.dec_layers; l++) {
    const p = `dec.L${l}.`;
    const ln1W = tfw.f32(`${p}ln1.w`, D), ln1B = c.is_rms ? null : tfw.f32(`${p}ln1.b`, D);
    const i1 = c.is_pre_ln ? normRow(ops, y, ln1W, ln1B, Md, D, c.is_rms, eps) : y;
    const sqkv = ops.linear(i1, matrix(`${p}self_qkv.w`, 3 * qkvD * D), c.has_bias ? tfw.f32(`${p}self_qkv.b`, 3 * qkvD) : null, Md, D, 3 * qkvD);
    let [sq, sk, sv] = splitQKV(sqkv, Md, qkvD, qkvD);
    if (work) {
      // The session has detached its one previous state until this forward
      // succeeds. Recycle its private K/V buffers, never a caller's output.
      sk = work.expand(sk, qkvD, prior.self[l][0]);
      sv = work.expand(sv, qkvD, prior.self[l][1]);
    }
    if (self) self.push([sk, sv]);
    let bFn = null;
    if (c.has_rel_pos) {
      const rb = c.per_layer_rel_bias ? tfw.f32(`${p}rel_bias`, c.num_buckets * H) : dSharedRel;
      bFn = (_b, hd, qi, ki) => rb[t5RelBucket(ki - qi, false, c.num_buckets, c.max_distance) * H + hd];
    }
    const sa = decoderAttention(ops, work, sq, sk, sv, B, Sd, Sd, H, Dh, c.attn_scale,
      { causal:true, biasFn:bFn, ...queryOptions });
    addInPlace(y, ops.linear(sa, matrix(`${p}self_out.w`, D * qkvD), c.has_bias ? tfw.f32(`${p}self_out.b`, D) : null, Md, qkvD, D));
    if (!c.is_pre_ln) y = normRow(ops, y, ln1W, ln1B, Md, D, c.is_rms, eps);

    const ln2W = tfw.f32(`${p}ln2.w`, D), ln2B = c.is_rms ? null : tfw.f32(`${p}ln2.b`, D);
    const i2 = c.is_pre_ln ? normRow(ops, y, ln2W, ln2B, Md, D, c.is_rms, eps) : y;
    const cq = ops.linear(i2, matrix(`${p}cross_q.w`, qkvD * D), c.has_bias ? tfw.f32(`${p}cross_q.b`, qkvD) : null, Md, D, qkvD);
    let ck, cv;
    if (hit) {
      [ck, cv] = cross[l];
    } else {
      const ckv = ops.linear(x, matrix(`${p}cross_kv.w`, 2 * qkvD * D), c.has_bias ? tfw.f32(`${p}cross_kv.b`, 2 * qkvD) : null, M, D, 2 * qkvD);
      ck = new Float32Array(M * qkvD);
      cv = new Float32Array(M * qkvD);
      for (let m = 0; m < M; m++) {
        ck.set(ckv.subarray(m * 2 * qkvD, m * 2 * qkvD + qkvD), m * qkvD);
        cv.set(ckv.subarray(m * 2 * qkvD + qkvD, (m + 1) * 2 * qkvD), m * qkvD);
      }
      if (reuse) cross.push([ck, cv]);
    }
    const xa = decoderAttention(ops, work, cq, ck, cv, B, Sd, S, H, Dh, c.attn_scale, queryOptions);
    addInPlace(y, ops.linear(xa, matrix(`${p}cross_out.w`, D * qkvD), c.has_bias ? tfw.f32(`${p}cross_out.b`, D) : null, Md, qkvD, D));
    if (!c.is_pre_ln) y = normRow(ops, y, ln2W, ln2B, Md, D, c.is_rms, eps);

    const ln3W = tfw.f32(`${p}ln3.w`, D), ln3B = c.is_rms ? null : tfw.f32(`${p}ln3.b`, D);
    const i3 = c.is_pre_ln ? normRow(ops, y, ln3W, ln3B, Md, D, c.is_rms, eps) : y;
    let ff;
    if (c.act_type === 3) {
      ff = gegluTanhAct(ops.linear(i3, matrix(`${p}fc1.w`, 2 * Mlp * D), null, Md, D, 2 * Mlp), Md, Mlp);
    } else {
      ff = ops.linear(i3, matrix(`${p}fc1.w`, Mlp * D), c.has_bias ? tfw.f32(`${p}fc1.b`, Mlp) : null, Md, D, Mlp);
      for (let i = 0; i < ff.length; i++) ff[i] = c.act_type === 0 ? relu(ff[i]) : c.act_type === 2 ? geluTanh(ff[i]) : geluExact(ff[i]);
    }
    addInPlace(y, ops.linear(ff, matrix(`${p}fc2.w`, D * Mlp), c.has_bias ? tfw.f32(`${p}fc2.b`, D) : null, Md, Mlp, D));
    if (!c.is_pre_ln) y = normRow(ops, y, ln3W, ln3B, Md, D, c.is_rms, eps);
  }
  if (c.has_dec_final_ln) y = normRow(ops, y, tfw.f32('dec.final_ln.w', D), c.is_rms ? null : tfw.f32('dec.final_ln.b', D), Md, D, c.is_rms, eps);
  if (c.lm_head_scale !== 1) for (let i = 0; i < y.length; i++) y[i] *= c.lm_head_scale;
  const linear = ops.linear;
  const cols = c.vocab_size_pad, vocab = c.vocab_size;
  const head = matrix('lm_head.w', cols * D);
  const bias = c.has_lm_bias ? tfw.f32('lm_head.b', vocab) : null;
  const saved = work && prior.logits;
  // Consume the final WASM projection before any other operation can reuse
  // its scratch. Only a separate, dense copy leaves the decoder.
  const logits = projectT5Head(ops, y, head, bias, Md, { linear, D, cols, vocab, work, total:B * Sd }, saved);
  if (suffix) checkFlanProjection(logits, Md * vocab);
  if (work) {
    work.expand(logits, vocab, saved);
    const output = new Float32Array(saved);
    prev.suffix = { ids:inputs.dec_ids, self, logits:saved };
    flanSession.current = prev;
    return output;
  }
  if (reuse && logits.length === Md * vocab) {
    const entry = hit ? prev : { tfw, ops, B, ids:inputs.enc_ids, cross };
    if (suffix) entry.suffix = { ids:inputs.dec_ids, self, logits:logits.slice() };
    else if (entry.suffix) delete entry.suffix;
    flanSession.current = entry;
  }
  return logits;
}

// =========================================================================
// 5. ASR Extended (Parakeet FastConformer CTC / Cohere 2.0 / Voxtral)
// =========================================================================
export function runAsrExt(tfw, inputs, ops) {
  const c = tfw.config;
  if (c.mode === 2 || tfw.arch === 'asr_ext_hf_whisper') {
    const plan = checkWhisper(tfw, inputs);
    if (plan) {
      for (const chunk of plan.chunks) chunk.write(asrBlock(tfw, chunk.input, ops));
      return plan.output;
    }
    if (inputs.mel.buffer === ops.mem?.buffer) inputs = { ...inputs, mel: new Float32Array(inputs.mel) };
  } else if (c.mode !== 0 && c.mode !== 1) throw new Error('Unsupported ASR mode');
  return asrBlock(tfw, inputs, ops);
}

function asrBlock(tfw, inputs, ops) {
  const c = tfw.config;
  const B = inputs.B, T0 = inputs.T, D = c.enc_d, H = c.enc_heads, Dh = c.enc_head_dim, Mlp = c.enc_mlp_dim, eps = c.ln_eps;
  const stemAct = c.mode === 0 ? silu : geluExact;
  const c1 = ops.conv1dNcl(inputs.mel, tfw.f32('stem1.w', D * c.n_mels * 3), tfw.f32('stem1.b', D), B, c.n_mels, T0, D, 3, 1, 1);
  for (let i = 0; i < c1.data.length; i++) c1.data[i] = stemAct(c1.data[i]);
  const c2 = ops.conv1dNcl(c1.data, tfw.f32('stem2.w', D * D * 3), tfw.f32('stem2.b', D), B, D, c1.T, D, 3, 2, 1);
  for (let i = 0; i < c2.data.length; i++) c2.data[i] = stemAct(c2.data[i]);
  const T = c2.T, M = B * T;
  let x = new Float32Array(M * D);
  for (let b = 0; b < B; b++)
    for (let t = 0; t < T; t++)
      for (let d = 0; d < D; d++) x[(b * T + t) * D + d] = c2.data[(b * D + d) * T + t];
  if (c.enc_has_pos) {
    const pos = tfw.f32('enc.pos', c.enc_max_pos * D);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) x[(b * T + t) * D + d] += pos[t * D + d];
  }

  for (let l = 0; l < c.enc_layers; l++) {
    const p = `enc.L${l}.`;
    if (c.mode === 0) {
      // Half-step FF1 (SiLU)
      const f1n = ops.layerNorm(x, tfw.f32(`${p}ff1_ln.w`, D), tfw.f32(`${p}ff1_ln.b`, D), M, D, eps);
      const f1a = ops.linear(f1n, tfw.f16(`${p}ff1.w1`, Mlp * D), tfw.f32(`${p}ff1.b1`, Mlp), M, D, Mlp);
      for (let i = 0; i < f1a.length; i++) f1a[i] = silu(f1a[i]);
      addInPlace(x, ops.linear(f1a, tfw.f16(`${p}ff1.w2`, D * Mlp), tfw.f32(`${p}ff1.b2`, D), M, Mlp, D), 0.5);
    }
    const an = ops.layerNorm(x, tfw.f32(`${p}attn_ln.w`, D), tfw.f32(`${p}attn_ln.b`, D), M, D, eps);
    const qkv = ops.linear(an, tfw.f16(`${p}qkv.w`, 3 * D * D), tfw.f32(`${p}qkv.b`, 3 * D), M, D, 3 * D);
    const [q, k, v] = splitQKV(qkv, M, D, D);
    const attn = ops.attention(q, k, v, B, T, T, H, H, Dh, 1 / Math.sqrt(Dh));
    addInPlace(x, ops.linear(attn, tfw.f16(`${p}out.w`, D * D), tfw.f32(`${p}out.b`, D), M, D, D));

    if (c.mode === 0) {
      // Conformer Conv module: LN -> PW1(2D) -> GLU -> DWConv1d -> SiLU -> PW2(D)
      const cn = ops.layerNorm(x, tfw.f32(`${p}conv_ln.w`, D), tfw.f32(`${p}conv_ln.b`, D), M, D, eps);
      const pw1 = ops.linear(cn, tfw.f16(`${p}pw1.w`, 2 * D * D), tfw.f32(`${p}pw1.b`, 2 * D), M, D, 2 * D);
      const gluNcl = new Float32Array(B * D * T);
      for (let b = 0; b < B; b++)
        for (let t = 0; t < T; t++) {
          const m = b * T + t;
          for (let d = 0; d < D; d++) gluNcl[(b * D + d) * T + t] = pw1[m * 2 * D + d] * sigmoid(pw1[m * 2 * D + D + d]);
        }
      const dw = ops.conv1dNcl(gluNcl, tfw.f32(`${p}dw.w`, D * c.conv_kernel), tfw.f32(`${p}dw.b`, D), B, D, T, D, c.conv_kernel, 1, c.conv_kernel >> 1, 1, D);
      const dwBtc = new Float32Array(M * D);
      for (let b = 0; b < B; b++)
        for (let t = 0; t < T; t++)
          for (let d = 0; d < D; d++) dwBtc[(b * T + t) * D + d] = silu(dw.data[(b * D + d) * T + t]);
      addInPlace(x, ops.linear(dwBtc, tfw.f16(`${p}pw2.w`, D * D), tfw.f32(`${p}pw2.b`, D), M, D, D));
    }

    const f2n = ops.layerNorm(x, tfw.f32(`${p}ff2_ln.w`, D), tfw.f32(`${p}ff2_ln.b`, D), M, D, eps);
    const f2a = ops.linear(f2n, tfw.f16(`${p}ff2.w1`, Mlp * D), tfw.f32(`${p}ff2.b1`, Mlp), M, D, Mlp);
    for (let i = 0; i < f2a.length; i++) f2a[i] = c.mode === 0 ? silu(f2a[i]) : geluExact(f2a[i]);
    addInPlace(x, ops.linear(f2a, tfw.f16(`${p}ff2.w2`, D * Mlp), tfw.f32(`${p}ff2.b2`, D), M, Mlp, D), c.mode === 0 ? 0.5 : 1.0);
    if (c.mode === 0) x = ops.layerNorm(x, tfw.f32(`${p}final_ln.w`, D), tfw.f32(`${p}final_ln.b`, D), M, D, eps);
  }

  if (c.mode === 0) {
    return ops.linear(x, tfw.f16('ctc.w', c.vocab_size_pad * D), tfw.f32('ctc.b', c.vocab_size), M, D, c.vocab_size_pad, D, c.vocab_size);
  }
  x = ops.layerNorm(x, tfw.f32('enc.ln.w', D), tfw.f32('enc.ln.b', D), M, D, eps);
  if (c.mode === 2) return x; // Whisper encoder ends at last_hidden_state.
  // Voxtral adapter + causal LLM prefill logits
  const sk = c.stack_k, Ts = Math.floor(T / sk), Ms = B * Ts, dD = c.dec_d;
  const stacked = new Float32Array(Ms * sk * D);
  for (let b = 0; b < B; b++)
    for (let ts = 0; ts < Ts; ts++)
      stacked.set(x.subarray((b * T + ts * sk) * D, (b * T + (ts + 1) * sk) * D), (b * Ts + ts) * sk * D);
  let y = ops.linear(stacked, tfw.f16('proj1.w', dD * sk * D), tfw.f32('proj1.b', dD), Ms, sk * D, dD);
  for (let i = 0; i < y.length; i++) y[i] = geluExact(y[i]);
  y = ops.linear(y, tfw.f16('proj2.w', dD * dD), tfw.f32('proj2.b', dD), Ms, dD, dD);
  const dH = c.dec_heads, dKv = c.dec_kv_heads, dDh = c.dec_head_dim, dMlp = c.dec_mlp_dim, qD = dH * dDh, kvD = dKv * dDh;
  for (let l = 0; l < c.dec_layers; l++) {
    const p = `dec.L${l}.`;
    const yn = ops.rmsNorm(y, tfw.f32(`${p}ln1.w`, dD), Ms, dD, c.dec_rms_eps);
    const qkv = ops.linear(yn, tfw.f16(`${p}qkv.w`, (qD + 2 * kvD) * dD), null, Ms, dD, qD + 2 * kvD);
    const [q, k, v] = splitQKV(qkv, Ms, qD, kvD);
    ops.applyRope1d(q, B, Ts, dH, dDh, c.dec_rope_theta);
    ops.applyRope1d(k, B, Ts, dKv, dDh, c.dec_rope_theta);
    const a = ops.attention(q, k, v, B, Ts, Ts, dH, dKv, dDh, 1 / Math.sqrt(dDh), { causal: true });
    addInPlace(y, ops.linear(a, tfw.f16(`${p}out.w`, dD * qD), null, Ms, qD, dD));
    const yn2 = ops.rmsNorm(y, tfw.f32(`${p}ln2.w`, dD), Ms, dD, c.dec_rms_eps);
    const gu = ops.linear(yn2, tfw.f16(`${p}fc1.w`, 2 * dMlp * dD), null, Ms, dD, 2 * dMlp);
    addInPlace(y, ops.linear(swigluAct(gu, Ms, dMlp), tfw.f16(`${p}fc2.w`, dD * dMlp), null, Ms, dMlp, dD));
  }
  y = ops.rmsNorm(y, tfw.f32('dec.final_ln.w', dD), Ms, dD, c.dec_rms_eps);
  return ops.linear(y, tfw.f16('dec.lm_head.w', c.dec_vocab_pad * dD), null, Ms, dD, c.dec_vocab_pad, dD, c.dec_vocab_size);
}

// =========================================================================
// 6. Time-Series Foundation Models (TimesFM 2.5, Kronos, TTM, PatchTST-FM)
// =========================================================================
function patchClsRows(x, B, S, width) {
  const cls = new Float32Array(B * width);
  for (let b = 0; b < B; b++) {
    const start = b * S * width;
    cls.set(x.subarray(start, start + width), b * width);
  }
  return cls;
}

export function runTsFm(tfw, inputs, ops) {
  if (tfw.arch === 'chronos_bolt') return runBoltWasm(tfw, inputs, ops);
  const c = tfw.config;
  const patch = tfw.arch === 'ts_fm_patchtst_cls' ? preparePatchTst(tfw, inputs) : null;
  const { B, S } = patch ?? inputs;
  const D = c.d_model, eps = c.ln_eps;
  // Packed GEMM can change reduction order when the row count falls below 32.
  const clsOnly = patch && ops.patchClsOnly === true && !ops.e?.gemm_packed_f32 &&
    tfw.manifest?.format === 'plan90_patchtst_fp32' && c.mode === 3 && c.num_layers === 3 &&
    S === 43 && c.num_input_channels === 7 && c.context_length === 512 && c.in_dim === 12 &&
    c.patch_stride === 12 && D === 128 && c.num_heads === 16 && c.num_kv_heads === 16 &&
    c.head_dim === 8 && c.mlp_dim === 512 && c.out_dim === 96 && c.out_dim_pad === 96;
  let M = B * S, x;
  if (patch) {
    const pos = tfw.f32('pos_embed', S * D);
    const projected = ops.linear(patch.patches, tfw.f16('in.o.w', D * c.in_dim),
      tfw.f32('in.o.b', D), B * (S - 1), c.in_dim, D);
    x = new Float32Array(M * D);
    for (let b = 0; b < B; b++) {
      const row = x.subarray(b * S * D, (b + 1) * S * D);
      row.set(patch.cls.subarray(b * D, (b + 1) * D));
      row.set(projected.subarray(b * (S - 1) * D, (b + 1) * (S - 1) * D), D);
      addInPlace(row, pos);
    }
  } else if (c.mode === 0) {
    // TimesFM residual input block
    const h = ops.linear(inputs.x, tfw.f16('in.h.w', c.in_hidden_dim * c.in_dim), tfw.f32('in.h.b', c.in_hidden_dim), M, c.in_dim, c.in_hidden_dim);
    for (let i = 0; i < h.length; i++) h[i] = silu(h[i]);
    x = ops.linear(h, tfw.f16('in.o.w', D * c.in_hidden_dim), tfw.f32('in.o.b', D), M, c.in_hidden_dim, D);
    addInPlace(x, ops.linear(inputs.x, tfw.f16('in.r.w', D * c.in_dim), null, M, c.in_dim, D));
  } else if (c.mode === 1) {
    const emb = tfw.f16('tok_emb', c.vocab_size * D);
    x = new Float32Array(M * D);
    for (let m = 0; m < M; m++) x.set(emb.subarray(inputs.ids[m] * D, (inputs.ids[m] + 1) * D), m * D);
  } else {
    x = ops.linear(inputs.x, tfw.f16('in.o.w', D * c.in_dim), tfw.f32('in.o.b', D), M, c.in_dim, D);
  }

  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    if (c.mode === 2) {
      // TTM Patch-Mixing + Channel-Mixing MLP-Mixer
      const actFn = c.act_type === 2 ? relu : c.act_type === 1 ? geluExact : silu;
      // Transpose [B, S, D] -> [B*D, S], then LayerNorm over S
      const xt = new Float32Array(B * D * S);
      for (let b = 0; b < B; b++) for (let s = 0; s < S; s++) for (let d = 0; d < D; d++) xt[(b * D + d) * S + s] = x[(b * S + s) * D + d];
      const xn = ops.layerNorm(xt, tfw.f32(`${p}pm.ln.w`, S), tfw.f32(`${p}pm.ln.b`, S), B * D, S, eps);
      const pm1 = ops.linear(xn, tfw.f16(`${p}pm.fc1.w`, c.patch_mlp_dim * S), tfw.f32(`${p}pm.fc1.b`, c.patch_mlp_dim), B * D, S, c.patch_mlp_dim);
      for (let i = 0; i < pm1.length; i++) pm1[i] = actFn(pm1[i]);
      const pm2 = ops.linear(pm1, tfw.f16(`${p}pm.fc2.w`, S * c.patch_mlp_dim), tfw.f32(`${p}pm.fc2.b`, S), B * D, c.patch_mlp_dim, S);
      for (let b = 0; b < B; b++) for (let s = 0; s < S; s++) for (let d = 0; d < D; d++) x[(b * S + s) * D + d] += pm2[(b * D + d) * S + s];

      const xn2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, eps);
      const f1 = ops.linear(xn2, tfw.f16(`${p}fc1.w`, c.mlp_dim * D), tfw.f32(`${p}fc1.b`, c.mlp_dim), M, D, c.mlp_dim);
      for (let i = 0; i < f1.length; i++) f1[i] = actFn(f1[i]);
      addInPlace(x, ops.linear(f1, tfw.f16(`${p}fc2.w`, D * c.mlp_dim), tfw.f32(`${p}fc2.b`, D), M, c.mlp_dim, D));
    } else {
      const H = c.num_heads, Hkv = c.num_kv_heads, Dh = c.head_dim, qD = H * Dh, kvD = Hkv * Dh;
      const xn = patch ? x : normRow(ops, x, tfw.f32(`${p}ln1.w`, D), c.is_rms ? null : tfw.f32(`${p}ln1.b`, D), M, D, c.is_rms, eps);
      const qkv = ops.linear(xn, tfw.f16(`${p}qkv.w`, (qD + 2 * kvD) * D), c.has_bias ? tfw.f32(`${p}qkv.b`, qD + 2 * kvD) : null, M, D, qD + 2 * kvD);
      let [q, k, v] = splitQKV(qkv, M, qD, kvD);
      if (c.has_qk_norm) {
        q = ops.rmsNorm(q, tfw.f32(`${p}q_nw`, Dh), M * H, Dh, eps);
        k = ops.rmsNorm(k, tfw.f32(`${p}k_nw`, Dh), M * Hkv, Dh, eps);
      }
      if (c.has_rope) {
        ops.applyRope1d(q, B, S, H, Dh, c.rope_theta);
        ops.applyRope1d(k, B, S, Hkv, Dh, c.rope_theta);
      }
      let queries = S;
      if (clsOnly && l === c.num_layers - 1) {
        // The forecast reads only CLS. Keep K/V for every patch, then run
        // the final projection, residuals and row-wise FFN only for CLS.
        q = patchClsRows(q, B, S, qD);
        x = patchClsRows(x, B, S, D);
        queries = 1;
        M = B;
      }
      const attn = ops.attention(q, k, v, B, queries, S, H, Hkv, Dh, 1 / Math.sqrt(Dh), { causal: !!c.is_causal });
      addInPlace(x, ops.linear(attn, tfw.f16(`${p}out.w`, D * qD), c.has_bias ? tfw.f32(`${p}out.b`, D) : null, M, qD, D));

      const xn2 = patch ? x : normRow(ops, x, tfw.f32(`${p}ln2.w`, D), c.is_rms ? null : tfw.f32(`${p}ln2.b`, D), M, D, c.is_rms, eps);
      let ff;
      if (c.is_gated) {
        const gu = ops.linear(xn2, tfw.f16(`${p}fc1.w`, 2 * c.mlp_dim * D), c.has_bias ? tfw.f32(`${p}fc1.b`, 2 * c.mlp_dim) : null, M, D, 2 * c.mlp_dim);
        ff = swigluAct(gu, M, c.mlp_dim);
      } else {
        ff = ops.linear(xn2, tfw.f16(`${p}fc1.w`, c.mlp_dim * D), c.has_bias ? tfw.f32(`${p}fc1.b`, c.mlp_dim) : null, M, D, c.mlp_dim);
        for (let i = 0; i < ff.length; i++) ff[i] = c.act_type === 2 ? relu(ff[i]) : c.act_type === 1 ? geluExact(ff[i]) : silu(ff[i]);
      }
      addInPlace(x, ops.linear(ff, tfw.f16(`${p}fc2.w`, D * c.mlp_dim), c.has_bias ? tfw.f32(`${p}fc2.b`, D) : null, M, c.mlp_dim, D));
    }
  }
  if (c.has_final_norm) x = normRow(ops, x, tfw.f32('final_ln.w', D), c.is_rms ? null : tfw.f32('final_ln.b', D), M, D, c.is_rms, eps);
  if (c.mode === 0) {
    const h = ops.linear(x, tfw.f16('out.h.w', c.out_hidden_dim * D), tfw.f32('out.h.b', c.out_hidden_dim), M, D, c.out_hidden_dim);
    for (let i = 0; i < h.length; i++) h[i] = silu(h[i]);
    const o = ops.linear(h, tfw.f16('out.o.w', c.out_dim_pad * c.out_hidden_dim), tfw.f32('out.o.b', c.out_dim_pad), M, c.out_hidden_dim, c.out_dim_pad, c.out_hidden_dim, c.out_dim);
    const r = ops.linear(x, tfw.f16('out.r.w', c.out_dim_pad * D), null, M, D, c.out_dim_pad, D, c.out_dim);
    addInPlace(o, r);
    return o;
  }
  const ob = tfw.has('out.o.b') ? tfw.f32('out.o.b', c.out_dim) : null;
  if (patch) {
    const cls = clsOnly ? x : patchClsRows(x, B, S, D);
    return patch.restore(ops.linear(cls, tfw.f16('out.o.w', c.out_dim_pad * D), ob, B, D, c.out_dim_pad, D, c.out_dim));
  }
  if (c.mode === 2 || c.mode === 3) {
    return ops.linear(x, tfw.f16('out.o.w', c.out_dim_pad * S * D), ob, B, S * D, c.out_dim_pad, S * D, c.out_dim);
  }
  return ops.linear(x, tfw.f16('out.o.w', c.out_dim_pad * D), ob, M, D, c.out_dim_pad, D, c.out_dim);
}

// =========================================================================
// 7. General NHWC CNN Graph Engine (ResNet-50, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO)
// =========================================================================
export function runCnn(tfw, inputs, ops) {
  const c = snapshotCnnConfig(tfw);
  const { matrix, B, H, W, x } = prepareCnn(tfw, inputs, null, c);
  const slots = new Array(c.num_slots);
  slots[0] = { data: x, H, W, C: c.in_c };

  for (const op of c.ops) {
    const t = op.type;
    const s0 = slots[op.in0];
    if (t === 0) { // CONV2D
      const w = matrix(op.w0, op.c_out_pad * op.kh * op.kw * op.c_in);
      const b = tfw.f32(op.b0, op.c_out);
      const wTrim = op.c_out_pad === op.c_out ? w : w.subarray(0, op.c_out * op.kh * op.kw * op.c_in);
      const scale = op.bn_scale ? tfw.f32(op.bn_scale, op.c_out) : null;
      const r = ops.conv2dNhwc(s0.data, wTrim, scale ? null : b, B, s0.H, s0.W, op.c_in, op.c_out, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, op.dh || 1, op.dw || 1, 0);
      if (scale) {
        // The packer retains FP32 scales where folding would lose FP16 accuracy.
        for (let i = 0; i < r.data.length; i++) {
          const ch = i % op.c_out;
          r.data[i] = r.data[i] * scale[ch] + b[ch];
        }
      }
      if (op.gamma) {
        const g = tfw.f32(op.gamma, op.c_out);
        for (let m = 0; m < B * r.H * r.W; m++) for (let ch = 0; ch < op.c_out; ch++) r.data[m * op.c_out + ch] *= g[ch];
      }
      if (op.in1 >= 0) addInPlace(r.data, slots[op.in1].data);
      if (op.act) for (let i = 0; i < r.data.length; i++) r.data[i] = applyActVal(r.data[i], op.act);
      slots[op.out] = r;
    } else if (t === 1) { // DWCONV2D
      slots[op.out] = ops.dwConv2dNhwc(s0.data, tfw.f32(op.w0, op.c_in * op.kh * op.kw), tfw.f32(op.b0, op.c_in), B, s0.H, s0.W, op.c_in, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, op.act || 0);
    } else if (t === 2) { // POOL2D (0=max, 1=avg)
      const Ho = Math.floor((s0.H + 2 * op.ph - op.kh) / op.sh) + 1;
      const Wo = Math.floor((s0.W + 2 * op.pw - op.kw) / op.sw) + 1;
      const out = new Float32Array(B * Ho * Wo * s0.C);
      for (let n = 0; n < B; n++) {
        for (let oy = 0; oy < Ho; oy++) {
          for (let ox = 0; ox < Wo; ox++) {
            const dst = ((n * Ho + oy) * Wo + ox) * s0.C;
            for (let ch = 0; ch < s0.C; ch++) {
              let acc = op.mode === 0 ? -Infinity : 0;
              let cnt = 0;
              for (let ky = 0; ky < op.kh; ky++) {
                const iy = oy * op.sh - op.ph + ky;
                for (let kx = 0; kx < op.kw; kx++) {
                  const ix = ox * op.sw - op.pw + kx;
                  if (iy >= 0 && iy < s0.H && ix >= 0 && ix < s0.W) {
                    const v = s0.data[((n * s0.H + iy) * s0.W + ix) * s0.C + ch];
                    if (op.mode === 0) { if (v > acc) acc = v; } else { acc += v; cnt++; }
                  }
                }
              }
              out[dst + ch] = op.mode === 0 ? acc : acc / Math.max(cnt, 1);
            }
          }
        }
      }
      slots[op.out] = { data: out, H: Ho, W: Wo, C: s0.C };
    } else if (t === 3) { // GAP
      const out = new Float32Array(B * s0.C);
      const sp = s0.H * s0.W;
      for (let n = 0; n < B; n++) {
        for (let p = 0; p < sp; p++) for (let ch = 0; ch < s0.C; ch++) out[n * s0.C + ch] += s0.data[(n * sp + p) * s0.C + ch];
        for (let ch = 0; ch < s0.C; ch++) out[n * s0.C + ch] /= sp;
      }
      slots[op.out] = { data: out, H: 1, W: 1, C: s0.C };
    } else if (t === 4) { // SE_BLOCK
      const sp = s0.H * s0.W, C = s0.C, Cm = op.c_mid;
      const gap = new Float32Array(B * C);
      for (let n = 0; n < B; n++) {
        for (let p = 0; p < sp; p++) for (let ch = 0; ch < C; ch++) gap[n * C + ch] += s0.data[(n * sp + p) * C + ch];
        for (let ch = 0; ch < C; ch++) gap[n * C + ch] /= sp;
      }
      const h1 = ops.linear(gap, matrix(op.w0, Cm * C), tfw.f32(op.b0, Cm), B, C, Cm);
      for (let i = 0; i < h1.length; i++) h1[i] = applyActVal(h1[i], op.act);
      const g = ops.linear(h1, matrix(op.w1, C * Cm), tfw.f32(op.b1, C), B, Cm, C);
      for (let i = 0; i < g.length; i++) g[i] = applyActVal(g[i], op.act2);
      const out = new Float32Array(s0.data.length);
      for (let n = 0; n < B; n++) for (let p = 0; p < sp; p++) for (let ch = 0; ch < C; ch++) out[(n * sp + p) * C + ch] = s0.data[(n * sp + p) * C + ch] * g[n * C + ch];
      slots[op.out] = { data: out, H: s0.H, W: s0.W, C };
    } else if (t === 5) { // LAYERNORM
      slots[op.out] = { data: ops.layerNorm(s0.data, tfw.f32(op.w0, s0.C), tfw.f32(op.b0, s0.C), B * s0.H * s0.W, s0.C, op.eps), H: s0.H, W: s0.W, C: s0.C };
    } else if (t === 6) { // GROUPNORM
      slots[op.out] = { data: ops.groupNormNhwc(s0.data, tfw.f32(op.w0, s0.C), tfw.f32(op.b0, s0.C), B, s0.H, s0.W, s0.C, op.groups, op.eps, op.act || 0), H: s0.H, W: s0.W, C: s0.C };
    } else if (t === 7) { // UPSAMPLE2D (nearest)
      const Ho = s0.H * op.sh, Wo = s0.W * op.sw, out = new Float32Array(B * Ho * Wo * s0.C);
      for (let n = 0; n < B; n++)
        for (let oy = 0; oy < Ho; oy++)
          for (let ox = 0; ox < Wo; ox++) {
            const src = ((n * s0.H + Math.floor(oy / op.sh)) * s0.W + Math.floor(ox / op.sw)) * s0.C;
            out.set(s0.data.subarray(src, src + s0.C), ((n * Ho + oy) * Wo + ox) * s0.C);
          }
      slots[op.out] = { data: out, H: Ho, W: Wo, C: s0.C };
    } else if (t === 8) { // CONCAT2
      const s1 = slots[op.in1], C = s0.C + s1.C, M = B * s0.H * s0.W, out = new Float32Array(M * C);
      for (let m = 0; m < M; m++) {
        out.set(s0.data.subarray(m * s0.C, (m + 1) * s0.C), m * C);
        out.set(s1.data.subarray(m * s1.C, (m + 1) * s1.C), m * C + s0.C);
      }
      slots[op.out] = { data: out, H: s0.H, W: s0.W, C };
    } else if (t === 9) { // LINEAR
      const M = B * s0.H * s0.W;
      const y = ops.linear(s0.data, matrix(op.w0, op.c_out_pad * s0.C), tfw.f32(op.b0, op.c_out), M, s0.C, op.c_out_pad, s0.C, op.c_out);
      if (op.act) for (let i = 0; i < y.length; i++) y[i] = applyActVal(y[i], op.act);
      slots[op.out] = { data: y, H: s0.H, W: s0.W, C: op.c_out };
    } else if (t === 10) { // ADD2
      const s1 = slots[op.in1], out = new Float32Array(s0.data.length);
      for (let i = 0; i < out.length; i++) {
        let v = s0.data[i] + s1.data[i];
        out[i] = op.act ? applyActVal(v, op.act) : v;
      }
      slots[op.out] = { data: out, H: s0.H, W: s0.W, C: s0.C };
    } else if (t === 11) { // SLICE_C
      const M = B * s0.H * s0.W, out = new Float32Array(M * op.c_out);
      for (let m = 0; m < M; m++) out.set(s0.data.subarray(m * s0.C + op.c_start, m * s0.C + op.c_start + op.c_out), m * op.c_out);
      slots[op.out] = { data: out, H: s0.H, W: s0.W, C: op.c_out };
    }
  }
  return slots[c.out_slot].data;
}

// =========================================================================
// 8. UNet (SD 1.5 / SDXL / ControlNet) & VAE Decoder
// =========================================================================
// Tag only SD projections and convolutions. SD self-attention has a
// separate marker so other engines can safely share the same ops instance.
function sdLinear(ops, x, w, b, M, K, N) {
  return ops.linear(x, w, b, M, K, N, K, N, true);
}

function sdConv3x3(ops, x, w, b, B, H, W, Ci, Co, stride = 1) {
  return ops.conv2dNhwc(x, w, b, B, H, W, Ci, Co, 3, 3, stride, stride, 1, 1, 1, 1, 0, { sd: true });
}

function runSdResblock(tfw, ops, pfx, x, B, H, W, Ci, Co, groups, temb, tembD) {
  let h = ops.groupNormNhwc(x, tfw.f32(`${pfx}gn1.w`, Ci), tfw.f32(`${pfx}gn1.b`, Ci), B, H, W, Ci, groups, 1e-5, 2);
  h = sdConv3x3(ops, h, tfw.f16(`${pfx}c1.w`, Co * 9 * Ci), tfw.f32(`${pfx}c1.b`, Co), B, H, W, Ci, Co).data;
  if (temb) {
    const ts = new Float32Array(temb.length);
    for (let i = 0; i < ts.length; i++) ts[i] = silu(temb[i]);
    const tp = sdLinear(ops, ts, tfw.f16(`${pfx}t.w`, Co * tembD), tfw.f32(`${pfx}t.b`, Co), B, tembD, Co);
    const sp = H * W;
    for (let b = 0; b < B; b++) for (let p = 0; p < sp; p++) for (let c = 0; c < Co; c++) h[(b * sp + p) * Co + c] += tp[b * Co + c];
  }
  h = ops.groupNormNhwc(h, tfw.f32(`${pfx}gn2.w`, Co), tfw.f32(`${pfx}gn2.b`, Co), B, H, W, Co, groups, 1e-5, 2);
  h = sdConv3x3(ops, h, tfw.f16(`${pfx}c2.w`, Co * 9 * Co), tfw.f32(`${pfx}c2.b`, Co), B, H, W, Co, Co).data;
  const skip = tfw.has(`${pfx}sk.w`)
    ? ops.conv2dNhwc(x, tfw.f16(`${pfx}sk.w`, Co * Ci), tfw.f32(`${pfx}sk.b`, Co),
      B, H, W, Ci, Co, 1, 1, 1, 1, 0, 0, 1, 1, 0, { sd: true }).data
    : x;
  addInPlace(h, skip);
  return h;
}

function runSpatialTf(tfw, ops, pfx, x, B, H, W, C, groups, nBlocks, nHeads, ctx, ctxLen, ctxD) {
  const M = B * H * W, Dh = C / nHeads;
  let h = ops.groupNormNhwc(x, tfw.f32(`${pfx}gn.w`, C), tfw.f32(`${pfx}gn.b`, C), B, H, W, C, groups, 1e-6, 0);
  h = sdLinear(ops, h, tfw.f16(`${pfx}pin.w`, C * C), tfw.f32(`${pfx}pin.b`, C), M, C, C);
  for (let i = 0; i < nBlocks; i++) {
    const bp = `${pfx}B${i}.`;
    const n1 = ops.layerNorm(h, tfw.f32(`${bp}ln1.w`, C), tfw.f32(`${bp}ln1.b`, C), M, C, 1e-5);
    const sq = sdLinear(ops, n1, tfw.f16(`${bp}sa.q`, C * C), null, M, C, C);
    const sk = sdLinear(ops, n1, tfw.f16(`${bp}sa.k`, C * C), null, M, C, C);
    const sv = sdLinear(ops, n1, tfw.f16(`${bp}sa.v`, C * C), null, M, C, C);
    const sa = ops.attention(sq, sk, sv, B, H * W, H * W, nHeads, nHeads, Dh, 1 / Math.sqrt(Dh),
      { sdSelf: true });
    addInPlace(h, sdLinear(ops, sa, tfw.f16(`${bp}sa.o`, C * C), tfw.f32(`${bp}sa.ob`, C), M, C, C));

    const n2 = ops.layerNorm(h, tfw.f32(`${bp}ln2.w`, C), tfw.f32(`${bp}ln2.b`, C), M, C, 1e-5);
    const xq = sdLinear(ops, n2, tfw.f16(`${bp}xa.q`, C * C), null, M, C, C);
    const xk = sdLinear(ops, ctx, tfw.f16(`${bp}xa.k`, C * ctxD), null, B * ctxLen, ctxD, C);
    const xv = sdLinear(ops, ctx, tfw.f16(`${bp}xa.v`, C * ctxD), null, B * ctxLen, ctxD, C);
    const xa = ops.attention(xq, xk, xv, B, H * W, ctxLen, nHeads, nHeads, Dh, 1 / Math.sqrt(Dh));
    addInPlace(h, sdLinear(ops, xa, tfw.f16(`${bp}xa.o`, C * C), tfw.f32(`${bp}xa.ob`, C), M, C, C));

    const n3 = ops.layerNorm(h, tfw.f32(`${bp}ln3.w`, C), tfw.f32(`${bp}ln3.b`, C), M, C, 1e-5);
    const ff1 = sdLinear(ops, n3, tfw.f16(`${bp}ff1.w`, 8 * C * C), tfw.f32(`${bp}ff1.b`, 8 * C), M, C, 8 * C);
    // GEGLU: [val, gate] = chunk(2) -> val * gelu(gate)
    const Mlp = 4 * C, ff = new Float32Array(M * Mlp);
    for (let m = 0; m < M; m++) {
      const o = m * 2 * Mlp, dst = m * Mlp;
      for (let j = 0; j < Mlp; j++) ff[dst + j] = ff1[o + j] * geluExact(ff1[o + Mlp + j]);
    }
    addInPlace(h, sdLinear(ops, ff, tfw.f16(`${bp}ff2.w`, C * Mlp), tfw.f32(`${bp}ff2.b`, C), M, Mlp, C));
  }
  h = sdLinear(ops, h, tfw.f16(`${pfx}pout.w`, C * C), tfw.f32(`${pfx}pout.b`, C), M, C, C);
  addInPlace(h, x);
  return h;
}

export function runUnetSd(tfw, inputs, ops) {
  const c = tfw.config;
  if (ops.sdFmaReady === true && (tfw.arch !== 'unet_sd' || (c.mode !== undefined && c.mode !== 0)))
    throw new TypeError('SD FMA supports only U-Net (unet_sd, mode 0 or omitted)');
  const B = inputs.B, groups = c.num_groups ?? 32;
  if (ops.sdSoftmaxReady === true && B !== 1) throw new RangeError('SD softmax supports only B1');
  if (ops.sdWinogradReady === true && (inputs.H !== 64 || inputs.W !== 64 || inputs.ctx_len !== 77 ||
      c.ctx_dim !== 768 || c.in_c !== 4 || c.out_c !== 4 || c.stages?.length !== 4 ||
      c.mid_attn_heads !== 8 || c.mid_attn_depth !== 1 ||
      ![320, 640, 1280, 1280].every((channels, i) => {
        const stage = c.stages[i];
        return stage?.c === channels && stage.num_res === 2 && stage.has_attn === +(i < 3) &&
          stage.attn_depth === +(i < 3) && stage.attn_heads === (i < 3 ? 8 : 1);
      })))
    throw new RangeError('SD Winograd requires the SD 1.5 U-Net profile');
  let H = inputs.H, W = inputs.W;
  const isVae = tfw.arch === 'vae_sd' || c.mode === 1;

  if (isVae) {
    let x = inputs.x, Ci = c.in_c;
    if (tfw.has('pq.w')) {
      const cPad = Math.ceil(Ci / 8) * 8;
      x = ops.conv2dNhwc(x, tfw.f16('pq.w', cPad * Ci).subarray(0, Ci * Ci), tfw.f32('pq.b', Ci), B, H, W, Ci, Ci, 1, 1).data;
    }
    const chs = c.channels;
    let C = chs[0];
    x = sdConv3x3(ops, x, tfw.f16('cin.w', C * 9 * Ci), tfw.f32('cin.b', C), B, H, W, Ci, C).data;
    x = runSdResblock(tfw, ops, 'M.R0.', x, B, H, W, C, C, groups, null, 0);
    // Mid self-attention
    const mn = ops.groupNormNhwc(x, tfw.f32('M.A.gn.w', C), tfw.f32('M.A.gn.b', C), B, H, W, C, groups, 1e-6, 0);
    const M = B * H * W;
    const mq = ops.linear(mn, tfw.f16('M.A.q', C * C), tfw.f32('M.A.qb', C), M, C, C);
    const mk = ops.linear(mn, tfw.f16('M.A.k', C * C), tfw.f32('M.A.kb', C), M, C, C);
    const mv = ops.linear(mn, tfw.f16('M.A.v', C * C), tfw.f32('M.A.vb', C), M, C, C);
    const ma = ops.attention(mq, mk, mv, B, H * W, H * W, 1, 1, C, 1 / Math.sqrt(C));
    addInPlace(x, ops.linear(ma, tfw.f16('M.A.o', C * C), tfw.f32('M.A.ob', C), M, C, C));
    x = runSdResblock(tfw, ops, 'M.R1.', x, B, H, W, C, C, groups, null, 0);
    for (let s = 0; s < chs.length; s++) {
      const Co = chs[s];
      for (let r = 0; r < c.layers_per_block; r++) {
        x = runSdResblock(tfw, ops, `U${s}.R${r}.`, x, B, H, W, C, Co, groups, null, 0);
        C = Co;
      }
      if (tfw.has(`U${s}.up.w`)) {
        const Ho = H * 2, Wo = W * 2, up = new Float32Array(B * Ho * Wo * C);
        for (let n = 0; n < B; n++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
          const src = ((n * H + (oy >> 1)) * W + (ox >> 1)) * C;
          up.set(x.subarray(src, src + C), ((n * Ho + oy) * Wo + ox) * C);
        }
        H = Ho; W = Wo;
        x = sdConv3x3(ops, up, tfw.f16(`U${s}.up.w`, C * 9 * C), tfw.f32(`U${s}.up.b`, C), B, H, W, C, C).data;
      }
    }
    x = ops.groupNormNhwc(x, tfw.f32('cout.gn.w', C), tfw.f32('cout.gn.b', C), B, H, W, C, groups, 1e-6, 2);
    const outPad = Math.ceil(c.out_c / 8) * 8;
    return sdConv3x3(ops, x, tfw.f16('cout.w', outPad * 9 * C).subarray(0, c.out_c * 9 * C), tfw.f32('cout.b', c.out_c), B, H, W, C, c.out_c).data;
  }

  // UNet (SD 1.5 / SDXL)
  const stages = c.stages, tdIn = c.temb_in_dim, td = c.temb_dim, ctxD = c.ctx_dim, ctx = inputs.ctx, ctxLen = inputs.ctx_len;
  const gEps = c.gn_eps ?? 1e-5;
  const gGroups = c.gn_groups ?? groups;
  const halfT = tdIn >> 1;
  const tSin = new Float32Array(B * tdIn);
  for (let b = 0; b < B; b++) {
    const tv = inputs.ts[b];
    for (let i = 0; i < halfT; i++) {
      const ang = tv * Math.exp(-Math.log(10000.0) * i / halfT);
      tSin[b * tdIn + i] = Math.cos(ang);
      tSin[b * tdIn + halfT + i] = Math.sin(ang);
    }
  }
  let temb = sdLinear(ops, tSin, tfw.f16('te1.w', td * tdIn), tfw.f32('te1.b', td), B, tdIn, td);
  for (let i = 0; i < temb.length; i++) temb[i] = silu(temb[i]);
  temb = sdLinear(ops, temb, tfw.f16('te2.w', td * td), tfw.f32('te2.b', td), B, td, td);
  if (tfw.has('ae1.w') && inputs.add_emb) {
    let ae = sdLinear(ops, inputs.add_emb, tfw.f16('ae1.w', td * c.add_emb_in_dim), tfw.f32('ae1.b', td), B, c.add_emb_in_dim, td);
    for (let i = 0; i < ae.length; i++) ae[i] = silu(ae[i]);
    addInPlace(temb, sdLinear(ops, ae, tfw.f16('ae2.w', td * td), tfw.f32('ae2.b', td), B, td, td));
  }
  let C = stages[0].c;
  let x = sdConv3x3(ops, inputs.x, tfw.f16('cin.w', C * 9 * c.in_c), tfw.f32('cin.b', C), B, H, W, c.in_c, C).data;
  const skips = [{ data: x.slice(), H, W, C }];
  for (let s = 0; s < stages.length; s++) {
    const st = stages[s], Co = st.c;
    for (let r = 0; r < st.num_res; r++) {
      x = runSdResblock(tfw, ops, `D${s}.R${r}.`, x, B, H, W, C, Co, gGroups, temb, td);
      C = Co;
      if (st.has_attn) x = runSpatialTf(tfw, ops, `D${s}.A${r}.`, x, B, H, W, C, gGroups, st.attn_depth, st.attn_heads, ctx, ctxLen, ctxD);
      skips.push({ data: x.slice(), H, W, C });
    }
    if (tfw.has(`D${s}.dn.w`)) {
      const r = sdConv3x3(ops, x, tfw.f16(`D${s}.dn.w`, C * 9 * C), tfw.f32(`D${s}.dn.b`, C), B, H, W, C, C, 2);
      x = r.data; H = r.H; W = r.W;
      skips.push({ data: x.slice(), H, W, C });
    }
  }
  x = runSdResblock(tfw, ops, 'M.R0.', x, B, H, W, C, C, gGroups, temb, td);
  x = runSpatialTf(tfw, ops, 'M.A0.', x, B, H, W, C, gGroups, c.mid_attn_depth, c.mid_attn_heads, ctx, ctxLen, ctxD);
  x = runSdResblock(tfw, ops, 'M.R1.', x, B, H, W, C, C, gGroups, temb, td);
  if (inputs.ctrl_mid) addInPlace(x, inputs.ctrl_mid);

  const upStages = [...stages].reverse();
  for (let s = 0; s < upStages.length; s++) {
    const st = upStages[s], Co = st.c;
    for (let r = 0; r < st.num_res + 1; r++) {
      const sk = skips.pop();
      const catC = C + sk.C, M = B * H * W;
      const cat = new Float32Array(M * catC);
      for (let m = 0; m < M; m++) {
        cat.set(x.subarray(m * C, (m + 1) * C), m * catC);
        cat.set(sk.data.subarray(m * sk.C, (m + 1) * sk.C), m * catC + C);
      }
      x = runSdResblock(tfw, ops, `U${s}.R${r}.`, cat, B, H, W, catC, Co, gGroups, temb, td);
      C = Co;
      if (st.has_attn) x = runSpatialTf(tfw, ops, `U${s}.A${r}.`, x, B, H, W, C, gGroups, st.attn_depth, st.attn_heads, ctx, ctxLen, ctxD);
    }
    if (tfw.has(`U${s}.up.w`)) {
      const Ho = H * 2, Wo = W * 2, up = new Float32Array(B * Ho * Wo * C);
      for (let n = 0; n < B; n++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
        const src = ((n * H + (oy >> 1)) * W + (ox >> 1)) * C;
        up.set(x.subarray(src, src + C), ((n * Ho + oy) * Wo + ox) * C);
      }
      H = Ho; W = Wo;
      x = sdConv3x3(ops, up, tfw.f16(`U${s}.up.w`, C * 9 * C), tfw.f32(`U${s}.up.b`, C), B, H, W, C, C).data;
    }
  }
  x = ops.groupNormNhwc(x, tfw.f32('cout.gn.w', C), tfw.f32('cout.gn.b', C), B, H, W, C, gGroups, gEps, 2);
  const outPad = c.out_c_pad ?? Math.ceil(c.out_c / 8) * 8;
  return sdConv3x3(ops, x, tfw.f16('cout.w', outPad * 9 * C).subarray(0, c.out_c * 9 * C), tfw.f32('cout.b', c.out_c), B, H, W, C, c.out_c).data;
}

// =========================================================================
// 9. LLM-Codec TTS (Qwen3-TTS / XTTS-v2 / OmniVoice multi-codebook decode)
// =========================================================================
import { barkCoarse } from './llm_tts_bark.mjs';

export function runLlmTts(tfw, inputs, ops) {
  const c = tfw.config;
  const bark = barkCoarse(tfw, inputs);
  const D = c.d_model, L = c.num_layers, H = c.num_heads, Hkv = c.num_kv_heads, Dh = c.head_dim;
  const qD = H * Dh, kvD = Hkv * Dh, Mlp = c.mlp_dim, K = c.num_codebooks, Vc = c.codec_vocab, Vpad = c.codec_vocab_pad;
  const eps = c.ln_eps ?? 1e-6;
  const textEmb = tfw.f16('text_emb', c.text_vocab * D);
  const codecEmb = bark ? textEmb : tfw.f16('codec_emb', K * Vc * D);
  const headsW = tfw.f16('codec_heads.w', K * Vpad * D);
  const maxSteps = inputs.max_steps;
  const prompt = inputs.prompt_ids;
  const P = prompt.length;
  const totalT = P + maxSteps;
  const kCache = Array.from({ length: L }, () => new Float32Array(totalT * kvD));
  const vCache = Array.from({ length: L }, () => new Float32Array(totalT * kvD));

  const forwardStep = (xIn, pos, nTok) => {
    bark?.addPositions(xIn, pos);
    let x = xIn;
    for (let l = 0; l < L; l++) {
      const p = `L${l}.`;
      const xn = normRow(ops, x, tfw.f32(`${p}ln1.w`, D), c.is_rms || bark ? null : tfw.f32(`${p}ln1.b`, D), nTok, D, c.is_rms, eps);
      const qkv = ops.linear(xn, tfw.f16(`${p}qkv.w`, (qD + 2 * kvD) * D), c.has_bias ? tfw.f32(`${p}qkv.b`, qD + 2 * kvD) : null, nTok, D, qD + 2 * kvD);
      let [q, k, v] = splitQKV(qkv, nTok, qD, kvD);
      if (c.has_qk_norm) {
        q = ops.rmsNorm(q, tfw.f32(`${p}q_nw`, Dh), nTok * H, Dh, eps);
        k = ops.rmsNorm(k, tfw.f32(`${p}k_nw`, Dh), nTok * Hkv, Dh, eps);
      }
      if (c.has_rope) {
        ops.applyRope1d(q, 1, nTok, H, Dh, c.rope_theta, pos);
        ops.applyRope1d(k, 1, nTok, Hkv, Dh, c.rope_theta, pos);
      }
      kCache[l].set(k, pos * kvD);
      vCache[l].set(v, pos * kvD);
      const kvLen = pos + nTok;
      const attn = ops.attention(q, kCache[l].subarray(0, kvLen * kvD), vCache[l].subarray(0, kvLen * kvD), 1, nTok, kvLen, H, Hkv, Dh, 1 / Math.sqrt(Dh), { causal: nTok > 1 });
      addInPlace(x, ops.linear(attn, tfw.f16(`${p}out.w`, D * qD), c.has_bias ? tfw.f32(`${p}out.b`, D) : null, nTok, qD, D));

      const xn2 = normRow(ops, x, tfw.f32(`${p}ln2.w`, D), c.is_rms || bark ? null : tfw.f32(`${p}ln2.b`, D), nTok, D, c.is_rms, eps);
      let ff;
      if (c.is_gated) {
        ff = swigluAct(ops.linear(xn2, tfw.f16(`${p}fc1.w`, 2 * Mlp * D), null, nTok, D, 2 * Mlp), nTok, Mlp);
      } else {
        ff = ops.linear(xn2, tfw.f16(`${p}fc1.w`, Mlp * D), c.has_bias ? tfw.f32(`${p}fc1.b`, Mlp) : null, nTok, D, Mlp);
        for (let i = 0; i < ff.length; i++) ff[i] = geluExact(ff[i]);
      }
      addInPlace(x, ops.linear(ff, tfw.f16(`${p}fc2.w`, D * Mlp), c.has_bias ? tfw.f32(`${p}fc2.b`, D) : null, nTok, Mlp, D));
    }
    const last = x.subarray((nTok - 1) * D, nTok * D);
    const fn = normRow(ops, last, tfw.f32('final_ln.w', D), c.is_rms || bark ? null : tfw.f32('final_ln.b', D), 1, D, c.is_rms, eps);
    const logits = ops.linear(fn, headsW, null, 1, D, K * Vpad);
    if (bark) return bark.greedy(logits, pos + nTok);
    const codes = new Int32Array(K);
    for (let k = 0; k < K; k++) {
      let bv = -Infinity, bi = 0;
      const base = k * Vpad;
      for (let v = 0; v < Vc; v++) if (logits[base + v] > bv) { bv = logits[base + v]; bi = v; }
      codes[k] = bi;
    }
    return codes;
  };

  const x0 = new Float32Array(P * D);
  for (let i = 0; i < P; i++) x0.set(textEmb.subarray(prompt[i] * D, (prompt[i] + 1) * D), i * D);
  const outCodes = new Int32Array(maxSteps * K);
  let cur = forwardStep(x0, 0, P);
  outCodes.set(cur, 0);
  for (let st = 1; st < maxSteps; st++) {
    const embSum = new Float32Array(D);
    for (let k = 0; k < K; k++) {
      const off = (k * Vc + cur[k]) * D;
      for (let d = 0; d < D; d++) embSum[d] += codecEmb[off + d];
    }
    cur = forwardStep(embSum, P + st - 1, 1);
    outCodes.set(cur, st * K);
  }
  return outCodes;
}

// =========================================================================
// 10. Neural Vocoders (Vocos ConvNeXt-1D + ISTFT & BigVGAN SnakeBeta MRF)
// =========================================================================
import { checkHiftF0 } from './vocoder_hift.mjs';

// The existing grouped convolution accumulates in JS, starting with the
// bias and rounding once into FP32. Keep that order in channels-last layout.
// Only the first and last three frames of each utterance need clipping.
function vocosDepthwise7(x, w, bias, B, T, D, out) {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const row = (b * T + t) * D;
      if (t < 3 || t >= T - 3) {
        const first = Math.max(0, 3 - t), end = Math.min(7, T + 3 - t);
        for (let d = 0; d < D; d++) {
          let y = bias[d];
          for (let k = first; k < end; k++) y += x[row + d + (k - 3) * D] * w[d * 7 + k];
          out[row + d] = y;
        }
      } else {
        for (let d = 0; d < D; d++) {
          const i = row + d, j = d * 7;
          out[i] = bias[d] + x[i - 3 * D] * w[j] + x[i - 2 * D] * w[j + 1] +
            x[i - D] * w[j + 2] + x[i] * w[j + 3] + x[i + D] * w[j + 4] +
            x[i + 2 * D] * w[j + 5] + x[i + 3 * D] * w[j + 6];
        }
      }
    }
  }
}

function vocosDepthwiseNcl(ops, x, w, bias, B, T, D, K, out) {
  const xNcl = new Float32Array(B * D * T);
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) xNcl[(b * D + d) * T + t] = x[(b * T + t) * D + d];
  const dw = ops.conv1dNcl(xNcl, w, bias, B, D, T, D, K, 1, K >> 1, 1, D);
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) out[(b * T + t) * D + d] = dw.data[(b * D + d) * T + t];
}

export function runVocoder(tfw, inputs, ops) {
  const c = tfw.config;
  const B = inputs.B, T = inputs.T;
  if (c.mode === 'hift_f0') {
    checkHiftF0(tfw, inputs);
    let x = inputs.mel;
    for (let i = 0; i < 5; i++) {
      const name = 'condnet.' + (2 * i), ci = i ? 512 : 80;
      x = ops.conv1dNcl(x, tfw.f32(name + '.weight', 512 * ci * 3), tfw.f32(name + '.bias', 512),
        B, ci, T, 512, 3, 1, 1).data;
      for (let j = 0; j < x.length; j++) if (x[j] < 0) x[j] = Math.expm1(x[j]);
    }
    const y = ops.conv1dNcl(x, tfw.f32('classifier.weight', 512), tfw.f32('classifier.bias', 1),
      B, 512, T, 1, 1).data;
    for (let j = 0; j < y.length; j++) y[j] = Math.abs(y[j]);
    return y;
  }
  if (c.mode === 0) {
    // Vocos
    const D = c.d_model, Mlp = c.mlp_dim, M = B * T;
    const emb = ops.conv1dNcl(inputs.mel, tfw.f32('emb.w', D * c.n_mels * c.emb_kernel), tfw.f32('emb.b', D), B, c.n_mels, T, D, c.emb_kernel, 1, c.emb_kernel >> 1);
    let x = new Float32Array(M * D);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) x[(b * T + t) * D + d] = emb.data[(b * D + d) * T + t];
    x = ops.layerNorm(x, tfw.f32('emb_ln.w', D), tfw.f32('emb_ln.b', D), M, D, 1e-6);
    const direct = tfw.arch === 'vocos' && tfw.manifest?.format === 'plan90_vocos_fp32' &&
      c.dw_kernel === 7 && D === 512 && T === 128;
    const dwBtc = new Float32Array(M * D);
    for (let l = 0; l < c.num_layers; l++) {
      const p = `L${l}.`;
      const w = tfw.f32(`${p}dw.w`, D * c.dw_kernel), bias = tfw.f32(`${p}dw.b`, D);
      if (direct) vocosDepthwise7(x, w, bias, B, T, D, dwBtc);
      else vocosDepthwiseNcl(ops, x, w, bias, B, T, D, c.dw_kernel, dwBtc);
      let h = ops.layerNorm(dwBtc, tfw.f32(`${p}ln.w`, D), tfw.f32(`${p}ln.b`, D), M, D, 1e-6);
      h = ops.linear(h, tfw.f16(`${p}pw1.w`, Mlp * D), tfw.f32(`${p}pw1.b`, Mlp), M, D, Mlp);
      for (let i = 0; i < h.length; i++) h[i] = geluExact(h[i]);
      h = ops.linear(h, tfw.f16(`${p}pw2.w`, D * Mlp), tfw.f32(`${p}pw2.b`, D), M, Mlp, D);
      addResidualLS(x, h, tfw.f32(`${p}gamma`, D), M, D);
    }
    x = ops.layerNorm(x, tfw.f32('fin_ln.w', D), tfw.f32('fin_ln.b', D), M, D, 1e-6);
    const spec = ops.linear(x, tfw.f16('head.w', c.head_out_pad * D), tfw.f32('head.b', c.head_out), M, D, c.head_out_pad, D, c.head_out);
    return ops.istft(spec, tfw.f32('istft_window', c.n_fft), B, T, c.n_fft, c.hop_length);
  }
  // BigVGAN SnakeBeta MRF
  const snake = (arr, a, bArr, C, len) => {
    const out = new Float32Array(arr.length);
    for (let n = 0; n < B; n++) {
      for (let ch = 0; ch < C; ch++) {
        const av = Math.exp(a[ch]), invB = bArr ? Math.exp(-bArr[ch]) : 1 / av;
        const base = (n * C + ch) * len;
        for (let t = 0; t < len; t++) {
          const v = arr[base + t], s = Math.sin(av * v);
          out[base + t] = v + invB * s * s;
        }
      }
    }
    return out;
  };
  let C = c.upsample_initial_channel, len = T;
  const hasB = !!c.has_beta;
  let x = ops.conv1dNcl(inputs.mel, tfw.f32('pre.w', C * c.n_mels * 7), tfw.f32('pre.b', C), B, c.n_mels, len, C, 7, 1, 3).data;
  for (let s = 0; s < c.up_rates.length; s++) {
    const sp = `U${s}.`, rate = c.up_rates[s], uk = c.up_kernels[s], Co = C >> 1;
    x = snake(x, tfw.f32(`${sp}a`, C), hasB ? tfw.f32(`${sp}b`, C) : null, C, len);
    const tr = ops.convTranspose1dNcl(x, tfw.f32(`${sp}w`, C * Co * uk), tfw.f32(`${sp}bc`, Co), B, C, len, Co, uk, rate, (uk - rate) >> 1);
    x = tr.data; len = tr.T; C = Co;
    const mrfSum = new Float32Array(x.length);
    for (let r = 0; r < c.res_kernels.length; r++) {
      const rk = c.res_kernels[r];
      let h = x.slice();
      for (let d = 0; d < c.res_dils.length; d++) {
        const dp = `${sp}R${r}.D${d}.`, dil = c.res_dils[d];
        let z = snake(h, tfw.f32(`${dp}a1`, C), hasB ? tfw.f32(`${dp}b1`, C) : null, C, len);
        z = ops.conv1dNcl(z, tfw.f32(`${dp}c1.w`, C * C * rk), tfw.f32(`${dp}c1.b`, C), B, C, len, C, rk, 1, ((rk - 1) * dil) >> 1, dil).data;
        z = snake(z, tfw.f32(`${dp}a2`, C), hasB ? tfw.f32(`${dp}b2`, C) : null, C, len);
        z = ops.conv1dNcl(z, tfw.f32(`${dp}c2.w`, C * C * rk), tfw.f32(`${dp}c2.b`, C), B, C, len, C, rk, 1, (rk - 1) >> 1, 1).data;
        addInPlace(h, z);
      }
      addInPlace(mrfSum, h);
    }
    const invR = 1 / c.res_kernels.length;
    for (let i = 0; i < x.length; i++) x[i] = mrfSum[i] * invR;
  }
  x = snake(x, tfw.f32('post.a', C), hasB ? tfw.f32('post.b', C) : null, C, len);
  const y = ops.conv1dNcl(x, tfw.f32('post.w', C * 7), tfw.f32('post.bc', 1), B, C, len, 1, 7, 1, 3).data;
  for (let i = 0; i < y.length; i++) y[i] = Math.tanh(y[i]);
  return y;
}

// =========================================================================
// 11. SAM 2.1 / SAM 3 (Hiera Multi-Scale + 2D-RoPE Memory Attention)
// =========================================================================
function applyRope2dInterleaved(x, B, Hsp, Wsp, H, Dh, theta = 10000.0) {
  const half = Dh >> 1, qtr = Dh >> 2, HW = Hsp * Wsp, D = H * Dh;
  const freqs = new Float32Array(qtr);
  for (let i = 0; i < qtr; i++) freqs[i] = 1 / Math.pow(theta, (2 * i) / half);
  for (let b = 0; b < B; b++) {
    for (let py = 0; py < Hsp; py++) {
      for (let px = 0; px < Wsp; px++) {
        const idx = b * HW + py * Wsp + px;
        for (let h = 0; h < H; h++) {
          const base = idx * D + h * Dh;
          for (let i = 0; i < qtr; i++) {
            const ax = px * freqs[i], ay = py * freqs[i];
            const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
            const x0 = x[base + 2 * i], x1 = x[base + 2 * i + 1];
            x[base + 2 * i] = x0 * cx - x1 * sx; x[base + 2 * i + 1] = x0 * sx + x1 * cx;
            const y0 = x[base + half + 2 * i], y1 = x[base + half + 2 * i + 1];
            x[base + half + 2 * i] = y0 * cy - y1 * sy; x[base + half + 2 * i + 1] = y0 * sy + y1 * cy;
          }
        }
      }
    }
  }
}

export function runSam23(tfw, inputs, ops) {
  const block0 = checkSamBlock0(tfw, inputs);
  const c = tfw.config;
  const { matrix, has } = samImageMatrix(tfw);
  const B = inputs.B;
  const stemK = c.stem_k ?? 7, stemS = c.stem_s ?? 4, stemP = c.stem_p ?? 3;
  let D = c.stem_dim ?? c.blocks[0].dim_in;
  const st = ops.conv2dNhwc(inputs.img, matrix('stem.w', D * stemK * stemK * (c.in_c ?? 3)), tfw.f32('stem.b', D), B, inputs.H, inputs.W, c.in_c ?? 3, D, stemK, stemK, stemS, stemS, stemP, stemP);
  let H = st.H, W = st.W, x = st.data;
  const pos2d = tfw.f32('pos2d', H * W * D);
  for (let b = 0; b < B; b++) for (let i = 0; i < H * W * D; i++) x[b * H * W * D + i] += pos2d[i];

  for (let bi = 0; bi < c.blocks.length; bi++) {
    const bc = c.blocks[bi], p = `B${bi}.`, Din = bc.dim_in, Dout = bc.dim_out, nh = bc.heads, Dh = Dout / nh, qPool = bc.q_pool;
    const mlpDim = bc.mlp_dim ?? bc.mlp;
    const ws = bc.win_size ?? bc.win ?? 0;
    const xn = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, Din), tfw.f32(`${p}ln1.b`, Din), B * H * W, Din, 1e-6);
    const qkv = ops.linear(xn, matrix(`${p}qkv.w`, 3 * Dout * Din), tfw.f32(`${p}qkv.b`, 3 * Dout), B * H * W, Din, 3 * Dout);
    let [q, k, v] = splitQKV(qkv, B * H * W, Dout, Dout);
    let Hn = H, Wn = W, skip = x;
    const pool2 = (src, C) => {
      const out = new Float32Array(B * (H >> 1) * (W >> 1) * C);
      const h2 = H >> 1, w2 = W >> 1;
      for (let b = 0; b < B; b++) for (let oy = 0; oy < h2; oy++) for (let ox = 0; ox < w2; ox++) {
        const dst = ((b * h2 + oy) * w2 + ox) * C;
        for (let ch = 0; ch < C; ch++) {
          let mx = -Infinity;
          for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
            const val = src[((b * H + oy * 2 + dy) * W + ox * 2 + dx) * C + ch];
            if (val > mx) mx = val;
          }
          out[dst + ch] = mx;
        }
      }
      return out;
    };
    if (has(`${p}skip.w`)) {
      skip = ops.linear(xn, matrix(`${p}skip.w`, Dout * Din), tfw.f32(`${p}skip.b`, Dout), B * H * W, Din, Dout);
      if (qPool) skip = pool2(skip, Dout);
    } else if (qPool) {
      skip = pool2(x, Din);
    }
    if (qPool) {
      Hn = H >> 1; Wn = W >> 1;
      q = pool2(q, Dout);
    }
    let attn;
    if (ws > 0 && !qPool && H % ws === 0 && W % ws === 0) {
      const nwy = H / ws, nwx = W / ws, nW = B * nwy * nwx, wSq = ws * ws;
      const packW = (src) => {
        const dst = new Float32Array(nW * wSq * Dout);
        for (let b = 0; b < B; b++) for (let wy = 0; wy < nwy; wy++) for (let wx = 0; wx < nwx; wx++) {
          const wb = (b * nwy + wy) * nwx + wx;
          for (let y = 0; y < ws; y++) for (let xx = 0; xx < ws; xx++) {
            const sOff = ((b * H + wy * ws + y) * W + wx * ws + xx) * Dout;
            dst.set(src.subarray(sOff, sOff + Dout), (wb * wSq + y * ws + xx) * Dout);
          }
        }
        return dst;
      };
      const aw = ops.attention(packW(q), packW(k), packW(v), nW, wSq, wSq, nh, nh, Dh, 1 / Math.sqrt(Dh));
      attn = new Float32Array(B * H * W * Dout);
      for (let b = 0; b < B; b++) for (let wy = 0; wy < nwy; wy++) for (let wx = 0; wx < nwx; wx++) {
        const wb = (b * nwy + wy) * nwx + wx;
        for (let y = 0; y < ws; y++) for (let xx = 0; xx < ws; xx++) {
          const dOff = ((b * H + wy * ws + y) * W + wx * ws + xx) * Dout;
          attn.set(aw.subarray((wb * wSq + y * ws + xx) * Dout, (wb * wSq + y * ws + xx + 1) * Dout), dOff);
        }
      }
    } else {
      attn = ops.attention(q, k, v, B, Hn * Wn, H * W, nh, nh, Dh, 1 / Math.sqrt(Dh));
    }
    H = Hn; W = Wn; D = Dout;
    const M = B * H * W;
    x = ops.linear(attn, matrix(`${p}proj.w`, D * D), tfw.f32(`${p}proj.b`, D), M, D, D);
    addInPlace(x, skip);
    const xn2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, 1e-6);
    const f1 = ops.linear(xn2, matrix(`${p}fc1.w`, mlpDim * D), tfw.f32(`${p}fc1.b`, mlpDim), M, D, mlpDim);
    for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
    addInPlace(x, ops.linear(f1, matrix(`${p}fc2.w`, D * mlpDim), tfw.f32(`${p}fc2.b`, D), M, mlpDim, D));
  }

  if (block0) return x;
  const Dm = c.fpn_dim ?? c.neck_dim, memD = c.mem_dim ?? Dm, M = B * H * W;
  x = ops.linear(x, matrix('neck.w', Dm * D), tfw.f32('neck.b', Dm), M, D, Dm);
  const nMem = c.mem_layers ?? 0;
  if (nMem > 0 && inputs.mem) {
    const nh = c.mem_heads, Dh = Dm / nh, mMlp = c.mem_mlp_dim, memLen = inputs.mem_len;
    for (let l = 0; l < nMem; l++) {
      const p = `M${l}.`;
      const n1 = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, Dm), tfw.f32(`${p}ln1.b`, Dm), M, Dm, 1e-6);
      const sqkv = ops.linear(n1, tfw.f16(`${p}sa.qkv.w`, 3 * Dm * Dm), tfw.f32(`${p}sa.qkv.b`, 3 * Dm), M, Dm, 3 * Dm);
      const [sq, sk, sv] = splitQKV(sqkv, M, Dm, Dm);
      applyRope2dInterleaved(sq, B, H, W, nh, Dh, c.rope_theta ?? 10000);
      applyRope2dInterleaved(sk, B, H, W, nh, Dh, c.rope_theta ?? 10000);
      const sa = ops.attention(sq, sk, sv, B, H * W, H * W, nh, nh, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(sa, tfw.f16(`${p}sa.o.w`, Dm * Dm), tfw.f32(`${p}sa.o.b`, Dm), M, Dm, Dm));

      const n2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, Dm), tfw.f32(`${p}ln2.b`, Dm), M, Dm, 1e-6);
      const xq = ops.linear(n2, tfw.f16(`${p}xa.q.w`, Dm * Dm), tfw.f32(`${p}xa.q.b`, Dm), M, Dm, Dm);
      const xk = ops.linear(inputs.mem, tfw.f16(`${p}xa.k.w`, Dm * memD), tfw.f32(`${p}xa.k.b`, Dm), B * memLen, memD, Dm);
      const xv = ops.linear(inputs.mem, tfw.f16(`${p}xa.v.w`, Dm * memD), tfw.f32(`${p}xa.v.b`, Dm), B * memLen, memD, Dm);
      applyRope2dInterleaved(xq, B, H, W, nh, Dh, c.rope_theta ?? 10000);
      const xa = ops.attention(xq, xk, xv, B, H * W, memLen, nh, nh, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(xa, tfw.f16(`${p}xa.o.w`, Dm * Dm), tfw.f32(`${p}xa.o.b`, Dm), M, Dm, Dm));

      const n3 = ops.layerNorm(x, tfw.f32(`${p}ln3.w`, Dm), tfw.f32(`${p}ln3.b`, Dm), M, Dm, 1e-6);
      const f1 = ops.linear(n3, tfw.f16(`${p}fc1.w`, mMlp * Dm), tfw.f32(`${p}fc1.b`, mMlp), M, Dm, mMlp);
      for (let i = 0; i < f1.length; i++) f1[i] = relu(f1[i]);
      addInPlace(x, ops.linear(f1, tfw.f16(`${p}fc2.w`, Dm * mMlp), tfw.f32(`${p}fc2.b`, Dm), M, mMlp, Dm));
    }
    x = ops.layerNorm(x, tfw.f32('mem.ln.w', Dm), tfw.f32('mem.ln.b', Dm), M, Dm, 1e-6);
  }
  return x;
}

// =========================================================================
// 12. DETR Family (RT-DETR v2, Table Transformer, Grounding DINO MS-DeformAttn)
// =========================================================================
export function runDetrExt(tfw, inputs, ops) {
  return decodeDetr(tfw, prepareDetr(tfw.config, inputs, false), ops);
}

function decodeDetr(tfw, inputs, ops) {
  const c = inputs.config;
  const B = inputs.B, Q = inputs.Q, M = B * Q, D = c.d_model, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim;
  let x = inputs.queries;
  const mem = inputs.memory, S = inputs.S;

  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const sqkv = ops.linear(x, tfw.f16(`${p}sa.qkv.w`, 3 * D * D), tfw.f32(`${p}sa.qkv.b`, 3 * D), M, D, 3 * D);
    const [sq, sk, sv] = splitQKV(sqkv, M, D, D);
    const sa = ops.attention(sq, sk, sv, B, Q, Q, H, H, Dh, 1 / Math.sqrt(Dh));
    addInPlace(x, ops.linear(sa, tfw.f16(`${p}sa.o.w`, D * D), tfw.f32(`${p}sa.o.b`, D), M, D, D));
    x = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), M, D, 1e-5);

    if (c.has_text_ca && inputs.text) {
      const St = inputs.St;
      const tq = ops.linear(x, tfw.f16(`${p}ta.q.w`, D * D), tfw.f32(`${p}ta.q.b`, D), M, D, D);
      const tk = ops.linear(inputs.text, tfw.f16(`${p}ta.k.w`, D * D), tfw.f32(`${p}ta.k.b`, D), B * St, D, D);
      const tv = ops.linear(inputs.text, tfw.f16(`${p}ta.v.w`, D * D), tfw.f32(`${p}ta.v.b`, D), B * St, D, D);
      const ta = ops.attention(tq, tk, tv, B, Q, St, H, H, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(ta, tfw.f16(`${p}ta.o.w`, D * D), tfw.f32(`${p}ta.o.b`, D), M, D, D));
      x = ops.layerNorm(x, tfw.f32(`${p}lnt.w`, D), tfw.f32(`${p}lnt.b`, D), M, D, 1e-5);
    }

    let ca;
    if (c.use_deform) {
      const Lvl = c.num_levels, P = c.num_points;
      const val = ops.linear(mem, tfw.f16(`${p}val.w`, D * D), tfw.f32(`${p}val.b`, D), B * S, D, D);
      const nOff = H * Lvl * P * 2, nOffPad = Math.ceil(nOff / 8) * 8;
      const nAw = H * Lvl * P, nAwPad = Math.ceil(nAw / 8) * 8;
      const offs = ops.linear(x, tfw.f16(`${p}off.w`, nOffPad * D), tfw.f32(`${p}off.b`, nOff), M, D, nOffPad, D, nOff);
      const aw = ops.linear(x, tfw.f16(`${p}aw.w`, nAwPad * D), tfw.f32(`${p}aw.b`, nAw), M, D, nAwPad, D, nAw);
      ca = new Float32Array(M * D);
      const meta = inputs.meta;
      for (let b = 0; b < B; b++) {
        for (let q = 0; q < Q; q++) {
          const mq = b * Q + q;
          for (let h = 0; h < H; h++) {
            const lpCnt = Lvl * P;
            const awBase = mq * nAw + h * lpCnt;
            let mx = -Infinity;
            for (let i = 0; i < lpCnt; i++) if (aw[awBase + i] > mx) mx = aw[awBase + i];
            let sm = 0;
            const probs = new Float32Array(lpCnt);
            for (let i = 0; i < lpCnt; i++) { probs[i] = Math.exp(aw[awBase + i] - mx); sm += probs[i]; }
            for (let i = 0; i < lpCnt; i++) probs[i] /= sm;
            for (let lv = 0; lv < Lvl; lv++) {
              const Hl = meta[3 * lv], Wl = meta[3 * lv + 1];
              const rx = inputs.ref_pts[(mq * Lvl + lv) * 2];
              const ry = inputs.ref_pts[(mq * Lvl + lv) * 2 + 1];
              for (let pt = 0; pt < P; pt++) {
                const idx = lv * P + pt;
                const wt = probs[idx];
                const ox = offs[mq * nOff + (h * lpCnt + idx) * 2];
                const oy = offs[mq * nOff + (h * lpCnt + idx) * 2 + 1];
                const sx = (rx + ox / Wl) * Wl - 0.5;
                const sy = (ry + oy / Hl) * Hl - 0.5;
                const x0 = Math.floor(sx), y0 = Math.floor(sy), x1 = x0 + 1, y1 = y0 + 1;
                const lx = sx - x0, ly = sy - y0;
                const w00 = (1 - lx) * (1 - ly), w01 = lx * (1 - ly), w10 = (1 - lx) * ly, w11 = lx * ly;
                const base = b * S + meta[3 * lv + 2];
                const dst = mq * D + h * Dh;
                const addCorner = (yy, xx, ww) => {
                  if (yy < 0 || yy >= Hl || xx < 0 || xx >= Wl) return;
                  const vOff = (base + yy * Wl + xx) * D + h * Dh;
                  const f = wt * ww;
                  for (let d = 0; d < Dh; d++) ca[dst + d] += f * val[vOff + d];
                };
                addCorner(y0, x0, w00); addCorner(y0, x1, w01); addCorner(y1, x0, w10); addCorner(y1, x1, w11);
              }
            }
          }
        }
      }
    } else {
      const cq = ops.linear(x, tfw.f16(`${p}ca.q.w`, D * D), tfw.f32(`${p}ca.q.b`, D), M, D, D);
      const ck = ops.linear(mem, tfw.f16(`${p}ca.k.w`, D * D), tfw.f32(`${p}ca.k.b`, D), B * S, D, D);
      const cv = ops.linear(mem, tfw.f16(`${p}ca.v.w`, D * D), tfw.f32(`${p}ca.v.b`, D), B * S, D, D);
      ca = ops.attention(cq, ck, cv, B, Q, S, H, H, Dh, 1 / Math.sqrt(Dh));
    }
    addInPlace(x, ops.linear(ca, tfw.f16(`${p}ca.o.w`, D * D), tfw.f32(`${p}ca.o.b`, D), M, D, D));
    x = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, 1e-5);
    const f1 = ops.linear(x, tfw.f16(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), M, D, Mlp);
    for (let i = 0; i < f1.length; i++) f1[i] = relu(f1[i]);
    addInPlace(x, ops.linear(f1, tfw.f16(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), M, Mlp, D));
    x = ops.layerNorm(x, tfw.f32(`${p}ln3.w`, D), tfw.f32(`${p}ln3.b`, D), M, D, 1e-5);
  }
  const cls = ops.linear(x, tfw.f16('cls.w', c.num_classes_pad * D), tfw.f32('cls.b', c.num_classes), M, D, c.num_classes_pad, D, c.num_classes);
  let bx = ops.linear(x, tfw.f16('box1.w', D * D), tfw.f32('box1.b', D), M, D, D);
  for (let i = 0; i < bx.length; i++) bx[i] = relu(bx[i]);
  bx = ops.linear(bx, tfw.f16('box2.w', D * D), tfw.f32('box2.b', D), M, D, D);
  for (let i = 0; i < bx.length; i++) bx[i] = relu(bx[i]);
  const box = ops.linear(bx, tfw.f16('box3.w', 8 * D), tfw.f32('box3.b', 4), M, D, 8, D, 4);
  for (let i = 0; i < box.length; i++) box[i] = sigmoid(box[i]);
  return { cls, box };
}

// =========================================================================
// 13. Extended Audio (ECAPA-TDNN, AST, MusicGen 4-codebook KV-cached)
// =========================================================================
export function runAudioExt(tfw, inputs, ops) {
  const c = tfw.config;
  if (c.mode === 1 || tfw.arch === 'ast') {
    // v1 is the existing local AST module, with a bare linear head.
    const legacy = tfw.arch === 'ast' && c.mode === 1 && tfw.manifest?.version === 1 &&
      !('format' in tfw.manifest) && c.model_type === undefined && c.has_head_ln === undefined;
    if (!legacy) checkAst(tfw, inputs);
  } else if (c.mode !== 0 && c.mode !== 2) throw new Error('Unsupported audio mode');
  if (c.mode === 0) {
    // ECAPA-TDNN: mel [B, T, n_mels] -> [B, emb_dim]
    const B = inputs.B, T = inputs.T, C = c.channels, sc = c.scale, cs = C / sc;
    const xNcl = new Float32Array(B * c.n_mels * T);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let m = 0; m < c.n_mels; m++) xNcl[(b * c.n_mels + m) * T + t] = inputs.mel[(b * T + t) * c.n_mels + m];
    let x = ops.conv1dNcl(xNcl, tfw.f32('stem.w', C * c.n_mels * 5), tfw.f32('stem.b', C), B, c.n_mels, T, C, 5, 1, 2).data;
    for (let i = 0; i < x.length; i++) x[i] = relu(x[i]);
    const outs = [];
    for (let bi = 0; bi < c.block_dils.length; bi++) {
      const p = `B${bi}.`, dil = c.block_dils[bi], res = x.slice();
      let h = ops.conv1dNcl(x, tfw.f16(`${p}t1.w`, C * C), tfw.f32(`${p}t1.b`, C), B, C, T, C, 1, 1, 0).data;
      for (let i = 0; i < h.length; i++) h[i] = relu(h[i]);
      const chunks = [];
      for (let s = 0; s < sc; s++) {
        const ch = new Float32Array(B * cs * T);
        for (let b = 0; b < B; b++) ch.set(h.subarray((b * C + s * cs) * T, (b * C + (s + 1) * cs) * T), b * cs * T);
        chunks.push(ch);
      }
      const ys = [chunks[0]];
      for (let s = 1; s < sc; s++) {
        const inp = s === 1 ? chunks[s] : chunks[s].map((v, idx) => v + ys[s - 1][idx]);
        const r = ops.conv1dNcl(inp, tfw.f32(`${p}r${s - 1}.w`, cs * cs * 3), tfw.f32(`${p}r${s - 1}.b`, cs), B, cs, T, cs, 3, 1, dil, dil).data;
        for (let i = 0; i < r.length; i++) r[i] = relu(r[i]);
        ys.push(r);
      }
      const cat = new Float32Array(B * C * T);
      for (let b = 0; b < B; b++) for (let s = 0; s < sc; s++) cat.set(ys[s].subarray(b * cs * T, (b + 1) * cs * T), (b * C + s * cs) * T);
      h = ops.conv1dNcl(cat, tfw.f16(`${p}t2.w`, C * C), tfw.f32(`${p}t2.b`, C), B, C, T, C, 1, 1, 0).data;
      for (let i = 0; i < h.length; i++) h[i] = relu(h[i]);
      const mean = new Float32Array(B * C);
      for (let b = 0; b < B; b++) for (let ch = 0; ch < C; ch++) {
        let sm = 0; for (let t = 0; t < T; t++) sm += h[(b * C + ch) * T + t];
        mean[b * C + ch] = sm / T;
      }
      const se1 = ops.linear(mean, tfw.f16(`${p}se1.w`, c.se_channels * C), tfw.f32(`${p}se1.b`, c.se_channels), B, C, c.se_channels);
      for (let i = 0; i < se1.length; i++) se1[i] = relu(se1[i]);
      const se2 = ops.linear(se1, tfw.f16(`${p}se2.w`, C * c.se_channels), tfw.f32(`${p}se2.b`, C), B, c.se_channels, C);
      for (let b = 0; b < B; b++) for (let ch = 0; ch < C; ch++) {
        const g = sigmoid(se2[b * C + ch]);
        for (let t = 0; t < T; t++) h[(b * C + ch) * T + t] = res[(b * C + ch) * T + t] + h[(b * C + ch) * T + t] * g;
      }
      x = h; outs.push(x);
    }
    const mfaIn = C * outs.length, mc = c.mfa_channels;
    const mCat = new Float32Array(B * mfaIn * T);
    for (let b = 0; b < B; b++) for (let o = 0; o < outs.length; o++) mCat.set(outs[o].subarray(b * C * T, (b + 1) * C * T), (b * mfaIn + o * C) * T);
    const mfa = ops.conv1dNcl(mCat, tfw.f16('mfa.w', mc * mfaIn), tfw.f32('mfa.b', mc), B, mfaIn, T, mc, 1, 1, 0).data;
    const hBtc = new Float32Array(B * T * mc);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let ch = 0; ch < mc; ch++) hBtc[(b * T + t) * mc + ch] = relu(mfa[(b * mc + ch) * T + t]);
    const a1 = ops.linear(hBtc, tfw.f16('asp1.w', c.asp_channels * mc), tfw.f32('asp1.b', c.asp_channels), B * T, mc, c.asp_channels);
    for (let i = 0; i < a1.length; i++) a1[i] = relu(a1[i]);
    const a2 = ops.linear(a1, tfw.f16('asp2.w', mc * c.asp_channels), tfw.f32('asp2.b', mc), B * T, c.asp_channels, mc);
    const stats = new Float32Array(B * 2 * mc);
    for (let b = 0; b < B; b++) {
      for (let ch = 0; ch < mc; ch++) {
        let mx = -Infinity;
        for (let t = 0; t < T; t++) if (a2[(b * T + t) * mc + ch] > mx) mx = a2[(b * T + t) * mc + ch];
        let sm = 0;
        const w = new Float32Array(T);
        for (let t = 0; t < T; t++) { w[t] = Math.exp(a2[(b * T + t) * mc + ch] - mx); sm += w[t]; }
        let mn = 0, sq = 0;
        for (let t = 0; t < T; t++) { const wt = w[t] / sm, hv = hBtc[(b * T + t) * mc + ch]; mn += wt * hv; sq += wt * hv * hv; }
        stats[b * 2 * mc + ch] = mn;
        stats[b * 2 * mc + mc + ch] = Math.sqrt(Math.max(sq - mn * mn, 1e-12));
      }
    }
    return ops.linear(stats, tfw.f16('fc.w', c.emb_dim_pad * 2 * mc), tfw.f32('fc.b', c.emb_dim), B, 2 * mc, c.emb_dim_pad, 2 * mc, c.emb_dim);
  }
  if (c.mode === 1) {
    // AST Spectrogram ViT
    const matrix = tfw.manifest?.format === 'plan90_ast_fp32' ? tfw.f32.bind(tfw) : tfw.f16.bind(tfw);
    const eps = c.ln_eps ?? 1e-6;
    const B = inputs.B, D = c.d_model, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim;
    const p = ops.conv2dNhwc(inputs.spec, matrix('patch.w', D * c.patch_h * c.patch_w), tfw.f32('patch.b', D), B, inputs.H, inputs.W, 1, D, c.patch_h, c.patch_w, c.stride_h, c.stride_w);
    const Np = p.H * p.W, S = Np + 2, M = B * S;
    const cls = tfw.f32('cls_tok', D), dist = tfw.f32('dist_tok', D), pos = tfw.f32('pos_emb', S * D);
    let x = new Float32Array(M * D);
    for (let b = 0; b < B; b++) {
      x.set(cls, b * S * D);
      x.set(dist, (b * S + 1) * D);
      x.set(p.data.subarray(b * Np * D, (b + 1) * Np * D), (b * S + 2) * D);
      for (let i = 0; i < S * D; i++) x[b * S * D + i] += pos[i];
    }
    for (let l = 0; l < c.num_layers; l++) {
      const lp = `L${l}.`;
      const xn = ops.layerNorm(x, tfw.f32(`${lp}ln1.w`, D), tfw.f32(`${lp}ln1.b`, D), M, D, eps);
      const qkv = ops.linear(xn, matrix(`${lp}qkv.w`, 3 * D * D), tfw.f32(`${lp}qkv.b`, 3 * D), M, D, 3 * D);
      const [q, k, v] = splitQKV(qkv, M, D, D);
      const a = ops.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(a, matrix(`${lp}out.w`, D * D), tfw.f32(`${lp}out.b`, D), M, D, D));
      const xn2 = ops.layerNorm(x, tfw.f32(`${lp}ln2.w`, D), tfw.f32(`${lp}ln2.b`, D), M, D, eps);
      const f1 = ops.linear(xn2, matrix(`${lp}fc1.w`, Mlp * D), tfw.f32(`${lp}fc1.b`, Mlp), M, D, Mlp);
      for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
      addInPlace(x, ops.linear(f1, matrix(`${lp}fc2.w`, D * Mlp), tfw.f32(`${lp}fc2.b`, D), M, Mlp, D));
    }
    x = ops.layerNorm(x, tfw.f32('fin_ln.w', D), tfw.f32('fin_ln.b', D), M, D, eps);
    const avg = new Float32Array(B * D);
    for (let b = 0; b < B; b++) for (let d = 0; d < D; d++) avg[b * D + d] = 0.5 * (x[b * S * D + d] + x[(b * S + 1) * D + d]);
    const headIn = c.has_head_ln
      ? ops.layerNorm(avg, tfw.f32('head_ln.w', D), tfw.f32('head_ln.b', D), B, D, eps) : avg;
    return ops.linear(headIn, matrix('head.w', c.num_classes_pad * D), tfw.f32('head.b', c.num_classes), B, D, c.num_classes_pad, D, c.num_classes);
  }
  // MusicGen 4-codebook KV-cached decoder
  const D = c.d_model, L = c.num_layers, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim, K = c.num_codebooks, V = c.codec_vocab, Vp = c.codec_vocab_pad;
  const Sc = inputs.Sc, steps = inputs.max_steps;
  const emb = tfw.f16('mg.emb', K * V * D), pos = tfw.f32('mg.pos', c.max_pos * D), heads = tfw.f16('mg.heads', K * Vp * D);
  const kC = Array.from({ length: L }, () => new Float32Array(steps * D));
  const vC = Array.from({ length: L }, () => new Float32Array(steps * D));
  const xkC = Array.from({ length: L }, (_, l) => ops.linear(inputs.cond, tfw.f16(`L${l}.xa.k`, D * c.cond_dim), null, Sc, c.cond_dim, D));
  const xvC = Array.from({ length: L }, (_, l) => ops.linear(inputs.cond, tfw.f16(`L${l}.xa.v`, D * c.cond_dim), null, Sc, c.cond_dim, D));
  const out = new Int32Array(steps * K);
  let cur = inputs.init_codes;
  for (let st = 0; st < steps; st++) {
    let x = new Float32Array(D);
    for (let k = 0; k < K; k++) { const off = (k * V + cur[k]) * D; for (let d = 0; d < D; d++) x[d] += emb[off + d]; }
    for (let d = 0; d < D; d++) x[d] += pos[st * D + d];
    for (let l = 0; l < L; l++) {
      const p = `L${l}.`;
      const n1 = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), 1, D, 1e-5);
      const qkv = ops.linear(n1, tfw.f16(`${p}qkv.w`, 3 * D * D), null, 1, D, 3 * D);
      const [q, k, v] = splitQKV(qkv, 1, D, D);
      kC[l].set(k, st * D); vC[l].set(v, st * D);
      const sa = ops.attention(q, kC[l].subarray(0, (st + 1) * D), vC[l].subarray(0, (st + 1) * D), 1, 1, st + 1, H, H, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(sa, tfw.f16(`${p}out.w`, D * D), null, 1, D, D));
      const nx = ops.layerNorm(x, tfw.f32(`${p}lnxa.w`, D), tfw.f32(`${p}lnxa.b`, D), 1, D, 1e-5);
      const xq = ops.linear(nx, tfw.f16(`${p}xa.q`, D * D), null, 1, D, D);
      const xa = ops.attention(xq, xkC[l], xvC[l], 1, 1, Sc, H, H, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(xa, tfw.f16(`${p}xa.o`, D * D), null, 1, D, D));
      const n2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), 1, D, 1e-5);
      const f1 = ops.linear(n2, tfw.f16(`${p}fc1.w`, Mlp * D), null, 1, D, Mlp);
      for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
      addInPlace(x, ops.linear(f1, tfw.f16(`${p}fc2.w`, D * Mlp), null, 1, Mlp, D));
    }
    x = ops.layerNorm(x, tfw.f32('fin_ln.w', D), tfw.f32('fin_ln.b', D), 1, D, 1e-5);
    const logits = ops.linear(x, heads, null, 1, D, K * Vp);
    const nxt = new Int32Array(K);
    for (let k = 0; k < K; k++) {
      let bv = -Infinity, bi = 0;
      for (let v = 0; v < V; v++) if (logits[k * Vp + v] > bv) { bv = logits[k * Vp + v]; bi = v; }
      nxt[k] = bi;
    }
    out.set(nxt, st * K);
    cur = nxt;
  }
  return out;
}

// =========================================================================
// 14. Swin Transformer & SegFormer
// =========================================================================
export function runSwinSegformer(tfw, inputs, ops) {
  const c = tfw.config;
  const matrix = swinMatrix(tfw, inputs);
  const B = inputs.B;
  if (c.mode === 0) {
    // Swin Transformer
    const d0 = c.stages[0].dim;
    const st = ops.conv2dNhwc(inputs.img, matrix('stem.w', d0 * 16 * 3), tfw.f32('stem.b', d0), B, inputs.H, inputs.W, 3, d0, 4, 4, 4, 4);
    let H = st.H, W = st.W, D = d0;
    let x = ops.layerNorm(st.data, tfw.f32('stem.ln.w', D), tfw.f32('stem.ln.b', D), B * H * W, D, 1e-5);
    for (let s = 0; s < c.stages.length; s++) {
      const sc = c.stages[s], nh = sc.heads, Dh = D / nh, Mlp = sc.mlp_dim ?? sc.mlp, ws = sc.win_size ?? c.window_size, wSq = ws * ws;
      for (let bi = 0; bi < sc.depth; bi++) {
        const p = `S${s}.B${bi}.`, hasMask = tfw.has(`${p}mask`);
        const sh = (bi % 2 === 1 && (hasMask || Math.min(H, W) > ws)) ? (ws >> 1) : 0;
        const xn = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), B * H * W, D, 1e-5);
        // Cyclic roll + window partition
        const nwy = H / ws, nwx = W / ws, nW = B * nwy * nwx;
        const winIn = new Float32Array(nW * wSq * D);
        for (let b = 0; b < B; b++) for (let wy = 0; wy < nwy; wy++) for (let wx = 0; wx < nwx; wx++) {
          const wb = (b * nwy + wy) * nwx + wx;
          for (let y = 0; y < ws; y++) for (let xx = 0; xx < ws; xx++) {
            const sy = (wy * ws + y + sh) % H, sx = (wx * ws + xx + sh) % W;
            const sOff = ((b * H + sy) * W + sx) * D;
            winIn.set(xn.subarray(sOff, sOff + D), (wb * wSq + y * ws + xx) * D);
          }
        }
        const qkv = ops.linear(winIn, matrix(`${p}qkv.w`, 3 * D * D), tfw.f32(`${p}qkv.b`, 3 * D), nW * wSq, D, 3 * D);
        const [q, k, v] = splitQKV(qkv, nW * wSq, D, D);
        const rpb = tfw.f32(`${p}rpb`, nh * wSq * wSq);
        const mask = tfw.has(`${p}mask`) ? tfw.f32(`${p}mask`, nwy * nwx * wSq * wSq) : null;
        const aw = ops.attention(q, k, v, nW, wSq, wSq, nh, nh, Dh, 1 / Math.sqrt(Dh), {
          biasFn: (wb, hd, qi, ki) => {
            let v = rpb[(hd * wSq + qi) * wSq + ki];
            if (mask) v += mask[((wb % (nwy * nwx)) * wSq + qi) * wSq + ki];
            return v;
          },
        });
        const ao = ops.linear(aw, matrix(`${p}proj.w`, D * D), tfw.f32(`${p}proj.b`, D), nW * wSq, D, D);
        // Unwindow + reverse cyclic roll + residual add
        for (let b = 0; b < B; b++) for (let wy = 0; wy < nwy; wy++) for (let wx = 0; wx < nwx; wx++) {
          const wb = (b * nwy + wy) * nwx + wx;
          for (let y = 0; y < ws; y++) for (let xx = 0; xx < ws; xx++) {
            const sy = (wy * ws + y + sh) % H, sx = (wx * ws + xx + sh) % W;
            const dOff = ((b * H + sy) * W + sx) * D, sOff = (wb * wSq + y * ws + xx) * D;
            for (let d = 0; d < D; d++) x[dOff + d] += ao[sOff + d];
          }
        }
        const xn2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), B * H * W, D, 1e-5);
        const f1 = ops.linear(xn2, matrix(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), B * H * W, D, Mlp);
        for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
        addInPlace(x, ops.linear(f1, matrix(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), B * H * W, Mlp, D));
      }
      if (sc.has_merge) {
        const Hn = H >> 1, Wn = W >> 1, mg = new Float32Array(B * Hn * Wn * 4 * D);
        for (let b = 0; b < B; b++) for (let oy = 0; oy < Hn; oy++) for (let ox = 0; ox < Wn; ox++) {
          const dst = ((b * Hn + oy) * Wn + ox) * 4 * D;
          const p00 = ((b * H + 2 * oy) * W + 2 * ox) * D;
          const p10 = ((b * H + 2 * oy + 1) * W + 2 * ox) * D;
          const p01 = ((b * H + 2 * oy) * W + 2 * ox + 1) * D;
          const p11 = ((b * H + 2 * oy + 1) * W + 2 * ox + 1) * D;
          mg.set(x.subarray(p00, p00 + D), dst);
          mg.set(x.subarray(p10, p10 + D), dst + D);
          mg.set(x.subarray(p01, p01 + D), dst + 2 * D);
          mg.set(x.subarray(p11, p11 + D), dst + 3 * D);
        }
        const mgn = ops.layerNorm(mg, tfw.f32(`S${s}.M.ln.w`, 4 * D), tfw.f32(`S${s}.M.ln.b`, 4 * D), B * Hn * Wn, 4 * D, 1e-5);
        x = ops.linear(mgn, matrix(`S${s}.M.fc.w`, 2 * D * 4 * D), null, B * Hn * Wn, 4 * D, 2 * D);
        H = Hn; W = Wn; D *= 2;
      }
    }
    x = ops.layerNorm(x, tfw.f32('fin.ln.w', D), tfw.f32('fin.ln.b', D), B * H * W, D, 1e-5);
    const gap = new Float32Array(B * D), sp = H * W;
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < sp; i++) for (let d = 0; d < D; d++) gap[b * D + d] += x[(b * sp + i) * D + d];
      for (let d = 0; d < D; d++) gap[b * D + d] /= sp;
    }
    return ops.linear(gap, matrix('head.w', c.num_classes_pad * D), tfw.f32('head.b', c.num_classes), B, D, c.num_classes_pad, D, c.num_classes);
  }
  // SegFormer
  let x = inputs.img, H = inputs.H, W = inputs.W, C = 3;
  const decDim = c.decoder_dim, feats = [];
  for (let s = 0; s < c.stages.length; s++) {
    const sc = c.stages[s], sp = `S${s}.`, D = sc.dim, nh = sc.heads, Dh = D / nh, Mlp = sc.mlp;
    const pe = ops.conv2dNhwc(x, tfw.f16(`${sp}pe.w`, D * sc.pe_k * sc.pe_k * C), tfw.f32(`${sp}pe.b`, D), B, H, W, C, D, sc.pe_k, sc.pe_k, sc.pe_s, sc.pe_s, sc.pe_p, sc.pe_p);
    H = pe.H; W = pe.W; C = D;
    x = ops.layerNorm(pe.data, tfw.f32(`${sp}peln.w`, D), tfw.f32(`${sp}peln.b`, D), B * H * W, D, 1e-6);
    for (let bi = 0; bi < sc.depth; bi++) {
      const p = `${sp}B${bi}.`, M = B * H * W;
      const xn = ops.layerNorm(x, tfw.f32(`${p}ln1.w`, D), tfw.f32(`${p}ln1.b`, D), M, D, 1e-6);
      const q = ops.linear(xn, tfw.f16(`${p}q.w`, D * D), tfw.f32(`${p}q.b`, D), M, D, D);
      let kvIn = xn, Sk = H * W;
      if (sc.sr > 1) {
        const sr = ops.conv2dNhwc(xn, tfw.f16(`${p}sr.w`, D * sc.sr * sc.sr * D), tfw.f32(`${p}sr.b`, D), B, H, W, D, D, sc.sr, sc.sr, sc.sr, sc.sr);
        Sk = sr.H * sr.W;
        kvIn = ops.layerNorm(sr.data, tfw.f32(`${p}srln.w`, D), tfw.f32(`${p}srln.b`, D), B * Sk, D, 1e-6);
      }
      const k = ops.linear(kvIn, tfw.f16(`${p}k.w`, D * D), tfw.f32(`${p}k.b`, D), B * Sk, D, D);
      const v = ops.linear(kvIn, tfw.f16(`${p}v.w`, D * D), tfw.f32(`${p}v.b`, D), B * Sk, D, D);
      const a = ops.attention(q, k, v, B, H * W, Sk, nh, nh, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(a, tfw.f16(`${p}o.w`, D * D), tfw.f32(`${p}o.b`, D), M, D, D));

      const xn2 = ops.layerNorm(x, tfw.f32(`${p}ln2.w`, D), tfw.f32(`${p}ln2.b`, D), M, D, 1e-6);
      const f1 = ops.linear(xn2, tfw.f16(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), M, D, Mlp);
      const dw = ops.dwConv2dNhwc(f1, tfw.f32(`${p}dw.w`, Mlp * 9), tfw.f32(`${p}dw.b`, Mlp), B, H, W, Mlp, 3, 3, 1, 1, 1, 1, 3);
      addInPlace(x, ops.linear(dw.data, tfw.f16(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), M, Mlp, D));
    }
    x = ops.layerNorm(x, tfw.f32(`${sp}fln.w`, D), tfw.f32(`${sp}fln.b`, D), B * H * W, D, 1e-6);
    const proj = ops.linear(x, tfw.f16(`${sp}dec.w`, decDim * D), tfw.f32(`${sp}dec.b`, decDim), B * H * W, D, decDim);
    feats.push({ data: proj, H, W });
  }
  const H0 = feats[0].H, W0 = feats[0].W, M0 = B * H0 * W0, nS = feats.length;
  const cat = new Float32Array(M0 * nS * decDim);
  for (let s = 0; s < nS; s++) {
    const f = feats[s];
    for (let b = 0; b < B; b++) {
      for (let oy = 0; oy < H0; oy++) {
        const sy = Math.max(0, Math.min(f.H - 1, (oy + 0.5) * (f.H / H0) - 0.5));
        const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, f.H - 1), wy = sy - y0;
        for (let ox = 0; ox < W0; ox++) {
          const sx = Math.max(0, Math.min(f.W - 1, (ox + 0.5) * (f.W / W0) - 0.5));
          const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, f.W - 1), wx = sx - x0;
          const dst = ((b * H0 + oy) * W0 + ox) * nS * decDim + s * decDim;
          const p00 = ((b * f.H + y0) * f.W + x0) * decDim, p01 = ((b * f.H + y0) * f.W + x1) * decDim;
          const p10 = ((b * f.H + y1) * f.W + x0) * decDim, p11 = ((b * f.H + y1) * f.W + x1) * decDim;
          for (let d = 0; d < decDim; d++) {
            const top = f.data[p00 + d] + wx * (f.data[p01 + d] - f.data[p00 + d]);
            const bot = f.data[p10 + d] + wx * (f.data[p11 + d] - f.data[p10 + d]);
            cat[dst + d] = top + wy * (bot - top);
          }
        }
      }
    }
  }
  const fused = ops.linear(cat, tfw.f16('fuse.w', decDim * nS * decDim), tfw.f32('fuse.b', decDim), M0, nS * decDim, decDim);
  for (let i = 0; i < fused.length; i++) fused[i] = relu(fused[i]);
  return ops.linear(fused, tfw.f16('head.w', c.num_classes_pad * decDim), tfw.f32('head.b', c.num_classes), M0, decDim, c.num_classes_pad, decDim, c.num_classes);
}

// =========================================================================
// 15. TRELLIS / TRELLIS.2 / SF3D (3D Flow Transformer: AdaLN-Zero + QK-Norm + 3D RoPE + XAttn)
// =========================================================================
function applyRope3d(x, coords, B, S, H, Dh, theta = 10000.0) {
  const rp = Math.floor(Dh / 6), D = H * Dh;
  const freqs = new Float32Array(rp);
  for (let i = 0; i < rp; i++) freqs[i] = 1 / Math.pow(theta, (2 * i) / (2 * rp));
  for (let b = 0; b < B; b++) {
    for (let s = 0; s < S; s++) {
      const m = b * S + s;
      for (let h = 0; h < H; h++) {
        const base = m * D + h * Dh;
        for (let a = 0; a < 3; a++) {
          const coord = coords[m * 3 + a], ab = base + a * 2 * rp;
          for (let i = 0; i < rp; i++) {
            const ang = coord * freqs[i], cc = Math.cos(ang), sn = Math.sin(ang);
            const x0 = x[ab + 2 * i], x1 = x[ab + 2 * i + 1];
            x[ab + 2 * i] = x0 * cc - x1 * sn; x[ab + 2 * i + 1] = x1 * cc + x0 * sn;
          }
        }
      }
    }
  }
}

export function runTrellis3d(tfw, inputs, ops) {
  const c = tfw.config;
  const B = inputs.B, S = inputs.S, M = B * S, D = c.d_model, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim, eps = 1e-6;
  const onesD = new Float32Array(D).fill(1), zerosD = new Float32Array(D);
  let x = ops.linear(inputs.x, tfw.f16('in.w', D * c.in_dim), tfw.f32('in.b', D), M, c.in_dim, D);

  const adaMod = (src, shift, scale, sOff, scOff) => {
    const ln = ops.layerNorm(src, onesD, zerosD, M, D, eps);
    for (let b = 0; b < B; b++) {
      for (let s = 0; s < S; s++) {
        const o = (b * S + s) * D;
        for (let d = 0; d < D; d++) ln[o + d] = ln[o + d] * (1 + scale[b * 6 * D + scOff + d]) + shift[b * 6 * D + sOff + d];
      }
    }
    return ln;
  };
  const gateAdd = (dst, delta, mod, gOff) => {
    for (let b = 0; b < B; b++)
      for (let s = 0; s < S; s++) {
        const o = (b * S + s) * D;
        for (let d = 0; d < D; d++) dst[o + d] += delta[o + d] * mod[b * 6 * D + gOff + d];
      }
  };

  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const mod = ops.linear(inputs.temb, tfw.f16(`${p}mod.w`, 6 * D * D), tfw.f32(`${p}mod.b`, 6 * D), B, D, 6 * D);
    const xn = adaMod(x, mod, mod, 0, D);
    const qkv = ops.linear(xn, tfw.f16(`${p}sa.qkv.w`, 3 * D * D), tfw.f32(`${p}sa.qkv.b`, 3 * D), M, D, 3 * D);
    let [q, k, v] = splitQKV(qkv, M, D, D);
    if (c.has_qk_norm) {
      q = ops.rmsNorm(q, tfw.f32(`${p}q_nw`, Dh), M * H, Dh, eps);
      k = ops.rmsNorm(k, tfw.f32(`${p}k_nw`, Dh), M * H, Dh, eps);
    }
    applyRope3d(q, inputs.coords, B, S, H, Dh, c.rope_theta ?? 10000);
    applyRope3d(k, inputs.coords, B, S, H, Dh, c.rope_theta ?? 10000);
    const sa = ops.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh));
    gateAdd(x, ops.linear(sa, tfw.f16(`${p}sa.o.w`, D * D), tfw.f32(`${p}sa.o.b`, D), M, D, D), mod, 2 * D);

    if (c.has_xattn && inputs.ctx) {
      const Sc = inputs.Sc;
      const xnx = ops.layerNorm(x, tfw.f32(`${p}lnxa.w`, D), tfw.f32(`${p}lnxa.b`, D), M, D, eps);
      const xq = ops.linear(xnx, tfw.f16(`${p}xa.q.w`, D * D), tfw.f32(`${p}xa.q.b`, D), M, D, D);
      const xk = ops.linear(inputs.ctx, tfw.f16(`${p}xa.k.w`, D * c.ctx_dim), tfw.f32(`${p}xa.k.b`, D), B * Sc, c.ctx_dim, D);
      const xv = ops.linear(inputs.ctx, tfw.f16(`${p}xa.v.w`, D * c.ctx_dim), tfw.f32(`${p}xa.v.b`, D), B * Sc, c.ctx_dim, D);
      const xa = ops.attention(xq, xk, xv, B, S, Sc, H, H, Dh, 1 / Math.sqrt(Dh));
      addInPlace(x, ops.linear(xa, tfw.f16(`${p}xa.o.w`, D * D), tfw.f32(`${p}xa.o.b`, D), M, D, D));
    }
    const xn2 = adaMod(x, mod, mod, 3 * D, 4 * D);
    const f1 = ops.linear(xn2, tfw.f16(`${p}fc1.w`, Mlp * D), tfw.f32(`${p}fc1.b`, Mlp), M, D, Mlp);
    for (let i = 0; i < f1.length; i++) f1[i] = geluExact(f1[i]);
    gateAdd(x, ops.linear(f1, tfw.f16(`${p}fc2.w`, D * Mlp), tfw.f32(`${p}fc2.b`, D), M, Mlp, D), mod, 5 * D);
  }

  const fmod = ops.linear(inputs.temb, tfw.f16('fin.mod.w', 2 * D * D), tfw.f32('fin.mod.b', 2 * D), B, D, 2 * D);
  const fln = ops.layerNorm(x, onesD, zerosD, M, D, eps);
  for (let b = 0; b < B; b++) for (let s = 0; s < S; s++) {
    const o = (b * S + s) * D;
    for (let d = 0; d < D; d++) fln[o + d] = fln[o + d] * (1 + fmod[b * 2 * D + D + d]) + fmod[b * 2 * D + d];
  }
  return ops.linear(fln, tfw.f16('out.w', c.out_dim_pad * D), tfw.f32('out.b', c.out_dim), M, D, c.out_dim_pad, D, c.out_dim);
}

export const PLAN90_WASM_ENGINES = Object.freeze({
  vit: runVitPlan90,
  wav2vec2: runWav2Vec2,
  text_enc: runTextEncPlan90,
  t5bart: runT5Bart,
  asr_ext: markWhisperBatch(runAsrExt),
  ts_fm: markChronosBolt(runTsFm),
  cnn: runCnn,
  unet_sd: runUnetSd,
  llm_tts: runLlmTts,
  vocoder: runVocoder,
  sam23: markSamBlock0(runSam23),
  detr_ext: runDetrExt,
  audio_ext: runAudioExt,
  swin_segformer: runSwinSegformer,
  trellis3d: runTrellis3d,
});

export function runPlan90Wasm(family, tfw, inputs, { forceScalar = false, ops = null } = {}) {
  if (typeof family !== 'string' || !Object.hasOwn(PLAN90_WASM_ENGINES, family)) {
    throw new Error('Unknown Plan-90 family' + (typeof family === 'string' ? `: ${family}` : ''));
  }
  if (family !== 't5bart' && (ops?.flan6ResidentReady === true || ops?.flan6FmaReady === true))
    throw new RangeError('FLAN S6 requires the T5 engine');
  if (family !== 't5bart' && ops?.flan16FmaReady === true) throw new RangeError('FLAN S16 requires the T5 engine');
  if (family !== 'vit' && ops?.vitFmaReady === true) throw new RangeError('ViT FMA requires the ViT engine');
  const fn = PLAN90_WASM_ENGINES[family];
  if (forceScalar && ops?.isSimd) throw new RangeError('forceScalar requires scalar operations');
  if (fn === runDetrExt && !ops) {
    const frame = prepareDetr(tfw.config, inputs, false);
    return decodeDetr(tfw, frame, new WasmPlan90Ops({ forceScalar }));
  }
  const bolt = family === 'ts_fm' && tfw.arch === 'chronos_bolt';
  const runner = ops ?? new WasmPlan90Ops({ forceScalar, batchedQk: bolt, batchedGemm: bolt });
  return fn(tfw, inputs, runner);
}

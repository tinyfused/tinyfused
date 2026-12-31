// SPDX-License-Identifier: MIT
// WASM SIMD128 (and scalar fallback) operator suite for all 15 Plan-90 model families.
// Accelerates linear/GEMM, LayerNorm, dot products, Conv1d, and radix-2 FFT directly via
// @tinyfused/webgpu-core's zero-dependency WASM SIMD128 binary module (`simd_core.mjs`).

import { dispatchObservers, flan16Batches, flan16Options } from '../wasm/encoder.mjs';
import { createSimdCore, fftTwiddles } from '../wasm/simd_core.mjs';
import { flanTransposeModule } from '../wasm/flan_transpose.mjs';
import { createSdWinograd } from './sd_winograd.mjs';
import { flanFP32, flanSuffixHeads } from './text_inputs.mjs';
import { TfwWeights } from './tfw_loader.mjs';

import { registerVitPair, assertVitIdle } from './vit_mlp.mjs';

const INV_SQRT2 = 0.7071067811865475;
const SQRT_2_OVER_PI = 0.7978845608028654;

export function erfAS(x) {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t) - 0.284496736) * t + 0.254829592) * t;
  return s * (1 - poly * Math.exp(-Math.min(ax * ax, 80)));
}

export const geluExact = (x) => 0.5 * x * (1 + erfAS(x * INV_SQRT2));
export const geluTanh = (x) => 0.5 * x * (1 + Math.tanh(Math.max(-15, Math.min(15, SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))));
export const quickGelu = (x) => x / (1 + Math.exp(Math.max(-80, Math.min(80, -1.702 * x))));
export const silu = (x) => x / (1 + Math.exp(Math.max(-80, Math.min(80, -x))));
export const sigmoid = (x) => 1 / (1 + Math.exp(Math.max(-80, Math.min(80, -x))));
export const relu = (x) => (x > 0 ? x : 0);

export function applyActVal(x, act) {
  switch (act) {
    case 0: return x;
    case 1: return x > 0 ? x : 0; // RELU
    case 2: return silu(x);       // SILU
    case 3: return geluExact(x);  // GELU
    case 4: return x < 0 ? 0 : (x > 6 ? 6 : x); // RELU6
    case 5: return x * (Math.min(Math.max(x + 3, 0), 6) / 6); // HARDSWISH
    case 6: return Math.min(Math.max(x + 3, 0), 6) / 6;       // HARDSIGMOID
    case 7: return sigmoid(x);
    case 8: return x > 0 ? x : 0.1 * x;
    default: return x;
  }
}

// One time window per row. Ten-tap filters use two extra zero lanes.
// Both this padding and converting JS group sums to FP32 change rounding.
// Clear both the boundary taps and the unused SIMD lanes after each reuse.
function wavWindows(dst, x, base, T, channels, K, stride, pad, start, count, depth) {
  dst.fill(0, 0, Math.ceil(count / 4) * 4 * depth);
  for (let t = 0; t < count; t++) {
    const offset = (start + t) * stride - pad;
    if (K === 10) {
      for (let k = 0; k < K; k++) dst[t * depth + k] = x[base + offset + k];
      continue;
    }
    const lo = Math.max(0, offset), hi = Math.min(T, offset + K);
    for (let c = 0; c < channels; c++) {
      const src = base + c * T;
      dst.set(x.subarray(src + lo, src + hi), t * depth + c * K + lo - offset);
    }
  }
}

function storeWavRows(out, result, b, channel, co, To, start, count, cols, batchBase) {
  for (let c = 0; c < co; c++) {
    const dst = batchBase + (channel + c) * To + start;
    if (b) {
      const bias = b[channel + c];
      for (let t = 0; t < count; t++) out[dst + t] = result[c * cols + t] + bias;
    } else {
      out.set(result.subarray(c * cols, c * cols + count), dst);
    }
  }
}

const attentionPanelRows = 64;

// B32 × 16 rows of 512 inputs and 32128 logits, plus a 16 × 512 panel.
// The private FP32 pack follows scratch and never moves during the session.
const flanScratch = 64 * 1024 ** 2;
// A foreign legacy reader might have a different view of a pending pack.
// Track the buffer weakly until the runner confirms its snapshot.
const pendingFlan = new WeakSet();
const claimedFlan = new WeakSet();
const snapshotKey = Symbol();

function checkSuffixRows(starts, batch, rows) {
  if (!(starts instanceof Uint8Array) || starts.length !== batch)
    throw new RangeError('Invalid FLAN query starts');
  let total = 0;
  for (let b = 0; b < batch; b++) {
    const first = starts[b];
    if (first > 16) throw new RangeError('Invalid FLAN query start');
    total += 16 - first;
  }
  if (total !== rows || !total || total === batch * 16)
    throw new RangeError('Invalid FLAN suffix rows');
}

function flanShape(c) {
  return c?.d_model === 512 && c.num_heads === 6 && c.head_dim === 64 && c.mlp_dim === 1024 &&
    c.enc_layers === 8 && c.dec_layers === 8 && c.vocab_size === 32128 && c.vocab_size_pad === 32128;
}

function flanMetadataMatches(stage, tfw) {
  const { manifest, config, tensors, json } = stage;
  return tfw.manifest === manifest && tfw.config === config && tfw.tensors === tensors &&
    manifest.config === config && manifest.tensors === tensors && JSON.stringify(manifest) === json;
}

function checkFlanManifest(manifest) {
  if (!flanFP32({ manifest, arch:manifest?.arch }) || !flanShape(manifest.config) || !manifest.tensors)
    throw Error('Invalid FLAN manifest');
}

// For unmasked encoder sequences, turn each row of Q.K^T into a
// probability vector in place. Keep the existing FP32 score storage and
// JS max/sum order. Only sdPv keeps the unrounded probabilities to match
// the JS multiply against V. The 64-row panels use FP32 for both GEMMs.
function normalizePanel(scores, rows, S, scale, stride, probabilities = null) {
  for (let start = 0; start < rows * stride; start += stride) {
    const end = start + S;
    let max = -Infinity;
    for (let i = start; i < end; i++) {
      const score = scores[i] * scale;
      scores[i] = score;
      if (score > max) max = score;
    }
    let sum = 0;
    for (let i = start; i < end; i++) {
      const p = Math.exp(Math.max(-80, scores[i] - max));
      scores[i] = p;
      sum += p;
    }
    const inv = 1 / Math.max(sum, 1e-20);
    if (probabilities) {
      const base = (start / stride) * S;
      for (let i = 0; i < S; i++) probabilities[base + i] = scores[start + i] * inv;
      continue;
    }
    for (let i = start; i < end; i++) scores[i] *= inv;
    // Exclude the scratch columns from the maximum and denominator, then
    // zero their probabilities before the SIMD reduction against V.
    if (stride !== S) scores.fill(0, end, start + stride);
  }
}

function vitClsProjection(m, k, n) {
  return Number.isInteger(m) && m >= 1 && m <= 32 &&
    ((k === 768 && (n === 768 || n === 3072)) || (k === 3072 && n === 768));
}

export class WasmPlan90Ops {
  #dispatches = 0;
  #trace;
  #batchedQk;
  #batchedConv;
  #longAttention;
  #vitPanel;
  #vitFma;
  #vitTokens;
  #wavFc1Only;
  #wavPv;
  #sdPv;
  #sdPanel;
  #sdFma;
  #sdSoftmax;
  #sdWinograd;
  #flan;
  #flan6Fma;
  #snapshotBuffer;

  static _fromFlanSnapshot(flags,memory) {
    return WasmPlan90Ops.#fromSnapshot(flags,memory,6);
  }

  static _fromFlan16Snapshot(flags,memory) {
    return WasmPlan90Ops.#fromSnapshot(flags,memory,16);
  }

  static #fromSnapshot(flags,memory,width) {
    // The adapter is the sole creator of this private heap. Consume the
    // grant before compiling, including failed attempts or unsupported FMA.
    const expected = Math.ceil((flanScratch + 307847168) / 65536) * 65536;
    const options = { ...flags };
    if (options[`flan${width}Fma`] !== true || !(memory instanceof WebAssembly.Memory) ||
        claimedFlan.has(memory) || Object.hasOwn(memory,'buffer') || memory.buffer.byteLength !== expected)
      throw new TypeError(`Invalid FLAN S${width} snapshot`);
    claimedFlan.add(memory);
    return new WasmPlan90Ops(options,snapshotKey,memory);
  }
  #flan6Kernel;
  #flanHead;
  #flan16; // undefined for ordinary SIMD, null after release
  #flanStage; // undefined: unused, null: growth declined, object: awaiting verification

  // Completed WASM compute exports. Pure JS operators do not count.
  get totalDispatches() { return this.#dispatches; }
  get chronosBoltReady() {
    return this.#batchedQk && this.isSimd === true && this.path === 'simd128' &&
      typeof this.e?.gemm_f32 === 'function' && typeof this.e.gemv_f32 === 'function' &&
      !this.e.gemm_packed_f32;
  }
  get vitFmaReady() {
    const t = this.#vitTokens;
    if (t && (this.mem !== t.memory || Object.getPrototypeOf(t.memory) !== WebAssembly.Memory.prototype ||
        Object.hasOwn(t.memory, 'buffer') || (t.bound && (this.e !== t.bound || this.core?.exports !== t.bound))))
      return false;
    return this.#vitFma && this.#vitPanel && this.core?.vitFmaReady === true &&
      this.isSimd === true && this.path === 'simd128' && this.mem != null &&
      this.e?.memory === this.mem && this.core.memory === this.mem &&
      typeof this.e.gemm_packed_f32 === 'function' && typeof this.e.gemm_f32 === 'function' &&
      this.e.gemm_packed_f32 !== this.e.gemm_f32 && typeof this.e.gemv_f32 === 'function' &&
      typeof this.e.layernorm_f32 === 'function';
  }
  get flan6FmaReady() {
    if (!this.#flan6Fma || this.mem === null) return false;
    if (!this.mem || this.core?.flan6FmaReady !== true || this.e !== this.core.exports ||
        this.core.memory !== this.mem || this.e.memory !== this.mem ||
        this.e.gemm_fma_f32 !== this.#flan6Kernel || this.e.gemm_f32 === this.#flan6Kernel ||
        this.isSimd !== true || this.path !== 'simd128')
      throw new Error('FLAN S6 FMA unavailable or destroyed');
    return true;
  }
  // Storage and rounding are independent. An ordinary SIMD module may
  // consume the verified graph only if it imported that private memory.
  get flan6ResidentReady() {
    if (!this.#flan6Kernel || this.mem === null) return false;
    if (this.#snapshotBuffer && this.mem?.buffer !== this.#snapshotBuffer)
      throw Error('Invalid FLAN S6 reservation');
    if (this.#flan6Fma) return this.flan6FmaReady;
    if (!this.#snapshotBuffer || this.e !== this.core?.exports || !this.#stageMemory() ||
        this.e.gemm_f32 !== this.#flan6Kernel || this.e.gemm_fma_f32 !== undefined ||
        this.isSimd !== true || this.path !== 'simd128')
      throw Error('Changed FLAN S6 SIMD kernel');
    return true;
  }
  _checkFlan6(tfw, inputs, full) {
    if (!full || !flanShape(tfw.config) || inputs.S !== 12 || inputs.Sd !== 6 || inputs.B > 32)
      throw new RangeError('FLAN S6 FMA requires the FP32 six-position profile');
    if (this.#flan || this.flanResidentWeights === true) this.#checkFlanHead(tfw, inputs.B * 6, 6);
  }
  get flan16FmaReady() {
    const state = this.#flan16;
    if (!state) return false;
    const { core, gemm, fused, gemv, stage } = state;
    if (this.core !== core || this.e !== core.exports || this.mem !== core.memory ||
        this.e.memory !== this.mem || this.e.gemm_f32 !== gemm ||
        this.e.gemm_fma_f32 !== fused || this.e.gemv_f32 !== gemv ||
        this.isSimd !== true || this.path !== 'simd128' ||
        (stage && (this.#flan?.bytes !== stage.bytes || this.mem.buffer !== stage.bytes.buffer || !this.#canStageFlan())))
      throw Error('FLAN S16 FMA unavailable or destroyed');
    return true;
  }
  _checkFlan16(tfw, inputs, full) {
    if (!full || inputs.S !== 12 || inputs.Sd !== 16 || !inputs.dec_ids)
      throw new RangeError('FLAN S16 FMA requires the FP32 sixteen-position profile');
    this.#checkFlanHead(tfw, inputs.B * 16, 16);
  }
  get sdPanelReady() {
    return this.#sdPanel && this.isSimd === true && this.path === 'simd128' &&
      typeof this.e?.gemm_f32 === 'function';
  }
  get sdFmaReady() {
    return this.#sdFma && this.mem != null && this.sdPanelReady && typeof this.e.gemm_fma_f32 === 'function' &&
      this.e.gemm_fma_f32 !== this.e.gemm_f32;
  }
  get sdSoftmaxReady() {
    return this.#sdSoftmax && this.sdFmaReady && typeof this.e.sd_softmax_f32 === 'function' &&
      this.e.sd_softmax_f32 !== this.e.gemm_f32 && this.e.sd_softmax_f32 !== this.e.gemm_fma_f32;
  }
  get sdWinogradReady() {
    return this.#sdWinograd?.ready() === true;
  }

  constructor({ forceScalar = false, batchedQk = false, batchedGemm = false, packedGemm = false,
    batchedConv = false, longAttention = false, wavFc1 = false, wavPv = false, vitPanel = false, vitFma = false,
    sdPv = false, sdPanel = false, sdFma = false, sdSoftmax = false, sdWinograd = false, wavTapMajor = false,
    flan6Fma = false, flan16Fma = false } = {}, key, heap) {
    const memory = key === snapshotKey ? heap : undefined;
    const flanFma = flan6Fma || flan16Fma;
    if (typeof flan6Fma !== 'boolean' || typeof flan16Fma !== 'boolean' || (flan6Fma && flan16Fma) ||
        (flanFma && (batchedGemm !== true || batchedQk !== true ||
          [forceScalar, batchedConv, longAttention, packedGemm, wavFc1, wavPv, wavTapMajor,
            sdPv, sdPanel, sdFma, sdSoftmax, sdWinograd, vitPanel, vitFma].some(x => x !== false))))
      throw new TypeError(`FLAN S${flan16Fma ? 16 : 6} FMA requires batchedGemm and batchedQk alone`);
    if (typeof vitFma !== 'boolean' || (vitFma && (batchedGemm !== true || batchedQk !== true ||
        packedGemm !== true || vitPanel !== true || [forceScalar, batchedConv, longAttention,
          wavFc1, wavPv, wavTapMajor, sdPv, sdPanel, sdFma, sdSoftmax, sdWinograd].some(flag => flag !== false))))
      throw new TypeError('ViT FMA requires vitPanel, packedGemm, batchedGemm and batchedQk alone');
    if (typeof sdWinograd !== 'boolean' || (sdWinograd && sdSoftmax !== true))
      throw new TypeError('SD Winograd requires SD softmax');
    if (typeof sdSoftmax !== 'boolean' || (sdSoftmax && sdFma !== true))
      throw new TypeError('SD softmax requires SD FMA');
    if (typeof sdFma !== 'boolean' || (sdFma && (sdPanel !== true || batchedGemm !== true ||
        batchedQk !== true || [forceScalar, sdPv, packedGemm, batchedConv, longAttention,
          wavFc1, wavPv, wavTapMajor, vitPanel].some(flag => flag !== false))))
      throw new TypeError('SD FMA requires sdPanel, batchedGemm and batchedQk alone');
    if (sdPv === true && sdPanel === true) throw new TypeError('Choose only one SD attention variant');
    this.#batchedQk = batchedQk === true;
    this.#wavFc1Only = wavFc1 === true && packedGemm !== true;
    // Only the verified S16 operator can select single-batch row tiles.
    const batch = flan16Fma ? new WebAssembly.Global({ value:'i32', mutable:true }, 0) : undefined;
    const options = { forceScalar, batchedGemm, packedGemm: packedGemm === true || wavFc1 === true,
      wavPv: wavPv === true && this.#batchedQk, sdPv: sdPv === true && this.#batchedQk, sdFma, sdSoftmax, vitFma, flan6Fma:flanFma };
    if (batch) flan16Options.set(options, batch);
    this.core = createSimdCore(options, memory);
    if (memory !== undefined) {
      if (this.core.memory !== memory) throw Error(`Changed FLAN S${flan16Fma ? 16 : 6} snapshot`);
      this.#snapshotBuffer = memory.buffer;
    }
    this.e = this.core.exports;
    this.#wavPv = typeof this.e.wav_pv_f32 === 'function';
    this.#sdPv = typeof this.e.sd_pv_f32 === 'function';
    this.#batchedConv = batchedConv === true && typeof this.e.gemm_f32 === 'function';
    const panels = this.#batchedQk && typeof this.e.gemm_f32 === 'function';
    this.#sdPanel = sdPanel === true && panels;
    this.#sdFma = sdFma;
    this.#sdSoftmax = sdSoftmax;
    this.#longAttention = longAttention === true && panels;
    this.#vitPanel = vitPanel === true && panels;
    this.#vitFma = vitFma;
    this.mem = this.core.memory;
    this.path = this.core.path;
    this.isSimd = this.core.simd();
    this.#flan6Fma = flan6Fma && this.core.flan6FmaReady === true;
    if (flan6Fma && (this.#flan6Fma || this.#snapshotBuffer))
      this.#flan6Kernel = this.#flan6Fma ? this.e.gemm_fma_f32 : this.e.gemm_f32;
    if (flan6Fma && (!this.isSimd || this.path !== 'simd128' || typeof this.e.gemm_f32 !== 'function' ||
        typeof this.e.gemv_f32 !== 'function' || this.flan6FmaReady !== !!this.e.gemm_fma_f32))
      throw new Error('FLAN S6 requires consistent SIMD exports');
    if (flan16Fma) {
      const { gemm_f32:gemm, gemm_fma_f32:fused, gemv_f32:gemv } = this.e;
      const ready = this.core.flan6FmaReady === true;
      if (!this.isSimd || this.path !== 'simd128' || typeof gemm !== 'function' || typeof gemv !== 'function' || gemm === gemv ||
          (ready ? typeof fused !== 'function' || fused === gemm || fused === gemv : fused !== undefined))
        throw Error('FLAN S16 requires consistent SIMD exports');
      if (ready) {
        this.#flan16 = { core:this.core, gemm, fused, gemv };
        flan16Batches.set(this, batch);
        const project = (x, w, rows) => {
          if (!(batch.value > 0 && rows > 0 && rows < batch.value * 16) ||
              w.byteOffset !== flanScratch + this.#flanHead)
            throw Error('Invalid FLAN S16 suffix projection');
          return this.#linearView(x, w, rows, 512, 32128, 512, 32128, false, false);
        };
        flanSuffixHeads.set(this, { project, attend:this.#suffixAttention.bind(this, batch) });
      }
    }
    if (vitFma && !this.vitFmaReady) throw new Error('ViT FMA unavailable: missing SIMD exports');
    if (sdFma && !this.sdFmaReady) throw new Error('SD FMA unavailable: missing SIMD exports');
    if (sdSoftmax && !this.sdSoftmaxReady) throw new Error('SD softmax unavailable: missing SIMD export');
    // Prepare all transforms on the same memory before the first dispatch.
    // The callback accounts for completed exports even if a later call fails.
    if (sdWinograd) {
      this.#sdWinograd = createSdWinograd(this, (name, m, k, n) => {
        this.#dispatches++;
        this.#trace?.(name, m, k, n);
      });
      if (!this.sdWinogradReady) throw new Error('SD Winograd unavailable');
    }
    if (vitFma) {
      // Reuse the checked four-lane GEMM import on our own scratch before
      // any model work. The original packed module still handles CLS.
      const panel = createSimdCore({ batchedGemm:true, flan6Fma:true }, this.mem);
      // The import probe returns plain SIMD on a confirmed lack of FMA.
      // Keep using packed in that case. Traps and other errors propagate.
      const run = panel.exports.gemm_fma_f32;
      const ordinary = panel.flan6FmaReady === undefined && run === undefined;
      if (panel.memory !== this.mem || panel.exports.memory !== this.mem ||
          typeof panel.exports.gemm_f32 !== 'function' ||
          (!ordinary && (panel.flan6FmaReady !== true || typeof run !== 'function')))
        throw Error('Inconsistent ViT token kernel');
      this.#vitTokens = { e:this.e, memory:this.mem, run };
    }
    this._twiddles = new Map();
  }

  #residentEnabled() {
    return this.flanResidentWeights === true && this.isSimd === true && this.path === 'simd128' &&
      (this.flan6ResidentReady || (this.flanEncoderReuse === true && this.flanCrossKvReuse === true));
  }

  #stageMemory() {
    return this.mem === this.core?.memory && this.mem === this.e?.memory && typeof this.e?.gemm_f32 === 'function';
  }

  #canStageFlan() {
    return this.#residentEnabled() && (!!this.#flan6Kernel || this.flanSuffixReuse === true);
  }

  // Placement is optional. Only initial growth may decline for capacity.
  // A malformed view or any failure after work started must propagate.
  #flanView(length) {
    try {
      this._ensureBytes(flanScratch + length);
    } catch (error) {
      if (!(error instanceof RangeError) || this.#dispatches !== 0) throw error;
      Reflect.set(this, 'flanResidentWeights', false);
      return;
    }
    return new Uint8Array(this.mem.buffer, flanScratch, length);
  }

  // The runner has verified the manifest digest and selected the dynamic
  // 12/16 graph. Reserve fresh pages for its snapshot, not a resident reader.
  _reserveFlan(manifest, packing = undefined) {
    if (!this.mem || this.#flan || this.#flanStage || this.#dispatches)
      throw Error('FLAN reservation requires a fresh session');
    if (this.#flanStage === null || !this.#canStageFlan()) return;
    if (!this.#stageMemory() || (this.#snapshotBuffer ?
      this.mem.buffer !== this.#snapshotBuffer :
      this.mem.buffer.byteLength > flanScratch))
      throw Error('Invalid FLAN reservation');
    checkFlanManifest(manifest);
    const stage = { manifest, config:manifest.config, tensors:manifest.tensors, json:JSON.stringify(manifest) };
    this.#flanStage = stage;
    try {
      stage.bytes = this.#flanView(manifest.total_bytes);
      // A private S16 snapshot can supply an unbound packing module. The
      // adapter binds it to its validated reservation, never a cached heap.
      if (stage.bytes && packing && this.#snapshotBuffer && !this.#flan6Kernel)
        packing.transpose16 = flanTransposeModule();
    } catch (error) {
      this.destroy();
      throw error;
    }
    if (stage.bytes) pendingFlan.add(stage.bytes.buffer);
    else this.#flanStage = null;
    return stage.bytes;
  }

  #acceptFlan(tfw) {
    const stage = this.#flanStage, bytes = stage.bytes;
    if (!bytes || stage.claimed) throw Error('Invalid FLAN activation');
    stage.claimed = true;
    if (!this.#canStageFlan()) throw Error('FLAN activation disabled');
    if (!this.#stageMemory() || !(tfw instanceof TfwWeights) || tfw.bytes !== bytes ||
        tfw.buffer !== bytes.buffer || bytes.buffer !== this.mem.buffer || tfw.byteOffset !== flanScratch ||
        !flanFP32(tfw)) throw Error('Invalid FLAN reservation or reader');
    if (!flanMetadataMatches(stage, tfw)) throw Error('Changed FLAN manifest');
    pendingFlan.delete(bytes.buffer);
    this.#flanStage = undefined;
    if (this.#flan16) this.#flan16.stage = stage;
    if (this.#flan6Kernel || this.#flan16) this.#flanHead = tfw.tensors['lm_head.w'];
    this.#flan = tfw;
    return tfw;
  }

  // Only the SDK runner calls this after verifying both digests. Older
  // runners provide an external snapshot and still take the copy path.
  _residentFlan(tfw) {
    if (!this.mem) throw Error('FLAN session destroyed');
    if (this.#flanStage) return this.#acceptFlan(tfw);
    if (this.#flan6Kernel) throw Error('FLAN S6 requires a verified reservation');
    if (this.#flan16) throw Error('FLAN S16 requires a verified reservation');
    if (this.#flanStage === null || !this.#residentEnabled() ||
        !(tfw instanceof TfwWeights) || !flanFP32(tfw) || !flanShape(tfw.config)) return;
    if (this.#flan || tfw.buffer === this.mem.buffer) throw Error('FLAN memory already assigned');
    if (pendingFlan.has(tfw.bytes.buffer)) throw Error('Foreign FLAN reservation');
    const bytes = this.#flanView(tfw.bytes.byteLength);
    if (!bytes) return;
    bytes.set(tfw.bytes);
    this.#flan = new tfw.constructor(bytes, tfw.manifest);
    return this.#flan;
  }

  #checkFlanHead(tfw, rows, width) {
    if (!Number.isSafeInteger(rows) || rows < 1 || rows > 32 * width || !flanShape(tfw?.config))
      throw new RangeError(`Invalid FLAN S${width} projection`);
    if (width === 16 && (!this.flan16FmaReady || !this.#flan16?.stage ||
        !flanMetadataMatches(this.#flan16.stage, tfw)))
      throw Error('Invalid FLAN S16 reservation');
    if (!this.#flan || this.#flan !== tfw || !this.#residentEnabled() ||
        tfw.buffer !== this.mem.buffer || tfw.byteOffset !== flanScratch ||
        tfw.bytes.buffer !== tfw.buffer || tfw.bytes.byteOffset !== flanScratch ||
        !Number.isSafeInteger(this.#flanHead) || tfw.tensors['lm_head.w'] !== this.#flanHead)
      throw Error(`Invalid FLAN S${width} resident pack`);
    const { d_model:k, vocab_size_pad:n } = tfw.config;
    const w = tfw.f32('lm_head.w', n * k);
    if (this.#flanAddress(w, n, k, k) !== flanScratch + this.#flanHead || rows * (k + n) * 4 > flanScratch)
      throw Error(`Invalid FLAN S${width} head address`);
    return true;
  }

  // The SDK validates B, S and Sd. The final vocabulary projection needs
  // the largest arena. A resident pack already reserved 64 MiB for it.
  _reserveFlanHead(tfw, rows) {
    if (this.#flan16 !== undefined) return this.#checkFlanHead(tfw, rows, 16);
    if (this.#flan6Kernel && (this.#flan || this.flanResidentWeights === true))
      return this.#checkFlanHead(tfw, rows, 6);
    if (this.#flan || !flanShape(tfw?.config)) return true;
    if (!Number.isSafeInteger(rows) || rows < 1 || rows > 32 * 16)
      throw new RangeError('Invalid FLAN projection rows');
    const { d_model: k, vocab_size_pad: n } = tfw.config;
    // The aligned weight, input and logits use the same addresses as linear().
    const panel = this.e.gemm_packed_f32 && rows >= 32 && !this.#wavFc1Only ? 16 * k : 0;
    try {
      this._ensureBytes((n * k + rows * (k + n) + panel) * Float32Array.BYTES_PER_ELEMENT);
      return true;
    } catch (error) {
      if (error instanceof RangeError) return false;
      throw error;
    }
  }

  // Use the address of this exact view, never an address retained from
  // another call. External packs and strided matrices still upload.
  #flanAddress(w, rows, cols, stride) {
    const pack = this.#flan;
    if (this.#flan16) {
      // The runner installs this slot exactly once after digest verification.
      const slot = Object.getOwnPropertyDescriptor(pack, 'flanCrossKvSession');
      if (!slot?.value || slot.writable || slot.configurable ||
          !Object.getOwnPropertyDescriptor(slot.value, 'current')?.writable)
        throw Error('Invalid FLAN S16 session');
    }
    const six = this.#flan6Kernel && (!!pack || this.flanResidentWeights === true);
    if (!pack || (!six && !pack.flanCrossKvSession) || this.flanResidentWeights !== true ||
        stride !== cols || !(w instanceof Float32Array) || w.length !== rows * cols ||
        w.buffer !== pack.buffer || w.byteOffset < pack.byteOffset ||
        w.byteOffset + w.byteLength > pack.byteOffset + pack.bytes.byteLength) {
      if (six) throw Error('Invalid FLAN S6 resident weight address');
      if (this.#flan16) throw Error('Invalid FLAN S16 resident weight address');
      return null;
    }
    return w.byteOffset;
  }

  destroy() {
    if (this.#flan16) {
      flanSuffixHeads.delete(this);
      flan16Batches.delete(this);
      this.#flan16 = null;
    }
    else if (!this.#flan && this.#flanStage === undefined && !this.#sdFma && !this.#vitFma && !this.#flan6Fma && !this.#snapshotBuffer) return;
    this.#snapshotBuffer = undefined;
    this.#flanStage = undefined;
    this.#flan6Kernel = undefined;
    this.#vitTokens = undefined;
    this.#trace = undefined;
    this.#sdWinograd = this.#flan = this.core = this.e = this.mem = null;
  }

  static {
    dispatchObservers.set(this, (ops, trace) => {
      if (ops.#dispatches || ops.#trace || typeof trace !== 'function')
        throw Error('A WASM profile requires an unused operator');
      ops.#trace = trace;
    });
    registerVitPair(this.prototype, geluExact, (ops, four, m, k, n) => {
      ops.#dispatches++;
      ops.#trace?.(four ? 'gemm_fma_f32' : 'gemm_packed_f32', m, k, n);
    }, (ops, e) => {
      const t = ops.#vitTokens;
      // Explicit clients can supply their own table before the first pair.
      // Keep that choice fixed even after a failed FC1 or FC2.
      if (!t || t.memory !== ops.mem || (t.bound && t.bound !== e)) throw Error('ViT token kernel changed');
      t.bound = e;
      return t.e === e ? t.run : undefined;
    });
  }

  _ensureBytes(bytes) {
    if (this.#vitFma) assertVitIdle(this);
    if (this.#flanStage?.bytes) throw Error('FLAN weights pending verification');
    if (this.#flan && (bytes > flanScratch || this.#flan.buffer !== this.mem.buffer))
      throw new RangeError('Invalid FLAN scratch or detached weights');
    if (bytes > this.mem.buffer.byteLength) {
      this.mem.grow(Math.ceil((bytes - this.mem.buffer.byteLength) / 65536));
    }
  }

  _alloc(cursorRef, bytes) {
    const at = cursorRef.c;
    // memory32 addresses are unsigned. The end cursor may equal 4 GiB,
    // but that sentinel must never be handed back as a pointer.
    if (!Number.isSafeInteger(at) || at < 0 || at >= 2 ** 32 ||
        !Number.isSafeInteger(bytes) || bytes < 0 || bytes > 2 ** 32 - at)
      throw new RangeError('Plan-90 allocation outside WASM memory32');
    const need = at + bytes;
    this._ensureBytes(need);
    cursorRef.c = Math.ceil(need / 16) * 16;
    return at;
  }

  #linearView(x, w, M, K, N, wCols, outCols, sd, vitCls) {
    if (this.#vitFma && !this.vitFmaReady) throw new Error('ViT FMA unavailable or destroyed');
    // Keep the packed reduction order for the final three CLS projections.
    // These have one row per image. The classifier still uses GEMV/GEMM.
    const shortCls = this.#vitFma && vitCls === true;
    if (shortCls && (sd || K !== wCols || N !== outCols || !vitClsProjection(M, K, N)))
      throw new RangeError('ViT FMA requires a CLS projection');
    if ((this.#flan6Kernel || this.#flan6Fma) && !this.flan6ResidentReady)
      throw Error('FLAN S6 kernel unavailable or destroyed');
    if (this.#flan16 !== undefined && (!this.flan16FmaReady || !this.#flan))
      throw Error('FLAN S16 requires resident weights');
    const fused = this.#flan6Fma || !!this.#flan16 || (sd === true && this.#sdFma);
    if (fused && this.#sdSoftmax && !this.sdSoftmaxReady) throw new Error('SD softmax unavailable or destroyed');
    if (fused && !this.#flan6Fma && !this.#flan16 && !this.sdFmaReady) throw new Error('SD FMA unavailable or destroyed');
    // A one-row suffix must round like the same row of a full S16 forward.
    const panels = this.e.gemm_f32 && (M >= 2 || shortCls || (this.#flan16 && M === 1)) &&
      K > 0 && N > 0 && K % 4 === 0 && N % 4 === 0;
    if (x.length < M * K || wCols < K || w.length < (N - 1) * wCols + K) {
      throw new RangeError('Incomplete Plan-90 GEMM input or weights');
    }
    const cur = { c: 0 };
    const resident = this.#flanAddress(w, N, K, wCols);
    const pw = resident ?? this._alloc(cur, N * wCols * 4);
    const px = this._alloc(cur, M * K * 4);
    const py = this._alloc(cur, M * N * 4);
    // Scratch lives only during this call. Allocating up front may grow memory
    // and detach previously constructed views, so construct f32 afterwards.
    // The pinned Wav2Vec2 FC1 has 164 frames per utterance. Keep the
    // four-lane reduction for all other projections under this opt-in.
    const packed = panels && this.e.gemm_packed_f32 && (M >= 32 || shortCls) && N % 16 === 0 &&
      (!this.#wavFc1Only || (K === 768 && N === 3072 && Number.isInteger(M) && M % 164 === 0 && M <= 164 * 32));
    const scratch = packed ? this._alloc(cur, 64 * K) : 0;
    const f32 = new Float32Array(this.mem.buffer);
    if (wCols !== K) {
      for (let n = 0; n < N; n++) {
        f32.set(w.subarray(n * wCols, n * wCols + K), (pw >>> 2) + n * K);
      }
    } else if (resident === null) {
      f32.set(w.subarray(0, N * K), pw >>> 2);
    }
    f32.set(x.subarray(0, M * K), px >>> 2);
    if (panels) {
      if (fused) this.e.gemm_fma_f32(pw, px, py, M, K, N);
      else if (packed) this.e.gemm_packed_f32(pw, px, py, M, K, N, scratch);
      else this.e.gemm_f32(pw, px, py, M, K, N);
      this.#dispatches++;
      this.#trace?.(fused ? 'gemm_fma_f32' : packed ? 'gemm_packed_f32' : 'gemm_f32', M, K, N);
    } else {
      for (let m = 0; m < M; m++) {
        this.e.gemv_f32(pw, px + m * K * 4, py + m * N * 4, N, K);
        this.#dispatches++;
        this.#trace?.('gemv_f32', N, K);
      }
    }
    return new Float32Array(this.mem.buffer, py, M * N);
  }

  /**
   * Batched Linear / GEMM: Y[m, n] = sum_k X[m, k] * W[n, k] + (b ? b[n] : 0)
   * Never reuse a previous call's mutable weights.
   */
  linear(x, w, b, M, K, N, wCols = K, outCols = N, sd = false, vitCls = false) {
    const yMem = this.#linearView(x, w, M, K, N, wCols, outCols, sd, vitCls);
    const out = new Float32Array(M * outCols);
    if (b) {
      for (let m = 0; m < M; m++) {
        const mo = m * outCols, my = m * N;
        for (let n = 0; n < outCols; n++) out[mo + n] = yMem[my + n] + b[n];
      }
    } else if (outCols === N) {
      out.set(yMem);
    } else {
      for (let m = 0; m < M; m++) {
        out.set(yMem.subarray(m * N, m * N + outCols), m * outCols);
      }
    }
    return out;
  }

  /** Row-wise LayerNorm [M, D] via WASM SIMD128 `layernorm_f32`. */
  layerNorm(x, w, b, M, D, eps = 1e-5) {
    const cur = { c: 0 };
    const px = this._alloc(cur, M * D * 4);
    const pg = this._alloc(cur, D * 4);
    const pb = this._alloc(cur, D * 4);
    const py = this._alloc(cur, M * D * 4);
    const f32 = new Float32Array(this.mem.buffer);
    f32.set(x.subarray(0, M * D), px >>> 2);
    if (w) f32.set(w.subarray(0, D), pg >>> 2);
    else f32.fill(1, pg >>> 2, (pg >>> 2) + D);
    if (b) f32.set(b.subarray(0, D), pb >>> 2);
    else f32.fill(0, pb >>> 2, (pb >>> 2) + D);
    for (let m = 0; m < M; m++) {
      this.e.layernorm_f32(px + m * D * 4, pg, pb, py + m * D * 4, D, eps);
      this.#dispatches++;
      this.#trace?.('layernorm_f32', D);
    }
    return new Float32Array(this.mem.buffer, py, M * D).slice();
  }

  /** Row-wise RMSNorm [M, D]. */
  rmsNorm(x, w, M, D, eps = 1e-6, addOne = false) {
    const out = new Float32Array(M * D);
    for (let m = 0; m < M; m++) {
      const off = m * D;
      let s2 = 0;
      for (let d = 0; d < D; d++) { const v = x[off + d]; s2 += v * v; }
      const inv = 1 / Math.sqrt(s2 / D + eps);
      for (let d = 0; d < D; d++) {
        const g = w ? (addOne ? 1 + w[d] : w[d]) : 1;
        out[off + d] = x[off + d] * inv * g;
      }
    }
    return out;
  }

  /** NHWC GroupNorm [B, H, W, C] with optional activation. */
  groupNormNhwc(x, w, b, B, H, W, C, groups, eps = 1e-5, act = 0) {
    const out = new Float32Array(B * H * W * C);
    const cg = C / groups;
    const spatial = H * W;
    const count = spatial * cg;
    for (let n = 0; n < B; n++) {
      const bOff = n * spatial * C;
      for (let g = 0; g < groups; g++) {
        const c0 = g * cg;
        let sum = 0;
        for (let p = 0; p < spatial; p++) {
          const base = bOff + p * C + c0;
          for (let c = 0; c < cg; c++) sum += x[base + c];
        }
        const mean = sum / count;
        let sq = 0;
        for (let p = 0; p < spatial; p++) {
          const base = bOff + p * C + c0;
          for (let c = 0; c < cg; c++) { const d = x[base + c] - mean; sq += d * d; }
        }
        const inv = 1 / Math.sqrt(sq / count + eps);
        for (let p = 0; p < spatial; p++) {
          const base = bOff + p * C + c0;
          for (let c = 0; c < cg; c++) {
            const ci = c0 + c;
            let v = (x[base + c] - mean) * inv * w[ci] + b[ci];
            if (act) v = applyActVal(v, act);
            out[base + c] = v;
          }
        }
      }
    }
    return out;
  }

  /**
   * Standard Conv2d NHWC: x [B, H, W, Ci], w_nhwc [Co_pad, Kh*Kw*Ci], b [Co]
   * Im2col + WASM SIMD128 `linear`!
   */
  conv2dNhwc(x, wNhwc, b, B, H, W, Ci, Co, kh, kw, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, act = 0, opts) {
    if (opts?.sd === true && this.#sdFma && !this.sdFmaReady) throw new Error('SD FMA unavailable or destroyed');
    if (opts?.sd === true && this.#sdWinograd && B === 1 && H === W && kh === 3 && kw === 3 &&
        sh === 1 && sw === 1 && ph === 1 && pw === 1 && dh === 1 && dw === 1 && act === 0 &&
        this.#sdWinograd.supports(H, Ci, Co)) {
      const data = this.#sdWinograd.run(x, wNhwc, b, H, Ci, Co);
      return { data, H, W, C: Co };
    }
    const Ho = Math.floor((H + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
    const Wo = Math.floor((W + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
    const K = kh * kw * Ci;
    const M = B * Ho * Wo;
    // A truncated subarray would leave values from the previous panel.
    if (x.length < B * H * W * Ci || wNhwc.length < Co * K || (b && b.length < Co))
      throw new RangeError('Incomplete Plan-90 convolution input, weights or bias');
    let y;
    if (kh === 1 && kw === 1 && sh === 1 && sw === 1 && ph === 0 && pw === 0) {
      y = this.linear(x, wNhwc, b, M, K, Co, K, Co, opts?.sd === true);
    } else {
      // SD 1.5 U3.R0.c1 needs 135 MiB per 64x64 image. Bound both
      // im2col and its WASM upload, splitting rows only (never K).
      const spatial = Ho * Wo;
      // Other families expect a single linear call even at high batch.
      const limit = opts?.sd === true
        ? Math.min(Math.max(4096, spatial), Math.floor(144 * 1024 ** 2 / (4 * K))) : M;
      const cap = M <= limit ? M : Math.floor(limit / 32) * 32;
      if (!Number.isSafeInteger(cap) || cap <= 0 || (M > cap && cap < 64))
        throw new RangeError('Invalid or oversized Plan-90 im2col panel');
      const col = new Float32Array(cap * K);
      if (M > cap) y = new Float32Array(M * Co);
      for (let start = 0; start < M;) {
        const remaining = M - start;
        // Keep the last call on the same GEMM path, even for M=cap+1.
        let rows = Math.min(cap, remaining);
        if (remaining > cap && remaining - cap < 32) rows -= 32;
        for (let r = 0; r < rows; r++) {
          const row = start + r, n = Math.floor(row / spatial);
          const oy = Math.floor((row % spatial) / Wo), ox = row % Wo;
          let dst = r * K;
          for (let ky = 0; ky < kh; ky++) {
            const iy = oy * sh - ph + ky * dh;
            for (let kx = 0; kx < kw; kx++) {
              const ix = ox * sw - pw + kx * dw;
              if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                const srcOff = ((n * H + iy) * W + ix) * Ci;
                col.set(x.subarray(srcOff, srcOff + Ci), dst);
              } else if (start) {
                col.fill(0, dst, dst + Ci);
              }
              dst += Ci;
            }
          }
        }
        const panel = this.linear(col, wNhwc, b, rows, K, Co, K, Co, opts?.sd === true);
        if (rows === M) y = panel;
        else y.set(panel, start * Co);
        start += rows;
      }
    }
    if (act) {
      for (let i = 0; i < y.length; i++) y[i] = applyActVal(y[i], act);
    }
    return { data: y, H: Ho, W: Wo, C: Co };
  }

  /** Depthwise Conv2d NHWC: x [B, H, W, C], w [C, Kh, Kw], b [C]. */
  dwConv2dNhwc(x, w, b, B, H, W, C, kh, kw, sh = 1, sw = 1, ph = 0, pw = 0, act = 0) {
    const Ho = Math.floor((H + 2 * ph - kh) / sh) + 1;
    const Wo = Math.floor((W + 2 * pw - kw) / sw) + 1;
    const out = new Float32Array(B * Ho * Wo * C);
    const kk = kh * kw;
    for (let n = 0; n < B; n++) {
      for (let oy = 0; oy < Ho; oy++) {
        for (let ox = 0; ox < Wo; ox++) {
          const dst = ((n * Ho + oy) * Wo + ox) * C;
          for (let c = 0; c < C; c++) {
            let acc = b ? b[c] : 0;
            const wBase = c * kk;
            for (let ky = 0; ky < kh; ky++) {
              const iy = oy * sh - ph + ky;
              if (iy < 0 || iy >= H) continue;
              for (let kx = 0; kx < kw; kx++) {
                const ix = ox * sw - pw + kx;
                if (ix < 0 || ix >= W) continue;
                acc += x[((n * H + iy) * W + ix) * C + c] * w[wBase + ky * kw + kx];
              }
            }
            out[dst + c] = act ? applyActVal(acc, act) : acc;
          }
        }
      }
    }
    return { data: out, H: Ho, W: Wo, C };
  }

  // Swap the usual im2col operands: filters [Co/G, depth] times windows
  // transposed writes contiguous time rows, already in NCL order.
  #wavConv(x, w, b, out, B, Ci, T, Co, K, stride, pad, groups, To) {
    const ci = Ci / groups, co = Co / groups;
    if (x.length < B * Ci * T || w.length < Co * ci * K || (b && b.length < Co)) {
      throw new RangeError('Incomplete Plan-90 convolution input, weights or bias');
    }
    const depth = K === 10 ? 12 : ci * K;
    const cap = Math.min(K === 10 ? 512 : 64, Math.ceil(To / 4) * 4);
    const cur = { c: 0 };
    const pw = this._alloc(cur, co * depth * 4);
    const px = this._alloc(cur, cap * depth * 4);
    const py = this._alloc(cur, co * cap * 4);
    const filters = new Float32Array(this.mem.buffer, pw, co * depth);
    const windows = new Float32Array(this.mem.buffer, px, cap * depth);
    const result = new Float32Array(this.mem.buffer, py, co * cap);
    for (let g = 0; g < groups; g++) {
      if (K === 10) {
        filters.fill(0);
        for (let c = 0; c < co; c++) filters.set(w.subarray(c * K, (c + 1) * K), c * depth);
      } else {
        filters.set(w.subarray(g * co * depth, (g + 1) * co * depth));
      }
      for (let n = 0; n < B; n++) {
        for (let start = 0; start < To; start += cap) {
          const count = Math.min(cap, To - start), cols = Math.ceil(count / 4) * 4;
          wavWindows(windows, x, (n * Ci + g * ci) * T, T, ci, K, stride, pad, start, count, depth);
          this.e.gemm_f32(px, pw, py, co, depth, cols);
          this.#dispatches++;
          this.#trace?.('gemm_f32', co, depth, cols);
          storeWavRows(out, result, b, g * co, co, To, start, count, cols, n * Co * To);
        }
      }
    }
    return { data: out, T: To };
  }

  /** Conv1d NCL: x [B, Ci, T], w [Co, Ci/G, K], b [Co] -> [B, Co, To]. */
  conv1dNcl(x, w, b, B, Ci, T, Co, K, stride = 1, pad = 0, dil = 1, groups = 1) {
    if (![B,Ci,T,Co,K,stride,dil,groups].every(v => Number.isSafeInteger(v) && v > 0) ||
        !Number.isSafeInteger(pad) || pad < 0 || Ci % groups || Co % groups)
      throw new RangeError('Invalid Plan-90 convolution geometry');
    const To = Math.floor((T + 2 * pad - dil * (K - 1) - 1) / stride) + 1;
    if (!Number.isSafeInteger(To) || To < 1 || !Number.isSafeInteger(B * Co * To))
      throw new RangeError('Invalid Plan-90 convolution output length');
    const out = new Float32Array(B * Co * To);
    const ciG = Ci / groups, coG = Co / groups;
    if (this.#batchedConv && dil === 1 && To > 0) {
      const first = groups === 1 && Ci === 1 && K === 10 && stride === 5 && pad === 0;
      const position = groups > 1 && Ci === Co && Number.isInteger(ciG) && K === 128 && stride === 1 && pad === 64;
      if (first || position) return this.#wavConv(x, w, b, out, B, Ci, T, Co, K, stride, pad, groups, To);
    }
    if (groups === 1 && dil === 1) {
      // Im2col + WASM SIMD128 GEMM!
      const Ktot = Ci * K;
      const wMat = new Float32Array(Co * Ktot);
      wMat.set(w.subarray(0, Co * Ktot));
      for (let n = 0; n < B; n++) {
        const col = new Float32Array(To * Ktot);
        for (let t = 0; t < To; t++) {
          const rBase = t * Ktot;
          for (let c = 0; c < Ci; c++) {
            const xBase = (n * Ci + c) * T;
            for (let k = 0; k < K; k++) {
              const it = t * stride - pad + k;
              if (it >= 0 && it < T) col[rBase + c * K + k] = x[xBase + it];
            }
          }
        }
        const yTC = this.linear(col, wMat, b, To, Ktot, Co); // [To, Co]
        for (let c = 0; c < Co; c++) {
          const oBase = (n * Co + c) * To;
          for (let t = 0; t < To; t++) out[oBase + t] = yTC[t * Co + c];
        }
      }
      return { data: out, T: To };
    }
    for (let n = 0; n < B; n++) {
      for (let g = 0; g < groups; g++) {
        for (let oc = 0; oc < coG; oc++) {
          const co = g * coG + oc;
          const oBase = (n * Co + co) * To;
          const bias = b ? b[co] : 0;
          for (let t = 0; t < To; t++) {
            let acc = bias;
            for (let ic = 0; ic < ciG; ic++) {
              const ci = g * ciG + ic;
              const xBase = (n * Ci + ci) * T;
              const wBase = (co * ciG + ic) * K;
              for (let k = 0; k < K; k++) {
                const it = t * stride - pad + k * dil;
                if (it >= 0 && it < T) acc += x[xBase + it] * w[wBase + k];
              }
            }
            out[oBase + t] = acc;
          }
        }
      }
    }
    return { data: out, T: To };
  }

  /** ConvTranspose1d NCL: x [B, Ci, T], w [Ci, Co, K], b [Co] -> [B, Co, To]. */
  convTranspose1dNcl(x, w, b, B, Ci, T, Co, K, stride, pad) {
    const To = (T - 1) * stride - 2 * pad + K;
    const out = new Float32Array(B * Co * To);
    for (let n = 0; n < B; n++) {
      for (let co = 0; co < Co; co++) {
        out.fill(b ? b[co] : 0, (n * Co + co) * To, (n * Co + co + 1) * To);
      }
      for (let ci = 0; ci < Ci; ci++) {
        const xBase = (n * Ci + ci) * T;
        for (let t = 0; t < T; t++) {
          const xv = x[xBase + t];
          for (let co = 0; co < Co; co++) {
            const wBase = (ci * Co + co) * K;
            const oBase = (n * Co + co) * To;
            for (let k = 0; k < K; k++) {
              const ot = t * stride - pad + k;
              if (ot >= 0 && ot < To) out[oBase + ot] += xv * w[wBase + k];
            }
          }
        }
      }
    }
    return { data: out, T: To };
  }

  #attentionPanels(q, k, v, B, S, H, Dh, scale, Sk = S, exactPv = false, sdSelf = false) {
    const D = H * Dh, length = B * S * D;
    const capacity = exactPv ? 4 : attentionPanelRows;
    // Only the five full-resolution SD self-attention blocks. ASR and
    // cross-attention can have identical shapes on a shared ops instance.
    const softmax = sdSelf === true && this.#sdSoftmax && B === 1 && S === 4096 && Sk === S && Dh === 40 &&
      H === 8 && scale === 1 / Math.sqrt(40) && capacity === 64;
    if (softmax && !this.sdSoftmaxReady) throw new Error('SD softmax unavailable or destroyed');
    // The Winograd profile also fuses QK and PV, exclusively in the
    // 4096-key SD self-attention panels validated above.
    const fused = softmax && this.#sdWinograd;
    if (fused && !this.sdWinogradReady) throw new Error('SD Winograd unavailable or destroyed');
    if (![q, k, v].every((x, i) => x instanceof Float32Array && x.length === (i ? B * Sk * D : length))) {
      throw new RangeError('Invalid Plan-90 attention panel inputs');
    }
    // A caller can pass views into this module's own memory. Growing it can
    // detach those views, and packing one head can overwrite later heads.
    const scratch = this.mem.buffer;
    if (q.buffer === scratch) q = new Float32Array(q);
    if (k.buffer === scratch) k = new Float32Array(k);
    if (v.buffer === scratch) v = new Float32Array(v);
    const out = new Float32Array(length);
    // Keep one head of K and V resident. Once Q.K^T is ready,
    // its probability-weighted output can overwrite the Q panel.
    const cur = { c: 0 };
    // gemm_f32 requires K and N aligned to four. Pad ViT's 197 keys and
    // SD's 77 text keys in scratch only. Softmax excludes the extra keys.
    const stride = Math.ceil(Sk / 4) * 4;
    const pk = this._alloc(cur, stride * Dh * 4);
    const pv = this._alloc(cur, stride * Dh * 4);
    const pq = this._alloc(cur, capacity * Dh * 4);
    const pp = this._alloc(cur, capacity * stride * 4);
    const prob = exactPv ? this._alloc(cur, capacity * Sk * 8) : 0;
    const keys = new Float32Array(this.mem.buffer, pk, stride * Dh);
    const values = new Float32Array(this.mem.buffer, pv, stride * Dh);
    const panel = new Float32Array(this.mem.buffer, pq, capacity * Dh);
    const scores = new Float32Array(this.mem.buffer, pp, capacity * stride);
    const probabilities = exactPv ? new Float64Array(this.mem.buffer, prob, capacity * Sk) : null;
    if (stride !== Sk) {
      keys.fill(0, Sk * Dh);
      if (!exactPv) for (let d = 0; d < Dh; d++) values.fill(0, d * stride + Sk, (d + 1) * stride);
    }
    for (let b = 0; b < B; b++) {
      for (let h = 0; h < H; h++) {
        const base = b * S * D + h * Dh;
        const kvBase = b * Sk * D + h * Dh;
        for (let t = 0; t < Sk; t++) {
          const src = kvBase + t * D;
          keys.set(k.subarray(src, src + Dh), t * Dh);
          if (exactPv) values.set(v.subarray(src, src + Dh), t * Dh);
          else for (let d = 0; d < Dh; d++) values[d * stride + t] = v[src + d];
        }
        for (let t = 0; t < S; t += capacity) {
          const rows = Math.min(capacity, S - t);
          for (let i = 0; i < rows; i++) {
            const src = base + (t + i) * D;
            panel.set(q.subarray(src, src + Dh), i * Dh);
          }
          if (fused) this.e.gemm_fma_f32(pk, pq, pp, rows, Dh, stride);
          else this.e.gemm_f32(pk, pq, pp, rows, Dh, stride);
          this.#dispatches++;
          this.#trace?.(fused ? 'gemm_fma_f32' : 'gemm_f32', rows, Dh, stride);
          if (softmax) {
            if (this.e.sd_softmax_f32(pp, rows, scale) !== 0) throw new Error('nonfinite SD softmax scores');
            this.#dispatches++;
            this.#trace?.('sd_softmax_f32', rows);
          } else normalizePanel(scores, rows, Sk, scale, stride, probabilities);
          if (exactPv) this.e.sd_pv_f32(prob, pv, pq, Sk, Dh);
          else if (fused) this.e.gemm_fma_f32(pv, pp, pq, rows, stride, Dh);
          else this.e.gemm_f32(pv, pp, pq, rows, stride, Dh);
          this.#dispatches++;
          if (exactPv) this.#trace?.('sd_pv_f32', rows, Sk, Dh);
          else this.#trace?.(fused ? 'gemm_fma_f32' : 'gemm_f32', rows, stride, Dh);
          for (let i = 0; i < rows; i++) {
            out.set(panel.subarray(i * Dh, (i + 1) * Dh), base + (t + i) * D);
          }
        }
      }
    }
    return out;
  }

  // SAM 2.1 windows and two-way decoder use interleaved [B,S,H,Dh] rows.
  // Keep the explicit unmasked route separate from the generic attention policy.
  samAttention(q, k, v, B, Sq, Sk, H, Dh, scale) {
    if (!this.#batchedQk || this.isSimd !== true || this.path !== 'simd128' ||
        !this.mem || this.e?.memory !== this.mem || typeof this.e.gemm_f32 !== 'function' ||
        this.e.gemm_f32 === this.e.gemv_f32 || this.e.gemm_f32 === this.e.gemm_packed_f32)
      throw new Error('SAM attention unavailable: requires SIMD GEMM panels');
    // At most one head of K/V and 64 query and score rows in scratch.
    // Dh is four-aligned and #attentionPanels pads only the key stride.
    if (![B, Sq, Sk, H].every(n => Number.isInteger(n) && n > 0) ||
        B > 32 || Sq > 4096 || Sk > 4096 || H > 8 ||
        ![16, 32, 96].includes(Dh) || scale !== 1 / Math.sqrt(Dh))
      throw new RangeError('Invalid SAM attention dimensions or scale');
    // Packing or growing scratch would invalidate borrowed inputs on that memory.
    if ([q, k, v].some(x => x?.buffer === this.mem.buffer))
      throw new RangeError('SAM attention inputs must not alias WASM scratch');
    return this.#attentionPanels(q, k, v, B, Sq, H, Dh, scale, Sk);
  }

  #suffixAttention(batch, q, k, v, B, Sk, scale, { causal, biasFn, flanQueryStart }, rows) {
    if (batch.value !== B || !this.flan16FmaReady || this.flanSuffixReuse !== true)
      throw Error('Inactive FLAN S16 attention');
    if (Sk !== (causal ? 16 : 12)) throw new RangeError('Invalid FLAN S16 key count');
    checkSuffixRows(flanQueryStart, B, rows);
    return this.#attentionRows(q, k, v, B, 16, Sk, 6, 6, 64, scale, causal, biasFn, flanQueryStart, false, rows);
  }

  /**
   * Scaled Dot-Product Attention (MHA or GQA), optional causal mask, optional additive bias.
   * q: [B, Sq, H, Dh], k: [B, Sk, Hkv, Dh], v: [B, Sk, Hkv, Dh] (all interleaved [B, S, H*Dh]).
   */
  attention(q, k, v, B, Sq, Sk, H, Hkv, Dh, scale,
    { causal = false, biasFn = null, flanQueryStart, sdSelf = false } = {}) {
    // The pinned SD 1.5 spatial and text attention calls have complete
    // groups of 64 queries and use the same eight interleaved heads.
    if ((this.#sdPv || this.#sdPanel) && !causal && !biasFn && !flanQueryStart && H === 8 && Hkv === 8 &&
        Number.isInteger(B) && B >= 1 && B <= 32 && (Sk === Sq || Sk === 77) && scale === 1 / Math.sqrt(Dh) &&
        ((Sq === 4096 && Dh === 40) || (Sq === 1024 && Dh === 80) || ((Sq === 256 || Sq === 64) && Dh === 160))) {
      return this.#attentionPanels(q, k, v, B, Sq, H, Dh, scale, Sk, this.#sdPv, sdSelf);
    }
    const vit = this.#vitPanel && Sq === 197 && H === 12 && Dh === 64 && scale === 1/8 &&
      Number.isInteger(B) && B >= 1 && B <= 32;
    const long = this.#longAttention && Sq > 512 && Sq <= 2048 && Sq % 4 === 0 &&
      Dh > 0 && Dh <= 128 && Dh % 4 === 0;
    if ((vit || long) && !causal && !biasFn && Sq === Sk && H === Hkv) {
      return this.#attentionPanels(q, k, v, B, Sq, H, Dh, scale);
    }
    const wav = this.#wavPv && !causal && !biasFn && Sq === 164 && Sk === 164 &&
      H === 12 && Hkv === 12 && Dh === 64 && scale === 1/8 && Number.isInteger(B) && B >= 1 && B <= 32;
    if (wav) {
      if (![q, k, v].every(x => x instanceof Float32Array && x.length === B * Sq * H * Dh))
        throw new RangeError('Invalid Wav2Vec2 attention inputs');
      const scratch = this.mem.buffer;
      if (q.buffer === scratch) q = new Float32Array(q);
      if (k.buffer === scratch) k = new Float32Array(k);
      if (v.buffer === scratch) v = new Float32Array(v);
    }
    return this.#attentionRows(q, k, v, B, Sq, Sk, H, Hkv, Dh, scale, causal, biasFn, flanQueryStart, wav);
  }

  #attentionRows(q, k, v, B, Sq, Sk, H, Hkv, Dh, scale, causal, biasFn, flanQueryStart, wav, packedRows = 0) {
    const D = H * Dh, Dkv = Hkv * Dh, grp = H / Hkv;
    const out = new Float32Array((packedRows || B * Sq) * D);
    const scores = new Float32Array(Sk);
    const cur = { c: 0 };
    const pq = this._alloc(cur, Dh * 4);
    const rows = this.#batchedQk ? (causal ? Math.min(Sq, Sk) : Sk) : 0;
    const pk = this._alloc(cur, (rows || 1) * Dh * 4);
    const pd = rows ? this._alloc(cur, rows * 4) : 0;
    // One head of V and four queries at a time, independent of batch size.
    const pv = wav ? this._alloc(cur, Sk * Dh * 4) : 0;
    const py = wav ? this._alloc(cur, 4 * Dh * 4) : 0;
    const pp = wav ? this._alloc(cur, 4 * Sk * 8) : 0;
    const panel = wav ? new Float64Array(this.mem.buffer, pp, 4 * Sk) : null;
    const f32 = new Float32Array(this.mem.buffer);
    const starts = packedRows ? flanQueryStart : this.flanSuffixReuse === true && Sq === 16 &&
      flanQueryStart instanceof Uint8Array && flanQueryStart.length === B ? flanQueryStart : null;
    let next = 0;
    for (let b = 0; b < B; b++) {
      // Only Q and its output can omit the prefix. K/V, the causal mask
      // and relative bias still use the original absolute positions.
      const first = starts?.[b] ?? 0;
      if (first > Sq) throw new RangeError('Invalid FLAN query start');
      if (first === Sq) continue;
      const origin = packedRows ? next - first : b * Sq;
      next += Sq - first;
      for (let h = 0; h < H; h++) {
        const hk = Math.floor(h / grp);
        // Pack a single KV head once for all queries and all heads in its group.
        if (rows && h % grp === 0) {
          for (let ki = 0; ki < rows; ki++) {
            const kOff = (b * Sk + ki) * Dkv + hk * Dh;
            f32.set(k.subarray(kOff, kOff + Dh), (pk >>> 2) + ki * Dh);
            if (wav) f32.set(v.subarray(kOff, kOff + Dh), (pv >>> 2) + ki * Dh);
          }
        }
        for (let qi = first; qi < Sq; qi++) {
          const qOff = (origin + qi) * D + h * Dh;
          f32.set(q.subarray(qOff, qOff + Dh), pq >>> 2);
          const kEnd = causal ? Math.min(Sk, qi + 1) : Sk;
          if (rows) {
            // gemv_f32 uses the same WASM dot reduction for each key.
            this.e.gemv_f32(pk, pq, pd, kEnd, Dh);
            this.#dispatches++;
            this.#trace?.('gemv_f32', kEnd, Dh);
          }
          let maxS = -Infinity;
          for (let ki = 0; ki < kEnd; ki++) {
            let s;
            if (rows) {
              s = f32[(pd >>> 2) + ki] * scale;
            } else {
              const kOff = (b * Sk + ki) * Dkv + hk * Dh;
              f32.set(k.subarray(kOff, kOff + Dh), pk >>> 2);
              s = this.e.dot(pq, pk, Dh) * scale;
              this.#dispatches++;
              this.#trace?.('dot', Dh);
            }
            if (biasFn) s += biasFn(b, h, qi, ki);
            scores[ki] = s;
            if (s > maxS) maxS = s;
          }
          let sumP = 0;
          for (let ki = 0; ki < kEnd; ki++) {
            const p = Math.exp(Math.max(-80, scores[ki] - maxS));
            scores[ki] = p;
            sumP += p;
          }
          const inv = 1 / Math.max(sumP, 1e-20);
          const oOff = qOff;
          if (wav) {
            const row = qi % 4;
            for (let ki = 0; ki < Sk; ki++) panel[row * Sk + ki] = scores[ki] * inv;
            if (row === 3) {
              this.e.wav_pv_f32(pp, pv, py);
              this.#dispatches++;
              this.#trace?.('wav_pv_f32', 4, Sk, Dh);
              for (let j = 0; j < 4; j++) {
                const src = (py >>> 2) + j * Dh;
                out.set(f32.subarray(src, src + Dh), oOff + (j - row) * D);
              }
            }
            continue;
          }
          for (let ki = 0; ki < kEnd; ki++) {
            const w = scores[ki] * inv;
            const vOff = (b * Sk + ki) * Dkv + hk * Dh;
            for (let d = 0; d < Dh; d++) out[oOff + d] += w * v[vOff + d];
          }
        }
      }
    }
    return out;
  }

  /** Apply half-split 1D RoPE in-place to tensor [B, S, H*Dh]. */
  applyRope1d(x, B, S, H, Dh, theta = 10000.0, posOffset = 0) {
    const half = Dh >> 1;
    const invF = new Float32Array(half);
    for (let i = 0; i < half; i++) invF[i] = 1 / Math.pow(theta, (2 * i) / Dh);
    const D = H * Dh;
    for (let b = 0; b < B; b++) {
      for (let s = 0; s < S; s++) {
        const pos = posOffset + s;
        for (let h = 0; h < H; h++) {
          const base = (b * S + s) * D + h * Dh;
          for (let i = 0; i < half; i++) {
            const a = pos * invF[i];
            const c = Math.cos(a), sn = Math.sin(a);
            const x0 = x[base + i], x1 = x[base + half + i];
            x[base + i] = x0 * c - x1 * sn;
            x[base + half + i] = x1 * c + x0 * sn;
          }
        }
      }
    }
  }

  /** ISTFT via WASM SIMD128 `radix2_fft_f32` (matches Vocos GPU ISTFT exactly). */
  istft(spec, win, B, T, nFft, hop) {
    const nFreq = (nFft >> 1) + 1;
    const outLen = (T - 1) * hop + nFft;
    const trim = nFft >> 1;
    const audioLen = outLen - 2 * trim;
    const out = new Float32Array(B * audioLen);
    let tw = this._twiddles.get(nFft);
    if (!tw) { tw = fftTwiddles(nFft); this._twiddles.set(nFft, tw); }

    const re = new Float32Array(nFft);
    const im = new Float32Array(nFft);
    const invN = 1 / nFft;

    for (let b = 0; b < B; b++) {
      const y = new Float32Array(outLen);
      const env = new Float32Array(outLen);
      for (let t = 0; t < T; t++) {
        const sBase = (b * T + t) * (2 * nFreq);
        for (let k = 0; k < nFreq; k++) {
          const mag = Math.min(Math.exp(spec[sBase + k]), 1e2);
          const ph = spec[sBase + nFreq + k];
          const r = mag * Math.cos(ph);
          const imv = mag * Math.sin(ph);
          // Conjugate for IFFT via forward FFT: IFFT(X) = conj(FFT(conj(X))) / N
          re[k] = r;
          im[k] = -imv;
          if (k > 0 && k < nFreq - 1) {
            re[nFft - k] = r;
            im[nFft - k] = imv;
          }
        }
        const res = this.core.fft(re, im, tw);
        this.#dispatches++;
        this.#trace?.('radix2_fft_f32', re.length, tw.length);
        const start = t * hop;
        for (let i = 0; i < nFft; i++) {
          const w = win[i];
          y[start + i] += (res.re[i] * invN) * w;
          env[start + i] += w * w;
        }
      }
      const oBase = b * audioLen;
      for (let i = 0; i < audioLen; i++) {
        out[oBase + i] = y[trim + i] / Math.max(env[trim + i], 1e-8);
      }
    }
    return out;
  }
}

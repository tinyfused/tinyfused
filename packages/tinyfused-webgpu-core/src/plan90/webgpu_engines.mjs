// SPDX-License-Identifier: MIT
import { prepareDetr } from './detr_inputs.mjs';
// All 15 Plan-90 model families running 100% on real WebGPU WGSL compute shaders via
// @tinyfused/webgpu-core (`GpuContext`, `PipelineCache`, `CommandBatch`), consuming the
// exact same `.tfw` + `.tfw.json` binary weight files shared with CUDA, Metal, and WASM.

import { checkSamBlock0, markSamBlock0, samImageMatrix } from './sam_image.mjs';
import { MAX_WG_PER_DIM, ceilDiv } from '../common.mjs';
import { GpuContext } from '../runtime.mjs';
import { GpuWorkError } from '../gpu_work.mjs';
import { prepareCnn, snapshotCnnConfig, swinMatrix } from './image_storage.mjs';
import * as vocosFft from '../wgsl/vocos_fft.mjs';
import { PLAN90_WGSL_SPECS, p90BoltSpecs } from '../wgsl/plan90_ops.mjs';
import { wavFeaturePlan, wavFeatureSpec } from '../wgsl/wav_feature.mjs';
import { sdConv3Variant, sdConvPlan, sdConvSpec } from '../wgsl/sd_conv.mjs';
import { sdAttentionPlan, sdAttentionSpec } from '../wgsl/sd_attention.mjs';
import { sdCrossPlan, sdCrossSpec } from '../wgsl/sd_cross.mjs';
import { sdOnlinePlan, sdOnlineSpec } from '../wgsl/sd_online.mjs';
import { sdWinogradPlan, sdWinogradSpecs } from '../wgsl/sd_winograd.mjs';
import { preparePatchTst } from './patchtst.mjs';
import { boltAttend, boltCrossDirect, boltProject, supportsBoltDirect, supportsBoltFused } from './bolt_ops.mjs';
import { p90BoltDirectSpecs } from './bolt_direct.mjs';
import { p90BoltDecodeSpecs } from './bolt_decode.mjs';
import { p90BoltEncoderSpecs } from './bolt_encoder_wgsl.mjs';
import { boltEncoder32 } from './bolt_encoder.mjs';
import { markChronosBolt, runBoltGpu } from './chronos_bolt.mjs';
import { runAstGpu, runWhisperGpu } from './audio_speech_gpu.mjs';
import { markWhisperBatch } from './audio_speech.mjs';

// Only the checked T5 graph can pass packed projections to attention().
const flanSixLayout = Symbol('FLAN S6 layout');
const SD_WINOGRAD_BATCHES = [1, 2, 4, 8, 16, 32];

function foldPlan90Grid(groups, limit = MAX_WG_PER_DIM) {
  if (!(Number.isInteger(groups) && groups >= 0)) {
    throw new Error(`workgroup count ${groups} must be a non-negative integer`);
  }
  if (groups === 0) return [0, 0, 1];
  if (groups <= limit) return [groups, 1, 1];
  const y = ceilDiv(groups, limit);
  if (y > limit) {
    throw new Error(`grid of ${groups} workgroups exceeds ${limit} per dimension`);
  }
  const x = ceilDiv(groups, y);
  return [x, y, 1];
}

function storageLimit(device) {
  return Math.min(device.limits?.maxStorageBufferBindingSize ?? Infinity, device.limits?.maxBufferSize ?? Infinity);
}

function storageBytes(device, count) {
  const size = Math.max(16, count * 4);
  const limit = storageLimit(device);
  if (!Number.isSafeInteger(count) || count < 0 || !Number.isSafeInteger(size) || size > limit) {
    throw new RangeError(`Plan90 requires ${size} bytes of storage, device limit ${limit}`);
  }
  return size;
}

class BufferPool {
  constructor(device) {
    this.device = device;
    this.free = new Map();
    this.active = [];
    this.usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  }
  alloc(f32Count, exact = false) {
    const bytes = storageBytes(this.device, f32Count);
    const rounded = 2 ** Math.ceil(Math.log2(Math.max(256, bytes)));
    const { maxStorageBufferBindingSize = Infinity, maxBufferSize = Infinity } = this.device.limits;
    let bucket = exact || rounded > Math.min(maxStorageBufferBindingSize, maxBufferSize) ? bytes : rounded;
    if (this.bestFit && !exact) {
      // Wav2Vec2 starts with very large feature maps and shrinks every
      // convolution. Reuse the smallest sufficient buffer, or allocate
      // exactly the requested size to avoid rounding hundreds of MiB up.
      let best;
      for (const [size, available] of this.free) {
        if (available.length && size >= bytes && (best === undefined || size < best)) best = size;
      }
      bucket = best ?? bytes;
    }
    const list = this.free.get(bucket);
    let buf;
    if (list && list.length > 0) {
      buf = list.pop();
    } else {
      buf = this.device.createBuffer({ size: bucket, usage: this.usage });
    }
    this.active.push({ bucket, buf });
    return { buf, len: f32Count };
  }
  // Within a submit only later dispatches can reuse dead storage. A queue
  // write would run before *all* dispatches, including earlier readers.
  releaseAll(...keep) {
    let n = 0;
    for (const entry of this.active) {
      const { bucket, buf } = entry;
      if (keep.some(t => t?.buf === buf)) {
        this.active[n++] = entry;
        continue;
      }
      let list = this.free.get(bucket);
      if (!list) { list = []; this.free.set(bucket, list); }
      list.push(buf);
    }
    this.active.length = n;
  }
  destroy() {
    this.releaseAll();
    for (const list of this.free.values()) for (const b of list) b.destroy();
    this.free.clear();
  }
}

// One optional encoder per operations instance. Its tensor always belongs
// to the scratch pool, which remains the sole owner of GPU allocation.
const flanEncoders = new WeakMap();

// A submitted batch no longer owns ops.batch, but its readback can still fail.
// Track successful begins only, without retaining an encoder after submit.
const batchSerial = Symbol('Plan90 batch serial');

// The optional B32 pipelines belong to one direct activation. Resetting
// the mode also invalidates any in-flight compilation of that generation.
const boltSchedules = new WeakMap();

// Compare the values as uploaded, including signed zeros and NaN payloads.
function sameF32Bits(a, b) {
  if (!a || a.length !== b.length) return false;
  const left = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const right = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return false;
  return true;
}

// SD 1.5 has eight heads throughout the U-Net. Cross attention uses
// the same query layout as self attention and a 77-token CLIP context.
function sdAttentionShape(B, Sq, Sk, H, Hkv, Dh, scale) {
  return Number.isInteger(B) && B >= 1 && B <= 32 && H === 8 && Hkv === 8 &&
    (Sk === Sq || Sk === 77) && scale === 1 / Math.sqrt(Dh) &&
    ((Sq === 4096 && Dh === 40) || (Sq === 1024 && Dh === 80) ||
      ((Sq === 256 || Sq === 64) && Dh === 160));
}

export class WebGpuPlan90Ops {
  constructor(device) {
    this.device = device;
    this.ctx = new GpuContext(device);
    this.pool = new BufferPool(device);
    this.pipes = {};
    this.ready = false;
    this.destroyed = false;
    this.weights = null;
    this.wCache = new Map();
    this.dummyBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.uChunkSlots = 2048; // 2048 uniform slots (512 KiB) per chunk; grows by adding chunks without destroying in-flight ones
    this.uChunks = [this._newUniformChunk()];
    this.uChunkIdx = 0;
    this.batch = null;
    this[batchSerial] = 0;
    this.totalDispatches = 0;
    this.maxWorkgroupsPerDim = Math.min(
      MAX_WG_PER_DIM,
      device?.limits?.maxComputeWorkgroupsPerDimension ?? MAX_WG_PER_DIM,
    );
  }

  _assertLive() {
    if (this.destroyed) throw new Error('Plan90 WebGPU operations destroyed');
    this.ctx.assertLive();
  }

  async init() {
    this._assertLive();
    if (this.ready) return;
    const entries = Object.entries(PLAN90_WGSL_SPECS);
    const compiled = await Promise.all(entries.map(([, fn]) => this.ctx.pipelines.get(fn())));
    this._assertLive();
    entries.forEach(([k], i) => { this.pipes[k] = compiled[i]; });
    this.ready = true;
  }

  _newUniformChunk() {
    const staging = new Uint32Array(this.uChunkSlots * 64);
    const buf = this.device.createBuffer({
      size: this.uChunkSlots * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    return { buf, staging, stagingF32: new Float32Array(staging.buffer), cursor: 0 };
  }

  _allocUniformSlot() {
    let chunk = this.uChunks[this.uChunkIdx];
    if (chunk.cursor >= this.uChunkSlots) {
      this.uChunkIdx += 1;
      if (this.uChunkIdx >= this.uChunks.length) {
        this.uChunks.push(this._newUniformChunk());
      }
      chunk = this.uChunks[this.uChunkIdx];
      chunk.cursor = 0;
    }
    const slot = chunk.cursor++;
    return { chunk, slot };
  }

  begin(scratchShape, { bestFit = false, sd = false, wav = null, keepEncoder = null, keepCross = [], keepLogits = null } = {}) {
    this._assertLive();
    this.batch = this.ctx.batch({ label: 'p90-forward' });
    this[batchSerial]++;
    this.#batchPipes = wav && this.#supportsWavOrder(wav) ? this.#wavPipes : null;
    this.#sdRun = sd && this.#sdAttention;
    if (!this.#sdRun || !this.#sdWinograd || this.scratchShape !== scratchShape) this.#freeWinograd();
    flanEncoders.delete(this);
    // Retain scratch storage only for the current transformer shape.
    if (this.scratchShape !== scratchShape) this.pool.destroy();
    else this.pool.releaseAll(keepEncoder, ...keepCross, keepLogits);
    this.scratchShape = scratchShape;
    this.pool.bestFit = bestFit;
    this.uChunkIdx = 0;
    for (const chunk of this.uChunks) chunk.cursor = 0;
  }

  discard() {
    flanEncoders.delete(this);
    this.batch?.discard();
    this.batch = null;
    this.#batchPipes = null;
    this.#sdRun = false;
    this.#freeWinograd();
  }

  #flushUniforms() {
    for (let i = 0; i <= this.uChunkIdx; i++) {
      const chunk = this.uChunks[i];
      if (chunk.cursor > 0) {
        this.device.queue.writeBuffer(chunk.buf, 0, chunk.staging.buffer, 0, chunk.cursor * 256);
      }
    }
  }

  #takeActiveBatch() {
    const batch = this.batch;
    if (!batch || batch.closed) throw new Error('WebGPU flushAndRead requires an active batch');
    this.batch = null;
    this.#batchPipes = null;
    this.#sdRun = false;
    return batch;
  }

  async flushAndRead(gpuTensor) {
    const batch = this.#takeActiveBatch();
    let readBuf, out, failure, mapped = false;
    // Release every resource even if cleanup fails. Preserve the first exception.
    const cleanup = fn => {
      try { fn(); } catch (error) { failure ??= { error }; }
    };
    try {
      this.#flushUniforms();
      const bytes = Math.max(4, gpuTensor.len * 4);
      readBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      batch.copy(gpuTensor.buf, 0, readBuf, 0, bytes);
      this.totalDispatches += batch.submit().dispatches;
      if (!this.#sdWinograd) this.#freeWinograd();
      await readBuf.mapAsync(GPUMapMode.READ);
      mapped = true;
      out = new Float32Array(readBuf.getMappedRange()).slice();
    } catch (error) {
      failure = { error };
      if (!batch.closed) cleanup(() => batch.discard());
    }
    if (mapped) cleanup(() => readBuf.unmap());
    if (readBuf) cleanup(() => readBuf.destroy());
    if (failure) throw failure.error;
    return out;
  }

  upload(arr) {
    this._assertLive();
    const t = this.pool.alloc(arr.length);
    this.device.queue.writeBuffer(t.buf, 0, arr.buffer, arr.byteOffset, arr.byteLength);
    return t;
  }

  _clearWeights(next = null) {
    flanEncoders.delete(this);
    const old = this.wCache;
    // Detach before destroy(), which can itself call back into this instance.
    const cache = this.wCache = new Map();
    this.weights = next;
    const errors = [];
    for (const { buf } of old.values()) {
      try { buf.destroy(); } catch (error) { errors.push(error); }
    }
    old.clear();
    if (errors.length) throw errors[0];
    return cache;
  }

  // An operations instance retains only the current immutable model's weights.
  // Cache transformed convolution weights too, without repeating CPU packing.
  _weight(tfw, key, read) {
    this._assertLive();
    const cache = tfw === this.weights ? this.wCache : this._clearWeights(tfw);
    if (cache !== this.wCache) throw new Error('Changed model during weight read');
    const cached = cache.get(key);
    if (cached) return cached;
    // Map identity also detects A -> B -> A. A nested request with the
    // same owner and key keeps its newer allocation.
    const check = () => {
      this._assertLive();
      if (cache !== this.wCache || this.weights !== tfw || cache.has(key))
        throw new Error('Changed model during weight read');
    };
    const arr = read(), len = arr.length;
    check();
    const size = storageBytes(this.device, len);
    const buf = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    try {
      this.device.queue.writeBuffer(buf, 0, arr.buffer, arr.byteOffset, arr.byteLength);
      check();
      const weight = { buf, len };
      cache.set(key, weight);
      return weight;
    } catch (error) {
      buf.destroy();
      throw error;
    }
  }

  wF16(tfw, name, count) {
    return this._weight(tfw, `h:${name}:${count}`, () =>
      this.#sdRun && tfw.f16Transient ? tfw.f16Transient(name, count) : tfw.f16(name, count));
  }

  wF32(tfw, name, count) {
    return this._weight(tfw, `f:${name}:${count}`, () => tfw.f32(name, count));
  }

  wCustom(tfw, key, arr, checkContents = false) {
    // FLAN's derived bias tables depend on live config as well as shape.
    // Refresh in the same slot instead of accumulating keys on each change.
    this._assertLive();
    const cache = this.wCache;
    const cached = tfw === this.weights && cache.get(key);
    if (!checkContents && !cached?.snapshot) return this._weight(tfw, key, () => arr);
    // Take ownership before calling device code. The writer and the
    // comparison on a later call must see the same version of the table.
    const snapshot = new Float32Array(arr);
    if (cached) {
      if (sameF32Bits(cached.snapshot, snapshot)) return cached;
      cache.delete(key);
      cached.buf.destroy();
      if (cache !== this.wCache || cache.has(key)) throw new Error('Changed model during weight read');
    }
    const weight = this._weight(tfw, key, () => snapshot);
    weight.snapshot = snapshot;
    return weight;
  }

  _grid1D(groups) {
    return foldPlan90Grid(groups, this.maxWorkgroupsPerDim);
  }

  _dispatch(pipeKey, u32Vals, f32Pairs, bufs, grid) {
    const [gx, gy = 1, gz = 1] = grid;
    if (gx === 0 || gy === 0 || gz === 0) return;
    if (gx > this.maxWorkgroupsPerDim || gy > this.maxWorkgroupsPerDim || gz > this.maxWorkgroupsPerDim) {
      throw new Error(
        `WebGPU dispatch [${gx}, ${gy}, ${gz}] for ${pipeKey} exceeds maxComputeWorkgroupsPerDimension=${this.maxWorkgroupsPerDim}`,
      );
    }
    const { chunk, slot } = this._allocUniformSlot();
    const base = slot * 64;
    for (let i = 0; i < u32Vals.length; i++) chunk.staging[base + i] = u32Vals[i] >>> 0;
    for (const [idx, val] of f32Pairs) chunk.stagingF32[base + idx] = val;
    const pipe = this.#batchPipes?.[pipeKey] ?? this.pipes[pipeKey];
    const entries = [{ binding: 0, resource: { buffer: chunk.buf, offset: slot * 256, size: 256 } }];
    for (let i = 0; i < bufs.length; i++) {
      entries.push({ binding: i + 1, resource: { buffer: bufs[i] ?? this.dummyBuf } });
    }
    const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    this.batch.dispatch(pipe, bg, [gx, gy, gz]);
  }

  #linearRequest = 0;
  #linearSpecs = new Map();

  #supportsLinear(spec) {
    const limits = this.device.limits;
    const x = spec.threadsX ?? spec.tileN / 4;
    const y = spec.threadsY ?? spec.tileM / 4;
    return !(limits.maxComputeWorkgroupStorageSize < spec.workgroupBytes ||
      limits.maxComputeInvocationsPerWorkgroup < x * y ||
      limits.maxComputeWorkgroupSizeX < x || limits.maxComputeWorkgroupSizeY < y);
  }

  // Explicit opt-in keeps additional pipelines out of the default init path.
  async setTiledLinear(enabled, { small = false, flan = false, vitWide = false } = {}) {
    this._assertLive();
    if (![enabled, small, flan, vitWide].every(flag => typeof flag === 'boolean')) {
      throw new TypeError('Expected boolean flags for tiled linear');
    }
    flanEncoders.delete(this);
    this.#resetBoltFused();
    const request = ++this.#linearRequest;
    this.#linearSpecs.clear();
    if (!enabled) return;
    const specs = [['linearTiled', {}]];
    if (vitWide) specs.push(['linearVitWide', {vitWide}]);
    if (small) specs.push(['linearTiledSmall', {small}]);
    if (flan) specs.push(['linearFlan', {flan}]);
    if (flan && small) specs.push(['linearFlanSmall', {small, flan}]);
    if (flan && this.flanPrefixReuse === true) specs.push(['linearFlanIndexed', {indexed: true}]);
    const supported = specs.map(([key, opts]) =>
      [key, PLAN90_WGSL_SPECS.linear({tiled: true, ...opts})]).filter(([, spec]) => this.#supportsLinear(spec));
    const pipes = await Promise.all(supported.map(([, spec]) => this.ctx.pipelines.get(spec)));
    this._assertLive();
    if (request !== this.#linearRequest) return;
    flanEncoders.delete(this);
    supported.forEach(([key, spec], i) => {
      this.pipes[key] = pipes[i];
      this.#linearSpecs.set(key, spec);
    });
  }

  // Only for the four dense projections on all 197 tokens of ViT-B/16.
  // Keep the native layout on unsupported grids and in the final CLS-only MLP.
  tryVitWide(tfw, name, X, bias, M, K, N, act) {
    const spec = this.#linearSpecs.get('linearVitWide');
    if (!spec || M % 197 || M < 197 || M > 32 * 197 ||
        !(K === 768 && [768, 2304, 3072].includes(N) || K === 3072 && N === 768) ||
        !bias || N / spec.tileN > this.maxWorkgroupsPerDim ||
        ceilDiv(M, spec.tileM) > this.maxWorkgroupsPerDim) return null;
    return this.#wideProjection('linearVitWide', spec, tfw, `kn:${name}:${K}:${N}`, name, X, bias, M, K, N, act);
  }

  tryWavWide(tfw, name, X, bias, M, K, N, act) {
    const spec = this.#batchPipes?.wavWideSpec;
    // A resident session packs once and uses the same KN layout even at B1.
    const wide = spec && (this.#batchPipes.k23Variant?.resident || M >= 8 * 164);
    const packed = `wav-kn:${name}:${K}:${N}`;
    // The SDK drains the previous readback before the next request. Each
    // projection occurs once in this forward, so its opposite layout is
    // dead. Retain one resident copy even across the B7/B8 boundary.
    const obsolete = wide ? `h:${name}:${K * N}` : packed;
    const old = tfw === this.weights && this.wCache.get(obsolete);
    if (old) {
      this.wCache.delete(obsolete);
      old.buf.destroy();
    }
    if (!wide) return null;
    return this.#wideProjection('linearWavWide', spec, tfw, packed, name, X, bias, M, K, N, act);
  }

  #wideProjection(op, spec, tfw, key, name, X, bias, M, K, N, act) {
    const W = this._weight(tfw, key, () => {
      const src = tfw.f16(name, N * K);
      const packed = new Float32Array(K * N);
      // Block the transpose to avoid touching one page per store for large N.
      for (let k0 = 0; k0 < K; k0 += 32) {
        for (let n = 0; n < N; n++) for (let k = k0; k < k0 + 32; k++)
          packed[k * N + n] = src[n * K + k];
      }
      return packed;
    });
    const Y = this.pool.alloc(M * N);
    this._dispatch(op, [M, K, N, N, K, 1, act, 0], [],
      [X.buf, W.buf, bias.buf, Y.buf], [N / spec.tileN, ceilDiv(M, spec.tileM), 1]);
    return Y;
  }

  get canIndexFlan() {
    return this.#linearSpecs.has('linearFlanIndexed') && this.maxWorkgroupsPerDim >= 502;
  }

  projectFlanRows(X, W, indices, output) {
    const vocab = 32128, rows = output.len / vocab;
    if (!this.canIndexFlan || !Number.isInteger(rows) || rows < 128 || rows > 512 ||
        X.len !== rows * 512 || indices.len < 1 || indices.len >= rows)
      throw new RangeError('Invalid indexed FLAN projection');
    this._dispatch('linearFlanIndexed', [indices.len, 512, vocab, vocab, 512, 0, 0, rows],
      [], [X.buf, W.buf, indices.buf, output.buf], [502, ceilDiv(indices.len, 32), 1]);
    return output;
  }

  linear(X, W, B, M, K, N, { wCols = K, outCols = N, act = 0 } = {}) {
    const Y = this.pool.alloc(M * outCols);
    const small = M < 32;
    // Both specializations are restricted to complete, bias-free projections
    // in the fixed six-token decoder / twelve-token encoder batch sweep.
    const flan = small ? 'linearFlanSmall' : 'linearFlan';
    const candidate = this.#linearSpecs.get(flan);
    const exact = candidate && !B && !act && wCols === K && outCols === N &&
      [384, 512, 1024].includes(K) && [6, 12, 24, 48, 96, 192, 384].includes(M) &&
      N % 64 === 0 && N / candidate.tileN <= this.maxWorkgroupsPerDim;
    const key = exact ? flan : small ? 'linearTiledSmall' : 'linearTiled';
    const spec = this.#linearSpecs.get(key);
    // The row tail is guarded. K slabs and vectorized output tiles must
    // be complete, and every weight row must start on a vec4 boundary.
    const tiled = spec && M >= 4 && K > 0 && K % spec.tileK === 0 &&
      wCols >= K && wCols % 4 === 0 && outCols > 0 && outCols <= N && outCols % spec.tileN === 0 &&
      ceilDiv(outCols, spec.tileN) <= this.maxWorkgroupsPerDim && ceilDiv(M, spec.tileM) <= this.maxWorkgroupsPerDim;
    const op = tiled ? key : 'linear';
    const gx = Math.min(this.maxWorkgroupsPerDim, ceilDiv(outCols, tiled ? spec.tileN : 16));
    const gy = Math.min(this.maxWorkgroupsPerDim, ceilDiv(M, tiled ? spec.tileM : 16));
    this._dispatch(op, [M, K, N, outCols, wCols, B ? 1 : 0, act, 0], [], [X.buf, W.buf, B?.buf, Y.buf], [gx, gy, 1]);
    return Y;
  }

  norm(X, W, B, M, D, isRms, eps = 1e-5) {
    const Y = this.pool.alloc(M * D);
    const hasWB = (W ? 1 : 0) | (B ? 2 : 0);
    this._dispatch('norm', [M, D, isRms ? 1 : 0, hasWB, 0, 0, 0, 0], [[4, eps]], [X.buf, W?.buf, B?.buf, Y.buf], this._grid1D(M));
    return Y;
  }

  groupNorm(X, W, B, Bsz, H, Wd, C, groups, eps = 1e-5, act = 0) {
    return this.#groupNorm('groupNorm', X, W, B, Bsz, H * Wd, C, groups, eps, act);
  }

  groupNormNcl(X, W, B, Bsz, T, C, eps = 1e-5, act = 0) {
    if (!this.#batchPipes?.groupNormNcl) return null;
    return this.#groupNorm('groupNormNcl', X, W, B, Bsz, T, C, C, eps, act);
  }

  #groupNorm(op, X, W, B, Bsz, spatial, C, groups, eps, act) {
    const Y = this.pool.alloc(Bsz * spatial * C);
    this._dispatch(op, [Bsz, spatial, C, groups, act, 0, 0, 0], [[7, eps]], [X.buf, W.buf, B.buf, Y.buf], this._grid1D(Bsz * groups));
    return Y;
  }

  #sharedAttention = null;
  #flanSixAttention = false;
  #sdAttention = false;
  #sdConv = false;
  #sdConv8 = null;
  #sdWinograd = false;
  #winoBuffers = null;
  #sdSelf = false;
  #sdOnline = false;
  #onlineRequested = false;
  #sdRun = false;
  #encoderAttention = null;
  #attentionRequest = 0;

  #supportsAttention(spec) {
    const limits = this.device.limits;
    return !(limits.maxComputeWorkgroupStorageSize < spec.workgroupBytes ||
      limits.maxComputeInvocationsPerWorkgroup < spec.lanes || limits.maxComputeWorkgroupSizeX < spec.lanes);
  }

  get flanSixAttentionReady() {
    return this.#flanSixAttention && this.ready && !this.destroyed && !this.ctx.lost &&
      !!this.pipes.flanSixQkv && !!this.pipes.flanSixKv;
  }

  #supportsFlanSix(spec) {
    // All three layouts share the same five storage bindings and workgroup.
    // The full output projection is bound even for B1.
    const head = 512 * 32128 * 4;
    const required = {
      maxBufferSize: head, maxStorageBufferBindingSize: head, maxStorageBuffersPerShaderStage: 5,
      maxComputeWorkgroupsPerDimension: 32 * 6, maxComputeWorkgroupStorageSize: spec.workgroupBytes,
      maxComputeInvocationsPerWorkgroup: spec.lanes, maxComputeWorkgroupSizeX: spec.lanes,
    };
    return Object.entries(required).every(([key, min]) => {
      const limit = this.device.limits[key];
      return Number.isSafeInteger(limit) && limit >= min;
    });
  }

  get chronosBoltReady() {
    // The largest single binding is the output patch's projection matrix.
    const bytes = 576 * 2048 * 4;
    const limits = this.device.limits;
    return this.ready && !this.destroyed && !this.ctx.lost && this.#sharedAttention?.maxKeys >= 7 &&
      this.#linearSpecs.size === 1 && this.#linearSpecs.has('linearTiled') &&
      !!this.pipes.attentionShared && !!this.pipes.linearTiled && this.maxWorkgroupsPerDim >= 128 &&
      limits.maxBufferSize >= bytes && limits.maxStorageBufferBindingSize >= bytes;
  }

  #boltRequest = 0;
  #boltFused = false;
  #boltDirectRequest = 0;
  #boltDirect = false;

  #resetBoltDirect() {
    this.#boltDirect = false;
    const state = boltSchedules.get(this);
    if (boltSchedules.delete(this)) {
      delete this.pipes.boltDecode;
      delete this.pipes.boltDecodeRes;
      if (state.encoder) for (const key of Object.keys(state.encoder)) delete this.pipes[key];
    }
    return ++this.#boltDirectRequest;
  }

  #resetBoltFused() {
    this.#resetBoltDirect();
    this.#boltFused = false;
    return ++this.#boltRequest;
  }

  get chronosBoltFusedReady() {
    return this.#boltFused && this.chronosBoltReady;
  }

  // Publish the four variants together. Changing either prerequisite
  // cancels a pending selection even if it is switched back before compile.
  async setChronosBoltFused(enabled = true) {
    this._assertLive();
    const request = this.#resetBoltFused();
    if (typeof enabled !== 'boolean') throw new TypeError('Expected boolean for Chronos Bolt fusion');
    if (!enabled || !this.chronosBoltReady || !supportsBoltFused(this)) return false;
    const entries = Object.entries(p90BoltSpecs());
    const pipes = await Promise.all(entries.map(([, spec]) => this.ctx.pipelines.get(spec)));
    this._assertLive();
    if (request !== this.#boltRequest || !this.chronosBoltReady) return false;
    if (pipes.some((pipe, i) => (pipe?.label ?? pipe?.name) !== entries[i][1].name))
      throw new Error('Missing Chronos Bolt pipeline');
    entries.forEach(([key], i) => { this.pipes[key] = pipes[i]; });
    this.#boltFused = true;
    return true;
  }

  get chronosBoltDirectReady() {
    return this.#boltDirect && this.chronosBoltFusedReady;
  }

  // This is a separate opt-in. Unsupported devices keep the fused schedule.
  async setChronosBoltDirect(enabled = true) {
    this._assertLive();
    const request = this.#resetBoltDirect();
    if (typeof enabled !== 'boolean') throw new TypeError('Expected boolean for Chronos Bolt direct');
    if (!enabled || !this.chronosBoltFusedReady || !supportsBoltDirect(this)) return false;
    const entries = Object.entries(p90BoltDirectSpecs());
    const pipes = await Promise.all(entries.map(([, spec]) => this.ctx.pipelines.get(spec)));
    this._assertLive();
    if (request !== this.#boltDirectRequest || !this.chronosBoltFusedReady) return false;
    if (pipes.some((pipe, i) => (pipe?.label ?? pipe?.name) !== entries[i][1].name))
      throw new Error('Missing Chronos Bolt direct pipeline');
    entries.forEach(([key], i) => { this.pipes[key] = pipes[i]; });
    boltSchedules.set(this, { done: false });
    this.#boltDirect = true;
    return true;
  }

  boltCrossDirect(args) {
    return boltCrossDirect(this, args);
  }

  boltProject(b, x, w, bias, m, k, n, act = 0, r = null) {
    return boltProject(this, b, x, w, bias, m, k, n, act, r);
  }

  boltAttend(args) {
    return boltAttend(this, args);
  }

  get sdAttentionReady() {
    return this.#sdAttention && !this.destroyed;
  }

  get sdOnlineReady() {
    return this.#sdOnline && !this.destroyed;
  }

  #resetAttention() {
    flanEncoders.delete(this);
    this.#resetBoltFused();
    ++this.#attentionRequest;
    this.#onlineRequested = false;
    this.#sharedAttention = null;
    this.#flanSixAttention = false;
    this.#sdAttention = false;
    this.#sdConv = false;
    this.#sdConv8 = null;
    this.#sdWinograd = false;
    // A recorded pass may still refer to the current buffers until submit.
    if (!this.batch) this.#freeWinograd();
    this.#sdSelf = false;
    this.#sdOnline = false;
    this.#sdRun = false;
    this.#encoderAttention = null;
  }

  // Keep the candidate out of init() so the default path pays no compile cost.
  async setSharedAttention(enabled, options = {}) {
    this._assertLive();
    // Only the online path changes the reduction order. Revoke its opt-in
    // before validation, including a request whose pipelines are still pending.
    // Established modes such as AST keep their selection on invalid options.
    if (this.#onlineRequested) this.#resetAttention();
    const { whisper = false, ast = false, vit = false, sd = false, sdOnline = false, flanSix = false } = options;
    if (sdOnline && !sd) throw new TypeError('Online attention requires the SD path');
    if (flanSix && (whisper || ast || vit || sd)) throw new TypeError('FLAN S6 requires a standalone attention path');
    if (![enabled, whisper, ast, vit, sd, sdOnline, flanSix].every(flag => typeof flag === 'boolean'))
      throw new TypeError('Expected boolean flags for shared attention');
    const sdSpec = enabled && sd && PLAN90_WGSL_SPECS.attention({ shared: true, whisper, ast, vit, sd });
    const tile = enabled && (whisper || ast || vit) && PLAN90_WGSL_SPECS.attention({ shared: true, whisper, ast, vit });
    this.#resetAttention();
    if (!enabled) return;
    const request = this.#attentionRequest;
    this.#onlineRequested = sdOnline;
    const spec = PLAN90_WGSL_SPECS.attention({ shared: true });
    const sdTiles = sdSpec && this.#supportsAttention(sdSpec) && [sdConvSpec(1), sdConvSpec(3)];
    // At 8x8 the usual 64-pixel tile leaves only 20 groups per image.
    // Halve the channel tile only for the measured opt-in path.
    const info = sdTiles && sdOnline && this.device.adapterInfo;
    const apple = info?.vendor === 'apple' && info.architecture === 'metal-3' && info.isFallbackAdapter === false;
    const small = apple && sdConv3Variant('64x32x32');
    if (small && this.#supportsLinear(small.spec)) sdTiles.push(small.spec);
    const wino = apple && sdWinogradSpecs();
    // The online path changes FP32 reduction order. Only compile its six
    // pipelines for an explicit request and publish them as one generation.
    const selfTiles = sdTiles && (sdOnline
      ? [40,80,160].flatMap(d => [sdOnlineSpec(d), sdCrossSpec(d)])
      : [sdAttentionSpec(40), sdAttentionSpec(80)]);
    const flan = flanSix && this.#supportsFlanSix(spec) &&
      ['qkv', 'kv'].map(layout => PLAN90_WGSL_SPECS.attention({ shared: true, flanSix: layout }));
    const [pipe, tiled, sdPipe, conv, self, transforms, packed] = await Promise.all([
      this.#supportsAttention(spec) && this.ctx.pipelines.get(spec),
      tile && this.#supportsAttention(tile) && tile.grid.every(n => n <= this.maxWorkgroupsPerDim) &&
        this.ctx.pipelines.get(tile),
      sdSpec && this.#supportsAttention(sdSpec) && this.ctx.pipelines.get(sdSpec),
      sdTiles && sdTiles.every(t => this.#supportsLinear(t)) &&
        Promise.all(sdTiles.map(t => this.ctx.pipelines.get(t))),
      selfTiles && selfTiles.every(t => this.#supportsAttention(t)) &&
        Promise.all(selfTiles.map(t => this.ctx.pipelines.get(t))),
      wino && wino.every(t => this.#supportsLinear(t)) &&
        Promise.all(wino.map(t => this.ctx.pipelines.get(t))),
      flan && Promise.all(flan.map(t => this.ctx.pipelines.get(t))),
    ]);
    this._assertLive();
    if (request !== this.#attentionRequest) return;
    flanEncoders.delete(this);
    if (pipe) {
      this.pipes.attentionShared = pipe;
      this.#sharedAttention = spec;
      if (packed && packed.every(Boolean)) {
        [this.pipes.flanSixQkv, this.pipes.flanSixKv] = packed;
        this.#flanSixAttention = true;
      }
    }
    if (sdPipe) {
      this.pipes.attentionSd = sdPipe;
      this.#sdAttention = true;
      if (self && self.every(Boolean)) {
        selfTiles.forEach((s,i) => { this.pipes[s.op] = self[i]; });
        this.#sdSelf = !sdOnline;
        this.#sdOnline = sdOnline;
      }
      if (conv && conv.every(Boolean)) {
        [this.pipes.sdConv1, this.pipes.sdConv3] = conv;
        this.#sdConv = true;
        if (conv[2] && this.#sdOnline) {
          this.pipes[small.spec.op] = conv[2];
          this.#sdConv8 = small.plan;
        }
        if (this.#sdOnline && transforms && transforms.every(Boolean)) {
          wino.forEach((s,i) => { this.pipes[s.op] = transforms[i]; });
          this.#sdWinograd = true;
        }
      }
    }
    if (tiled) {
      this.pipes[tile.op] = tiled;
      this.#encoderAttention = tile;
    }
  }

  tryVitAttention(qkv, B, S, H, Dh) {
    return this.#packedAttention(this.#encoderAttention, qkv, B, S, H, Dh, false);
  }

  tryWavAttention(qkv, B, S, H, Dh) {
    return this.#packedAttention(this.#batchPipes?.wavTile, qkv, B, S, H, Dh, true);
  }

  // Only packed projections use column offsets. Otherwise the caller
  // must split the input before invoking ordinary attention.
  #packedAttention(tile, qkv, B, S, H, Dh, wav) {
    if (!tile || B > this.maxWorkgroupsPerDim || qkv.len !== 3 * B * S * H * Dh ||
        !tile.matches(B, S, S, H, H, Dh, 1 / Math.sqrt(Dh), false, !wav, wav)) return null;
    const out = this.pool.alloc(B * S * H * Dh);
    this._dispatch(tile.op, tile.words, [], [qkv.buf, qkv.buf, qkv.buf, out.buf], [tile.grid[0], tile.grid[1], B]);
    return out;
  }

  attention(Q, K, V, Bsz, Sq, Sk, H, Hkv, Dh, scale, { causal = false, bias = null, biasBatchStride = 0, ast = false, [flanSixLayout]: layout } = {}) {
    if (layout && !this.flanSixAttentionReady) throw Error('FLAN S6 packed attention unavailable');
    const O = this.pool.alloc(Bsz * Sq * H * Dh);
    const tile = this.#encoderAttention;
    if (tile && Bsz <= this.maxWorkgroupsPerDim && !causal && !bias && biasBatchStride === 0 &&
        tile.matches(Bsz, Sq, Sk, H, Hkv, Dh, scale, ast)) {
      // The token-major flash kernel reads the example index from workgroup_id.z.
      const [gx, gy] = tile.grid;
      this._dispatch(tile.op, tile.words, [], [Q.buf, K.buf, V.buf, O.buf], [gx, gy, Bsz]);
      return O;
    }
    const fits = Sq <= this.maxWorkgroupsPerDim;
    const sd = this.#sdAttention && fits && !causal && !bias && !ast && biasBatchStride === 0 &&
      sdAttentionShape(Bsz, Sq, Sk, H, Hkv, Dh, scale);
    const shared = this.#sharedAttention && fits && Sk <= this.#sharedAttention.maxKeys && Dh <= 128;
    const gx = sd || shared ? Sq : Math.min(this.maxWorkgroupsPerDim, ceilDiv(Sq, 64));
    const [gy, gz] = this._grid1D(Bsz * H);
    const words = [Bsz, Sq, Sk, H, Hkv, Dh, causal ? 1 : 0, bias ? 1 : 0, biasBatchStride, 0, 0, 0];
    const floats = [[11, scale]];
    const buffers = [Q.buf, K.buf, V.buf, bias?.buf, O.buf];
    const plan = sd && this.#sdRun && (this.#sdOnline
      ? (Sk === 77 ? sdCrossPlan : sdOnlinePlan)(words, floats)
      : this.#sdSelf && sdAttentionPlan(words, floats));
    if (plan && plan.grid.every(n => n <= this.maxWorkgroupsPerDim)) {
      this._dispatch(plan.op, words, floats, buffers, plan.grid);
    } else {
      this._dispatch(layout ?? (sd ? 'attentionSd' : shared ? 'attentionShared' : 'attention'),
        words, floats, buffers, [gx, gy, gz]);
    }
    return O;
  }

  #freeWinograd() {
    if (!this.#winoBuffers) return;
    for (const buf of this.#winoBuffers) buf.destroy();
    this.#winoBuffers = null;
  }

  #tryWinograd(words, [x, w, bias, res, y]) {
    const plan = sdWinogradPlan(words);
    if (!plan) return false;
    const { weights, input, gemm, output, elements } = plan;
    const steps = [weights, input, gemm, output];
    if (steps.some(step => step.grid.some(n => n > this.maxWorkgroupsPerDim))) return false;
    const limit = Math.floor(storageLimit(this.device) / 4);
    const need = [elements.U, elements.V, elements.M];
    if (need.some(n => n > limit)) return false;
    if (!this.#winoBuffers) {
      // Maxima across the measured 32/64 layers. Regenerate U every time
      // instead of caching 1.18 GiB of expanded transformed weights.
      const tiles = words[0] * 16 * 16;
      const capacities = [36 * 1280 * 1280, 36 * tiles * 960, 36 * tiles * 640];
      const buffers = [];
      try {
        for (const count of capacities) {
          const size = storageBytes(this.device, Math.min(count, limit));
          buffers.push(this.device.createBuffer({size, usage:GPUBufferUsage.STORAGE}));
        }
      } catch (error) {
        for (const buf of buffers) buf.destroy();
        throw error;
      }
      this.#winoBuffers = buffers;
    }
    if (need.some((n,i) => n * 4 > this.#winoBuffers[i].size)) return false;
    // The four dispatches share one command pass. Nothing outside these
    // steps may reuse U, V or M, even when the activation pool is released.
    const [U,V,M] = this.#winoBuffers;
    const bindings = [[w,U], [x,V], [V,U,M], [M,bias,res,y]];
    steps.forEach((s,i) => this._dispatch(s.op, s.words, [], bindings[i], s.grid));
    return true;
  }

  conv2d(X, Wt, B, Bsz, H, Wd, Ci, Co, kh, kw, { sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, act = 0, res = null, isDw = false, bnScale = null, gamma = null } = {}) {
    const Ho = Math.floor((H + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
    const Wo = Math.floor((Wd + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
    const total = Bsz * Ho * Wo * Co;
    const Y = this.pool.alloc(total);
    const flags = (act & 15) | (B ? 16 : 0) | (res ? 32 : 0) | (isDw ? 64 : 0) | (bnScale ? 128 : 0) | (gamma ? 256 : 0);
    const buffers = [X.buf, Wt.buf, B?.buf, res?.buf, Y.buf];
    if (bnScale || gamma) buffers.push(bnScale?.buf, gamma?.buf);
    const words = [Bsz, H, Wd, Ci, Ho, Wo, Co, kh, kw, sh, sw, ph, pw, dh, dw, flags];
    // The 8x8 channel tile below has a separate, narrower batch range.
    if (this.#sdRun && this.#sdWinograd && SD_WINOGRAD_BATCHES.includes(Bsz) && this.#tryWinograd(words, buffers))
      return { t: Y, H: Ho, W: Wo, C: Co };
    const tile = this.#sdRun && this.#sdConv &&
      ((Ho === 8 && Bsz <= 2 && this.#sdConv8?.(words)) || sdConvPlan(words));
    if (tile && tile.grid.every(n => n <= this.maxWorkgroupsPerDim)) {
      this._dispatch(tile.op, words, [], buffers, tile.grid);
    } else {
      this._dispatch(bnScale || gamma ? 'cnnConv2d' : 'conv2d', words, [], buffers,
        this._grid1D(ceilDiv(total, 64)));
    }
    return { t: Y, H: Ho, W: Wo, C: Co };
  }

  #convRequest = 0;
  #tiledConv = new Map();
  #wavPipes = null;
  #batchPipes = null;

  get _wavOrderActive() { return this.#batchPipes !== null; }

  get wavNclReady() {
    return !!(this.#wavPipes?.groupNormNcl && this.#wavPipes.wavTile && this.#wavOrderReady());
  }

  get wavWideReady() {
    return !!this.#wavPipes?.wavWideSpec && this.wavNclReady;
  }

  get wavK23Ready() {
    return !!this.#wavPipes?.k23Variant && this.wavWideReady;
  }

  get wavResidentReady() {
    return this.wavK23Ready && this.#wavPipes.k23Variant.resident;
  }

  get wavFeatureReady() {
    return !!this.#wavPipes?.wavFeature && this.wavResidentReady;
  }

  tryWavFeature(tfw, audio, B, samples) {
    if (!this.#batchPipes?.wavFeature) return null;
    const plan = wavFeaturePlan(B, samples);
    const wt = this.wF32(tfw, 'conv0.w', 5120);
    const scale = this.wF32(tfw, 'conv0.ln.w', 512);
    const bias = this.wF32(tfw, 'conv0.ln.b', 512);
    const t = this.pool.alloc(plan.length);
    this._dispatch('wavFeature', plan.words, [[2, 1e-5]],
      [audio.buf, wt.buf, scale.buf, bias.buf, t.buf], plan.grid);
    return { t, T: plan.T };
  }

  // Select the whole layout before loading any weight. The first stride-2
  // convolution is the largest grid (165 x 8 x B). Other shapes and devices
  // keep their NCL weights, including untiled fallback dispatches.
  #wavOrderReady() {
    return this.#wavPipes && this.#linearSpecs.has('linearTiled') && this.maxWorkgroupsPerDim >= 165;
  }

  #supportsWavOrder({ config: c, B, samples }) {
    return this.#wavOrderReady() && samples === 52800 && B >= 1 && B <= 32 &&
      c.hidden_dim === 768 && c.pos_conv_kernel === 128 && c.pos_conv_groups === 16 &&
      c.num_layers === 12 && c.num_heads === 12 && c.head_dim === 64 && c.mlp_dim === 3072 &&
      c.vocab_size === 32 && c.vocab_size_pad === 32 &&
      !c.conv_bias && c.conv_dim.length === 7 &&
      [10, 3, 3, 3, 3, 2, 2].every((k, i) => c.conv_dim[i] === 512 &&
        c.conv_kernel[i] === k && c.conv_stride[i] === (i === 0 ? 5 : 2));
  }

  async setTiledConv(enabled, {
    wavOrder = false, wavFlash = false, wavNcl = false, wavWide = false, wavK23 = false, wavResident = false,
    wavFeature = false,
  } = {}) {
    this._assertLive();
    if (![enabled, wavOrder, wavFlash, wavNcl, wavWide, wavK23, wavResident, wavFeature].every(flag => typeof flag === 'boolean'))
      throw new TypeError('Expected boolean flags for tiled convolution');
    if (wavNcl && !(wavOrder && wavFlash)) throw new TypeError('Wav NCL requires packed order and Flash attention');
    if (wavWide && !wavNcl) throw new TypeError('Wav wide requires the NCL route');
    if (wavK23 && !wavWide) throw new TypeError('Wide K2/K3 requires wide Wav projections');
    if (wavResident && !wavK23) throw new TypeError('Resident Wav weights require wide K2/K3');
    if (wavFeature && !wavResident) throw new TypeError('Fused Wav features require resident weights');
    const request = ++this.#convRequest;
    this.#tiledConv.clear();
    this.#wavPipes = null;
    if (!enabled) return;
    const limits = this.device.limits;
    const variants = [2, 3, 128].map(kernel => ({
      kernel,
      key: kernel === 128 ? 'conv1dTiledPos' : `conv1dTiled${kernel}`,
      spec: PLAN90_WGSL_SPECS.conv1d({ tiled: kernel }),
    })).filter(({ spec }) => !(
      limits.maxComputeWorkgroupStorageSize < spec.workgroupBytes ||
      limits.maxComputeInvocationsPerWorkgroup < spec.tileT * spec.tileCo / 16 ||
      limits.maxComputeWorkgroupSizeX < spec.tileT / 4 ||
      limits.maxComputeWorkgroupSizeY < spec.tileCo / 4
    ));
    // Narrow packed convolutions fit the ordinary tiles. The separate
    // wide tile below carries its own grid and storage requirements.
    const wavSpecs = wavOrder && variants.length === 3 ? [
      ...variants.map(({ key, kernel }) => [key, PLAN90_WGSL_SPECS.conv1d({ tiled: kernel, wavOrder })]),
      ['linearTiled', PLAN90_WGSL_SPECS.linear({ tiled: true, biasLast: true })],
    ] : [];
    const tile = wavFlash && wavSpecs.length && PLAN90_WGSL_SPECS.attention({ shared: true, wav: true });
    const wide = wavWide && PLAN90_WGSL_SPECS.linear({ tiled: true, biasLast: true, wavWide: true });
    // Both tap counts share one shader. P.K supplies the reduction width.
    const k23 = wavK23 && PLAN90_WGSL_SPECS.conv1d({ tiled: 3, wavOrder, wavK23 });
    if (tile && this.#supportsAttention(tile)) {
      wavSpecs.push([tile.op, tile]);
      if (wavNcl && !(limits.maxComputeWorkgroupSizeX < 256 || limits.maxComputeInvocationsPerWorkgroup < 256)) {
        wavSpecs.push(['groupNormNcl', PLAN90_WGSL_SPECS.groupNorm({ ncl: true })]);
        if (wide && this.#supportsLinear(wide)) {
          wavSpecs.push(['linearWavWide', wide]);
          if (k23 && this.#supportsLinear(k23)) {
            wavSpecs.push(['conv1dWavK23', k23]);
            if (wavFeature && this.maxWorkgroupsPerDim >= 512 && !(limits.maxStorageBuffersPerShaderStage < 5))
              wavSpecs.push(['wavFeature', wavFeatureSpec()]);
          }
        }
      }
    }
    const pipes = await Promise.all([
      ...variants.map(({ spec }) => this.ctx.pipelines.get(spec)),
      ...wavSpecs.map(([, spec]) => this.ctx.pipelines.get(spec)),
    ]);
    this._assertLive();
    if (request !== this.#convRequest) return;
    variants.forEach(({ kernel, key, spec }, i) => {
      this.pipes[key] = pipes[i];
      this.#tiledConv.set(kernel, { key, spec });
    });
    if (wavSpecs.length) {
      this.#wavPipes = Object.fromEntries(wavSpecs.map(([key], i) => [key, pipes[variants.length + i]]));
      if (tile && this.#wavPipes[tile.op]) this.#wavPipes.wavTile = tile;
      if (this.#wavPipes.linearWavWide) this.#wavPipes.wavWideSpec = wide;
      if (this.#wavPipes.conv1dWavK23)
        this.#wavPipes.k23Variant = { key: 'conv1dWavK23', spec: k23, resident: wavResident };
    }
  }

  conv1d(X, Wt, B, Bsz, Ci, T, Co, K, { stride = 1, pad = 0, dil = 1, groups = 1, act = 0 } = {}) {
    const To = Math.floor((T + 2 * pad - dil * (K - 1) - 1) / stride) + 1;
    const total = Bsz * Co * To;
    const Y = this.pool.alloc(total);
    const variant = ((K === 2 || K === 3) && this.#batchPipes?.k23Variant) || this.#tiledConv.get(K);
    // One whole output-channel tile per workgroup, one sample per grid Z.
    // The positional variant covers exactly one group per output tile.
    const tiled = variant && dil === 1 && To > 0 && Bsz > 0 && (K === 128
      ? Ci === 768 && Co === 768 && groups === 16 && stride === 1 && pad === 64
      : Ci === 512 && Co === 512 && groups === 1 && stride === 2 && pad === 0);
    const grid = tiled && [ceilDiv(To, variant.spec.tileT), Co / variant.spec.tileCo, Bsz];
    const useTile = grid && grid.every(n => n <= this.maxWorkgroupsPerDim);
    if (this.#batchPipes && (K === 2 || K === 3) && !useTile)
      throw new RangeError('Wav2Vec2 packed weights require a complete channel tile');
    this._dispatch(useTile ? variant.key : 'conv1d', [Bsz, Ci, T, Co, To, K, stride, pad, dil, groups, B ? 1 : 0, act],
      [], [X.buf, Wt.buf, B?.buf, Y.buf], useTile ? grid : this._grid1D(ceilDiv(total, 64)));
    return { t: Y, T: To };
  }

  elem(op, total, A, B, C, p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, alpha = 1.0) {
    const Y = this.pool.alloc(total);
    this._dispatch('elem', [total, op, p0, p1, p2, p3, p4, 0], [[7, alpha]], [A.buf, B?.buf, C?.buf, Y.buf], this._grid1D(ceilDiv(total, 64)));
    return Y;
  }

  rope(X, Bsz, S, H, Dh, mode, p0 = 0, p1 = 0, theta = 10000.0, aux = null) {
    const total = Bsz * S * H * Dh;
    const Y = this.pool.alloc(total);
    this._dispatch('rope', [Bsz, S, H, Dh, mode, p0, p1, 0], [[7, theta]], [X.buf, aux?.buf, Y.buf], this._grid1D(ceilDiv(total, 64)));
    return Y;
  }

  spatial(op, total, A, B, p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0) {
    return this._spatialOutput(A, B, [total, op, p0, p1, p2, p3, p4, p5], false);
  }

  _spatialOutput(A, B, words, exact) {
    const total = words[0];
    const Y = this.pool.alloc(total, exact);
    this._dispatch('spatial', words, [], [A.buf, B?.buf, Y.buf], this._grid1D(ceilDiv(total, 64)));
    return Y;
  }

  // Eight layers at B32 retain 9 MiB instead of sixteen rounded 1 MiB buckets.
  splitCrossKV(kv, rows, width) {
    const slice = offset => this._spatialOutput(kv, null,
      [rows * width, 0, 2 * width, offset, width, 0, 0, 0], true);
    return [slice(0), slice(width)];
  }

  splitQKV(qkv, M, D, Dkv = D) {
    const st = D + 2 * Dkv;
    const q = this.spatial(0, M * D, qkv, null, st, 0, D);
    const k = this.spatial(0, M * Dkv, qkv, null, st, D, Dkv);
    const v = this.spatial(0, M * Dkv, qkv, null, st, D + Dkv, Dkv);
    return [q, k, v];
  }

  msDeform(Val, RefPts, Offs, Aw, LvlMeta, Bsz, Q, S, H, Dh, Lvl, P) {
    const total = Bsz * Q * H * Dh;
    const Y = this.pool.alloc(total);
    this._dispatch('msDeform', [Bsz, Q, S, H, Dh, Lvl, P, 0], [], [Val.buf, RefPts.buf, Offs.buf, Aw.buf, LvlMeta.buf, Y.buf], this._grid1D(ceilDiv(total, 64)));
    return Y;
  }

  istft(Spec, Win, Bsz, T, nFft, hop) {
    const audioLen = (T - 1) * hop;
    const total = Bsz * audioLen;
    const Y = this.pool.alloc(total);
    this._dispatch('istft', [Bsz, T, nFft, hop, audioLen, 0, 0, 0], [], [Spec.buf, Win.buf, Y.buf], this._grid1D(ceilDiv(total, 64)));
    return Y;
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    boltSchedules.delete(this);
    this.ready = false;
    this.discard();
    try {
      this._clearWeights();
    } finally {
      this.pool.destroy();
      this.dummyBuf.destroy();
      for (const chunk of this.uChunks) chunk.buf.destroy();
      this.uChunks.length = 0;
      this.pipes = {};
      this.#wavPipes = null;
      // The device belongs to the caller and can be shared with other sessions.
      this.ctx.teardown();
    }
  }
}

// Helper for T5 relative position bucket bias table (precomputed once per shape on GPU)
function t5BiasTable(tfw, key, Sq, Sk, bidir, nb, maxD, H) {
  const rb = tfw.f32(key, nb * H);
  const out = new Float32Array(H * Sq * Sk);
  for (let qi = 0; qi < Sq; qi++) {
    for (let ki = 0; ki < Sk; ki++) {
      let n = ki - qi, ret = 0, bNum = nb;
      if (bidir) { bNum >>= 1; if (n > 0) ret += bNum; n = Math.abs(n); }
      else { n = Math.max(-n, 0); }
      const me = bNum >> 1;
      const bkt = n < me ? ret + n : ret + Math.min(bNum - 1, me + Math.floor(Math.log(n / me) / Math.log(maxD / me) * (bNum - me)));
      for (let h = 0; h < H; h++) out[(h * Sq + qi) * Sk + ki] = rb[bkt * H + h];
    }
  }
  return out;
}

// =========================================================================
// All 15 Plan-90 WebGPU GPU-Resident Model Runners
// =========================================================================

// Final block of the two CLS heads only. QKV is still projected for every
// token. Select Q directly from [B,S,3D], retaining all S keys and values.
// Move the output gather to the residual, before its storage can be reused.
function splitClsBlock(g, x, qkv, B, S, D) {
  const cls = g.spatial(11, B * D, x, null, S, 0, D);
  const q = g.spatial(0, B * D, qkv, null, S * 3 * D, 0, D);
  const k = g.spatial(0, B * S * D, qkv, null, 3 * D, D, D);
  const v = g.spatial(0, B * S * D, qkv, null, 3 * D, 2 * D, D);
  return [cls, q, k, v];
}

async function runVitGpu(tfw, inputs, g) {
  const c = tfw.config;
  const D = c.hidden_dim, L = c.num_layers, H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim, eps = c.ln_eps ?? 1e-6;
  const B = inputs.B, Hp = inputs.H / c.patch_size, Wp = inputs.W / c.patch_size, Np = Hp * Wp;
  const nPref = (c.has_cls_token || 0) + (c.num_register_tokens || 0), S = nPref + Np, M = B * S;
  if (c.has_pos_embed && (inputs.H !== c.base_img_h || inputs.W !== c.base_img_w)) {
    throw new RangeError('ViT absolute positions require the checkpoint image dimensions');
  }
  // Assemble patches on host -> single upload, all transformer blocks + 2D RoPE + SwiGLU on GPU!
  const P = c.patch_size, Kpad = c.patch_k_pad;
  const clsOnly = g.vitClsOnly === true && tfw.arch === 'vit_cls' && tfw.manifest?.format === 'plan90_vit_fp32' &&
    Number.isSafeInteger(B) && B >= 1 && B <= 32 && inputs.H === 224 && inputs.W === 224 &&
    inputs.pixel_values?.length === B * 3 * 224 * 224 && P === 16 && c.patch_k_raw === 768 && Kpad === 768 &&
    S === 197 && D === 768 && H === 12 && Dh === 64 && L === 12 && Mlp === 3072 &&
    c.has_cls_token === 1 && c.num_register_tokens === 0 && c.has_pos_embed === 1 && c.has_rope_2d === 0 &&
    c.is_text === 0 && c.is_causal === 0 && c.has_pre_ln === 0 && c.has_post_ln === 1 &&
    c.has_layerscale === 0 && c.use_gated_mlp === 0 && c.act_type === 0 && c.has_patch_bias === 1 &&
    c.head_type === 5 && c.has_visual_proj === 1 && c.has_head_bias === 1 && c.proj_dim === 1000 && c.proj_dim_pad === 1000;
  function project(input, name, rows, k, n, act = 0) {
    const bias = g.wF32(tfw, `${name}.b`, n);
    const weight = `${name}.w`;
    if (clsOnly && rows === M) {
      const output = g.tryVitWide(tfw, weight, input, bias, rows, k, n, act);
      if (output) return output;
    }
    return g.linear(input, g.wF16(tfw, weight, n * k), bias, rows, k, n, { act });
  }
  const patches = new Float32Array(B * Np * Kpad);
  for (let b = 0; b < B; b++) for (let py = 0; py < Hp; py++) for (let px = 0; px < Wp; px++) {
    const dst = ((b * Hp + py) * Wp + px) * Kpad;
    let k = 0;
    for (let ch = 0; ch < 3; ch++) for (let ky = 0; ky < P; ky++) for (let kx = 0; kx < P; kx++) {
      patches[dst + k++] = inputs.pixel_values[((b * 3 + ch) * inputs.H + py * P + ky) * inputs.W + px * P + kx];
    }
  }
  g.begin(`vit:${B}:${S}:${D}:${Mlp}`);
  const gPatches = g.upload(patches);
  const gProj = g.linear(gPatches, g.wF16(tfw, 'patch.w', D * Kpad), c.has_patch_bias ? g.wF32(tfw, 'patch.b', D) : null, B * Np, Kpad, D);
  // Prepend CLS + registers on GPU via concat/upload prefix
  const prefArr = new Float32Array(B * nPref * D);
  const clsT = tfw.f32('cls_token', D), regT = c.num_register_tokens > 0 ? tfw.f32('reg_tokens', c.num_register_tokens * D) : null;
  for (let b = 0; b < B; b++) {
    prefArr.set(clsT, b * nPref * D);
    if (regT) prefArr.set(regT, (b * nPref + 1) * D);
  }
  const gPref = g.upload(prefArr);
  // Since B=1 for fixture (or general via spatial concat along S): concat [B, nPref*D] + [B, Np*D] -> [B, S*D]
  let x = g.spatial(4, M * D, gPref, gProj, nPref * D, Np * D);
  // Broadcast the [S, D] table over the batch.
  if (c.has_pos_embed) x = g.elem(9, M * D, x, g.wF32(tfw, 'pos_embed', S * D), null, B, S * D);
  for (let l = 0; l < L; l++) {
    g.pool.releaseAll(x);
    const p = `L${l}.`;
    const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, D), g.wF32(tfw, `${p}ln1.b`, D), M, D, false, eps);
    const qkv = project(xn, `${p}qkv`, M, D, 3 * D);
    g.pool.releaseAll(x, qkv);
    const lastCls = clsOnly && l === L - 1;
    const rows = lastCls ? B : M;
    let attn = clsOnly && !lastCls ? g.tryVitAttention(qkv, B, S, H, Dh) : null;
    if (!attn) {
      let q, k, v;
      if (lastCls) [x, q, k, v] = splitClsBlock(g, x, qkv, B, S, D);
      else [q, k, v] = g.splitQKV(qkv, M, D, D);
      if (c.has_rope_2d) {
        q = g.rope(q, B, S, H, Dh, 1, nPref, Wp, c.rope_theta ?? 100.0);
        k = g.rope(k, B, S, H, Dh, 1, nPref, Wp, c.rope_theta ?? 100.0);
      }
      g.pool.releaseAll(x, q, k, v);
      attn = g.attention(q, k, v, B, lastCls ? 1 : S, S, H, H, Dh, 1 / Math.sqrt(Dh));
    }
    g.pool.releaseAll(x, attn);
    const ao = project(attn, `${p}out`, rows, D, D);
    x = c.has_layerscale ? g.elem(2, rows * D, x, ao, g.wF32(tfw, `${p}ls1`, D), D) : g.elem(1, rows * D, x, ao, null);
    g.pool.releaseAll(x);
    const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), g.wF32(tfw, `${p}ln2.b`, D), rows, D, false, eps);
    let fm;
    if (c.use_gated_mlp) {
      const gu = g.linear(xn2, g.wF16(tfw, `${p}fc1.w`, 2 * Mlp * D), g.wF32(tfw, `${p}fc1.b`, 2 * Mlp), rows, D, 2 * Mlp);
      fm = g.elem(3, rows * Mlp, gu, null, null, Mlp);
    } else {
      fm = project(xn2, `${p}fc1`, rows, D, Mlp, 3);
    }
    const fo = project(fm, `${p}fc2`, rows, Mlp, D);
    x = c.has_layerscale ? g.elem(2, rows * D, x, fo, g.wF32(tfw, `${p}ls2`, D), D) : g.elem(1, rows * D, x, fo, null);
  }
  const seq = g.norm(x, g.wF32(tfw, 'post_ln.w', D), g.wF32(tfw, 'post_ln.b', D), clsOnly ? B : M, D, false, eps);
  const cls = clsOnly ? seq : g.spatial(11, B * D, seq, null, S, 0, D);
  if (c.head_type === 5) {
    const w = g.wF16(tfw, 'head.proj.w', c.proj_dim_pad * D);
    const b = c.has_head_bias ? g.wF32(tfw, 'head.proj.b', c.proj_dim) : null;
    return g.flushAndRead(g.linear(cls, w, b, B, D, c.proj_dim_pad, { outCols: c.proj_dim }));
  }
  return g.flushAndRead(cls);
}

function convWeights(tfw, name, outChannels, kernel, inChannels, out, base = 0) {
  const values = tfw.f16(name, outChannels * kernel * inChannels);
  for (let o = 0; o < outChannels; o++) {
    for (let k = 0; k < kernel; k++) {
      for (let c = 0; c < inChannels; c++) {
        out[base + (o * inChannels + c) * kernel + k] = values[(o * kernel + k) * inChannels + c];
      }
    }
  }
  return out;
}

function wavConvWeights(g, tfw, layer, co, k, ci) {
  if (layer === 0) return g.wF32(tfw, 'conv0.w', co * k);
  // wF16 uses a separate cache key from the transposed NCL representation.
  if (g._wavOrderActive) return g.wF16(tfw, `conv${layer}.w`, co * k * ci);
  return g._weight(tfw, `w2v_c${layer}`, () =>
    convWeights(tfw, `conv${layer}.w`, co, k, ci, new Float32Array(co * ci * k)));
}

function wavPositionWeights(g, tfw, D, kernel, groups) {
  return g._weight(tfw, 'w2v_pos', () => {
    const channels = D / groups;
    const out = new Float32Array(D * channels * kernel);
    for (let i = 0; i < groups; i++) {
      convWeights(tfw, `pos_conv.w.g${i}`, channels, kernel, channels, out, i * channels * channels * kernel);
    }
    return out;
  });
}

async function runWav2Vec2Gpu(tfw, inputs, g) {
  const c = tfw.config;
  const { returnFeatures = false } = inputs;
  if (typeof returnFeatures !== 'boolean') throw new TypeError('Wav2Vec2 returnFeatures must be boolean');
  if (returnFeatures && c.has_lm_head) throw new RangeError('Wav2Vec2 features require a model without a CTC head');
  if (!returnFeatures && !c.has_lm_head) throw new Error('WebGPU Wav2Vec2 without a CTC head requires returnFeatures');
  if (c.has_rel_pos || c.do_stable_layer_norm || c.feat_extract_norm !== 0) {
    throw new Error('WebGPU Wav2Vec2 requires a group-normalized, post-norm model without relative bias');
  }
  const { B, T: samples, audio, attention_mask, attentionMask, lengths } = inputs;
  if (attention_mask != null || attentionMask != null || lengths != null) {
    throw new RangeError('Wav2Vec2 requires unpadded waveforms of equal length');
  }
  if (!Number.isSafeInteger(B) || B <= 0 || !Number.isSafeInteger(samples) || samples <= 0 ||
      !(audio instanceof Float32Array) || audio.length !== B * samples || !audio.every(Number.isFinite)) {
    throw new RangeError('Wav2Vec2 requires finite Float32 audio with shape [B, T]');
  }
  // Check all full-batch allocations before encoding even the first layer.
  // A GPUBuffer and a storage binding can have different limits.
  let frames = samples, channels = 1, largest = audio.length;
  for (let i = 0; i < c.conv_dim.length; i++) {
    const kernel = c.conv_kernel[i], next = c.conv_dim[i];
    frames = Math.floor((frames - kernel) / c.conv_stride[i]) + 1;
    if (!Number.isSafeInteger(frames) || frames < 1) throw new RangeError('Wav2Vec2 audio too short for feature extractor');
    largest = Math.max(largest, B * frames * next, next * channels * kernel);
    channels = next;
  }
  const D = c.hidden_dim, pk = c.pos_conv_kernel, M = B * frames;
  largest = Math.max(largest, channels * D, D * (D / c.pos_conv_groups) * pk,
    B * (frames + (pk % 2 === 0 ? 1 : 0)) * D);
  if (!returnFeatures) largest = Math.max(largest, c.vocab_size_pad * D, M * c.vocab_size);
  if (c.num_layers) largest = Math.max(largest, Math.max(M, D) * Math.max(3 * D, c.mlp_dim));
  const { maxBufferSize = Infinity, maxStorageBufferBindingSize = Infinity } = g.device.limits;
  const bytes = Math.max(16, 4 * largest);
  if (!Number.isSafeInteger(bytes) || bytes > Math.min(maxBufferSize, maxStorageBufferBindingSize)) {
    throw new RangeError(`Wav2Vec2 B=${B} T=${samples} requires a ${bytes}-byte buffer ` +
      `(maxBufferSize=${maxBufferSize}, maxStorageBufferBindingSize=${maxStorageBufferBindingSize})`);
  }
  return checkedGpuWork(g, () => encodeWav2Vec2(tfw, g, audio, B, samples, returnFeatures));
}

// Conv0 and conv1 both use NCL. Only the original general-purpose norm
// needs the intermediate [B, T, C] layout.
function wavFeatureNorm(g, x, tfw, B, T, C) {
  const w = g.wF32(tfw, 'conv0.ln.w', C), b = g.wF32(tfw, 'conv0.ln.b', C);
  const direct = g.groupNormNcl?.(x, w, b, B, T, C, 1e-5, 3);
  if (direct) return direct;
  const xt = g.elem(11, B * T * C, x, null, null, C, T);
  g.pool.releaseAll(xt);
  const gn = g.groupNorm(xt, w, b, B, T, 1, C, C, 1e-5, 3);
  g.pool.releaseAll(gn);
  return g.elem(11, B * C * T, gn, null, null, T, C);
}

function encodeWav2Vec2(tfw, g, audio, B, samples, returnFeatures) {
  const c = tfw.config;
  // Keep the larger buffers across nearby shorter clips. Growing past the
  // current capacity or shrinking by half starts a new bounded pool.
  if (g.wavBatch !== B || samples > g.wavCapacity || samples * 2 <= g.wavCapacity) {
    g.wavBatch = B;
    g.wavCapacity = samples;
  }
  g.begin(`wav2vec2:${B}:${g.wavCapacity}`, { bestFit: true, wav: { config: c, B, samples } });
  let x = g.upload(audio), T = samples, ci = 1;
  const first = g.tryWavFeature?.(tfw, x, B, samples);
  if (first) {
    x = first.t; T = first.T; ci = c.conv_dim[0];
    g.pool.releaseAll(x);
  }
  for (let i = first ? 1 : 0; i < c.conv_dim.length; i++) {
    const co = c.conv_dim[i], k = c.conv_kernel[i], s = c.conv_stride[i];
    const wt = wavConvWeights(g, tfw, i, co, k, ci);
    const b = c.conv_bias ? g.wF32(tfw, `conv${i}.b`, co) : null;
    const r = g.conv1d(x, wt, b, B, ci, T, co, k, { stride: s, act: (c.feat_extract_norm === 0 && i === 0) ? 0 : 3 });
    x = r.t; T = r.T; ci = co;
    if (c.feat_extract_norm === 0 && i === 0) {
      // Only the most recent feature map is live between these dispatches.
      g.pool.releaseAll(x);
      x = wavFeatureNorm(g, x, tfw, B, T, co);
    }
    g.pool.releaseAll(x);
  }
  const M = B * T;
  const feat = g.elem(11, M * ci, x, null, null, ci, T);
  g.pool.releaseAll(feat);
  const fpn = g.norm(feat, g.wF32(tfw, 'fp.ln.w', ci), g.wF32(tfw, 'fp.ln.b', ci), M, ci, false, c.ln_eps);
  g.pool.releaseAll(fpn);
  const forward = () => projectWav2Vec2(tfw, g, fpn, B, T, ci, returnFeatures);
  return returnFeatures ? readWavOutputs(g, fpn, forward) : forward();
}

// Wav2Vec2Model returns the normalized convolution features before projection.
// Copy them now, since the transformer reuses their pooled storage. The hidden
// state readback submits the whole batch, including this copy.
async function readWavOutputs(g, fpn, forward) {
  const size = fpn.len * 4;
  const read = g.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    g.batch.copy(fpn.buf, 0, read, 0, size);
    const hidden = await forward();
    await read.mapAsync(GPUMapMode.READ);
    const features = new Float32Array(read.getMappedRange()).slice();
    read.unmap();
    return { last_hidden_state: hidden, extract_features: features };
  } finally {
    read.destroy();
  }
}

function projectWav2Vec2(tfw, g, fpn, B, T, ci, returnFeatures) {
  const c = tfw.config;
  const D = c.hidden_dim, M = B * T, H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim;
  let h = g.linear(fpn, g.wF16(tfw, 'fp.proj.w', D * ci), g.wF32(tfw, 'fp.proj.b', D), M, ci, D);

  const pk = c.pos_conv_kernel, pg = c.pos_conv_groups, pad = pk >> 1;
  const posWeights = wavPositionWeights(g, tfw, D, pk, pg);
  g.pool.releaseAll(h);
  const hNcl = g.elem(11, B * D * T, h, null, null, T, D);
  const posOut = g.conv1d(hNcl, posWeights, g.wF32(tfw, 'pos_conv.b', D), B, D, T, D, pk, { pad, groups: pg, act: 3 });
  g.pool.releaseAll(h, posOut.t);
  const posSlice = g.spatial(0, B * D * T, posOut.t, null, posOut.T, 0, T);
  g.pool.releaseAll(h, posSlice);
  const posBtc = g.elem(11, M * D, posSlice, null, null, D, T);
  g.pool.releaseAll(h, posBtc);
  h = g.elem(1, M * D, h, posBtc, null);
  g.pool.releaseAll(h);
  h = g.norm(h, g.wF32(tfw, 'enc.ln.w', D), g.wF32(tfw, 'enc.ln.b', D), M, D, false, c.ln_eps);

  function project(input, name, k, n, act = 0) {
    const weight = name + '.w', bias = g.wF32(tfw, name + '.b', n);
    return g.tryWavWide?.(tfw, weight, input, bias, M, k, n, act) ??
      g.linear(input, g.wF16(tfw, weight, k * n), bias, M, k, n, { act });
  }
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    g.pool.releaseAll(h);
    const qkv = project(h, p + 'qkv', D, 3 * D);
    let a = g.tryWavAttention?.(qkv, B, T, H, Dh);
    if (!a) {
      const [q, k, v] = g.splitQKV(qkv, M, D, D);
      g.pool.releaseAll(h, q, k, v);
      a = g.attention(q, k, v, B, T, T, H, H, Dh, 1 / Math.sqrt(Dh));
    }
    g.pool.releaseAll(h, a);
    const ao = project(a, p + 'out', D, D);
    h = g.norm(g.elem(1, M * D, h, ao, null), g.wF32(tfw, `${p}ln1.w`, D), g.wF32(tfw, `${p}ln1.b`, D), M, D, false, c.ln_eps);
    g.pool.releaseAll(h);
    const f1 = project(h, p + 'fc1', D, Mlp, 3);
    const f2 = project(f1, p + 'fc2', Mlp, D);
    g.pool.releaseAll(h, f2);
    h = g.norm(g.elem(1, M * D, h, f2, null), g.wF32(tfw, `${p}ln2.w`, D), g.wF32(tfw, `${p}ln2.b`, D), M, D, false, c.ln_eps);
  }
  g.pool.releaseAll(h);
  if (returnFeatures) return g.flushAndRead(h);
  const out = g.linear(h, g.wF16(tfw, 'lm_head.w', c.vocab_size_pad * D), g.wF32(tfw, 'lm_head.b', c.vocab_size), M, D, c.vocab_size_pad, { outCols: c.vocab_size });
  return g.flushAndRead(out);
}

import { checkTextInputs, checkT5Inputs, flanFP32 } from './text_inputs.mjs';

async function runTextEncGpu(tfw, inputs, g) {
  const c = tfw.config;
  const padding = checkTextInputs(tfw, inputs);
  if (c.pool_mode === 3) throw Error('Unsupported WebGPU text_enc token-classification head');
  const B = inputs.B, S = inputs.S, M = B * S, D = c.hidden_dim, E = c.has_emb_proj ? c.emb_dim : D;
  const H = c.num_heads, Dh = c.head_dim, Mlp = c.mlp_dim, eps = c.ln_eps;
  const wEmb = tfw.f16('word_emb', c.vocab_size * E), pEmb = tfw.f16('pos_emb', c.max_pos * E), tEmb = c.has_tt_emb ? tfw.f16('tt_emb', c.type_vocab_size * E) : null;
  const emb = new Float32Array(M * E);
  for (let b = 0; b < B; b++) for (let s = 0; s < S; s++) {
    const m = b * S + s, tid = inputs.input_ids[m], pid = s + (c.pos_offset || 0);
    for (let d = 0; d < E; d++) emb[m * E + d] = wEmb[tid * E + d] + pEmb[pid * E + d] + (tEmb ? tEmb[d] : 0);
  }
  g.begin();
  let x = g.upload(emb);
  const biasBatchStride = H * S * S;
  let bias = null;
  if (padding) {
    // The existing attention shader consumes bias[B,H,S,S]. Reuse it for all layers.
    storageBytes(g.device, B * biasBatchStride);
    const data = new Float32Array(B * biasBatchStride);
    for (let b = 0; b < B; b++) {
      const base = b * biasBatchStride;
      for (let s = 0; s < S; s++) data[base + s] = padding.mask[b * S + s] ? 0 : -1e30;
      for (let i = S; i < biasBatchStride; i += S) data.copyWithin(base + i, base, base + S);
    }
    bias = g.upload(data);
  }
  if (c.emb_norm) x = g.norm(x, g.wF32(tfw, 'emb_ln_w', E), g.wF32(tfw, 'emb_ln_b', E), M, E, false, eps);
  if (c.has_emb_proj) x = g.linear(x, g.wF16(tfw, 'emb_proj_w', D * E), g.wF32(tfw, 'emb_proj_b', D), M, E, D);
  const actCode = c.act_type === 3 ? 1 : c.act_type === 2 ? 2 : c.act_type === 1 ? 9 : 3;
  for (let l = 0; l < c.num_layers; l++) {
    const p = `l${l}.`;
    const qkv = g.linear(x, g.wF16(tfw, `${p}qkv_w`, 3 * D * D), g.wF32(tfw, `${p}qkv_b`, 3 * D), M, D, 3 * D);
    const [q, k, v] = g.splitQKV(qkv, M, D, D);
    const a = g.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh), { bias, biasBatchStride });
    const ao = g.linear(a, g.wF16(tfw, `${p}o_w`, D * D), g.wF32(tfw, `${p}o_b`, D), M, D, D);
    x = g.norm(g.elem(1, M * D, x, ao, null), g.wF32(tfw, `${p}ln1_w`, D), g.wF32(tfw, `${p}ln1_b`, D), M, D, false, eps);
    const f1 = g.linear(x, g.wF16(tfw, `${p}fc1_w`, Mlp * D), g.wF32(tfw, `${p}fc1_b`, Mlp), M, D, Mlp, { act: actCode });
    const f2 = g.linear(f1, g.wF16(tfw, `${p}fc2_w`, D * Mlp), g.wF32(tfw, `${p}fc2_b`, D), M, Mlp, D);
    x = g.norm(g.elem(1, M * D, x, f2, null), g.wF32(tfw, `${p}ln2_w`, D), g.wF32(tfw, `${p}ln2_b`, D), M, D, false, eps);
  }
  const NL = c.num_labels;
  if (NL === 0) {
    if (padding) {
      // spatial(1) divides by S, so pre-scale unmasked tokens by S / valid count.
      const scale = Float32Array.from(padding.mask, (v, i) => v * S / padding.counts[Math.floor(i / S)]);
      x = g.elem(10, M * D, x, g.upload(scale), null, D, 1);
    }
    let pooled = g.spatial(1, B * D, x, null, S, D);
    if (c.default_l2_norm) {
      // L2 normalization via RMSNorm with a constant gain of 1/sqrt(D).
      const gain = g.wCustom(tfw, 'text_l2', new Float32Array(D).fill(1 / Math.sqrt(D)));
      pooled = g.norm(pooled, gain, null, B, D, true, 1e-24 / D);
    }
    return g.flushAndRead(pooled);
  }
  const cls = g.spatial(11, B * D, x, null, S, 0, D);
  const hAct = c.head_mode === 4 ? (c.head_act_type === 3 ? 1 : 3) : 11;
  const h = g.linear(cls, g.wF32(tfw, 'cls_dense_w', D * D), g.wF32(tfw, 'cls_dense_b', D), B, D, D, { act: hAct });
  const out = g.linear(h, g.wF32(tfw, 'cls_out_w', NL * D), g.wF32(tfw, 'cls_out_b', NL), B, D, NL);
  return g.flushAndRead(out);
}

// Each finite FP32 term has magnitude below 2^128, so even 2^53
// terms cannot overflow a JS Number. A NaN or infinity makes the final
// sum non-finite, including opposite infinities. Visit all eight lanes
// and the tail without trusting a user-overridden iterator or callback.
function finiteFlanLogits(view, length) {
  let a = 0, b = 0, c = 0, d = 0, i = 0;
  for (; i + 7 < length; i += 8) {
    a += view[i] + view[i + 4];
    b += view[i + 1] + view[i + 5];
    c += view[i + 2] + view[i + 6];
    d += view[i + 3] + view[i + 7];
  }
  for (; i < length; ++i) a += view[i];
  return Number.isFinite(a + b + c + d);
}

// A causal decoder can only change a row from the first modified token
// onwards. Compare the selected embeddings too: direct callers can replace
// token data in place. Never use a caller's returned logits as the cache.
function changedFlanRows(prev, current) {
  if (!prev || !Object.is(prev.scale, current.scale) || !sameF32Bits(prev.bias, current.bias))
    return null;
  const { ids, embeddings } = current;
  const before = new Uint32Array(prev.embeddings.buffer);
  const now = new Uint32Array(embeddings.buffer);
  const selected = new Uint32Array(ids.length);
  let count = 0;
  for (let b = 0; b < ids.length; b += 16) {
    let row = b;
    for (; row < b + 16; row++) {
      if (ids[row] !== prev.ids[row]) break;
      const end = (row + 1) * 512;
      let j = row * 512;
      while (j < end && now[j] === before[j]) j++;
      if (j !== end) break;
    }
    // Strictly increasing indices. Lanes writing the same row would race.
    for (; row < b + 16; row++) selected[count++] = row;
  }
  // Re-evaluate the ordinary projection for identical inputs and dense
  // updates. Do not skip work when the mapping saves no whole tiles.
  return count && ceilDiv(count, 32) < ceilDiv(ids.length, 32) ? selected.subarray(0,count) : null;
}

async function runT5BartGpu(tfw, inputs, g) {
  const c = tfw.config;
  checkT5Inputs(c, inputs);
  const full = flanFP32(tfw);
  if (!inputs.dec_ids || !c.is_rms || !c.is_pre_ln || !c.has_rel_pos || c.per_layer_rel_bias ||
      c.has_bias || c.has_pos_emb || c.has_emb_ln || c.emb_scale !== 1 || c.has_lm_bias ||
      !c.has_enc_final_ln || !c.has_dec_final_ln || !c.has_lm_head || c.act_type !== 3) {
    throw Error('Unsupported WebGPU t5bart graph, expected T5 with shared relative biases and GeGLU');
  }
  const matrix = (full ? g.wF32 : g.wF16).bind(g, tfw);
  const B = inputs.B, S = inputs.S, Sd = inputs.Sd, M = B * S, Md = B * Sd;
  const D = c.d_model, H = c.num_heads, Dh = c.head_dim, qkvD = H * Dh, Mlp = c.mlp_dim, eps = c.ln_eps;
  const shape = `t5:${B}:${S}:${Sd}:${D}:${Mlp}`;
  // Only enable this for the dynamic FLAN greedy graph. The SDK pins the
  // immutable pack by digest and snapshots token tensors before queuing.
  const reuse = g.flanEncoderReuse === true && tfw.arch === 't5' &&
    (full || (tfw.manifest?.version === 1 && tfw.manifest.total_bytes === 153968640)) &&
    S === 12 && Sd === 16 && B <= 32 && D === 512 && H === 6 && Dh === 64 &&
    Mlp === 1024 && c.enc_layers === 8 && c.dec_layers === 8 && c.vocab_size === 32128;
  // Six 64-wide heads give QKV a 1152-column row and cross KV a 768-column
  // row. The output stays contiguous. Encoder and decoder keep distinct bias tables.
  const packed = full && Sd === 6 && S === 12 && B <= 32 && D === 512 && H === 6 && Dh === 64 &&
    Mlp === 1024 && c.enc_layers === 8 && c.dec_layers === 8 && c.vocab_size === 32128 &&
    c.vocab_size_pad === 32128 && c.attn_scale === 1 && g.flanSixAttentionReady === true;
  const selfAttention = (qkv, seq, bias, causal) => {
    const [q, k, v] = packed ? [qkv, qkv, qkv] : g.splitQKV(qkv, B * seq, qkvD, qkvD);
    const options = { bias, causal };
    if (packed) options[flanSixLayout] = 'flanSixQkv';
    return g.attention(q, k, v, B, seq, seq, H, H, Dh, c.attn_scale, options);
  };
  const ids = reuse ? new Int32Array(inputs.enc_ids) : inputs.enc_ids;
  const prev = reuse && flanEncoders.get(g);
  // Matrix and norm weights in _weight are immutable for the life of a
  // TFW object. Host gathers, relative biases, and scalar uniforms are
  // evaluated afresh and can change between calls on that same object.
  const tokW = (full ? tfw.f32('enc.tok_emb', c.vocab_size * D) : tfw.f16('enc.tok_emb', c.vocab_size * D));
  const eArr = new Float32Array(M * D), dArr = new Float32Array(Md * D);
  for (let m = 0; m < M; m++) eArr.set(tokW.subarray(ids[m] * D, (ids[m] + 1) * D), m * D);
  for (let m = 0; m < Md; m++) dArr.set(tokW.subarray(inputs.dec_ids[m] * D, (inputs.dec_ids[m] + 1) * D), m * D);
  const encTable = t5BiasTable(tfw, 'enc.L0.rel_bias', S, S, true, c.num_buckets, c.max_distance, H);
  // A fresh start always pays for the encoder, even on a repeated prompt.
  const hit = prev?.ready && prev.tfw === tfw && prev.full === full && prev.device === g.device &&
    g.scratchShape === shape && prev.shape === shape && inputs.dec_ids.some(id => id !== 0) &&
    Object.is(prev.eps, eps) && Object.is(prev.scale, c.attn_scale) &&
    prev.buckets === c.num_buckets && prev.distance === c.max_distance &&
    ids.every((id, i) => id === prev.ids[i]) && sameF32Bits(prev.eArr, eArr) &&
    sameF32Bits(prev.encTable, encTable) && g.pool.active.some(t => t.buf === prev.tensor.buf);
  // Keep one table per side even when the direct caller varies S or Sd.
  // Both tables remain live inputs when encoder reuse is disabled.
  const encBias = hit ? null : g.wCustom(tfw, 't5:enc-bias', encTable, true);
  const decTable = t5BiasTable(tfw, 'dec.L0.rel_bias', Sd, Sd, false, c.num_buckets, c.max_distance, H);
  const decBias = g.wCustom(tfw, 't5:dec-bias', decTable, true);

  // Cross K/V depend only on this encoder and the immutable projection
  // weights. Self attention, cross Q and the logits still run at every step.
  const cacheCross = reuse && full && g.flanCrossKvReuse === true;
  const crossHit = cacheCross && hit && prev.cross?.length === 2 * c.dec_layers &&
    prev.cross.every(t => g.pool.active.some(entry => entry.buf === t.buf));
  const cross = crossHit ? prev.cross : [];
  const prefix = cacheCross && g.flanPrefixReuse === true && g.canIndexFlan && B >= 8 &&
      c.vocab_size_pad === 32128
    ? { ids: Int32Array.from(inputs.dec_ids), embeddings: dArr, bias: decTable, scale: c.lm_head_scale }
    : null;
  const changed = prefix && crossHit && prev.prefix &&
    g.pool.active.some(t => t.buf === prev.prefix.logits.buf)
    ? changedFlanRows(prev.prefix, prefix) : null;
  const keepLogits = changed ? prev.prefix.logits : null;
  g.begin(shape, { keepEncoder: hit ? prev.tensor : null, keepCross: cross, keepLogits });
  // Complete every host upload before recycling any dispatch output.
  const rowMap = changed ? g.upload(changed) : null;
  let x = hit ? prev.tensor : g.upload(eArr);
  let y = g.upload(dArr);
  const zeros = c.lm_head_scale !== 1 ? g.upload(new Float32Array(Md * D)) : null;
  const retain = (...live) => g.pool.releaseAll(x, y, zeros, rowMap, keepLogits, ...cross, ...live);
  if (!hit) {
    for (let l = 0; l < c.enc_layers; l++) {
      const p = `enc.L${l}.`;
      const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, D), null, M, D, true, eps);
      const qkv = g.linear(xn, matrix(`${p}qkv.w`, 3 * qkvD * D), null, M, D, 3 * qkvD);
      retain(qkv);
      const a = selfAttention(qkv, S, encBias, false);
      x = g.elem(1, M * D, x, g.linear(a, matrix(`${p}out.w`, D * qkvD), null, M, qkvD, D), null);
      retain();
      const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), null, M, D, true, eps);
      const ff1 = g.linear(xn2, matrix(`${p}fc1.w`, 2 * Mlp * D), null, M, D, 2 * Mlp);
      const ff = g.elem(4, M * Mlp, ff1, null, null, Mlp);
      x = g.elem(1, M * D, x, g.linear(ff, matrix(`${p}fc2.w`, D * Mlp), null, M, Mlp, D), null);
      retain();
    }
    x = g.norm(x, g.wF32(tfw, 'enc.final_ln.w', D), null, M, D, true, eps);
  }

  retain();
  for (let l = 0; l < c.dec_layers; l++) {
    const p = `dec.L${l}.`;
    const y1 = g.norm(y, g.wF32(tfw, `${p}ln1.w`, D), null, Md, D, true, eps);
    const sqkv = g.linear(y1, matrix(`${p}self_qkv.w`, 3 * qkvD * D), null, Md, D, 3 * qkvD);
    retain(sqkv);
    const sa = selfAttention(sqkv, Sd, decBias, true);
    y = g.elem(1, Md * D, y, g.linear(sa, matrix(`${p}self_out.w`, D * qkvD), null, Md, qkvD, D), null);

    retain();
    const y2 = g.norm(y, g.wF32(tfw, `${p}ln2.w`, D), null, Md, D, true, eps);
    const cq = g.linear(y2, matrix(`${p}cross_q.w`, qkvD * D), null, Md, D, qkvD);
    let ck, cv;
    if (crossHit) {
      ck = cross[2 * l];
      cv = cross[2 * l + 1];
    } else {
      const ckv = g.linear(x, matrix(`${p}cross_kv.w`, 2 * qkvD * D), null, M, D, 2 * qkvD);
      if (packed) {
        ck = cv = ckv;
      } else if (cacheCross) {
        [ck, cv] = g.splitCrossKV(ckv, M, qkvD);
        cross.push(ck, cv);
      } else {
        ck = g.spatial(0, M * qkvD, ckv, null, 2 * qkvD, 0, qkvD);
        cv = g.spatial(0, M * qkvD, ckv, null, 2 * qkvD, qkvD, qkvD);
      }
    }
    const xa = g.attention(cq, ck, cv, B, Sd, S, H, H, Dh, c.attn_scale,
      packed ? { [flanSixLayout]: 'flanSixKv' } : undefined);
    y = g.elem(1, Md * D, y, g.linear(xa, matrix(`${p}cross_out.w`, D * qkvD), null, Md, qkvD, D), null);

    retain();
    const y3 = g.norm(y, g.wF32(tfw, `${p}ln3.w`, D), null, Md, D, true, eps);
    const ff = g.elem(4, Md * Mlp, g.linear(y3, matrix(`${p}fc1.w`, 2 * Mlp * D), null, Md, D, 2 * Mlp), null, null, Mlp);
    y = g.elem(1, Md * D, y, g.linear(ff, matrix(`${p}fc2.w`, D * Mlp), null, Md, Mlp, D), null);
    retain();
  }
  y = g.norm(y, g.wF32(tfw, 'dec.final_ln.w', D), null, Md, D, true, eps);
  if (zeros) y = g.elem(1, Md * D, zeros, y, null, 0, 0, 0, 0, 0, c.lm_head_scale);
  const head = matrix('lm_head.w', c.vocab_size_pad * D);
  const out = rowMap ? g.projectFlanRows(y, head, rowMap, keepLogits)
    : g.linear(y, head, null, Md, D, c.vocab_size_pad, { outCols: c.vocab_size });
  if (prefix) prefix.logits = out;
  if (!reuse) return g.flushAndRead(out);
  // Invalidate before any new forward, discard or pipeline change. A late
  // readback must never restore a tensor that its pool has since recycled.
  const next = { ids, tfw, full, shape, device: g.device, tensor: x, ready: false, eArr, encTable, cross, prefix,
    eps, scale: c.attn_scale, buckets: c.num_buckets, distance: c.max_distance };
  flanEncoders.set(g, next);
  const logits = await g.flushAndRead(out);
  if (logits.length === Md * c.vocab_size && finiteFlanLogits(logits, Md * c.vocab_size)) {
    next.ready = true;
  }
  return logits;
}

async function runAsrExtGpu(tfw, inputs, g) {
  if (tfw.config.mode === 2 || tfw.arch === 'asr_ext_hf_whisper') return runWhisperGpu(tfw, inputs, g, checkedGpuWork);
  return checkedGpuWork(g, () => runConformerGpu(tfw, inputs, g));
}

function runConformerGpu(tfw, inputs, g) {
  const c = tfw.config;
  if (c.mode !== 0) throw new Error('Unsupported WebGPU ASR mode');
  const B = inputs.B, D = c.enc_d, H = c.enc_heads, Dh = c.enc_head_dim, Mlp = c.enc_mlp_dim, eps = c.ln_eps;
  g.begin();
  const s1 = g.conv1d(g.upload(inputs.mel), g.wF32(tfw, 'stem1.w', D * c.n_mels * 3), g.wF32(tfw, 'stem1.b', D), B, c.n_mels, inputs.T, D, 3, { pad: 1, act: 2 });
  const s2 = g.conv1d(s1.t, g.wF32(tfw, 'stem2.w', D * D * 3), g.wF32(tfw, 'stem2.b', D), B, D, s1.T, D, 3, { stride: 2, pad: 1, act: 2 });
  const T = s2.T, M = B * T;
  let x = g.elem(11, M * D, s2.t, null, null, D, T);
  for (let l = 0; l < c.enc_layers; l++) {
    const p = `enc.L${l}.`;
    const f1n = g.norm(x, g.wF32(tfw, `${p}ff1_ln.w`, D), g.wF32(tfw, `${p}ff1_ln.b`, D), M, D, false, eps);
    const f1 = g.linear(f1n, g.wF16(tfw, `${p}ff1.w1`, Mlp * D), g.wF32(tfw, `${p}ff1.b1`, Mlp), M, D, Mlp, { act: 2 });
    x = g.elem(1, M * D, x, g.linear(f1, g.wF16(tfw, `${p}ff1.w2`, D * Mlp), g.wF32(tfw, `${p}ff1.b2`, D), M, Mlp, D), null, 0, 0, 0, 0, 0, 0.5);

    const an = g.norm(x, g.wF32(tfw, `${p}attn_ln.w`, D), g.wF32(tfw, `${p}attn_ln.b`, D), M, D, false, eps);
    const qkv = g.linear(an, g.wF16(tfw, `${p}qkv.w`, 3 * D * D), g.wF32(tfw, `${p}qkv.b`, 3 * D), M, D, 3 * D);
    const [q, k, v] = g.splitQKV(qkv, M, D, D);
    const a = g.attention(q, k, v, B, T, T, H, H, Dh, 1 / Math.sqrt(Dh));
    x = g.elem(1, M * D, x, g.linear(a, g.wF16(tfw, `${p}out.w`, D * D), g.wF32(tfw, `${p}out.b`, D), M, D, D), null);

    const cn = g.norm(x, g.wF32(tfw, `${p}conv_ln.w`, D), g.wF32(tfw, `${p}conv_ln.b`, D), M, D, false, eps);
    const pw1 = g.linear(cn, g.wF16(tfw, `${p}pw1.w`, 2 * D * D), g.wF32(tfw, `${p}pw1.b`, 2 * D), M, D, 2 * D);
    const glu = g.elem(6, M * D, pw1, null, null, D);
    const gluNcl = g.elem(11, B * D * T, glu, null, null, T, D);
    const dw = g.conv1d(gluNcl, g.wF32(tfw, `${p}dw.w`, D * c.conv_kernel), g.wF32(tfw, `${p}dw.b`, D), B, D, T, D, c.conv_kernel, { pad: c.conv_kernel >> 1, groups: D, act: 2 });
    const dwBtc = g.elem(11, M * D, dw.t, null, null, D, T);
    x = g.elem(1, M * D, x, g.linear(dwBtc, g.wF16(tfw, `${p}pw2.w`, D * D), g.wF32(tfw, `${p}pw2.b`, D), M, D, D), null);

    const f2n = g.norm(x, g.wF32(tfw, `${p}ff2_ln.w`, D), g.wF32(tfw, `${p}ff2_ln.b`, D), M, D, false, eps);
    const f2 = g.linear(f2n, g.wF16(tfw, `${p}ff2.w1`, Mlp * D), g.wF32(tfw, `${p}ff2.b1`, Mlp), M, D, Mlp, { act: 2 });
    x = g.elem(1, M * D, x, g.linear(f2, g.wF16(tfw, `${p}ff2.w2`, D * Mlp), g.wF32(tfw, `${p}ff2.b2`, D), M, Mlp, D), null, 0, 0, 0, 0, 0, 0.5);
    x = g.norm(x, g.wF32(tfw, `${p}final_ln.w`, D), g.wF32(tfw, `${p}final_ln.b`, D), M, D, false, eps);
  }
  const out = g.linear(x, g.wF16(tfw, 'ctc.w', c.vocab_size_pad * D), g.wF32(tfw, 'ctc.b', c.vocab_size), M, D, c.vocab_size_pad, { outCols: c.vocab_size });
  return g.flushAndRead(out);
}

async function runPatchTstGpu(tfw, inputs, g) {
  const c = tfw.config;
  const { B, S, patches, cls, restore } = preparePatchTst(tfw, inputs);
  const M = B * S, D = c.d_model, H = c.num_heads, Dh = c.head_dim;
  const clsOnly = g.patchClsOnly === true && tfw.manifest?.format === 'plan90_patchtst_fp32' &&
    inputs.B <= 64 && c.mode === 3 && c.num_input_channels === 7 && c.context_length === 512 &&
    c.in_dim === 12 && c.patch_stride === 12 && S === 43 && D === 128 && H === 16 && c.num_kv_heads === H &&
    Dh === 8 && c.num_layers === 3 && c.mlp_dim === 512 && c.is_causal === 0 && c.has_rope === 0 &&
    c.is_gated === 0 && c.has_bias === 1 && c.act_type === 1 && c.out_dim === 96 && c.out_dim_pad === 96;
  const linear = (input, name, rows, k, n, opts) => g.linear(input,
    g.wF16(tfw, name + '.w', n * k), g.wF32(tfw, name + '.b', opts?.outCols ?? n), rows, k, n, opts);
  g.begin(`patchtst:${B}:${S}:${D}:${c.mlp_dim}`, { bestFit: true });
  const projected = linear(g.upload(patches), 'in.o', B * (S - 1), c.in_dim, D);
  let x = g.spatial(4, M * D, g.upload(cls), projected, D, (S - 1) * D);
  x = g.elem(9, M * D, x, g.wF32(tfw, 'pos_embed', S * D), null, B, S * D);
  // Both queue uploads precede any reuse. Preserve the residual across attention and FFN.
  g.pool.releaseAll(x);
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    // Both evaluation BatchNorms are folded into QKV and FC1 in the offline packer.
    const lastCls = clsOnly && l === c.num_layers - 1;
    const rows = lastCls ? B : M;
    const qkv = linear(x, p + 'qkv', M, D, 3 * D);
    let q, k, v;
    if (lastCls) [x, q, k, v] = splitClsBlock(g, x, qkv, B, S, D);
    else [q, k, v] = g.splitQKV(qkv, M, D, D);
    g.pool.releaseAll(x, q, k, v);
    const attn = g.attention(q, k, v, B, lastCls ? 1 : S, S, H, H, Dh, 1 / Math.sqrt(Dh));
    g.pool.releaseAll(x, attn);
    x = g.elem(1, rows * D, x, linear(attn, p + 'out', rows, D, D), null);
    g.pool.releaseAll(x);
    const ff = linear(x, p + 'fc1', rows, D, c.mlp_dim, { act: 3 });
    x = g.elem(1, rows * D, x, linear(ff, p + 'fc2', rows, c.mlp_dim, D), null);
    g.pool.releaseAll(x);
  }
  const pooled = clsOnly ? x : g.spatial(11, B * D, x, null, S, 0, D);
  const y = linear(pooled, 'out.o', B, D, c.out_dim_pad, { outCols: c.out_dim });
  return restore(await g.flushAndRead(y));
}

// Compile the optional pair once per direct activation, only at B32.
// Each family has a separate validation scope. Refusing the new encoder
// must not discard the established decoder or any other direct pipeline.
async function prepareBoltPipelines(ops, specs) {
  const entries = Object.entries(specs);
  ops.device.pushErrorScope('validation');
  const pending = entries.map(async ([, spec]) => ops.ctx.pipelines.get(spec));
  // Pop immediately, even when the device throws synchronously. All
  // outstanding compiles still have their rejection handlers installed.
  const pop = async () => ops.device.popErrorScope();
  const [validation, ...pipes] = await Promise.allSettled([pop(), ...pending]);
  if (validation.status === 'rejected') throw validation.reason;
  if (validation.value || pipes.some((p, i) => p.status === 'rejected' ||
      (p.value?.label ?? p.value?.name) !== entries[i][1].name)) return null;
  return Object.fromEntries(entries.map(([key], i) => [key, pipes[i].value]));
}

async function prepareBoltSchedule(ops) {
  const info = ops.device.adapterInfo;
  const apple = info?.vendor === 'apple' && info.architecture === 'metal-3' &&
    info.isFallbackAdapter === false && ops.device.limits.maxComputeWorkgroupSizeX >= 256;
  return Promise.all([
    prepareBoltPipelines(ops, p90BoltDecodeSpecs()),
    apple ? prepareBoltPipelines(ops, p90BoltEncoderSpecs()) : null,
  ]);
}

// Only a cold, ordinary B32 feed waits for compilation. Capture its live
// subarray first. Leave accessors and malformed feeds to the original engine
// so it still reads them once under its error scopes and rejects asynchronously.
function coldBoltInput(tfw, inputs) {
  function data(object, key) {
    const d = Object.getOwnPropertyDescriptor(object, key);
    return d && Object.hasOwn(d, 'value') ? d.value : undefined;
  }
  try {
    if (data(tfw, 'arch') !== 'chronos_bolt' || data(inputs, 'B') !== 32) return null;
    const context = data(inputs, 'context');
    if (!ArrayBuffer.isView(context) || Object.getPrototypeOf(context) !== Float32Array.prototype ||
        Object.hasOwn(context, 'length') || context.length !== 32 * 96 || Reflect.ownKeys(inputs).length !== 2)
      return null;
    return { B: 32, context: new Float32Array(context) };
  } catch {
    // Exotic descriptors can throw before the regular engine even starts.
    return null;
  }
}

const checkedTsFm = checkedEngine(runTsFmGpu);
function checkedTsFmGpu(tfw, inputs, ops) {
  const state = boltSchedules.get(ops);
  const snapshot = state && !state.done && coldBoltInput(tfw, inputs);
  if (!snapshot) return checkedTsFm(tfw, inputs, ops);
  const pending = state.pending ??= prepareBoltSchedule(ops);
  return pending.then(([pair, encoder]) => {
    ops._assertLive();
    if (state !== boltSchedules.get(ops) || !ops.chronosBoltDirectReady)
      throw new Error('Chronos Bolt direct activation changed during decoder setup');
    if (pair) Object.assign(ops.pipes, pair);
    if (pair && encoder) {
      state.encoder = encoder;
      Object.assign(ops.pipes, encoder);
    }
    state.done = true;
    // Admission already inspected the model. Do not read its route again
    // across the asynchronous compilation boundary.
    return checkedGpuWork(ops, () => runBoltGpu(tfw, snapshot, ops, state.encoder ? boltEncoder32 : null));
  }, error => {
    if (state.pending === pending) state.pending = undefined;
    throw error;
  });
}

async function runTsFmGpu(tfw, inputs, g) {
  if (tfw.arch === 'chronos_bolt') {
    return runBoltGpu(tfw, inputs, g, boltSchedules.get(g)?.encoder ? boltEncoder32 : null);
  }
  if (tfw.arch === 'ts_fm_patchtst_cls') return runPatchTstGpu(tfw, inputs, g);
  const c = tfw.config;
  const B = inputs.B, S = inputs.S, M = B * S, D = c.d_model, H = c.num_heads, Hkv = c.num_kv_heads, Dh = c.head_dim, qD = H * Dh, kvD = Hkv * Dh, Mlp = c.mlp_dim, eps = c.ln_eps;
  g.begin();
  const xIn = g.upload(inputs.x);
  const ih = g.linear(xIn, g.wF16(tfw, 'in.h.w', c.in_hidden_dim * c.in_dim), g.wF32(tfw, 'in.h.b', c.in_hidden_dim), M, c.in_dim, c.in_hidden_dim, { act: 2 });
  const io = g.linear(ih, g.wF16(tfw, 'in.o.w', D * c.in_hidden_dim), g.wF32(tfw, 'in.o.b', D), M, c.in_hidden_dim, D);
  const ir = g.linear(xIn, g.wF16(tfw, 'in.r.w', D * c.in_dim), null, M, c.in_dim, D);
  let x = g.elem(1, M * D, io, ir, null);
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, D), null, M, D, true, eps);
    const qkv = g.linear(xn, g.wF16(tfw, `${p}qkv.w`, (qD + 2 * kvD) * D), null, M, D, qD + 2 * kvD);
    let [q, k, v] = g.splitQKV(qkv, M, qD, kvD);
    if (c.has_qk_norm) {
      q = g.norm(q, g.wF32(tfw, `${p}q_nw`, Dh), null, M * H, Dh, true, eps);
      k = g.norm(k, g.wF32(tfw, `${p}k_nw`, Dh), null, M * Hkv, Dh, true, eps);
    }
    if (c.has_rope) {
      q = g.rope(q, B, S, H, Dh, 0, 0, 0, c.rope_theta);
      k = g.rope(k, B, S, Hkv, Dh, 0, 0, 0, c.rope_theta);
    }
    const a = g.attention(q, k, v, B, S, S, H, Hkv, Dh, 1 / Math.sqrt(Dh), { causal: !!c.is_causal });
    x = g.elem(1, M * D, x, g.linear(a, g.wF16(tfw, `${p}out.w`, D * qD), null, M, qD, D), null);
    const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), null, M, D, true, eps);
    const gu = g.linear(xn2, g.wF16(tfw, `${p}fc1.w`, 2 * Mlp * D), null, M, D, 2 * Mlp);
    const ff = g.elem(3, M * Mlp, gu, null, null, Mlp);
    x = g.elem(1, M * D, x, g.linear(ff, g.wF16(tfw, `${p}fc2.w`, D * Mlp), null, M, Mlp, D), null);
  }
  x = g.norm(x, g.wF32(tfw, 'final_ln.w', D), null, M, D, true, eps);
  const oh = g.linear(x, g.wF16(tfw, 'out.h.w', c.out_hidden_dim * D), g.wF32(tfw, 'out.h.b', c.out_hidden_dim), M, D, c.out_hidden_dim, { act: 2 });
  const oo = g.linear(oh, g.wF16(tfw, 'out.o.w', c.out_dim_pad * c.out_hidden_dim), g.wF32(tfw, 'out.o.b', c.out_dim_pad), M, c.out_hidden_dim, c.out_dim_pad, { outCols: c.out_dim });
  const or = g.linear(x, g.wF16(tfw, 'out.r.w', c.out_dim_pad * D), null, M, D, c.out_dim_pad, { outCols: c.out_dim });
  return g.flushAndRead(g.elem(1, M * c.out_dim, oo, or, null));
}

// Fold the projection + shortcut + activation into a single dispatch only
// when no subsequent consumer needs the unmodified projection.
function canFuseCnnAdd({ ops, out_slot }, i) {
  const conv = ops[i], add = ops[i + 1];
  if (conv.act || conv.in1 >= 0 || add?.type !== 10 || add.in0 !== conv.out || add.in1 === conv.out) return false;
  if (add.out === conv.out) return true;
  for (let j = i + 2; j < ops.length; j++) {
    if (ops[j].in0 === conv.out || ops[j].in1 === conv.out) return false;
    if (ops[j].out === conv.out) return true;
  }
  return out_slot !== conv.out;
}

// The shared graph validator also admits operators implemented only in WASM.
const cnnGpuTypes = new Set([0, 1, 2, 3, 4, 9, 10]);

function prepareCnnGpu(tfw, inputs, g) {
  const c = snapshotCnnConfig(tfw);
  for (const op of c.ops) {
    if (!cnnGpuTypes.has(op.type)) throw new RangeError(`Unsupported WebGPU CNN operator ${op.type}`);
  }
  return prepareCnn(tfw, inputs, g, c);
}

async function checkedCnnGpu(tfw, inputs, g) {
  // Read user configuration before taking ownership. The public call may
  // have awaited init since preflight. Direct registry calls skip init.
  const plan = prepareCnnGpu(tfw, inputs, g);
  return checkedGpuWork(g, () => runCnnGpu(tfw, g, plan));
}

async function runCnnGpu(tfw, g, { c, matrix, B, H, W, x }) {
  g.begin(`cnn:${B}:${H}:${W}`, { bestFit: true });
  const slots = new Array(c.num_slots);
  slots[0] = { t: g.upload(x), H, W, C: c.in_c };
  for (let i = 0; i < c.ops.length; i++) {
    const op = c.ops[i];
    const s0 = slots[op.in0];
    if (op.type === 0) {
      const wt = matrix(op.w0, op.c_out_pad * op.kh * op.kw * op.c_in);
      const b = g.wF32(tfw, op.b0, op.c_out);
      const tail = canFuseCnnAdd(c, i) ? c.ops[++i] : op;
      slots[tail.out] = g.conv2d(s0.t, wt, b, B, s0.H, s0.W, op.c_in, op.c_out, op.kh, op.kw, {
        sh: op.sh, sw: op.sw, ph: op.ph, pw: op.pw, dh: op.dh ?? 1, dw: op.dw ?? 1,
        bnScale: op.bn_scale ? g.wF32(tfw, op.bn_scale, op.c_out) : null,
        gamma: op.gamma ? g.wF32(tfw, op.gamma, op.c_out) : null,
        act: tail.act ?? 0, res: tail.in1 >= 0 ? slots[tail.in1].t : null,
      });
    } else if (op.type === 1) {
      slots[op.out] = g.conv2d(s0.t, g.wF32(tfw, op.w0, op.c_in * op.kh * op.kw), g.wF32(tfw, op.b0, op.c_in), B, s0.H, s0.W, op.c_in, op.c_in, op.kh, op.kw, {
        sh: op.sh, sw: op.sw, ph: op.ph, pw: op.pw, act: op.act || 0, isDw: true,
      });
    } else if (op.type === 2) {
      const { kh, kw, sh, sw, ph, pw, mode } = op;
      const H = Math.floor((s0.H + 2 * ph - kh) / sh) + 1;
      const W = Math.floor((s0.W + 2 * pw - kw) / sw) + 1;
      const total = B * H * W * s0.C;
      const t = g.pool.alloc(total);
      g._dispatch('cnnPool', [total, s0.H, s0.W, s0.C, H, W, kh, kw, sh, sw, ph, pw, mode], [],
        [s0.t.buf, t.buf], g._grid1D(ceilDiv(total, 64)));
      slots[op.out] = { t, H, W, C: s0.C };
    } else if (op.type === 3) {
      slots[op.out] = { t: g.spatial(1, B * s0.C, s0.t, null, s0.H * s0.W, s0.C), H: 1, W: 1, C: s0.C };
    } else if (op.type === 4) {
      const sp = s0.H * s0.W, C = s0.C, Cm = op.c_mid;
      const gap = g.spatial(1, B * C, s0.t, null, sp, C);
      const h1 = g.linear(gap, matrix(op.w0, Cm * C), g.wF32(tfw, op.b0, Cm), B, C, Cm, { act: op.act });
      const gate = g.linear(h1, matrix(op.w1, C * Cm), g.wF32(tfw, op.b1, C), B, Cm, C, { act: op.act2 });
      slots[op.out] = { t: g.elem(10, B * sp * C, s0.t, gate, null, sp, C), H: s0.H, W: s0.W, C };
    } else if (op.type === 9) {
      const M = B * s0.H * s0.W;
      slots[op.out] = { t: g.linear(s0.t, matrix(op.w0, op.c_out_pad * s0.C), g.wF32(tfw, op.b0, op.c_out), M, s0.C, op.c_out_pad, { outCols: op.c_out, act: op.act || 0 }), H: s0.H, W: s0.W, C: op.c_out };
    } else if (op.type === 10) {
      const total = B * s0.H * s0.W * s0.C;
      const sum = g.elem(1, total, s0.t, slots[op.in1].t, null);
      const t = op.act ? g.elem(0, total, sum, null, null, op.act) : sum;
      slots[op.out] = { t, H: s0.H, W: s0.W, C: s0.C };
    } else {
      throw new Error(`Unsupported WebGPU CNN operator ${op.type}`);
    }
    // The slot table includes every still-live shortcut. Fused adds can
    // leave the projection's previous slot untouched, so keep that too.
    g.pool.releaseAll?.(...slots.map(s => s?.t));
  }
  return g.flushAndRead(slots[c.out_slot].t);
}

function sdResGpu(tfw, g, pfx, x, B, H, W, Ci, Co, groups, temb, td) {
  let h = g.groupNorm(x, g.wF32(tfw, `${pfx}gn1.w`, Ci), g.wF32(tfw, `${pfx}gn1.b`, Ci), B, H, W, Ci, groups, 1e-5, 2);
  h = g.conv2d(h, g.wF16(tfw, `${pfx}c1.w`, Co * 9 * Ci), g.wF32(tfw, `${pfx}c1.b`, Co), B, H, W, Ci, Co, 3, 3, { ph: 1, pw: 1 }).t;
  const ts = g.elem(0, B * td, temb, null, null, 2);
  const tp = g.linear(ts, g.wF16(tfw, `${pfx}t.w`, Co * td), g.wF32(tfw, `${pfx}t.b`, Co), B, td, Co);
  h = g.elem(9, B * H * W * Co, h, tp, null, H * W, Co);
  h = g.groupNorm(h, g.wF32(tfw, `${pfx}gn2.w`, Co), g.wF32(tfw, `${pfx}gn2.b`, Co), B, H, W, Co, groups, 1e-5, 2);
  const skip = tfw.has(`${pfx}sk.w`) ? g.conv2d(x, g.wF16(tfw, `${pfx}sk.w`, Co * Ci), g.wF32(tfw, `${pfx}sk.b`, Co), B, H, W, Ci, Co, 1, 1).t : x;
  return g.conv2d(h, g.wF16(tfw, `${pfx}c2.w`, Co * 9 * Co), g.wF32(tfw, `${pfx}c2.b`, Co), B, H, W, Co, Co, 3, 3, { ph: 1, pw: 1, res: skip }).t;
}

function sdSpatialTfGpu(tfw, g, pfx, x, B, H, W, C, groups, nBlk, nh, ctx, ctxLen, ctxD, retain) {
  retain(x);
  const M = B * H * W, Dh = C / nh;
  let h = g.groupNorm(x, g.wF32(tfw, `${pfx}gn.w`, C), g.wF32(tfw, `${pfx}gn.b`, C), B, H, W, C, groups, 1e-6, 0);
  h = g.linear(h, g.wF16(tfw, `${pfx}pin.w`, C * C), g.wF32(tfw, `${pfx}pin.b`, C), M, C, C);
  for (let i = 0; i < nBlk; i++) {
    retain(x, h);
    const bp = `${pfx}B${i}.`;
    const n1 = g.norm(h, g.wF32(tfw, `${bp}ln1.w`, C), g.wF32(tfw, `${bp}ln1.b`, C), M, C, false, 1e-5);
    const sa = g.attention(
      g.linear(n1, g.wF16(tfw, `${bp}sa.q`, C * C), null, M, C, C),
      g.linear(n1, g.wF16(tfw, `${bp}sa.k`, C * C), null, M, C, C),
      g.linear(n1, g.wF16(tfw, `${bp}sa.v`, C * C), null, M, C, C),
      B, H * W, H * W, nh, nh, Dh, 1 / Math.sqrt(Dh),
    );
    h = g.elem(1, M * C, h, g.linear(sa, g.wF16(tfw, `${bp}sa.o`, C * C), g.wF32(tfw, `${bp}sa.ob`, C), M, C, C), null);
    retain(x, h);
    const n2 = g.norm(h, g.wF32(tfw, `${bp}ln2.w`, C), g.wF32(tfw, `${bp}ln2.b`, C), M, C, false, 1e-5);
    const xa = g.attention(
      g.linear(n2, g.wF16(tfw, `${bp}xa.q`, C * C), null, M, C, C),
      g.linear(ctx, g.wF16(tfw, `${bp}xa.k`, C * ctxD), null, B * ctxLen, ctxD, C),
      g.linear(ctx, g.wF16(tfw, `${bp}xa.v`, C * ctxD), null, B * ctxLen, ctxD, C),
      B, H * W, ctxLen, nh, nh, Dh, 1 / Math.sqrt(Dh),
    );
    h = g.elem(1, M * C, h, g.linear(xa, g.wF16(tfw, `${bp}xa.o`, C * C), g.wF32(tfw, `${bp}xa.ob`, C), M, C, C), null);
    retain(x, h);
    const n3 = g.norm(h, g.wF32(tfw, `${bp}ln3.w`, C), g.wF32(tfw, `${bp}ln3.b`, C), M, C, false, 1e-5);
    const ff1 = g.linear(n3, g.wF16(tfw, `${bp}ff1.w`, 8 * C * C), g.wF32(tfw, `${bp}ff1.b`, 8 * C), M, C, 8 * C);
    const ff = g.elem(5, M * 4 * C, ff1, null, null, 4 * C);
    retain(x, h, ff);
    h = g.elem(1, M * C, h, g.linear(ff, g.wF16(tfw, `${bp}ff2.w`, C * 4 * C), g.wF32(tfw, `${bp}ff2.b`, C), M, 4 * C, C), null);
  }
  return g.elem(1, M * C, x, g.linear(h, g.wF16(tfw, `${pfx}pout.w`, C * C), g.wF32(tfw, `${pfx}pout.b`, C), M, C, C), null);
}

async function runUnetSdGpu(tfw, inputs, g) {
  const c = tfw.config;
  const B = inputs.B, stages = c.stages, tdIn = c.temb_in_dim, td = c.temb_dim, ctxD = c.ctx_dim, ctxLen = inputs.ctx_len, grps = c.gn_groups;
  const halfT = tdIn >> 1, tSin = new Float32Array(B * tdIn);
  for (let b = 0; b < B; b++) for (let i = 0; i < halfT; i++) {
    const ang = inputs.ts[b] * Math.exp(-Math.log(10000) * i / halfT);
    tSin[b * tdIn + i] = Math.cos(ang); tSin[b * tdIn + halfT + i] = Math.sin(ang);
  }
  g.begin(`unet_sd:${B}:${inputs.H}:${inputs.W}:${ctxLen}`, { bestFit: true, sd: true });
  const ctx = g.upload(inputs.ctx);
  let temb = g.linear(g.upload(tSin), g.wF16(tfw, 'te1.w', td * tdIn), g.wF32(tfw, 'te1.b', td), B, tdIn, td, { act: 2 });
  temb = g.linear(temb, g.wF16(tfw, 'te2.w', td * td), g.wF32(tfw, 'te2.b', td), B, td, td);
  if (tfw.has('ae1.w') && inputs.add_emb) {
    const ae1 = g.linear(g.upload(inputs.add_emb), g.wF16(tfw, 'ae1.w', td * c.add_emb_in_dim), g.wF32(tfw, 'ae1.b', td), B, c.add_emb_in_dim, td, { act: 2 });
    temb = g.elem(1, B * td, temb, g.linear(ae1, g.wF16(tfw, 'ae2.w', td * td), g.wF32(tfw, 'ae2.b', td), B, td, td), null);
  }
  let H = inputs.H, W = inputs.W, C = stages[0].c;
  let x = g.conv2d(g.upload(inputs.x), g.wF16(tfw, 'cin.w', C * 9 * c.in_c), g.wF32(tfw, 'cin.b', C), B, H, W, c.in_c, C, 3, 3, { ph: 1, pw: 1 }).t;
  // All queue writes precede the entire command buffer. Stage the mid-block
  // input before any scratch can be reused by an upload.
  let ctrl = inputs.ctrl_mid ? g.upload(inputs.ctrl_mid) : null;
  const skips = [{ t: x, C }];
  // The down path also saves x on the skip stack. Keep it until the
  // corresponding up block has encoded its concatenation.
  const retain = (...live) => g.pool?.releaseAll?.(ctx, temb, ctrl, ...skips.map(s => s.t), ...live);
  retain();
  for (let s = 0; s < stages.length; s++) {
    const st = stages[s], Co = st.c;
    for (let r = 0; r < st.num_res; r++) {
      x = sdResGpu(tfw, g, `D${s}.R${r}.`, x, B, H, W, C, Co, grps, temb, td); C = Co;
      if (st.has_attn) x = sdSpatialTfGpu(tfw, g, `D${s}.A${r}.`, x, B, H, W, C, grps, st.attn_depth, st.attn_heads, ctx, ctxLen, ctxD, retain);
      skips.push({ t: x, C });
      retain();
    }
    if (tfw.has(`D${s}.dn.w`)) {
      const r = g.conv2d(x, g.wF16(tfw, `D${s}.dn.w`, C * 9 * C), g.wF32(tfw, `D${s}.dn.b`, C), B, H, W, C, C, 3, 3, { sh: 2, sw: 2, ph: 1, pw: 1 });
      x = r.t; H = r.H; W = r.W; skips.push({ t: x, C });
    }
  }
  x = sdResGpu(tfw, g, 'M.R0.', x, B, H, W, C, C, grps, temb, td);
  x = sdSpatialTfGpu(tfw, g, 'M.A0.', x, B, H, W, C, grps, c.mid_attn_depth, c.mid_attn_heads, ctx, ctxLen, ctxD, retain);
  retain(x);
  x = sdResGpu(tfw, g, 'M.R1.', x, B, H, W, C, C, grps, temb, td);
  if (ctrl) {
    x = g.elem(1, B * H * W * C, x, ctrl, null);
    ctrl = null;
  }
  retain(x);
  const upStages = [...stages].reverse();
  for (let s = 0; s < upStages.length; s++) {
    const st = upStages[s], Co = st.c;
    for (let r = 0; r < st.num_res + 1; r++) {
      const sk = skips.pop();
      const cat = g.spatial(4, B * H * W * (C + sk.C), x, sk.t, C, sk.C);
      retain(cat);
      x = sdResGpu(tfw, g, `U${s}.R${r}.`, cat, B, H, W, C + sk.C, Co, grps, temb, td); C = Co;
      if (st.has_attn) x = sdSpatialTfGpu(tfw, g, `U${s}.A${r}.`, x, B, H, W, C, grps, st.attn_depth, st.attn_heads, ctx, ctxLen, ctxD, retain);
      retain(x);
    }
    if (tfw.has(`U${s}.up.w`)) {
      const up = g.spatial(3, B * 2 * H * 2 * W * C, x, null, H, W, C);
      H *= 2; W *= 2;
      x = g.conv2d(up, g.wF16(tfw, `U${s}.up.w`, C * 9 * C), g.wF32(tfw, `U${s}.up.b`, C), B, H, W, C, C, 3, 3, { ph: 1, pw: 1 }).t;
    }
  }
  x = g.groupNorm(x, g.wF32(tfw, 'cout.gn.w', C), g.wF32(tfw, 'cout.gn.b', C), B, H, W, C, grps, c.gn_eps ?? 1e-5, 2);
  const out = g.conv2d(x, g.wF16(tfw, 'cout.w', (c.out_c_pad ?? 8) * 9 * C), g.wF32(tfw, 'cout.b', c.out_c), B, H, W, C, c.out_c, 3, 3, { ph: 1, pw: 1 }).t;
  return g.flushAndRead(out);
}

import { barkCoarse } from './llm_tts_bark.mjs';

async function runLlmTtsGpu(tfw, inputs, g) {
  const c = tfw.config;
  const bark = barkCoarse(tfw, inputs);
  const D = c.d_model, L = c.num_layers, H = c.num_heads, Hkv = c.num_kv_heads, Dh = c.head_dim;
  const qD = H * Dh, kvD = Hkv * Dh, Mlp = c.mlp_dim, K = c.num_codebooks, Vc = c.codec_vocab, Vp = c.codec_vocab_pad, eps = c.ln_eps ?? 1e-6;
  const textEmb = tfw.f16('text_emb', c.text_vocab * D), codecEmb = bark ? textEmb : tfw.f16('codec_emb', K * Vc * D);
  const P = inputs.prompt_ids.length, steps = inputs.max_steps;
  const kBufs = [], vBufs = [];
  const step = (xArr, pos, nTok) => checkedGpuWork(g, async () => {
    // Allocate the persistent KV cache inside the first step's error scopes.
    if (!kBufs.length) {
      const size = storageBytes(g.device, (P + steps) * kvD);
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      for (let l = 0; l < L; l++) {
        kBufs.push(g.device.createBuffer({ size, usage }));
        vBufs.push(g.device.createBuffer({ size, usage }));
      }
    }
    g.begin();
    bark?.addPositions(xArr, pos);
    let x = g.upload(xArr);
    for (let l = 0; l < L; l++) {
      const p = `L${l}.`;
      const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, D), null, nTok, D, !bark, eps);
      const qkv = g.linear(xn, g.wF16(tfw, `${p}qkv.w`, (qD + 2 * kvD) * D), null, nTok, D, qD + 2 * kvD);
      let [q, k, v] = g.splitQKV(qkv, nTok, qD, kvD);
      if (!bark) {
        q = g.norm(q, g.wF32(tfw, `${p}q_nw`, Dh), null, nTok * H, Dh, true, eps);
        k = g.norm(k, g.wF32(tfw, `${p}k_nw`, Dh), null, nTok * Hkv, Dh, true, eps);
        q = g.rope(q, 1, nTok, H, Dh, 0, pos, 0, c.rope_theta);
        k = g.rope(k, 1, nTok, Hkv, Dh, 0, pos, 0, c.rope_theta);
      }
      g.batch.copy(k.buf, 0, kBufs[l], pos * kvD * 4, nTok * kvD * 4);
      g.batch.copy(v.buf, 0, vBufs[l], pos * kvD * 4, nTok * kvD * 4);
      const a = g.attention(q, { buf: kBufs[l], len: (pos + nTok) * kvD }, { buf: vBufs[l], len: (pos + nTok) * kvD }, 1, nTok, pos + nTok, H, Hkv, Dh, 1 / Math.sqrt(Dh), { causal: nTok > 1 });
      x = g.elem(1, nTok * D, x, g.linear(a, g.wF16(tfw, `${p}out.w`, D * qD), null, nTok, qD, D), null);
      const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), null, nTok, D, !bark, eps);
      const ff = bark
        ? g.linear(xn2, g.wF16(tfw, `${p}fc1.w`, Mlp * D), null, nTok, D, Mlp, { act: 3 })
        : g.elem(3, nTok * Mlp, g.linear(xn2, g.wF16(tfw, `${p}fc1.w`, 2 * Mlp * D), null, nTok, D, 2 * Mlp), null, null, Mlp);
      x = g.elem(1, nTok * D, x, g.linear(ff, g.wF16(tfw, `${p}fc2.w`, D * Mlp), null, nTok, Mlp, D), null);
    }
    const last = g.spatial(9, D, x, null, (nTok - 1) * D);
    const fn = g.norm(last, g.wF32(tfw, 'final_ln.w', D), null, 1, D, !bark, eps);
    const logits = await g.flushAndRead(g.linear(fn, g.wF16(tfw, 'codec_heads.w', K * Vp * D), null, 1, D, K * Vp));
    if (bark) return bark.greedy(logits, pos + nTok);
    const codes = new Int32Array(K);
    for (let k = 0; k < K; k++) {
      let bv = -Infinity, bi = 0;
      for (let v = 0; v < Vc; v++) if (logits[k * Vp + v] > bv) { bv = logits[k * Vp + v]; bi = v; }
      codes[k] = bi;
    }
    return codes;
  });

  try {
    const x0 = new Float32Array(P * D);
    for (let i = 0; i < P; i++) x0.set(textEmb.subarray(inputs.prompt_ids[i] * D, (inputs.prompt_ids[i] + 1) * D), i * D);
    const out = new Int32Array(steps * K);
    let cur = await step(x0, 0, P);
    out.set(cur, 0);
    for (let st = 1; st < steps; st++) {
      const embSum = new Float32Array(D);
      for (let k = 0; k < K; k++) { const off = (k * Vc + cur[k]) * D; for (let d = 0; d < D; d++) embSum[d] += codecEmb[off + d]; }
      cur = await step(embSum, P + st - 1, 1);
      out.set(cur, st * K);
    }
    return out;
  } finally {
    kBufs.forEach((b) => b.destroy());
    vBufs.forEach((b) => b.destroy());
  }
}

import { checkHiftF0 } from './vocoder_hift.mjs';

function useVocosFft(tfw, {B,T}, g) {
  const c = tfw.config;
  if (tfw.manifest?.format !== 'plan90_vocos_fp32' || tfw.manifest.version !== 2 ||
      tfw.arch !== 'vocos' || c.mode !== 0 || c.n_fft !== 1024 || c.hop_length !== 256 ||
      c.head_out !== 1026 || c.head_out_pad !== 1032 || c.n_mels !== 100 || c.d_model !== 512 ||
      c.mlp_dim !== 1536 || c.num_layers !== 8 || c.emb_kernel !== 7 || c.dw_kernel !== 7 ||
      T !== 128 || !Number.isInteger(B) || B < 1 || B > 32) return false;
  const limits = g.device.limits;
  return limits.maxComputeWorkgroupStorageSize >= 8192 &&
    limits.maxComputeInvocationsPerWorkgroup >= 128 && limits.maxComputeWorkgroupSizeX >= 128;
}

async function runVocoderGpu(tfw, inputs, g) {
  const fft = useVocosFft(tfw, inputs, g);
  // Compile before entering the synchronous per-device error scopes.
  if (fft && !g.pipes.vocosInverse) {
    const [inverse, overlap] = await Promise.all([
      g.ctx.pipelines.get(vocosFft.inverse), g.ctx.pipelines.get(vocosFft.overlap),
    ]);
    g._assertLive();
    g.pipes.vocosInverse = inverse;
    g.pipes.vocosOverlap = overlap;
  }
  return checkedGpuWork(g, () => encodeVocoder(tfw, inputs, g, fft));
}

async function encodeVocoder(tfw, inputs, g, fft) {
  const c = tfw.config;
  const B = inputs.B, T = inputs.T, D = c.d_model, Mlp = c.mlp_dim, M = B * T;
  if (c.mode === 'hift_f0') {
    checkHiftF0(tfw, inputs);
    g.begin();
    let x = g.upload(inputs.mel);
    for (let i = 0; i < 5; i++) {
      const name = 'condnet.' + (2 * i), ci = i ? 512 : 80;
      x = g.conv1d(x, g.wF32(tfw, name + '.weight', 512 * ci * 3), g.wF32(tfw, name + '.bias', 512),
        B, ci, T, 512, 3, { pad: 1, act: 12 }).t;
    }
    const logits = g.conv1d(x, g.wF32(tfw, 'classifier.weight', 512), g.wF32(tfw, 'classifier.bias', 1),
      B, 512, T, 1, 1).t;
    const y = await g.flushAndRead(logits);
    for (let j = 0; j < y.length; j++) y[j] = Math.abs(y[j]);
    return y;
  }
  g.begin();
  const emb = g.conv1d(g.upload(inputs.mel), g.wF32(tfw, 'emb.w', D * c.n_mels * c.emb_kernel), g.wF32(tfw, 'emb.b', D), B, c.n_mels, T, D, c.emb_kernel, { pad: c.emb_kernel >> 1 });
  let x = g.elem(11, M * D, emb.t, null, null, D, T);
  x = g.norm(x, g.wF32(tfw, 'emb_ln.w', D), g.wF32(tfw, 'emb_ln.b', D), M, D, false, 1e-6);
  // Only the mel upload uses a queue write to the scratch pool. Every
  // subsequent writer is a dispatch ordered after the previous readers.
  if (fft) g.pool.releaseAll(x);
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const xNcl = g.elem(11, B * D * T, x, null, null, T, D);
    const dw = g.conv1d(xNcl, g.wF32(tfw, `${p}dw.w`, D * c.dw_kernel), g.wF32(tfw, `${p}dw.b`, D), B, D, T, D, c.dw_kernel, { pad: c.dw_kernel >> 1, groups: D });
    let h = g.norm(g.elem(11, M * D, dw.t, null, null, D, T), g.wF32(tfw, `${p}ln.w`, D), g.wF32(tfw, `${p}ln.b`, D), M, D, false, 1e-6);
    if (fft) g.pool.releaseAll(x, h);
    h = g.linear(h, g.wF16(tfw, `${p}pw1.w`, Mlp * D), g.wF32(tfw, `${p}pw1.b`, Mlp), M, D, Mlp, { act: 3 });
    h = g.linear(h, g.wF16(tfw, `${p}pw2.w`, D * Mlp), g.wF32(tfw, `${p}pw2.b`, D), M, Mlp, D);
    x = g.elem(2, M * D, x, h, g.wF32(tfw, `${p}gamma`, D), D);
    if (fft) g.pool.releaseAll(x);
  }
  x = g.norm(x, g.wF32(tfw, 'fin_ln.w', D), g.wF32(tfw, 'fin_ln.b', D), M, D, false, 1e-6);
  const spec = g.linear(x, g.wF16(tfw, 'head.w', c.head_out_pad * D), g.wF32(tfw, 'head.b', c.head_out), M, D, c.head_out_pad, { outCols: c.head_out });
  const win = g.wF32(tfw, 'istft_window', c.n_fft);
  if (!fft) return g.flushAndRead(g.istft(spec, win, B, T, c.n_fft, c.hop_length));
  g.pool.releaseAll(spec);
  const frames = g.pool.alloc(M * c.n_fft);
  const audio = g.pool.alloc(B * (T - 1) * c.hop_length);
  g._dispatch('vocosInverse', [M], [], [spec.buf, frames.buf], g._grid1D(M));
  g._dispatch('vocosOverlap', [audio.len], [], [frames.buf, win.buf, audio.buf], g._grid1D(audio.len / 128));
  return g.flushAndRead(audio);
}

async function runSam23Gpu(tfw, inputs, g) {
  const block0 = checkSamBlock0(tfw, inputs);
  const c = tfw.config;
  const { matrix, has } = samImageMatrix(tfw, g);
  const B = inputs.B;
  let D = c.stem_dim;
  if (block0) {
    // FC1 is the largest binding (96 MiB). Validate it before any uploads.
    storageBytes(g.device, 256 * 256 * c.blocks[0].mlp_dim);
    g.begin('samBlock0', { bestFit: true });
  } else g.begin();
  const st = g.conv2d(g.upload(inputs.img), matrix('stem.w', D * 49 * c.in_c), g.wF32(tfw, 'stem.b', D), B, inputs.H, inputs.W, c.in_c, D, 7, 7, { sh: 4, sw: 4, ph: 3, pw: 3 });
  let H = st.H, W = st.W;
  let x = g.elem(9, B * H * W * D, st.t, g.wF32(tfw, 'pos2d', H * W * D), null, B, H * W * D);
  if (block0) g.pool.releaseAll(x);
  for (let bi = 0; bi < c.blocks.length; bi++) {
    const bc = c.blocks[bi], p = `B${bi}.`, Din = bc.dim_in, Dout = bc.dim_out, nh = bc.heads, Dh = Dout / nh, qPool = bc.q_pool, ws = bc.win_size;
    const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, Din), g.wF32(tfw, `${p}ln1.b`, Din), B * H * W, Din, false, 1e-6);
    let skip = x;
    if (has(`${p}skip.w`)) {
      skip = g.linear(xn, matrix(`${p}skip.w`, Dout * Din), g.wF32(tfw, `${p}skip.b`, Dout), B * H * W, Din, Dout);
      if (qPool) skip = g.spatial(2, B * (H >> 1) * (W >> 1) * Dout, skip, null, H, W, Dout);
    } else if (qPool) {
      skip = g.spatial(2, B * (H >> 1) * (W >> 1) * Din, x, null, H, W, Din);
    }
    const qkv = g.linear(xn, matrix(`${p}qkv.w`, 3 * Dout * Din), g.wF32(tfw, `${p}qkv.b`, 3 * Dout), B * H * W, Din, 3 * Dout);
    let [q, k, v] = g.splitQKV(qkv, B * H * W, Dout, Dout);
    if (block0) g.pool.releaseAll(skip, q, k, v);
    let Hn = H, Wn = W, a;
    if (ws > 0 && !qPool && H % ws === 0 && W % ws === 0) {
      const nW = B * (H / ws) * (W / ws), wSq = ws * ws;
      const qw = g.spatial(5, nW * wSq * Dout, q, null, H, W, Dout, ws, 0);
      const kw = g.spatial(5, nW * wSq * Dout, k, null, H, W, Dout, ws, 0);
      const vw = g.spatial(5, nW * wSq * Dout, v, null, H, W, Dout, ws, 0);
      if (block0) g.pool.releaseAll(skip, qw, kw, vw);
      const aw = g.attention(qw, kw, vw, nW, wSq, wSq, nh, nh, Dh, 1 / Math.sqrt(Dh));
      const ao = g.linear(aw, matrix(`${p}proj.w`, Dout * Dout), g.wF32(tfw, `${p}proj.b`, Dout), nW * wSq, Dout, Dout);
      x = g.spatial(6, B * H * W * Dout, ao, skip, H, W, Dout, ws, 0);
      if (block0) g.pool.releaseAll(x);
    } else {
      if (qPool) { Hn = H >> 1; Wn = W >> 1; q = g.spatial(2, B * Hn * Wn * Dout, q, null, H, W, Dout); }
      a = g.attention(q, k, v, B, Hn * Wn, H * W, nh, nh, Dh, 1 / Math.sqrt(Dh));
      const ao = g.linear(a, matrix(`${p}proj.w`, Dout * Dout), g.wF32(tfw, `${p}proj.b`, Dout), B * Hn * Wn, Dout, Dout);
      x = g.elem(1, B * Hn * Wn * Dout, skip, ao, null);
    }
    H = Hn; W = Wn; D = Dout;
    const M = B * H * W;
    const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), g.wF32(tfw, `${p}ln2.b`, D), M, D, false, 1e-6);
    const f1 = g.linear(xn2, matrix(`${p}fc1.w`, bc.mlp_dim * D), g.wF32(tfw, `${p}fc1.b`, bc.mlp_dim), M, D, bc.mlp_dim, { act: 3 });
    x = g.elem(1, M * D, x, g.linear(f1, matrix(`${p}fc2.w`, D * bc.mlp_dim), g.wF32(tfw, `${p}fc2.b`, D), M, bc.mlp_dim, D), null);
  }
  if (block0) return g.flushAndRead(x);
  const Dm = c.fpn_dim, memD = c.mem_dim, M = B * H * W, nh = c.mem_heads, Dh = Dm / nh, mMlp = c.mem_mlp_dim;
  x = g.linear(x, matrix('neck.w', Dm * D), g.wF32(tfw, 'neck.b', Dm), M, D, Dm);
  if (c.mem_layers === 0) return g.flushAndRead(x);
  const gMem = g.upload(inputs.mem);
  for (let l = 0; l < c.mem_layers; l++) {
    const p = `M${l}.`;
    const n1 = g.norm(x, g.wF32(tfw, `${p}ln1.w`, Dm), g.wF32(tfw, `${p}ln1.b`, Dm), M, Dm, false, 1e-6);
    const sqkv = g.linear(n1, g.wF16(tfw, `${p}sa.qkv.w`, 3 * Dm * Dm), g.wF32(tfw, `${p}sa.qkv.b`, 3 * Dm), M, Dm, 3 * Dm);
    let [sq, sk, sv] = g.splitQKV(sqkv, M, Dm, Dm);
    sq = g.rope(sq, B, H * W, nh, Dh, 2, W, 0, c.rope_theta);
    sk = g.rope(sk, B, H * W, nh, Dh, 2, W, 0, c.rope_theta);
    const sa = g.attention(sq, sk, sv, B, H * W, H * W, nh, nh, Dh, 1 / Math.sqrt(Dh));
    x = g.elem(1, M * Dm, x, g.linear(sa, g.wF16(tfw, `${p}sa.o.w`, Dm * Dm), g.wF32(tfw, `${p}sa.o.b`, Dm), M, Dm, Dm), null);

    const n2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, Dm), g.wF32(tfw, `${p}ln2.b`, Dm), M, Dm, false, 1e-6);
    const xq = g.rope(g.linear(n2, g.wF16(tfw, `${p}xa.q.w`, Dm * Dm), g.wF32(tfw, `${p}xa.q.b`, Dm), M, Dm, Dm), B, H * W, nh, Dh, 2, W, 0, c.rope_theta);
    const xk = g.linear(gMem, g.wF16(tfw, `${p}xa.k.w`, Dm * memD), g.wF32(tfw, `${p}xa.k.b`, Dm), B * inputs.mem_len, memD, Dm);
    const xv = g.linear(gMem, g.wF16(tfw, `${p}xa.v.w`, Dm * memD), g.wF32(tfw, `${p}xa.v.b`, Dm), B * inputs.mem_len, memD, Dm);
    const xa = g.attention(xq, xk, xv, B, H * W, inputs.mem_len, nh, nh, Dh, 1 / Math.sqrt(Dh));
    x = g.elem(1, M * Dm, x, g.linear(xa, g.wF16(tfw, `${p}xa.o.w`, Dm * Dm), g.wF32(tfw, `${p}xa.o.b`, Dm), M, Dm, Dm), null);

    const n3 = g.norm(x, g.wF32(tfw, `${p}ln3.w`, Dm), g.wF32(tfw, `${p}ln3.b`, Dm), M, Dm, false, 1e-6);
    const f1 = g.linear(n3, g.wF16(tfw, `${p}fc1.w`, mMlp * Dm), g.wF32(tfw, `${p}fc1.b`, mMlp), M, Dm, mMlp, { act: 1 });
    x = g.elem(1, M * Dm, x, g.linear(f1, g.wF16(tfw, `${p}fc2.w`, Dm * mMlp), g.wF32(tfw, `${p}fc2.b`, Dm), M, mMlp, Dm), null);
  }
  return g.flushAndRead(g.norm(x, g.wF32(tfw, 'mem.ln.w', Dm), g.wF32(tfw, 'mem.ln.b', Dm), M, Dm, false, 1e-6));
}

async function checkedDetrGpu(tfw, inputs, ops, initialize = false) {
  const frame = prepareDetr(tfw.config, inputs, true);
  if (initialize) await ops.init();
  return checkedGpuWork(ops, () => runDetrExtGpu(tfw, frame, ops));
}

async function runDetrExtGpu(tfw, inputs, g) {
  const c = inputs.config;
  const B = inputs.B, Q = inputs.Q, S = inputs.S, M = B * Q, D = c.d_model, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim, Lvl = c.num_levels, P = c.num_points;
  g.begin();
  let x = g.upload(inputs.queries);
  if (c.heads_only === true) return predictionHeads(tfw, c, g, x, M);

  const mem = g.upload(inputs.memory), rpts = g.upload(inputs.ref_pts), lvlMeta = g.upload(inputs.meta);
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const sqkv = g.linear(x, g.wF16(tfw, `${p}sa.qkv.w`, 3 * D * D), g.wF32(tfw, `${p}sa.qkv.b`, 3 * D), M, D, 3 * D);
    const [sq, sk, sv] = g.splitQKV(sqkv, M, D, D);
    const sa = g.attention(sq, sk, sv, B, Q, Q, H, H, Dh, 1 / Math.sqrt(Dh));
    x = g.norm(g.elem(1, M * D, x, g.linear(sa, g.wF16(tfw, `${p}sa.o.w`, D * D), g.wF32(tfw, `${p}sa.o.b`, D), M, D, D), null), g.wF32(tfw, `${p}ln1.w`, D), g.wF32(tfw, `${p}ln1.b`, D), M, D, false, 1e-5);

    const val = g.linear(mem, g.wF16(tfw, `${p}val.w`, D * D), g.wF32(tfw, `${p}val.b`, D), B * S, D, D);
    const nOff = H * Lvl * P * 2, nOffPad = Math.ceil(nOff / 8) * 8, nAw = H * Lvl * P, nAwPad = Math.ceil(nAw / 8) * 8;
    const offs = g.linear(x, g.wF16(tfw, `${p}off.w`, nOffPad * D), g.wF32(tfw, `${p}off.b`, nOff), M, D, nOffPad, { outCols: nOff });
    const aw = g.linear(x, g.wF16(tfw, `${p}aw.w`, nAwPad * D), g.wF32(tfw, `${p}aw.b`, nAw), M, D, nAwPad, { outCols: nAw });
    const ca = g.msDeform(val, rpts, offs, aw, lvlMeta, B, Q, S, H, Dh, Lvl, P);
    x = g.norm(g.elem(1, M * D, x, g.linear(ca, g.wF16(tfw, `${p}ca.o.w`, D * D), g.wF32(tfw, `${p}ca.o.b`, D), M, D, D), null), g.wF32(tfw, `${p}ln2.w`, D), g.wF32(tfw, `${p}ln2.b`, D), M, D, false, 1e-5);

    const f1 = g.linear(x, g.wF16(tfw, `${p}fc1.w`, Mlp * D), g.wF32(tfw, `${p}fc1.b`, Mlp), M, D, Mlp, { act: 1 });
    x = g.norm(g.elem(1, M * D, x, g.linear(f1, g.wF16(tfw, `${p}fc2.w`, D * Mlp), g.wF32(tfw, `${p}fc2.b`, D), M, Mlp, D), null), g.wF32(tfw, `${p}ln3.w`, D), g.wF32(tfw, `${p}ln3.b`, D), M, D, false, 1e-5);
  }
  return predictionHeads(tfw, c, g, x, M);
}

function predictionHeads(tfw, c, g, x, M) {
  const D = c.d_model;
  const cls = g.linear(x, g.wF16(tfw, 'cls.w', c.num_classes_pad * D), g.wF32(tfw, 'cls.b', c.num_classes), M, D, c.num_classes_pad, { outCols: c.num_classes });
  const b1 = g.linear(x, g.wF16(tfw, 'box1.w', D * D), g.wF32(tfw, 'box1.b', D), M, D, D, { act: 1 });
  const b2 = g.linear(b1, g.wF16(tfw, 'box2.w', D * D), g.wF32(tfw, 'box2.b', D), M, D, D, { act: 1 });
  const box = g.linear(b2, g.wF16(tfw, 'box3.w', 8 * D), g.wF32(tfw, 'box3.b', 4), M, D, 8, { outCols: 4, act: 7 });
  const cat = g.spatial(4, M * (c.num_classes + 4), cls, box, M * c.num_classes, M * 4);
  return g.flushAndRead(cat);
}

async function runAudioExtGpu(tfw, inputs, g) {
  const c = tfw.config;
  if (c.mode === 1 || tfw.arch === 'ast') return runAstGpu(tfw, inputs, g);
  if (c.mode !== 0) throw new Error('Unsupported WebGPU audio mode');
  const B = inputs.B, T = inputs.T, C = c.channels, sc = c.scale, cs = C / sc, mc = c.mfa_channels;
  g.begin();
  const xNcl = g.elem(11, B * c.n_mels * T, g.upload(inputs.mel), null, null, T, c.n_mels);
  let x = g.conv1d(xNcl, g.wF32(tfw, 'stem.w', C * c.n_mels * 5), g.wF32(tfw, 'stem.b', C), B, c.n_mels, T, C, 5, { pad: 2, act: 1 }).t;
  const outs = [];
  for (let bi = 0; bi < c.block_dils.length; bi++) {
    const p = `B${bi}.`, dil = c.block_dils[bi], res = x;
    let h = g.conv1d(x, g.wF16(tfw, `${p}t1.w`, C * C), g.wF32(tfw, `${p}t1.b`, C), B, C, T, C, 1, { act: 1 }).t;
    const chunks = [];
    for (let s = 0; s < sc; s++) chunks.push(g.spatial(0, B * cs * T, h, null, C * T, s * cs * T, cs * T));
    const ys = [chunks[0]];
    for (let s = 1; s < sc; s++) {
      const inp = s === 1 ? chunks[s] : g.elem(1, B * cs * T, chunks[s], ys[s - 1], null);
      ys.push(g.conv1d(inp, g.wF32(tfw, `${p}r${s - 1}.w`, cs * cs * 3), g.wF32(tfw, `${p}r${s - 1}.b`, cs), B, cs, T, cs, 3, { pad: dil, dil, act: 1 }).t);
    }
    let cat = ys[0];
    for (let s = 1; s < sc; s++) cat = g.spatial(4, B * (s + 1) * cs * T, cat, ys[s], s * cs * T, cs * T);
    h = g.conv1d(cat, g.wF16(tfw, `${p}t2.w`, C * C), g.wF32(tfw, `${p}t2.b`, C), B, C, T, C, 1, { act: 1 }).t;
    const hBtc = g.elem(11, B * T * C, h, null, null, C, T);
    const mean = g.spatial(1, B * C, hBtc, null, T, C);
    const se1 = g.linear(mean, g.wF16(tfw, `${p}se1.w`, c.se_channels * C), g.wF32(tfw, `${p}se1.b`, c.se_channels), B, C, c.se_channels, { act: 1 });
    const se2 = g.linear(se1, g.wF16(tfw, `${p}se2.w`, C * c.se_channels), g.wF32(tfw, `${p}se2.b`, C), B, c.se_channels, C, { act: 7 });
    const scaled = g.elem(10, B * T * C, hBtc, se2, null, T, C);
    x = g.elem(1, B * C * T, res, g.elem(11, B * C * T, scaled, null, null, T, C), null);
    outs.push(x);
  }
  let mCat = outs[0];
  for (let o = 1; o < outs.length; o++) mCat = g.spatial(4, B * (o + 1) * C * T, mCat, outs[o], o * C * T, C * T);
  const mfa = g.conv1d(mCat, g.wF16(tfw, 'mfa.w', mc * C * outs.length), g.wF32(tfw, 'mfa.b', mc), B, C * outs.length, T, mc, 1, { act: 1 }).t;
  const hBtc = g.elem(11, B * T * mc, mfa, null, null, mc, T);
  const a1 = g.linear(hBtc, g.wF16(tfw, 'asp1.w', c.asp_channels * mc), g.wF32(tfw, 'asp1.b', c.asp_channels), B * T, mc, c.asp_channels, { act: 1 });
  const a2 = g.linear(a1, g.wF16(tfw, 'asp2.w', mc * c.asp_channels), g.wF32(tfw, 'asp2.b', mc), B * T, c.asp_channels, mc);
  const stats = g.spatial(10, B * 2 * mc, hBtc, a2, T, mc);
  const out = g.linear(stats, g.wF16(tfw, 'fc.w', c.emb_dim_pad * 2 * mc), g.wF32(tfw, 'fc.b', c.emb_dim), B, 2 * mc, c.emb_dim_pad, { outCols: c.emb_dim });
  return g.flushAndRead(out);
}

function swinBias(tfw, g, p, B, windows, heads, area, hasMask) {
  const stride = area * area, headStride = heads * stride;
  if (!hasMask) return g.wF32(tfw, `${p}rpb`, headStride);
  // Keep only the current batch's expanded table. The packed mask covers
  // one image, while the shader indexes all B * windows windows in order.
  const key = `swb_${p}${windows}:${heads}:${area}`;
  const length = B * windows * headStride;
  const cached = g.wCache.get(key);
  if (cached && cached.len !== length) {
    g.wCache.delete(key);
    cached.buf.destroy();
  }
  return g._weight(tfw, key, () => {
    const rpb = tfw.f32(`${p}rpb`, headStride), mask = tfw.f32(`${p}mask`, windows * stride);
    const bias = new Float32Array(length);
    for (let w = 0; w < windows; w++) for (let h = 0; h < heads; h++) {
      for (let i = 0; i < stride; i++)
        bias[(w * heads + h) * stride + i] = rpb[h * stride + i] + mask[w * stride + i];
    }
    for (let b = 1; b < B; b++) bias.copyWithin(b * windows * headStride, 0, windows * headStride);
    return bias;
  });
}

function swinMlp(g, x, norm, M, D, width, w1, b1, w2, b2) {
  const project = (input, rows) => {
    const hidden = g.linear(input, w1, b1, rows, D, width, { act: 3 });
    return g.linear(hidden, w2, b2, rows, width, D);
  };
  const { maxBufferSize = Infinity, maxStorageBufferBindingSize = Infinity } = g.device.limits;
  const capacity = Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / (4 * width));
  if (M <= capacity) return project(norm, M);

  // At B32, stage zero's expanded MLP alone exceeds a 128 MiB binding.
  // Split independent rows, keeping the residual and one submit for all B.
  if (capacity < 1) throw RangeError('Swin MLP row exceeds WebGPU storage limit');
  const result = g.pool.alloc(M * D);
  const step = ceilDiv(M, ceilDiv(M, capacity));
  for (let start = 0; start < M; start += step) {
    const rows = Math.min(step, M - start);
    const chunk = g.spatial(9, rows * D, norm, null, start * D);
    const part = project(chunk, rows);
    g.batch.copy(part.buf, 0, result.buf, start * D * 4, rows * D * 4);
    g.pool.releaseAll(x, norm, result);
  }
  return result;
}

async function runSwinGpu(tfw, inputs, g) {
  const c = tfw.config;
  const matrix = swinMatrix(tfw, inputs, g);
  const B = inputs.B, d0 = c.stages[0].dim;
  g.begin(`swin:${B}:${inputs.H}:${inputs.W}`, { bestFit: true });
  const st = g.conv2d(g.upload(inputs.img), matrix('stem.w', d0 * 16 * 3), g.wF32(tfw, 'stem.b', d0), B, inputs.H, inputs.W, 3, d0, 4, 4, { sh: 4, sw: 4 });
  let H = st.H, W = st.W, D = d0;
  let x = g.norm(st.t, g.wF32(tfw, 'stem.ln.w', D), g.wF32(tfw, 'stem.ln.b', D), B * H * W, D, false, 1e-5);
  for (let s = 0; s < c.stages.length; s++) {
    const sc = c.stages[s], nh = sc.heads, Dh = D / nh, Mlp = sc.mlp_dim, ws = sc.win_size, wSq = ws * ws;
    for (let bi = 0; bi < sc.depth; bi++) {
      g.pool.releaseAll(x);
      const p = `S${s}.B${bi}.`, hasMask = tfw.has(`${p}mask`);
      const sh = (bi % 2 === 1 && (hasMask || Math.min(H, W) > ws)) ? (ws >> 1) : 0;
      const nwy = H / ws, nwx = W / ws, nW = B * nwy * nwx;
      const xn = g.norm(x, g.wF32(tfw, `${p}ln1.w`, D), g.wF32(tfw, `${p}ln1.b`, D), B * H * W, D, false, 1e-5);
      const winIn = g.spatial(5, nW * wSq * D, xn, null, H, W, D, ws, sh);
      g.pool.releaseAll(x, winIn);
      const qkv = g.linear(winIn, matrix(`${p}qkv.w`, 3 * D * D), g.wF32(tfw, `${p}qkv.b`, 3 * D), nW * wSq, D, 3 * D);
      g.pool.releaseAll(x, qkv);
      const [q, k, v] = g.splitQKV(qkv, nW * wSq, D, D);
      g.pool.releaseAll(x, q, k, v);
      const bias = swinBias(tfw, g, p, B, nwy * nwx, nh, wSq, hasMask);
      const aw = g.attention(q, k, v, nW, wSq, wSq, nh, nh, Dh, 1 / Math.sqrt(Dh), { bias, biasBatchStride: hasMask ? nh * wSq * wSq : 0 });
      g.pool.releaseAll(x, aw);
      const ao = g.linear(aw, matrix(`${p}proj.w`, D * D), g.wF32(tfw, `${p}proj.b`, D), nW * wSq, D, D);
      x = g.spatial(6, B * H * W * D, ao, x, H, W, D, ws, sh);
      g.pool.releaseAll(x);
      const xn2 = g.norm(x, g.wF32(tfw, `${p}ln2.w`, D), g.wF32(tfw, `${p}ln2.b`, D), B * H * W, D, false, 1e-5);
      const delta = swinMlp(g, x, xn2, B * H * W, D, Mlp,
        matrix(`${p}fc1.w`, Mlp * D), g.wF32(tfw, `${p}fc1.b`, Mlp),
        matrix(`${p}fc2.w`, D * Mlp), g.wF32(tfw, `${p}fc2.b`, D));
      g.pool.releaseAll(x, delta);
      x = g.elem(1, B * H * W * D, x, delta, null);
    }
    if (sc.has_merge) {
      g.pool.releaseAll(x);
      const Hn = H >> 1, Wn = W >> 1;
      const mg = g.spatial(7, B * Hn * Wn * 4 * D, x, null, H, W, D);
      const mgn = g.norm(mg, g.wF32(tfw, `S${s}.M.ln.w`, 4 * D), g.wF32(tfw, `S${s}.M.ln.b`, 4 * D), B * Hn * Wn, 4 * D, false, 1e-5);
      x = g.linear(mgn, matrix(`S${s}.M.fc.w`, 2 * D * 4 * D), null, B * Hn * Wn, 4 * D, 2 * D);
      H = Hn; W = Wn; D *= 2;
    }
  }
  x = g.norm(x, g.wF32(tfw, 'fin.ln.w', D), g.wF32(tfw, 'fin.ln.b', D), B * H * W, D, false, 1e-5);
  const gap = g.spatial(1, B * D, x, null, H * W, D);
  const out = g.linear(gap, matrix('head.w', c.num_classes_pad * D), g.wF32(tfw, 'head.b', c.num_classes), B, D, c.num_classes_pad, { outCols: c.num_classes });
  return g.flushAndRead(out);
}

async function runTrellis3dGpu(tfw, inputs, g) {
  const c = tfw.config;
  const B = inputs.B, S = inputs.S, Sc = inputs.Sc, M = B * S, D = c.d_model, H = c.num_heads, Dh = D / H, Mlp = c.mlp_dim, eps = 1e-6;
  g.begin();
  let x = g.linear(g.upload(inputs.x), g.wF16(tfw, 'in.w', D * c.in_dim), g.wF32(tfw, 'in.b', D), M, c.in_dim, D);
  const coords = g.upload(inputs.coords), temb = g.upload(inputs.temb), ctx = g.upload(inputs.ctx);
  for (let l = 0; l < c.num_layers; l++) {
    const p = `L${l}.`;
    const mod = g.linear(temb, g.wF16(tfw, `${p}mod.w`, 6 * D * D), g.wF32(tfw, `${p}mod.b`, 6 * D), B, D, 6 * D);
    const xn = g.elem(7, M * D, g.norm(x, null, null, M, D, false, eps), mod, null, D, S, 6 * D, 0, D);
    const qkv = g.linear(xn, g.wF16(tfw, `${p}sa.qkv.w`, 3 * D * D), g.wF32(tfw, `${p}sa.qkv.b`, 3 * D), M, D, 3 * D);
    let [q, k, v] = g.splitQKV(qkv, M, D, D);
    q = g.rope(g.norm(q, g.wF32(tfw, `${p}q_nw`, Dh), null, M * H, Dh, true, eps), B, S, H, Dh, 3, 0, 0, c.rope_theta, coords);
    k = g.rope(g.norm(k, g.wF32(tfw, `${p}k_nw`, Dh), null, M * H, Dh, true, eps), B, S, H, Dh, 3, 0, 0, c.rope_theta, coords);
    const sa = g.linear(g.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh)), g.wF16(tfw, `${p}sa.o.w`, D * D), g.wF32(tfw, `${p}sa.o.b`, D), M, D, D);
    x = g.elem(8, M * D, x, mod, sa, D, S, 6 * D, 2 * D);

    const xnx = g.norm(x, g.wF32(tfw, `${p}lnxa.w`, D), g.wF32(tfw, `${p}lnxa.b`, D), M, D, false, eps);
    const xa = g.attention(
      g.linear(xnx, g.wF16(tfw, `${p}xa.q.w`, D * D), g.wF32(tfw, `${p}xa.q.b`, D), M, D, D),
      g.linear(ctx, g.wF16(tfw, `${p}xa.k.w`, D * c.ctx_dim), g.wF32(tfw, `${p}xa.k.b`, D), B * Sc, c.ctx_dim, D),
      g.linear(ctx, g.wF16(tfw, `${p}xa.v.w`, D * c.ctx_dim), g.wF32(tfw, `${p}xa.v.b`, D), B * Sc, c.ctx_dim, D),
      B, S, Sc, H, H, Dh, 1 / Math.sqrt(Dh),
    );
    x = g.elem(1, M * D, x, g.linear(xa, g.wF16(tfw, `${p}xa.o.w`, D * D), g.wF32(tfw, `${p}xa.o.b`, D), M, D, D), null);

    const xn2 = g.elem(7, M * D, g.norm(x, null, null, M, D, false, eps), mod, null, D, S, 6 * D, 3 * D, 4 * D);
    const f1 = g.linear(xn2, g.wF16(tfw, `${p}fc1.w`, Mlp * D), g.wF32(tfw, `${p}fc1.b`, Mlp), M, D, Mlp, { act: 3 });
    const f2 = g.linear(f1, g.wF16(tfw, `${p}fc2.w`, D * Mlp), g.wF32(tfw, `${p}fc2.b`, D), M, Mlp, D);
    x = g.elem(8, M * D, x, mod, f2, D, S, 6 * D, 5 * D);
  }
  const fmod = g.linear(temb, g.wF16(tfw, 'fin.mod.w', 2 * D * D), g.wF32(tfw, 'fin.mod.b', 2 * D), B, D, 2 * D);
  const fln = g.elem(7, M * D, g.norm(x, null, null, M, D, false, eps), fmod, null, D, S, 2 * D, 0, D);
  const out = g.linear(fln, g.wF16(tfw, 'out.w', c.out_dim_pad * D), g.wF32(tfw, 'out.b', c.out_dim), M, D, c.out_dim_pad, { outCols: c.out_dim });
  return g.flushAndRead(out);
}

function beforeForward(ops) {
  const serial = ops[batchSerial];
  // FLAN can populate its weight cache before begin. Reject a second
  // forward before it can evict buffers belonging to an open encoder.
  if (serial !== undefined && ops.batch && !ops.batch.closed)
    throw new Error('GpuContext: a forward is already open on this context');
  return serial;
}

// Each engine records and submits synchronously up to its first readback.
// Error scopes belong to the device: pop them before the first await so an
// unrelated session cannot consume our errors. LLM-TTS checks each step.
async function checkedGpuWork(ops, encode) {
  const before = beforeForward(ops);
  const { device } = ops;
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('internal');
  let result;
  try {
    result = encode();
  } catch (error) {
    result = Promise.reject(error);
  }
  // Each synchronous encoder owns at most its first begin. A wrapper
  // around mapAsync may already have opened another batch before return.
  const encoded = ops[batchSerial] === before ? before : before + 1;
  const [output, ...checks] = await Promise.allSettled([
    result, device.popErrorScope(), device.popErrorScope(), device.popErrorScope(),
  ]);
  const failed = checks.find(check => check.status === 'rejected' || check.value);
  if (failed) {
    // A refused upload can leave cached weights or scratch buffers invalid.
    // Retire this instance, leaving the caller's device and other sessions live.
    ops.destroy();
    const error = failed.status === 'rejected' ? failed.reason : failed.value;
    throw new GpuWorkError(`Plan90 WebGPU error: ${error?.message ?? error}`);
  }
  if (output.status === 'rejected') {
    // On preflight failure, invalidate idle FLAN state as well. External
    // operations have no serial and keep their original discard contract.
    if (ops[batchSerial] === encoded) ops.discard();
    throw output.reason;
  }
  return output.value;
}

function checkedEngine(engine) {
  return (tfw, inputs, ops) => checkedGpuWork(ops, () => engine(tfw, inputs, ops));
}

export const PLAN90_WEBGPU_ENGINES = Object.freeze({
  vit: checkedEngine(runVitGpu),
  wav2vec2: runWav2Vec2Gpu,
  text_enc: checkedEngine(runTextEncGpu),
  t5bart: checkedEngine(runT5BartGpu),
  asr_ext: markWhisperBatch(runAsrExtGpu),
  ts_fm: Object.defineProperties(markChronosBolt(checkedTsFmGpu), {
    chronosBoltFused: { value: true },
    chronosBoltDirect: { value: true },
  }),
  cnn: checkedCnnGpu,
  unet_sd: checkedEngine(runUnetSdGpu),
  llm_tts: runLlmTtsGpu,
  vocoder: runVocoderGpu,
  sam23: markSamBlock0(checkedEngine(runSam23Gpu)),
  detr_ext: checkedDetrGpu,
  audio_ext: checkedEngine(runAudioExtGpu),
  swin_segformer: checkedEngine(runSwinGpu),
  trellis3d: checkedEngine(runTrellis3dGpu),
});

export async function runPlan90WebGpu(family, tfw, inputs, ops) {
  const fn = Object.hasOwn(PLAN90_WEBGPU_ENGINES, family) && PLAN90_WEBGPU_ENGINES[family];
  if (!fn) throw new Error(`Unknown Plan-90 WebGPU family: ${family}`);
  if (fn === checkedDetrGpu) return checkedDetrGpu(tfw, inputs, ops, true);
  if (fn === PLAN90_WEBGPU_ENGINES.cnn) prepareCnnGpu(tfw, inputs, ops);
  await ops.init();
  return fn(tfw, inputs, ops);
}

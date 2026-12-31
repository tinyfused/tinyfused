// SPDX-License-Identifier: MIT
// The execution side shared by every engine (mirrors tf_metal_core / tf_cuda_core):
//   CommandBatch     one GPUCommandEncoder and one compute pass per forward; one queue.submit() at the end.
//   ScratchArena     one persistent storage buffer, sub-allocated at the device's storage offset alignment (256 B by
//                    default); grows to the high-water mark, so warm calls create no buffers.
//   BindGroupCache   bind groups keyed by (shapeKey, slot, arena generation): warm calls create none.
//   PipelineCache    compute pipelines keyed by WGSL + entry point, compiled once, compilation errors surfaced.
//   watchDeviceLost  the status contract of blocks/transformers-js/tf_status.js: on loss an accelerated status turns
//                    into the original's (reason named) and the engine drops every cached GPU handle.
//   detectFeatures / requestCoreDevice   shader-f16, subgroups, timestamp-query and the limits the kernels need.

import { GpuWorkError, deviceEnd, lostReason } from './gpu_work.mjs';
export { lostReason };

export const ORIGINAL_PATH = 'original';
export const DEFAULT_ALIGNMENT = 256;

const STORAGE = () => (globalThis.GPUBufferUsage ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST : 0x80 | 0x4 | 0x8);
const align = (n, a) => Math.ceil(n / a) * a;

/**
 * Thrown by a GpuContext whose device was lost, or on which WebGPU refused a call; callers route the call to their
 * stock path. `info`: what deviceEnd() resolved to, or the reason of a lost device as text.
 */
export class DeviceLostError extends Error {
  constructor(info) {
    const refused = info instanceof GpuWorkError;
    const reason = refused ? lostReason(info) : typeof info === 'string' ? info : info?.reason ?? 'unknown';
    super(refused ? reason : `GPU device lost: ${reason}`);
    this.name = 'DeviceLostError'; this.reason = reason;
  }
}

// ---------------------------------------------------------------- features and device

/** What an adapter (or device) offers that the kernels care about. */
export const SUBGROUP_MATRIX_FEATURE = 'chromium-experimental-subgroup-matrix';

/**
 * True when the source can run the subgroup-matrix kernels (gemm / patch embedding `subgroupMatrix: true`): the
 * experimental feature, subgroups, and, when the adapter info lists its configs, an f32 × f32 → f32 8×8×8 one (the
 * kernels never use the f16 config: it accumulates in f16).
 */
export function hasSubgroupMatrixF32(adapterOrDevice) {
  const f = adapterOrDevice?.features;
  if (!f?.has(SUBGROUP_MATRIX_FEATURE) || !f.has('subgroups')) return false;
  const configs = (adapterOrDevice.info ?? adapterOrDevice.adapterInfo)?.subgroupMatrixConfigs;
  if (!configs) return true;
  return [...configs].some((c) => c.componentType === 'f32' && c.resultComponentType === 'f32' && c.M === 8 && c.N === 8 && c.K === 8);
}

export function detectFeatures(adapterOrDevice) {
  const f = adapterOrDevice?.features ?? new Set(), l = adapterOrDevice?.limits ?? {};
  return {
    f16: f.has('shader-f16'),
    subgroups: f.has('subgroups'),
    timestamps: f.has('timestamp-query'),
    subgroupMatrix: hasSubgroupMatrixF32(adapterOrDevice),
    limits: {
      maxStorageBufferBindingSize: l.maxStorageBufferBindingSize ?? 134217728,
      maxBufferSize: l.maxBufferSize ?? 268435456,
      maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize ?? 16384,
      maxComputeInvocationsPerWorkgroup: l.maxComputeInvocationsPerWorkgroup ?? 256,
      maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage ?? 8,
      minStorageBufferOffsetAlignment: l.minStorageBufferOffsetAlignment ?? DEFAULT_ALIGNMENT,
    },
  };
}

/**
 * Request a device with the optional features the adapter has (never required: an f32-only adapter still gets a
 * device) and the adapter's own maxima for the limits the kernels use. `subgroupMatrix: true` also asks for the
 * experimental subgroup-matrix feature when the adapter has a usable f32 config; `features.subgroupMatrix` says
 * whether the device got it.
 */
export async function requestCoreDevice(adapter, { f16 = true, subgroups = true, timestamps = false, subgroupMatrix = false, label = 'tinyfused-webgpu-core' } = {}) {
  const have = detectFeatures(adapter);
  const requiredFeatures = [];
  if (f16 && have.f16) requiredFeatures.push('shader-f16');
  if ((subgroups || subgroupMatrix) && have.subgroups) requiredFeatures.push('subgroups');
  if (timestamps && have.timestamps) requiredFeatures.push('timestamp-query');
  // experimental (Chrome: --enable-unsafe-webgpu or an origin trial), so opt-in only
  if (subgroupMatrix && have.subgroupMatrix) requiredFeatures.push(SUBGROUP_MATRIX_FEATURE);
  const requiredLimits = {};
  for (const k of ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxComputeWorkgroupStorageSize', 'maxStorageBuffersPerShaderStage', 'maxComputeInvocationsPerWorkgroup']) {
    if (adapter.limits?.[k] !== undefined) requiredLimits[k] = adapter.limits[k];
  }
  const device = await adapter.requestDevice({ label, requiredFeatures, requiredLimits });
  return { device, features: detectFeatures(device) };
}

// ---------------------------------------------------------------- status / device.lost

export function fallbackStatus(reasons, path = ORIGINAL_PATH) {
  const r = (reasons || []).filter(Boolean), named = r.length ? r : ['no reason recorded'];
  return { accelerated: false, path, reason: named.join('; '), reasons: named };
}
export function acceleratedStatus(extra) { return { ...extra, accelerated: true, path: 'tinyfused', reason: null, reasons: [] }; }

/**
 * Same contract as tf_status.js watchDeviceLost: when `device.lost` resolves, an accelerated `status` becomes the
 * original's in place (held references see it) and `onLost(info)` lets the owner drop its handles.
 */
export function watchDeviceLost(device, status, onLost, originalPath = ORIGINAL_PATH) {
  if (!device || !device.lost) return;
  deviceEnd(device).then((info) => {
    if (status && status.accelerated) Object.assign(status, fallbackStatus([lostReason(info)], originalPath));
    if (onLost) onLost(info);
  });
}

// ---------------------------------------------------------------- scratch arena

/**
 * One storage buffer, bump-allocated per forward and reset between forwards. A slice is { buffer, offset, size }
 * with offset a multiple of `alignment`. When a forward needs more than the capacity, a larger buffer replaces it
 * (the old one stays valid for slices already handed out and is destroyed at the next reset); the next forward
 * starts at the high-water mark, so steady state allocates nothing. `generation` changes whenever the buffer does
 * AND whenever the slice layout of the next forward can differ from the last one (after a forward that grew part
 * way, its early slices lived in the old buffer, so the same alloc sequence now lands at other offsets). Within
 * one generation, the same alloc sequence returns the same { buffer, offset }: bind-group caches key on it.
 */
export class ScratchArena {
  constructor(device, { alignment, initialBytes = 0, label = 'tf-scratch', usage } = {}) {
    this.device = device;
    this.alignment = alignment ?? device?.limits?.minStorageBufferOffsetAlignment ?? DEFAULT_ALIGNMENT;
    if (this.alignment & (this.alignment - 1)) throw new Error(`alignment ${this.alignment} is not a power of two`);
    this.usage = usage ?? STORAGE();
    this.label = label;
    this.buffer = null; this.capacity = 0; this.cursor = 0; this.frameBase = 0; this.highWater = 0; this.generation = 0;
    this.retired = []; this.allocations = 0; this.destroyed = false;
    if (initialBytes > 0) this.#grow(initialBytes);
  }
  #grow(bytes) {
    if (this.buffer) this.retired.push(this.buffer);
    this.capacity = align(Math.max(bytes, this.alignment), this.alignment);
    this.buffer = this.device.createBuffer({ label: this.label, size: this.capacity, usage: this.usage });
    this.allocations += 1; this.generation += 1;
  }
  /** A slice of `bytes` (rounded up to 4) at the next aligned offset. */
  alloc(bytes) {
    if (this.destroyed) throw this.lost !== undefined ? new DeviceLostError(this.lost) : new Error('ScratchArena is destroyed');
    const size = align(Math.max(4, bytes), 4), offset = align(this.cursor, this.alignment);
    if (!this.buffer || offset + size > this.capacity) {
      // a fresh buffer: earlier slices of this forward keep the old one; new slices restart at 0, and the bytes the
      // old buffer held this forward still count toward the high-water mark
      this.frameBase += align(this.cursor, this.alignment);
      this.#grow(Math.max(size, this.frameBase + size, this.highWater, this.capacity * 2));
      this.cursor = 0;
      return this.alloc(bytes);
    }
    this.cursor = offset + size;
    this.highWater = Math.max(this.highWater, this.frameBase + this.cursor);
    return { buffer: this.buffer, offset, size, generation: this.generation };
  }
  /** Start a new forward: free every slice, destroy retired buffers, presize to the high-water mark. */
  reset() {
    const grewMidForward = this.frameBase > 0;
    for (const b of this.retired.splice(0)) { try { b.destroy(); } catch (_) { /* already gone */ } }
    this.cursor = 0; this.frameBase = 0;
    if (this.buffer && this.capacity < this.highWater) this.#grow(this.highWater);
    else if (grewMidForward) this.generation += 1;   // same buffer, new layout: cached bind groups are stale
  }
  /** Free every buffer. `lost` (why the device ended): later alloc() calls throw DeviceLostError with it. */
  destroy(lost) {
    this.destroyed = true;
    if (lost !== undefined) this.lost = lost;
    for (const b of [...this.retired.splice(0), this.buffer]) { try { b?.destroy(); } catch (_) { /* already gone */ } }
    this.buffer = null; this.capacity = 0;
  }
}

// ---------------------------------------------------------------- caches

export class BindGroupCache {
  constructor() { this.map = new Map(); this.created = 0; }
  key(shapeKey, slot = 0, generation = 0) { return `${shapeKey}|${slot}|${generation}`; }
  /** The cached bind group for (shapeKey, slot, generation), created by `make()` on first use. */
  get(shapeKey, slot, generation, make) {
    const k = this.key(shapeKey, slot, generation);
    let g = this.map.get(k);
    if (!g) { g = make(); this.map.set(k, g); this.created += 1; }
    return g;
  }
  clear() { this.map.clear(); }
  get size() { return this.map.size; }
}

/** WGSL compilation messages of a module; throws on any error (with line numbers). */
export async function checkCompilation(module, name = 'shader') {
  if (!module.getCompilationInfo) return [];
  const info = await module.getCompilationInfo();
  const msgs = info.messages.map((m) => ({ type: m.type, line: m.lineNum, col: m.linePos, message: m.message }));
  const errors = msgs.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(`${name}: WGSL errors: ${errors.map((e) => `${e.line}:${e.col} ${e.message}`).join(' | ')}`);
  return msgs;
}

export class PipelineCache {
  constructor(device) { this.device = device; this.map = new Map(); this.compiled = 0; }
  /** The compute pipeline of a kernel spec (async: checks compilation info, uses createComputePipelineAsync). */
  async get(spec) {
    const k = `${spec.entryPoint}\n${spec.code}`;
    let p = this.map.get(k);
    if (!p) {
      p = (async () => {
        const module = this.device.createShaderModule({ label: spec.name, code: spec.code });
        await checkCompilation(module, spec.name);
        return this.device.createComputePipelineAsync({ label: spec.name, layout: 'auto', compute: { module, entryPoint: spec.entryPoint } });
      })();
      this.map.set(k, p);
      this.compiled += 1;
      p.catch(() => this.map.delete(k));
    }
    return p;
  }
  clear() { this.map.clear(); }
}

// ---------------------------------------------------------------- command batch

/**
 * Records a whole forward into one encoder: dispatches share one compute pass (WebGPU orders them and makes each
 * one's storage writes visible to the next); a buffer copy closes the pass and the next dispatch opens a new one.
 * `submit()` finishes the encoder and calls queue.submit() exactly once; `discard()` drops a forward that failed
 * before its submit (nothing reaches the queue). Either one closes the batch; `onClose` runs once when it does.
 */
export class CommandBatch {
  #onClose; #assertLive;
  constructor(device, { label = 'tf-forward', passDescriptor, onClose, assertLive } = {}) {
    this.device = device;
    this.encoder = device.createCommandEncoder({ label });
    this.pass = null; this.passDescriptor = passDescriptor;
    this.stats = { dispatches: 0, passes: 0, copies: 0, submits: 0 };
    this.submitted = false; this.discarded = false;
    this.#onClose = onClose; this.#assertLive = assertLive;
  }
  get closed() { return this.submitted || this.discarded; }
  #assertOpen() {
    if (this.#assertLive) this.#assertLive();               // a device lost mid-forward: DeviceLostError, not a WebGPU error
    if (this.submitted) throw new Error('CommandBatch already submitted');
    if (this.discarded) throw new Error('CommandBatch was discarded');
  }
  #finish() { const f = this.#onClose; this.#onClose = undefined; if (f) f(this); }
  #open() {
    this.#assertOpen();
    if (!this.pass) {
      const desc = this.stats.passes === 0 && this.passDescriptor ? this.passDescriptor : {};
      this.pass = this.encoder.beginComputePass(desc); this.stats.passes += 1;
    }
    return this.pass;
  }
  #close() { if (this.pass) { this.pass.end(); this.pass = null; } }
  dispatch(pipeline, bindGroup, [x, y = 1, z = 1]) {
    const pass = this.#open();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(x, y, z);
    this.stats.dispatches += 1;
    return this;
  }
  copy(src, srcOffset, dst, dstOffset, size) {
    // WebGPU rejects a copy within one buffer (a validation error at submit, far from the cause): fail here instead.
    // Two ScratchArena slices usually share a buffer, so copy between an arena slice and a separate buffer.
    if (src === dst) throw new Error('CommandBatch.copy: source and destination are the same buffer (WebGPU forbids it)');
    if (srcOffset % 4 || dstOffset % 4 || size % 4) throw new Error('CommandBatch.copy: offsets and size must be multiples of 4');
    this.#assertOpen();
    this.#close();
    this.encoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size);
    this.stats.copies += 1;
    return this;
  }
  /** Hook for timestamp resolves etc.: run `fn(encoder)` outside any pass. */
  withEncoder(fn) { this.#assertOpen(); this.#close(); fn(this.encoder); return this; }
  submit() {
    this.#assertOpen();
    try {
      this.#close();
      this.device.queue.submit([this.encoder.finish()]);
      this.submitted = true; this.stats.submits = 1;
    } finally {
      if (!this.submitted) this.discarded = true;           // a failed finish / submit leaves nothing to retry
      this.#finish();
    }
    return this.stats;
  }
  /** Abandon a forward that failed before submit(): ends the open pass, submits nothing. Idempotent; a no-op after
   *  submit(). */
  discard() {
    if (this.closed) return;
    this.discarded = true;
    try { this.#close(); } catch (_) { /* the encoder may already be invalid */ }
    this.#finish();
  }
}

// ---------------------------------------------------------------- context

/**
 * What one engine instance holds on a device: pipelines, bind groups, the scratch arena, its status. On device loss
 * every cache is dropped and the arena destroyed; `assertLive()` then throws DeviceLostError so the caller falls
 * back to its stock path for that call and every later one.
 *
 * One forward at a time: `batch()` resets the arena, so it refuses while the previous batch is neither submitted nor
 * discarded (two interleaved async forwards would otherwise get the same slices). Callers that run forwards
 * concurrently queue them (one promise chain per context) or use one context each.
 */
export class GpuContext {
  #open = null;
  constructor(device, { status = acceleratedStatus({}), onLost, alignment } = {}) {
    this.device = device; this.status = status; this.lost = null;
    this.features = detectFeatures(device);
    this.pipelines = new PipelineCache(device);
    this.bindGroups = new BindGroupCache();
    this.arena = new ScratchArena(device, { alignment });
    watchDeviceLost(device, status, (info) => { this.lost = info ?? { reason: 'unknown' }; this.teardown(); if (onLost) onLost(info); });
  }
  assertLive() { if (this.lost) throw new DeviceLostError(this.lost); }
  teardown() { this.pipelines.clear(); this.bindGroups.clear(); this.arena.destroy(this.lost ?? undefined); }
  batch(opts) {
    this.assertLive();
    if (this.#open) throw new Error('GpuContext: a forward is already open on this context; submit() or discard() its batch first');
    this.arena.reset();
    const batch = new CommandBatch(this.device, { ...opts, assertLive: () => this.assertLive(), onClose: (b) => { if (this.#open === b) this.#open = null; } });
    this.#open = batch;
    return batch;
  }
  dispose() { this.teardown(); try { this.device.destroy(); } catch (_) { /* already lost */ } }
}

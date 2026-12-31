// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/runtime: single-submit execution on a GPUDevice. Uses the WebGPU types of lib "dom".

export declare const ORIGINAL_PATH: 'original';
export declare const DEFAULT_ALIGNMENT: 256;

/** Thrown by a GpuContext whose device was lost, or on which WebGPU refused a call; route the call to the stock path. */
export declare class DeviceLostError extends Error {
  /** What deviceEnd() resolved to, or the reason of a lost device as text. */
  constructor(info: string | LostInfo | null | undefined);
  readonly reason: string;
}

export interface CoreLimits {
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxStorageBuffersPerShaderStage: number;
  minStorageBufferOffsetAlignment: number;
}
export interface CoreFeatures {
  f16: boolean;
  subgroups: boolean;
  timestamps: boolean;
  /** The experimental subgroup-matrix feature with an f32 8×8×8 config (and subgroups): `subgroupMatrix` kernels run. */
  subgroupMatrix: boolean;
  limits: CoreLimits;
}
/** Anything with WebGPU-style `features` and `limits` (a GPUAdapter or GPUDevice). */
export interface SubgroupMatrixConfigInfo {
  readonly componentType: string;
  readonly resultComponentType: string;
  readonly M: number;
  readonly N: number;
  readonly K: number;
}
export interface FeatureSource {
  readonly features?: { has(name: string): boolean };
  readonly limits?: Readonly<Partial<CoreLimits>>;
  /** GPUAdapter.info / GPUDevice.adapterInfo: Chrome lists `subgroupMatrixConfigs` (SubgroupMatrixConfigInfo[]) there. */
  readonly info?: object;
  readonly adapterInfo?: object;
}
export declare const SUBGROUP_MATRIX_FEATURE: 'chromium-experimental-subgroup-matrix';
export declare function hasSubgroupMatrixF32(adapterOrDevice: FeatureSource | null | undefined): boolean;
export declare function detectFeatures(adapterOrDevice: FeatureSource | null | undefined): CoreFeatures;
export declare function requestCoreDevice(adapter: GPUAdapter, options?: {
  f16?: boolean; subgroups?: boolean; timestamps?: boolean; label?: string;
  /** Also request the experimental subgroup-matrix feature when usable (default false). */
  subgroupMatrix?: boolean;
}): Promise<{ device: GPUDevice; features: CoreFeatures }>;

/** The engine status contract (blocks/transformers-js/tf_status.js). */
export interface EngineStatus {
  accelerated: boolean;
  path: string;
  reason: string | null;
  reasons: string[];
}
export interface LostInfo {
  readonly reason?: string;
  readonly message?: string;
}
export declare function lostReason(info: LostInfo | null | undefined): string;
export declare function fallbackStatus(reasons?: readonly (string | null | undefined | false)[] | null, path?: string):
  EngineStatus & { accelerated: false; reason: string };
export declare function acceleratedStatus<E extends object = {}>(extra?: E): E & EngineStatus & { accelerated: true; path: 'tinyfused'; reason: null };
/** On `device.lost`, an accelerated `status` turns into the fallback in place, then `onLost(info)` runs. */
export declare function watchDeviceLost(
  device: { readonly lost: Promise<GPUDeviceLostInfo> } | null | undefined,
  status: EngineStatus | null | undefined,
  onLost?: (info: GPUDeviceLostInfo) => void,
  originalPath?: string,
): void;

export interface ArenaSlice {
  readonly buffer: GPUBuffer;
  /** A multiple of the arena's alignment. */
  readonly offset: number;
  readonly size: number;
  readonly generation: number;
}
export interface ScratchArenaOptions {
  /** Default: the device's minStorageBufferOffsetAlignment, else 256. Must be a power of two. */
  alignment?: number;
  initialBytes?: number;
  label?: string;
  usage?: GPUBufferUsageFlags;
}
/** One storage buffer, bump-allocated per forward, grown to the high-water mark. */
export declare class ScratchArena {
  constructor(device: GPUDevice, options?: ScratchArenaOptions);
  readonly device: GPUDevice;
  readonly alignment: number;
  readonly usage: number;
  readonly label: string;
  readonly buffer: GPUBuffer | null;
  readonly capacity: number;
  readonly cursor: number;
  readonly highWater: number;
  /** Changes whenever the buffer or the next forward's slice layout changes. */
  readonly generation: number;
  /** Buffers created so far. */
  readonly allocations: number;
  readonly destroyed: boolean;
  /** Set when destroy() was given why the device ended. */
  readonly lost?: string | LostInfo;
  /** Throws DeviceLostError after destroy(lost), a plain Error after destroy(). */
  alloc(bytes: number): ArenaSlice;
  /** Start a new forward. */
  reset(): void;
  /** Free every buffer; `lost` marks the destruction as a device loss. */
  destroy(lost?: string | LostInfo): void;
}

/** Bind groups keyed by (shapeKey, slot, arena generation). */
export declare class BindGroupCache<G = GPUBindGroup> {
  readonly created: number;
  readonly size: number;
  key(shapeKey: string, slot?: number, generation?: number): string;
  get(shapeKey: string, slot: number, generation: number, make: () => G): G;
  clear(): void;
}

export interface CompilationMessage {
  type: GPUCompilationMessageType;
  line: number;
  col: number;
  message: string;
}
/** Throws on any WGSL error (with line numbers); returns every message otherwise. */
export declare function checkCompilation(module: GPUShaderModule, name?: string): Promise<CompilationMessage[]>;

export interface PipelineSource {
  readonly name: string;
  readonly code: string;
  readonly entryPoint: string;
}
export declare class PipelineCache {
  constructor(device: GPUDevice);
  readonly device: GPUDevice;
  readonly compiled: number;
  get(spec: PipelineSource): Promise<GPUComputePipeline>;
  clear(): void;
}

export interface CommandBatchStats {
  dispatches: number;
  passes: number;
  copies: number;
  submits: number;
}
export interface CommandBatchOptions {
  label?: string;
  /** Used for the first compute pass (e.g. timestampWrites). */
  passDescriptor?: GPUComputePassDescriptor;
  /** Runs once when the batch is submitted or discarded (GpuContext uses it to release the context). */
  onClose?: (batch: CommandBatch) => void;
  /** Called before every op; throws (DeviceLostError) to refuse work on a lost device. GpuContext sets it. */
  assertLive?: () => void;
}
/** One encoder and one queue.submit() per forward. */
export declare class CommandBatch {
  constructor(device: GPUDevice, options?: CommandBatchOptions);
  readonly device: GPUDevice;
  readonly encoder: GPUCommandEncoder;
  readonly stats: Readonly<CommandBatchStats>;
  readonly submitted: boolean;
  readonly discarded: boolean;
  /** submitted or discarded: the batch records nothing more. */
  readonly closed: boolean;
  dispatch(pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, grid: readonly [x: number, y?: number, z?: number]): this;
  /** Closes the open pass. Source and destination must be different buffers. */
  copy(src: GPUBuffer, srcOffset: number, dst: GPUBuffer, dstOffset: number, size: number): this;
  withEncoder(fn: (encoder: GPUCommandEncoder) => void): this;
  submit(): CommandBatchStats;
  /** Abandon a forward that failed before submit(): nothing reaches the queue. Idempotent; a no-op after submit(). */
  discard(): void;
}

/** Per-engine state on one device; torn down on device loss. */
export declare class GpuContext {
  constructor(device: GPUDevice, options?: { status?: EngineStatus; onLost?: (info: GPUDeviceLostInfo) => void; alignment?: number });
  readonly device: GPUDevice;
  readonly status: EngineStatus;
  readonly lost: LostInfo | null;
  readonly features: CoreFeatures;
  readonly pipelines: PipelineCache;
  readonly bindGroups: BindGroupCache;
  readonly arena: ScratchArena;
  /** Throws DeviceLostError after a loss or a refused call. */
  assertLive(): void;
  teardown(): void;
  /** assertLive, reset the arena, start a CommandBatch. One forward at a time: throws while the previous batch is
   *  neither submitted nor discarded. */
  batch(options?: CommandBatchOptions): CommandBatch;
  dispose(): void;
}

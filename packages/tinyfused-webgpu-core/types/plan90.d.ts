// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/plan90: Plan-90 15-family WASM SIMD128 and WebGPU WGSL engines.
import type { GpuContext } from './runtime.js';
import type { Plan90Family, Plan90Inputs, Plan90WavOutput, TfwWeights } from './plan90_wasm.js';
export * from './plan90_wasm.js';
export declare function createTableTransformerWebGpu(
  device: GPUDevice, weights: Uint8Array
): Promise<import('./plan90_wasm.js').TableTransformerRunner>;
export declare function createWhisperTinyWebGpu<T extends import('./plan90_wasm.js').WhisperTinyStage>(
  device: GPUDevice, weights: Uint8Array, stage: T
): Promise<import('./plan90_wasm.js').WhisperTinyRunner<T> & {
  /** Optional WebGPU decoder mode. Enable once after batch KV and last logits,
   * before the first run. For two aligned prefixes only the changed row restarts. */
  enablePartialKV?: T extends 'decoder' ? () => true : never;
}>;
export declare function createBarkSmallWebGpu<T extends import('./plan90_wasm.js').BarkSmallStage>(
  device: GPUDevice, bytes: Uint8Array, stage: T
): Promise<import('./plan90_wasm.js').BarkSmallRunner<T>>;
export declare function createTrellisSsflowWebGpu(
  device: GPUDevice, graph: Uint8Array, weights: Uint8Array
): Promise<import('./plan90_wasm.js').TrellisSsflowRunner>;

export interface GpuTensor {
  buf: GPUBuffer;
  len: number;
}

export declare class WebGpuPlan90Ops {
  readonly device: GPUDevice;
  readonly ctx: GpuContext;
  readonly destroyed: boolean;
  ready: boolean;
  /** Number of dispatches submitted since construction, including failed readbacks. */
  totalDispatches: number;
  /** True when shared attention and standard tiled linear are available for Chronos Bolt. */
  readonly chronosBoltReady: boolean;
  /** Requires initialized operations, shared attention and standard tiled linear.
   * Pass false to disable. Resolves to false when disabled or unsupported. */
  setChronosBoltFused(enabled?: boolean): Promise<boolean>;
  readonly chronosBoltFusedReady: boolean;
  /** Enable single-query cross-attention after setChronosBoltFused succeeds.
   * Pass false to keep the fused schedule without this optimization. */
  setChronosBoltDirect(enabled?: boolean): Promise<boolean>;
  readonly chronosBoltDirectReady: boolean;
  constructor(device: GPUDevice);
  init(): Promise<void>;
  /** Optionally select one unmasked flash variant, Whisper Tiny or FP32 AudioSet AST. */
  setSharedAttention(enabled: boolean, options?: { whisper?: boolean; ast?: boolean; sd?: boolean; sdOnline?: boolean }): Promise<void>;
  /** True when the optional SD attention pipeline is ready on this device. */
  readonly sdAttentionReady: boolean;
  /** Available after opting into SD online self attention and tiled cross attention. */
  readonly sdOnlineReady: boolean;
  /** Enable FP32 tiled feature and position convolutions. With tiled linear also
   * enabled, wavOrder uses packed tap-major Wav2Vec2 filters and post-GEMM bias. */
  setTiledConv(enabled: boolean, options?: { wavOrder?: boolean; wavFlash?: boolean; wavNcl?: boolean; wavWide?: boolean; wavK23?: boolean; wavResident?: boolean; wavFeature?: boolean }): Promise<void>;
  /** Requires all three flags and the compiled WebGPU variant. */
  readonly wavNclReady: boolean;
  /** Requires NCL and the wide FP32 projection pipeline. */
  readonly wavWideReady: boolean;
  readonly wavK23Ready: boolean;
  readonly wavResidentReady: boolean;
  readonly wavFeatureReady: boolean;
  /** Enable FP32 tiled projections. FLAN tiles are opt-in. The 6–24-row split-K variant requires both flags. */
  setTiledLinear(enabled: boolean, options?: { small?: boolean; flan?: boolean }): Promise<void>;
  upload(arr: Float32Array): GpuTensor;
  wF16(tfw: TfwWeights, name: string, count: number): GpuTensor;
  wF32(tfw: TfwWeights, name: string, count: number): GpuTensor;
  flushAndRead(t: GpuTensor): Promise<Float32Array>;
  /** Idempotently release operations and cached weights. The caller owns the GPU device. */
  destroy(): void;
}

type Plan90WebGpuOutput<F extends Plan90Family, Features extends boolean> =
  F extends 'wav2vec2' ? Plan90WavOutput<Features> :
  F extends 'ts_fm' ? Float32Array : Float32Array | Int32Array;
export type Plan90WebGpuRunner<F extends Plan90Family = Plan90Family> =
  <Features extends boolean = false>(tfw: TfwWeights, inputs: Plan90Inputs<F, Features>, ops: WebGpuPlan90Ops) =>
    Promise<Plan90WebGpuOutput<F, Features>>;

export declare const PLAN90_WEBGPU_ENGINES: {
  readonly [F in Plan90Family]: Plan90WebGpuRunner<F> &
    (F extends 'ts_fm' ? {
      readonly chronosBolt: true;
      readonly chronosBoltFused: true;
      readonly chronosBoltDirect: true;
    } : unknown)
};

export declare function runPlan90WebGpu<Features extends boolean = false>(
  family: 'wav2vec2',
  tfw: TfwWeights,
  inputs: Plan90Inputs<'wav2vec2', Features>,
  ops: WebGpuPlan90Ops,
): Promise<Plan90WavOutput<Features>>;
export declare function runPlan90WebGpu<F extends Plan90Family, Features extends boolean = false>(
  family: F,
  tfw: TfwWeights,
  inputs: Plan90Inputs<F, Features>,
  ops: WebGpuPlan90Ops,
): Promise<Plan90WebGpuOutput<F, Features>>;

/** One 1024 x 1024 frame. No device feature requests. */
export declare function supportsSam21Graph(device: GPUDevice): boolean;
export declare function createSam21Neck(device: GPUDevice, weights: Float32Array,
  layout: Record<string, [number, number[]]>, position: Float32Array): Promise<{
  /** Borrowed buffers valid until the next run or close. */
  run(image: Float32Array): Promise<GPUBuffer[]>;
  work(): { dispatches: number; submits: number };
  close(): Promise<void>;
}>;

/** SAM 2.1 Hiera Tiny with the fixed positive point at (480, 270). */
export declare function createSam21Complete(device: GPUDevice, weights: Float32Array,
  layout: Record<string, [number, number[]]>, position: Float32Array): Promise<{
  /** Independent CPU copy of three IoU scores followed by three 256 x 256 masks. */
  run(image: Float32Array): Promise<Float32Array>;
  work(): { dispatches: number; submits: number; decoderCalls: number };
  close(): Promise<void>;
}>;

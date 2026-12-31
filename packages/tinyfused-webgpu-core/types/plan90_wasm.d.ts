// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/plan90/wasm: DOM-free Plan-90 .tfw binary weight loader and WASM SIMD128 / scalar engines.
import type { SimdCore, SimdPath } from './wasm.js';

export type Plan90Family =
  | 'vit'
  | 'wav2vec2'
  | 'text_enc'
  | 't5bart'
  | 'asr_ext'
  | 'ts_fm'
  | 'cnn'
  | 'unet_sd'
  | 'llm_tts'
  | 'vocoder'
  | 'sam23'
  | 'detr_ext'
  | 'audio_ext'
  | 'swin_segformer'
  | 'trellis3d';

export interface TfwManifest {
  version?: number;
  arch?: string;
  model_type?: string;
  total_bytes?: number;
  config?: Record<string, unknown>;
  tensors?: Record<string, number>;
}

export declare function f16ArrayToF32(u16: Uint16Array): Float32Array;

export declare class TfwWeights {
  readonly bytes: Uint8Array;
  readonly buffer: ArrayBufferLike;
  readonly byteOffset: number;
  readonly manifest: TfwManifest;
  readonly config: Record<string, unknown>;
  readonly tensors: Record<string, number>;
  readonly arch: string;
  constructor(rawBytes: ArrayBuffer | Uint8Array, manifest: TfwManifest);
  has(name: string): boolean;
  offset(name: string): number;
  f16(name: string, count: number): Float32Array;
  f16Transient?(name: string, count: number): Float32Array;
  f32(name: string, count: number): Float32Array;
  i32(name: string, count: number): Int32Array;
}

export declare function erfAS(x: number): number;
export declare const geluExact: (x: number) => number;
export declare const geluTanh: (x: number) => number;
export declare const quickGelu: (x: number) => number;
export declare const silu: (x: number) => number;
export declare const sigmoid: (x: number) => number;
export declare const relu: (x: number) => number;
export declare function applyActVal(x: number, act: number): number;

/** Registered all-ones detector, normalized FP32 pixels [B,3,800,618]. */
export interface TableTransformerRunner {
  run(pixels: Float32Array, batch: number): Promise<{logits: Float32Array; pred_boxes: Float32Array}>;
  work(): {dispatches: number; submits: number; pages: number};
  close(): Promise<void>;
}
export declare function createTableTransformerWasm(weights: Uint8Array): Promise<TableTransformerRunner>;

export type WhisperTinyStage = 'encoder' | 'decoder';
export interface WhisperTinyRunner<T extends WhisperTinyStage> {
  /** Optional decoder capability. Request once before the first run.
   * Returns the largest batch with independent per-row key/value state. */
  enableBatchKV?: T extends 'decoder' ? () => 2 | 32 : never;
  /** Request once before the first run to project the final position only.
   * All prefix tokens still advance the attention state. */
  enableLastLogits?: T extends 'decoder' ? () => true : never;
  run(inputs: T extends 'encoder'
    ? { B: number; mel: Float32Array }
    : { B: number; L: number; tokens: Int32Array; hidden: Float32Array }
  ): Promise<Float32Array>;
  work(): { dispatches: number; submits: number; rows: number; starts: number; steps: number; incomplete?: true };
  close(): Promise<void>;
}
export declare function createWhisperTinyWasm<T extends WhisperTinyStage>(
  weights: Uint8Array, stage: T
): Promise<WhisperTinyRunner<T>>;

export type BarkSmallStage = 'semantic' | 'coarse' | 'fine' | 'codec';
interface BarkCausal {
  B: number; S: number; P: number; ids: Int32Array; past: Float32Array[];
}
export interface BarkSmallRunner<T extends BarkSmallStage> {
  run(data: T extends 'codec' ? {B: number; T: number; codes: Int32Array} :
    T extends 'fine' ? {B: number; ids: Int32Array; codebook: number} :
    T extends 'semantic' ? BarkCausal & {history: Int32Array} : BarkCausal
  ): Promise<T extends 'codec' ? {audio: Float32Array} :
    T extends 'fine' ? {logits: Float32Array} : {logits: Float32Array; present: Float32Array[]}>;
  work(): {dispatches: number; submits: number; runs: number};
  close(): Promise<void>;
}
export declare function createBarkSmallWasm<T extends BarkSmallStage>(
  bytes: Uint8Array, stage: T
): Promise<BarkSmallRunner<T>>;

/** One complete FP32 sparse structure flow forward, including all 24 transformer blocks. */
export interface TrellisSsflowRunner {
  run(data: {B: number; x: Float32Array; t: Float32Array; cond: Float32Array}): Promise<Float32Array>;
  work(): {dispatches: number; submits: number; runs: number};
  close(): Promise<void>;
}
export declare function createTrellisSsflowWasm(
  graph: Uint8Array, weights: Uint8Array
): Promise<TrellisSsflowRunner>;

export declare function createSam21CompleteWasm(
  weights: Float32Array, layout: Record<string, [number, number[]]>, position: Float32Array,
): Promise<{
  run(image: Float32Array): Promise<Float32Array>;
  work(): {dispatches: number; submits: 0; decoderCalls: number};
  close(): Promise<void>;
}>;

export declare class WasmPlan90Ops {
  readonly core: SimdCore;
  readonly path: SimdPath;
  readonly isSimd: boolean;
  /** Completed compute calls into the selected WebAssembly modules, across all runs. */
  readonly totalDispatches: number;
  /** True when batched QK and standard SIMD GEMM are enabled for Chronos Bolt. */
  readonly chronosBoltReady: boolean;
  /** True when the SD query panels were selected and SIMD GEMM is available. */
  readonly sdPanelReady: boolean;
  /** True while an SD panel instance has verified fused rounding at runtime. */
  readonly sdFmaReady: boolean;
  /** True when B1 SD self-attention has selected the SIMD softmax export. */
  readonly sdSoftmaxReady: boolean;
  /** True while all SD Winograd transforms and fused attention are ready. */
  readonly sdWinogradReady: boolean;
  /** batchedQk uses one GEMV per query. batchedGemm enables SIMD panels for aligned projections. packedGemm also packs 16 output channels for M >= 32.
   * wavFc1 packs only [164B, 768] x [3072, 768] speech projections with batchedGemm.
   * Choose at most one of sdPv and sdPanel for SD 1.5 on SIMD128 with batchedQk and batchedGemm.
   * sdFma requires sdPanel, batchedQk and batchedGemm. Throws if fused rounding is unavailable.
   * sdSoftmax additionally requires sdFma. Only B1 U-Net, full-resolution 4096-key panels.
   * sdWinograd requires sdSoftmax. SD 1.5 B1 only, with F(4,3) convolutions and fused QK/PV. */
  constructor(options?: { forceScalar?: boolean; batchedQk?: boolean; batchedGemm?: boolean; packedGemm?: boolean; wavFc1?: boolean; batchedConv?: boolean; longAttention?: boolean; sdPv?: boolean; sdPanel?: boolean; sdFma?: boolean; sdSoftmax?: boolean; sdWinograd?: boolean });
  destroy(): void;
  linear(
    x: Float32Array, w: Float32Array, b: Float32Array | null,
    M: number, K: number, N: number,
    wRowStride?: number, outCols?: number,
  ): Float32Array;
  layerNorm(
    x: Float32Array, g: Float32Array | null, b: Float32Array | null,
    rows: number, D: number, eps?: number,
  ): Float32Array;
  rmsNorm(
    x: Float32Array, g: Float32Array | null,
    rows: number, D: number, eps?: number, addOne?: boolean,
  ): Float32Array;
  groupNormNhwc(
    x: Float32Array, g: Float32Array, b: Float32Array,
    B: number, H: number, W: number, C: number, G: number,
    eps?: number, act?: number,
  ): Float32Array;
  conv2dNhwc(
    x: Float32Array, w: Float32Array, b: Float32Array | null,
    B: number, Hi: number, Wi: number, Ci: number, Co: number,
    kh: number, kw: number, sh?: number, sw?: number, ph?: number, pw?: number,
    dh?: number, dw?: number, act?: number,
  ): { data: Float32Array; H: number; W: number; C: number };
  dwConv2dNhwc(
    x: Float32Array, w: Float32Array, b: Float32Array | null,
    B: number, H: number, W: number, C: number,
    kh: number, kw: number, sh?: number, sw?: number, ph?: number, pw?: number, act?: number,
  ): { data: Float32Array; H: number; W: number; C: number };
  conv1dNcl(
    x: Float32Array, w: Float32Array, b: Float32Array | null,
    B: number, Ci: number, Li: number, Co: number,
    K: number, stride?: number, pad?: number, dilation?: number,
    groups?: number,
  ): { data: Float32Array; T: number };
  convTranspose1dNcl(
    x: Float32Array, w: Float32Array, b: Float32Array | null,
    B: number, Ci: number, Li: number, Co: number,
    K: number, stride: number, pad: number,
  ): { data: Float32Array; T: number };
  samAttention(
    q: Float32Array, k: Float32Array, v: Float32Array,
    B: number, Sq: number, Sk: number, H: number, Dh: number, scale: number,
  ): Float32Array;
  attention(
    q: Float32Array, k: Float32Array, v: Float32Array,
    B: number, Sq: number, Sk: number, Hq: number, Hkv: number, Dh: number, scale: number,
    options?: { causal?: boolean; biasFn?: ((batch: number, head: number, query: number, key: number) => number) | null },
  ): Float32Array;
  applyRope1d(
    x: Float32Array, B: number, S: number, H: number, Dh: number,
    theta?: number, posOffset?: number,
  ): void;
  istft(spec: Float32Array, win: Float32Array, B: number, T: number, nFft: number, hop: number): Float32Array;
}

export interface Plan90DetrOutput { cls: Float32Array; box: Float32Array }

/** Supports the headless Wav2Vec2Model call with returnFeatures: true. */
export declare const WAV2VEC2_BASE_OUTPUTS: true;
export interface Plan90WavFeatures {
  /** Encoder states in [batch, frames, hidden_dim] order. */
  last_hidden_state: Float32Array;
  /** Normalized features before projection in [batch, frames, channels] order. */
  extract_features: Float32Array;
}
export type Plan90Inputs<F extends Plan90Family, Features extends boolean = false> =
  Record<string, unknown> & { returnFeatures?: F extends 'wav2vec2' ? Features : unknown } &
  ([Features] extends [true] ? { returnFeatures: true } : unknown);
export type Plan90WavOutput<Features extends boolean> = Features extends true ? Plan90WavFeatures : Float32Array;
export type Plan90WasmOutput<F extends Plan90Family, Features extends boolean = false> =
  F extends 'wav2vec2' ? Plan90WavOutput<Features> :
  F extends 'detr_ext' ? Plan90DetrOutput : F extends 'llm_tts' ? Int32Array : Float32Array;
export type Plan90WasmRunner<F extends Plan90Family = Plan90Family> =
  <Features extends boolean = false>(tfw: TfwWeights, inputs: Plan90Inputs<F, Features>, ops: WasmPlan90Ops) =>
    Plan90WasmOutput<F, Features>;

export declare function runVitPlan90(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runWav2Vec2<Features extends boolean = false>(
  tfw: TfwWeights, inputs: Plan90Inputs<'wav2vec2', Features>, ops: WasmPlan90Ops,
): Plan90WavOutput<Features>;
export declare function runTextEncPlan90(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runT5Bart(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runAsrExt(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runTsFm(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runCnn(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runUnetSd(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runLlmTts(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Int32Array;
export declare function runVocoder(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runSam23(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runDetrExt(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Plan90DetrOutput;
export declare function runAudioExt(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runSwinSegformer(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;
export declare function runTrellis3d(tfw: TfwWeights, inputs: Record<string, unknown>, ops: WasmPlan90Ops): Float32Array;

export declare const PLAN90_WASM_ENGINES: {
  readonly [F in Plan90Family]: Plan90WasmRunner<F> & (F extends 'ts_fm' ? { readonly chronosBolt: true } : unknown)
};

export declare function runPlan90Wasm<Features extends boolean = false>(
  family: 'wav2vec2',
  tfw: TfwWeights,
  inputs: Plan90Inputs<'wav2vec2', Features>,
  options?: { forceScalar?: boolean; ops?: WasmPlan90Ops | null },
): Plan90WavOutput<Features>;
export declare function runPlan90Wasm<F extends Plan90Family, Features extends boolean = false>(
  family: F,
  tfw: TfwWeights,
  inputs: Plan90Inputs<F, Features>,
  options?: { forceScalar?: boolean; ops?: WasmPlan90Ops | null },
): Plan90WasmOutput<F, Features>;

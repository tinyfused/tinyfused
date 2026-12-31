// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/wgsl: WGSL kernel generators and host-side packers. DOM-free.
import type { KernelSpec, Precision } from './common.js';
export * from './common.js';

// ---------------------------------------------------------------- GEMM

export type Epilogue = 'NONE' | 'BIAS' | 'BIAS_GELU' | 'BIAS_SILU' | 'BIAS_RELU' | 'BIAS_RESIDUAL_ADD' | 'BIAS_GELU_TANH' | 'BIAS_QUICK_GELU';
export declare const EPILOGUE_HELPERS: Readonly<Partial<Record<Epilogue, string>>>;
export declare const EPILOGUES: readonly Epilogue[];
export type GemmTileName = 'large' | 'small';
export interface GemmTile {
  readonly BM: number;
  readonly BN: number;
  readonly BK: number;
  readonly TM: number;
  readonly TN: number;
}
export declare const GEMM_TILES: Readonly<Record<GemmTileName, GemmTile>>;
/** A subgroup-matrix tile: workgroup BM × BN × BK, each subgroup an SM × SN block of 8×8 f32 result matrices. */
export interface GemmSubgroupMatrixTile {
  readonly BM: number;
  readonly BN: number;
  readonly BK: number;
  readonly SM: number;
  readonly SN: number;
}
export declare const GEMM_SGMAT_TILES: Readonly<Record<GemmTileName, GemmSubgroupMatrixTile>>;
export declare function pickGemmTile(M: number, N: number): GemmTileName;
export type GemmParams = {
  M: number; N: number; K: number; batch: number;
  strideA: number; strideB: number; strideC: number; strideR: number;
};
/** B operand storage: dense [K, N], or a Q8_0 / Q4_0 [N, K] weight packed by quantizeQ8_0 / quantizeQ4_0. */
export type GemmWeights = 'dense' | 'q8_0' | 'q4_0';
export declare const GEMM_WEIGHTS: readonly GemmWeights[];
/** `tile` is the tile name, or `BMxBNxBK_TMxTN` / `BMxBNxBK_SMxSN` for a custom tile object. `weights` is set for the quantized kernels only. */
export type GemmVariant = Readonly<{ precision: Precision; epilogue: Epilogue; tile: GemmTileName | (string & {}); aligned: boolean; subgroupMatrix?: true; weights?: 'q8_0' | 'q4_0' }>;
export interface GemmOptions {
  precision?: Precision;
  epilogue?: Epilogue;
  /** A tile name or a custom tile (GemmTile for the portable path, GemmSubgroupMatrixTile with `subgroupMatrix`). */
  tile?: GemmTileName | GemmTile | GemmSubgroupMatrixTile;
  /** vec4 loads of A and B: needs K, N and the A / B strides to be multiples of 4 (quantized weights: A only, K and strideA). */
  aligned?: boolean;
  /**
   * Use the subgroup-matrix kernel (f32 8×8×8 multiply-accumulate). Needs a device with the experimental
   * 'chromium-experimental-subgroup-matrix' feature and 'subgroups' (CoreFeatures.subgroupMatrix). Default false.
   */
  subgroupMatrix?: boolean;
  /**
   * Weight-only quantized B (default 'dense'): 'q8_0' (gemm_q8) / 'q4_0' (gemm_q4) bind `qs` and `scales` (a
   * QuantizedMatrix of W [N, K]) instead of `b`, C = epilogue(A · Wᵀ). Needs K % 32 == 0.
   */
  weights?: GemmWeights;
}
export declare function gemmKernel(options?: GemmOptions): KernelSpec<GemmParams, GemmVariant>;
/** gemmKernel({ ...options, weights: 'q8_0' }). */
export declare function gemmQ8Kernel(options?: Omit<GemmOptions, 'weights'>): KernelSpec<GemmParams, GemmVariant>;
/** gemmKernel({ ...options, weights: 'q4_0' }). */
export declare function gemmQ4Kernel(options?: Omit<GemmOptions, 'weights'>): KernelSpec<GemmParams, GemmVariant>;
export declare function gemmParams(shape: {
  M: number; N: number; K: number; batch?: number;
  /** With quantized `weights`, strideB counts weights of the packed matrix (a multiple of 32; 0 shares it). */
  strideA?: number; strideB?: number; strideC?: number; strideR?: number; aligned?: boolean; weights?: GemmWeights;
}): GemmParams;
/** True when the shape may use `aligned: true`. */
export declare function gemmAligned(shape: { M: number; N: number; K: number; strideA?: number; strideB?: number; weights?: GemmWeights }): boolean;

// ---------------------------------------------------------------- GEMV and weight packing

export type GemvFormat = 'f32' | 'f16' | 'q8_0' | 'q4_0';
export type QuantFormat = 'q8_0' | 'q4_0';
export declare const GEMV_FORMATS: readonly GemvFormat[];
/** Weights per quantization block. */
export declare const QK: 32;
export type GemvParams = { N: number; K: number; rowsPerY: number; hasBias: number };
export type GemvVariant = Readonly<{ format: GemvFormat; precision: Precision; subgroups: boolean; wg: number; rows: number }>;
export interface GemvOptions {
  format?: GemvFormat;
  subgroups?: boolean;
  /** Workgroup size, a power of two. */
  wg?: number;
  rows?: number;
  /** Storage type of x, y and bias (default f16 for the f16 format, else f32). */
  precision?: Precision;
}
export declare function gemvKernel(options?: GemvOptions): KernelSpec<GemvParams, GemvVariant>;
export declare function gemvParams(shape: { N: number; K: number; format?: GemvFormat; hasBias?: boolean; rows?: number }): GemvParams;
/** A packed [N, K] matrix in the exact layout the GEMV shader reads. */
export interface QuantizedMatrix<F extends QuantFormat = QuantFormat> {
  qs: Uint32Array;
  /** binary16 block scales, two per u32 (even block in the low half). */
  scales: Uint32Array;
  N: number;
  K: number;
  format: F;
}
export declare function packQ8_0(w: ArrayLike<number>, N: number, K: number): QuantizedMatrix<'q8_0'>;
export declare function packQ4_0(w: ArrayLike<number>, N: number, K: number): QuantizedMatrix<'q4_0'>;
/** A packed matrix plus byte views of the same storage (no copies). */
export interface QuantizedWeights<F extends QuantFormat = QuantFormat> extends QuantizedMatrix<F> {
  /** Little-endian bytes of qs: Q8_0 byte n·K + k is the int8 code of W[n][k]; Q4_0 byte (n·K + k) / 2 holds it as q + 8, even k in the low nibble. */
  bytes: Uint8Array;
  /** The binary16 scale of each group of 32 weights along K (group (n·K + k) / 32). */
  scaleBits: Uint16Array;
}
/** Quantize W [N, K] (row-major) for gemm_q8 / the q8_0 GEMV. Throws unless K % 32 == 0. */
export declare function quantizeQ8_0(w: ArrayLike<number>, N: number, K: number): QuantizedWeights<'q8_0'>;
/** Quantize W [N, K] (row-major) for gemm_q4 / the q4_0 GEMV. Throws unless K % 32 == 0. */
export declare function quantizeQ4_0(w: ArrayLike<number>, N: number, K: number): QuantizedWeights<'q4_0'>;
/** The weights a packed matrix decodes to (exactly what the shader multiplies by). */
export declare function dequantize(matrix: QuantizedMatrix): Float32Array;

// ---------------------------------------------------------------- FlashAttention

export type HeadDim = 32 | 48 | 64 | 80 | 96 | 128;
export declare const HEAD_DIMS: readonly HeadDim[];
export declare const FA_SENTINEL: number;
/** K + V tile bytes the default Bc aims for (8192). */
export declare const FA_TILE_TARGET: number;
/** Workgroup bytes of a variant: K and V tiles, plus 4 · Bc mask bytes when `mask` (default true). */
export declare function faWorkgroupBytes(headDim: number, precision: Precision, bc: number, mask?: boolean): number;
/** Largest power-of-two Bc in [4, 32] with tiles within FA_TILE_TARGET and the whole footprint within `storage`. */
export declare function pickBc(headDim: number, precision: Precision, storage?: number, mask?: boolean): number;
/** 'heads': Q [B, Hq, S, D], K / V [B, Hkv, Skv, D], O like Q. 'tokens': token-major rows with strides / offsets (see FlashAttnTokens). */
export type FlashAttnLayout = 'heads' | 'tokens';
export declare const FA_LAYOUTS: readonly FlashAttnLayout[];
/** The 'tokens' layout, in elements (multiples of 4): Q row b·S + s at qRow · (b·S + s) + qOff, head h at + h·D; K / V
 *  rows at kvRow stride with offsets kOff / vOff; O row at oRow stride. A fused [B, S, (Hq + 2·Hkv)·D] projection binds
 *  as q, k and v with qRow = kvRow = (Hq + 2·Hkv)·D, qOff 0, kOff Hq·D, vOff (Hq + Hkv)·D. */
export type FlashAttnTokens = { qRow: number; kvRow: number; oRow: number; qOff: number; kOff: number; vOff: number };
export type FlashAttnParams = {
  S: number; Skv: number; Hq: number; Hkv: number; scaleLog2: number;
  causal: number; hasMask: number; pad0: number;
  /** Not a uniform: workgroup_id.z. */
  batch: number;
  /** The 'tokens' layout only: FlashAttnTokens in vec4 units. */
  qRow?: number; kvRow?: number; oRow?: number; qOff?: number; kOff?: number; vOff?: number; pad1?: number; pad2?: number;
};
export type FlashAttnVariant = Readonly<{ precision: Precision; headDim: HeadDim; br: number; bc: number; mask: boolean; bias?: true; layout?: 'tokens' }>;
export interface FlashAttnOptions {
  headDim: HeadDim;
  precision?: Precision;
  /** Query rows per workgroup (default 64). */
  br?: 16 | 32 | 64 | 128;
  /** Keys per shared-memory tile, a multiple of 4 (default: pickBc). */
  bc?: number;
  /** false: no key-padding mask (no mask tile); dispatch() then refuses params with hasMask. Default true. */
  mask?: boolean;
  /** true: an additive f32 score bias [Hq, S, Skv] (binding `attnBias`, shared by every batch). Default false. */
  bias?: boolean;
  /** The device's maxComputeWorkgroupStorageSize (default 16384); Bc is chosen to fit it. */
  maxWorkgroupStorage?: number;
  /** Default 'heads'. 'tokens': params need flashAttnParams({ tokens }). */
  layout?: FlashAttnLayout;
}
export declare function flashAttnKernel(options: FlashAttnOptions): KernelSpec<FlashAttnParams, FlashAttnVariant>;
export declare function flashAttnParams(shape: {
  S: number; Skv?: number; Hq: number; Hkv?: number; headDim: number; batch?: number;
  scale?: number; causal?: boolean; hasMask?: boolean;
  /** Required by (and only by) the 'tokens' layout. */
  tokens?: FlashAttnTokens | null;
}): FlashAttnParams;

// ---------------------------------------------------------------- norms, RoPE, SwiGLU

export type NormParams = { rows: number; D: number; eps: number; rowsPerY: number };
export type NormVariant = Readonly<{ precision: Precision; residual: boolean; subgroups: boolean; wg: number; vec4: boolean }>;
export interface NormOptions {
  precision?: Precision;
  /** Fuse h = x + resid before the norm and write h to `hOut`. */
  residual?: boolean;
  subgroups?: boolean;
  wg?: number;
  /** vec4 loads / stores; requires D % 4 == 0 (dispatch throws otherwise). */
  vec4?: boolean;
}
export declare function normParams(shape: { rows: number; D: number; eps?: number }): NormParams;
export declare function layerNormKernel(options?: NormOptions): KernelSpec<NormParams, NormVariant>;
export declare function rmsNormKernel(options?: NormOptions): KernelSpec<NormParams, NormVariant>;
/** Whether `vec4: true` measured faster for the shape (D % 4 == 0; f16, or f32 below ~2M elements). */
export declare function pickNormVec4(shape: { rows: number; D: number; precision?: Precision }): boolean;

export type RopeStyle = 'half' | 'interleaved';
export declare const ROPE_STYLES: readonly RopeStyle[];
export type RopeParams = {
  tokens: number; heads: number; headDim: number; rotDim: number; log2Theta: number;
  pad0: number; pad1: number; pad2: number;
};
export declare function ropeKernel(options?: { precision?: Precision; style?: RopeStyle; dims?: 1 | 2 }):
  KernelSpec<RopeParams, Readonly<{ precision: Precision; style: RopeStyle; dims: 1 | 2 }>>;
export declare function ropeParams(shape: { tokens: number; heads: number; headDim: number; rotDim?: number; theta?: number; dims?: 1 | 2 }): RopeParams;

export type SwigluLayout = 'split' | 'concat';
export type SwigluParams = { M: number; F: number; pad0: number; pad1: number };
/** `vec4`: one invocation per 4 outputs; requires F % 4 == 0 (dispatch throws otherwise). */
export type SwigluAct = 'silu' | 'gelu';
export declare function swigluKernel(options?: { precision?: Precision; layout?: SwigluLayout; vec4?: boolean; act?: SwigluAct }):
  KernelSpec<SwigluParams, Readonly<{ precision: Precision; layout: SwigluLayout; vec4: boolean; act?: 'gelu' }>>;
export declare function swigluParams(shape: { M: number; F: number }): SwigluParams;
/** Whether `vec4: true` measured faster for the shape (F % 4 == 0; below ~1M elements, or f16 concat). */
export declare function pickSwigluVec4(shape: { M: number; F: number; layout?: SwigluLayout; precision?: Precision }): boolean;

// ---------------------------------------------------------------- vision

export type PatchEmbedParams = { B: number; C: number; H: number; W: number; E: number; patchSize: number; hasPos: number; pad0: number };
/** 'direct': one invocation per output (tiny images); 'small' / 'large': implicit GEMM with 32 × 32 / 64 × 64 tiles. */
export type PatchEmbedTile = 'direct' | GemmTileName;
export interface PatchEmbedOptions {
  precision?: Precision;
  /** Default 'small'; pickPatchEmbedTile(shape) gives the measured best for a shape. */
  tile?: PatchEmbedTile;
  /** Subgroup-matrix implicit GEMM (tile 'small' / 'large' only); see GemmOptions.subgroupMatrix. */
  subgroupMatrix?: boolean;
}
export type PatchEmbedVariant = Readonly<{ precision: Precision; tile: PatchEmbedTile; subgroupMatrix?: true }>;
export declare function patchEmbedKernel(options?: PatchEmbedOptions): KernelSpec<PatchEmbedParams, PatchEmbedVariant>;
export declare function pickPatchEmbedTile(shape: { B?: number; H: number; W: number; E: number; patch: number }): PatchEmbedTile;
export declare function patchEmbedParams(shape: { B?: number; C: number; H: number; W: number; E: number; patch: number; hasPos?: boolean }): PatchEmbedParams;

export type DepthwiseConvParams = {
  B: number; C: number; H: number; W: number; K: number; stride: number; pad: number; Ho: number; Wo: number;
  pad0: number; pad1: number; pad2: number;
};
/** `tiled`: 16 × 16 output tiles with the input halo in shared memory (stride 1, K ≤ 7); default false (flat). */
export declare function depthwiseConvKernel(options?: { precision?: Precision; tiled?: boolean }): KernelSpec<DepthwiseConvParams, Readonly<{ precision: Precision; tiled: boolean }>>;
/** Whether `tiled: true` measured faster for the shape (stride 1, K 5 or 7). */
export declare function pickDepthwiseTiled(shape: { K?: number; stride?: number }): boolean;
export declare function depthwiseConvParams(shape: { B?: number; C: number; H: number; W: number; K?: number; stride?: number; pad?: number }): DepthwiseConvParams;

export type ResizeMode = 'nearest' | 'bilinear' | 'bilinear_align_corners';
export declare const RESIZE_MODES: readonly ResizeMode[];
export type ResizeParams = { planes: number; H: number; W: number; Ho: number; Wo: number; pad0: number; pad1: number; pad2: number };
export declare function resizeKernel(options?: { precision?: Precision; mode?: ResizeMode }): KernelSpec<ResizeParams, Readonly<{ precision: Precision; mode: ResizeMode }>>;
export declare function resizeParams(shape: { planes: number; H: number; W: number; Ho: number; Wo: number }): ResizeParams;

export type Matrix = readonly (readonly number[])[];
export declare const WINOGRAD_BT: Matrix;
export declare const WINOGRAD_G: Matrix;
export declare const WINOGRAD_G_SCALE: readonly number[];
export declare const WINOGRAD_AT: Matrix;
/** U [36][Cout][Cin] from weights [Cout, Cin, 3, 3], FP64. */
export declare function winogradWeights(w: ArrayLike<number>, Cout: number, Cin: number): Float64Array;
export type WinogradShape = { B: number; C: number; H: number; W: number; Cout: number; T: number; tilesY: number; tilesX: number };
export interface WinogradPlan {
  B: number; C: number; H: number; W: number; Cout: number; tilesY: number; tilesX: number; T: number;
  /** Element counts of x, U, V, M and y. */
  elements: { x: number; U: number; V: number; M: number; y: number };
  input: WinogradShape;
  gemm: GemmParams;
  output: WinogradShape;
  /** C % 4 == 0 and T % 4 == 0: winogradKernels({ aligned: true }) may be used for this shape. */
  aligned: boolean;
}
export declare function winogradPlan(shape: { B?: number; C: number; H: number; W: number; Cout: number }): WinogradPlan;
export type WinogradVariant = Readonly<{ precision: Precision; intermediate: Precision }>;
export interface WinogradKernels {
  /** Storage type of U, V and M. */
  intermediate: Precision;
  input: KernelSpec<WinogradShape, WinogradVariant>;
  gemm: KernelSpec<GemmParams, GemmVariant>;
  output: KernelSpec<WinogradShape, WinogradVariant>;
}
export declare function winogradKernels(options?: {
  precision?: Precision; tile?: GemmTileName; intermediate?: Precision;
  /** vec4 operand loads in the batched GEMM; only when winogradPlan(shape).aligned (the gemm dispatch throws otherwise). */
  aligned?: boolean;
  /** Subgroup-matrix batched GEMM (needs the chromium-experimental-subgroup-matrix feature and an f32 8×8×8 config). */
  subgroupMatrix?: boolean;
}): WinogradKernels;

// ---------------------------------------------------------------- fused single-pass kernels

export type ImagePreprocessParams = {
  outW: number; outH: number; invOutW: number; invOutH: number; valueScale: number; bgr: number; pad0: number; pad1: number;
  mean0: number; mean1: number; mean2: number; pad2: number; invStd0: number; invStd1: number; invStd2: number; pad3: number;
};
/**
 * texture_2d<f32> -> bilinear resize (half-pixel, align_corners=False, no antialias) -> (rgb · valueScale − mean) / std
 * (optional BGR) -> NCHW [3, outH, outW]. The source extent is textureDimensions of the bound texture.
 * Bindings: src (texture view), out.
 */
export declare function imagePreprocessKernel(options?: { precision?: Precision }): KernelSpec<ImagePreprocessParams, Readonly<{ precision: Precision }>>;
export declare function imagePreprocessParams(shape: {
  outW: number; outH: number;
  mean?: readonly [number, number, number] | readonly number[]; std?: readonly [number, number, number] | readonly number[];
  valueScale?: number; bgr?: boolean;
}): ImagePreprocessParams;

export type NormKind = 'layernorm' | 'rmsnorm';
export declare const NORM_KINDS: readonly NormKind[];
export type FusedNormParams = { rows: number; D: number; eps: number; rowsPerY: number };
export type FusedNormVariant = Readonly<{
  precision: Precision; norm: NormKind; residual: boolean; bias: boolean; beta: boolean; hOut: boolean; vectorized: boolean;
  subgroups: boolean; wg: number; maxD: number;
}>;
export interface FusedNormOptions {
  precision?: Precision;
  norm?: NormKind;
  /** h = x (+ bias) + resid (default true). */
  residual?: boolean;
  /** Add a per-column bias to x before the residual (pre-norm bias). */
  bias?: boolean;
  /** Add a per-column beta after the norm (default: true for layernorm, false for rmsnorm). */
  beta?: boolean;
  /** Write h to `hOut` (default: residual). */
  hOut?: boolean;
  /** vec4 bindings (D % 4 == 0, default true); false takes any D. */
  vectorized?: boolean;
  subgroups?: boolean;
  /** Workgroup size: 32, 64 (default), 128 or 256. */
  wg?: 32 | 64 | 128 | 256;
  /** Row width held in registers (default 1024, multiple of 4); wider rows stream the rest. */
  maxD?: number;
}
/**
 * Single-pass residual + bias + LayerNorm / RMSNorm (+ beta). Bindings: x, y, gamma, beta?, resid?, bias?, hOut?
 * (the names and order of layerNormKernel({ residual })).
 */
export declare function fusedResidualNormKernel(options?: FusedNormOptions): KernelSpec<FusedNormParams, FusedNormVariant>;
export declare function fusedResidualNormParams(shape: { rows: number; D: number; eps?: number }): FusedNormParams;

export type QkvRopeParams = {
  tokens: number; S: number; Hq: number; Hkv: number; headDim: number; rotDim: number;
  maxSeq: number; posOffset: number; log2Theta: number; pad0: number; pad1: number; pad2: number;
};
/** Packed QKV -> rotated Q [B, Hq, S, D] + K / V cache scatter at posOffset. Bindings: qkv, q, kCache, vCache, pos. */
export declare function fusedQkvRopeKernel(options?: { precision?: Precision; style?: RopeStyle; dims?: 1 | 2 }):
  KernelSpec<QkvRopeParams, Readonly<{ precision: Precision; style: RopeStyle; dims: 1 | 2 }>>;
export declare function fusedQkvRopeParams(shape: {
  B?: number; S: number; Hq: number; Hkv?: number; headDim: number; rotDim?: number; maxSeq: number; posOffset?: number; theta?: number; dims?: 1 | 2;
}): QkvRopeParams;

// ---------------------------------------------------------------- Plan-90 generic WGSL compute kernels

export interface Plan90WgslSpec {
  readonly key: string;
  readonly name?: string;
  readonly entryPoint: string;
  readonly code: string;
}
// Factory results carry a pipeline label. Existing user-supplied specs can omit it.
type GeneratedPlan90WgslSpec = Plan90WgslSpec & { readonly name: string };
export declare function p90BoltSpecs(): {
  boltLinearRes: GeneratedPlan90WgslSpec;
  boltLinearTiledRes: GeneratedPlan90WgslSpec & { tileM: number; tileN: number; tileK: number; workgroupBytes: number };
  boltQkvShared: GeneratedPlan90WgslSpec & { lanes: number; maxKeys: number; workgroupBytes: number };
  boltKvShared: GeneratedPlan90WgslSpec & { lanes: number; maxKeys: number; workgroupBytes: number };
};
/** wavWide uses [K,N] weights and requires tiled and biasLast. */
export declare function p90LinearSpec(options?: { tiled?: boolean; small?: boolean; flan?: boolean; biasLast?: boolean; wavWide?: boolean }): GeneratedPlan90WgslSpec;
export declare function p90NormSpec(): GeneratedPlan90WgslSpec;
/** NCL layout requires one group per channel (groups = C). Defaults to NHWC. */
export declare function p90GroupNormSpec(options?: { ncl?: boolean }): GeneratedPlan90WgslSpec;
export declare function p90AttentionSpec(options?: { shared?: boolean; whisper?: boolean; ast?: boolean; sd?: boolean }): GeneratedPlan90WgslSpec;
export declare function p90Conv2dNhwcSpec(): GeneratedPlan90WgslSpec;
export declare function p90CnnConv2dSpec(): GeneratedPlan90WgslSpec;
export declare function p90CnnPoolSpec(): GeneratedPlan90WgslSpec;
export declare function p90Conv1dNclSpec(options?: { tiled?: 2 | 3 | 128; wavOrder?: boolean; wavK23?: boolean }): GeneratedPlan90WgslSpec;
export declare function p90ElemSpec(): GeneratedPlan90WgslSpec;
export declare function p90RopeSpec(): GeneratedPlan90WgslSpec;
export declare function p90MsDeformSpec(): GeneratedPlan90WgslSpec;
export declare function p90IstftSpec(): GeneratedPlan90WgslSpec;
export declare function p90SpatialMiscSpec(): GeneratedPlan90WgslSpec;
export declare const PLAN90_WGSL_SPECS: Readonly<{
  linear: typeof p90LinearSpec;
  norm: typeof p90NormSpec;
  groupNorm: typeof p90GroupNormSpec;
  attention: typeof p90AttentionSpec;
  conv2d: typeof p90Conv2dNhwcSpec;
  cnnConv2d: typeof p90CnnConv2dSpec;
  cnnPool: typeof p90CnnPoolSpec;
  conv1d: typeof p90Conv1dNclSpec;
  elem: typeof p90ElemSpec;
  rope: typeof p90RopeSpec;
  msDeform: typeof p90MsDeformSpec;
  istft: typeof p90IstftSpec;
  spatial: typeof p90SpatialMiscSpec;
}>;

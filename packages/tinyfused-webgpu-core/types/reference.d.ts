// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/reference: CPU references (f64 math, Float32Array results) for every kernel. DOM-free.
import type { Epilogue, NormKind, ResizeMode, RopeStyle, SwigluLayout } from './wgsl.js';

export type Floats = ArrayLike<number>;
export declare function erf(x: number): number;
export declare function gelu(x: number): number;
export declare function silu(x: number): number;
export declare function geluTanh(x: number): number;
export declare function quickGelu(x: number): number;
export declare function gemmRef(A: Floats, B: Floats, o: { M: number; N: number; K: number; epilogue?: Epilogue; bias?: Floats; resid?: Floats }): Float32Array;
export declare function gemvRef(W: Floats, x: Floats, o: { N: number; K: number; bias?: Floats }): Float32Array;
export declare function attentionRef(q: Floats, k: Floats, v: Floats, o: {
  B?: number; Hq: number; Hkv?: number; S: number; Skv?: number; D: number;
  causal?: boolean; keyMask?: Floats | null; scale?: number; bias?: Floats | null;
}): Float32Array;
export declare function layerNormRef(x: Floats, o: { rows: number; D: number; gamma: Floats; beta: Floats; eps?: number; resid?: Floats }): { y: Float32Array; h: Float32Array };
export declare function rmsNormRef(x: Floats, o: { rows: number; D: number; gamma: Floats; eps?: number; resid?: Floats }): { y: Float32Array; h: Float32Array };
export declare function ropeRef(x: Floats, pos: Floats, o: { tokens: number; heads: number; headDim: number; rotDim?: number; theta?: number; style?: RopeStyle; dims?: 1 | 2 }): Float32Array;
export declare function swigluRef(gate: Floats, up: Floats | null, o: { M: number; F: number; layout?: SwigluLayout; act?: 'silu' | 'gelu' }): Float32Array;
export declare function conv2dRef(x: Floats, w: Floats, bias: Floats | null, o: { B?: number; C: number; H: number; W: number; Cout: number; K?: number; stride?: number; pad?: number }): Float32Array;
export declare function winogradRef(x: Floats, w: Floats, bias: Floats | null, o: { B?: number; C: number; H: number; W: number; Cout: number }): Float32Array;
export declare function depthwiseRef(x: Floats, w: Floats, bias: Floats, o: { B?: number; C: number; H: number; W: number; K?: number; stride?: number; pad?: number }): Float32Array;
export declare function patchEmbedRef(x: Floats, w: Floats, bias: Floats, posEmbed: Floats | null, o: { B?: number; C: number; H: number; W: number; E: number; patch: number }): Float32Array;
export declare function resizeRef(x: Floats, o: { planes: number; H: number; W: number; Ho: number; Wo: number; mode?: ResizeMode }): Float32Array;
export declare function imagePreprocessRef(rgba: Floats, o: {
  srcW: number; srcH: number; outW: number; outH: number; mean?: readonly number[]; std?: readonly number[]; valueScale?: number; bgr?: boolean;
}): Float32Array;
/** h = (x + bias) + resid rounded to f32 per add (the kernel's order); the norm in f64 with exact centring. */
export declare function fusedResidualNormRef(x: Floats, o: {
  rows: number; D: number; gamma: Floats; beta?: Floats; bias?: Floats; resid?: Floats; eps?: number; norm?: NormKind;
}): { y: Float32Array; h: Float32Array };
export declare function fusedQkvRopeRef(qkv: Floats, pos: Floats, o: {
  B?: number; S: number; Hq: number; Hkv?: number; headDim: number; rotDim?: number; maxSeq: number; posOffset?: number;
  theta?: number; style?: RopeStyle; dims?: 1 | 2; kCache?: Floats; vCache?: Floats;
}): { q: Float32Array; kCache: Float32Array; vCache: Float32Array };
export declare function dotF32(a: Floats, b: Floats): number;
export declare function gemvF32(w: Float32Array, x: Floats, rows: number, cols: number): Float32Array;
export declare function conv1dF32(x: Floats, w: Floats): Float32Array;
export declare function layerNormF32(x: Floats, g: Floats, b: Floats, eps?: number): Float32Array;
export declare function dftRef(re: Floats, im: Floats): { re: Float64Array; im: Float64Array };
export declare function fftF32(re: Floats, im: Floats, twiddles: Floats): { re: Float32Array; im: Float32Array };
export declare function maxAbsErr(a: Floats, b: Floats): number;

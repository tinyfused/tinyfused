// SPDX-License-Identifier: MIT
// @tinyfused/webgpu-core/wasm: the WASM SIMD128 core (scalar fallback, same ABI). DOM-free.

export type SimdPath = 'simd128' | 'scalar';
export type Floats = ArrayLike<number>;

export interface SimdCore {
  /** Which module runs: 'simd128' or the scalar fallback. */
  readonly path: SimdPath;
  /** The raw instance exports (pointers are byte offsets into `memory`). */
  readonly exports: Readonly<Record<string, unknown>>;
  readonly memory: { readonly buffer: ArrayBuffer; grow(deltaPages: number): number };
  /** True when the SIMD128 module is the one running. */
  simd(): boolean;
  dot(a: Floats, b: Floats): number;
  /** y[r] = dot(W[r, :], x), W row-major [rows, cols]. */
  gemv(w: Floats, x: Floats, rows: number, cols: number): Float32Array;
  /** Valid cross-correlation: x.length − w.length + 1 outputs. */
  conv1d(x: Floats, w: Floats): Float32Array;
  layernorm(x: Floats, gamma: Floats, beta: Floats, eps?: number): Float32Array;
  /** In-place radix-2 DIT FFT of a power-of-two length (copies in, copies out). */
  fft(re: Floats, im: Floats, twiddles?: Floats): { re: Float32Array; im: Float32Array };
}

export declare function simdCoreBytes(options?: { simd?: boolean }): Uint8Array;
export declare function simdSupported(): boolean;
/** Twiddles for size n: Float32Array(2 · (n − 1)), per stage cos block then sin block. */
export declare function fftTwiddles(n: number): Float32Array;
export declare function createSimdCore(options?: { forceScalar?: boolean }): SimdCore;
export declare function loadSimdCore(options?: { forceScalar?: boolean }): Promise<SimdCore>;

// SPDX-License-Identifier: MIT
// Shared shapes of every WGSL generator. DOM-free: usable without lib "dom".

export type Precision = 'f16' | 'f32';
export type UniformType = 'u32' | 'f32' | 'i32';
/** One 4-byte field of the uniform block at @binding(0). */
export type UniformField = readonly [name: string, type: UniformType];
/** 'texture': a sampled texture_2d<f32> binding (resource: a GPUTextureView), never a buffer. */
export type BindingKind = 'uniform' | 'read' | 'storage' | 'texture';
/** `bindings[i]` is @binding(i) of @group(0); binding 0 is always the uniform `params`. */
export interface KernelBinding {
  readonly name: string;
  readonly kind: BindingKind;
}
/** Workgroup counts for dispatchWorkgroups(x, y, z). */
export type Grid = [x: number, y: number, z: number];
/** Uniform values: every field of the kernel's uniform block, by name. */
export type UniformValues = Readonly<Record<string, number>>;

/** A generated compute kernel (frozen). `V` is the params object its `*Params()` helper returns. */
export interface KernelSpec<V = UniformValues, Variant = Readonly<Record<string, unknown>>> {
  readonly name: string;
  readonly code: string;
  readonly entryPoint: 'main';
  readonly workgroupSize: readonly [number, number, number];
  readonly fields: readonly UniformField[];
  readonly bindings: readonly KernelBinding[];
  readonly variant: Variant;
  /** Workgroup counts for a call with these params. */
  dispatch(values: V): Grid;
  /** The uniform buffer bytes (4 bytes per field, padded to 16). Throws when a field is missing or not a u32. */
  pack(values: V): ArrayBuffer;
}

export declare function scalar<P extends Precision>(precision: P): P;
export declare function header(options?: { precision?: Precision; subgroups?: boolean }): string;
export declare function uniformBlock(fields: readonly UniformField[]): string;
export declare function packParams(fields: readonly UniformField[], values: UniformValues): ArrayBuffer;
export declare function kernel<V = UniformValues, Variant = Readonly<Record<string, unknown>>>(definition: {
  name: string;
  code: string;
  workgroupSize: readonly [number, number, number];
  fields: readonly UniformField[];
  bindings: readonly KernelBinding[];
  dispatch: (values: V) => Grid;
  variant: Variant;
}): KernelSpec<V, Variant>;

export declare function ceilDiv(a: number, b: number): number;
export declare function ilog2(n: number): number;
export declare function isPow2(n: number): boolean;
export declare const MAX_WG_PER_DIM: 65535;
/** `groups` workgroups folded into an [x, y, 1] grid at MAX_WG_PER_DIM ([0, 0, 1] when empty). */
export declare function foldGrid(groups: number): [number, number, 1];

/** IEEE binary16 bits of a number, round-to-nearest-even. */
export declare function f32ToF16Bits(value: number): number;
export declare function f16BitsToF32(bits: number): number;
export declare function f16round(value: number): number;
export declare function toF16Array(data: ArrayLike<number>): Uint16Array;
export declare function fromF16Array(bits: ArrayLike<number>): Float32Array;

/** WGSL for `fn wg_sum{n}(v: array<f32, n>, lid: u32, sg_lane: u32) -> array<f32, n>`. */
export declare function reduceSnippet(options: { wg: number; n?: number; subgroups?: boolean }): string;
export declare function reduceBuiltins(subgroups: boolean): string;
export declare function sgLaneArg(subgroups: boolean): string;
/** WGSL `tf_erf`, `tf_gelu` (exact, erf-based) and `tf_silu`. */
export declare const ACTIVATIONS: string;

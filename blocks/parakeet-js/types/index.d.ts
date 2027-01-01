// @tinyfused/parakeet — types: every parakeet.js export is re-exported; fromHub adds an optional `tinyfused` option and
// the returned model a `tinyfused` status property.
// SPDX-License-Identifier: MIT
export * from 'parakeet.js';
import { fromHub as originalFromHub } from 'parakeet.js';
/** Supported parakeet.js peer version. Incompatible exports use parakeet.js directly. */
export declare const TESTED_PARAKEET_JS: '1.4.4';
/** Diagnostics a status may carry on either path. */
export interface TinyfusedStatusDetail {
  calls?: { accelerated: number; original: number };
  fallbacks?: string[];
  /** Kernel variant of the accelerated path ('mma' | 'fma' | 'fma-noSG' | 'fma-u16x' | 'fma-u16x-noSG'). */
  kernels?: string;
  /** The decoder weights that the WebGPU kernels compute with. */
  decoderQuant?: 'int8' | 'fp32';
  /** Completed WASM position products. Reusing an existing length adds none. */
  projections?: number;
  version?: string;
}
/** The model uses WebGPU kernels or WASM encoder position projections. */
export interface TinyfusedAccelerated extends TinyfusedStatusDetail { accelerated: true; path: 'tinyfused'; reason: null; reasons: [] }
/** parakeet.js (the original) runs this model, for the reasons given (joined with '; ' in `reason`). */
export interface TinyfusedOriginal extends TinyfusedStatusDetail { accelerated: false; path: 'parakeet.js'; reason: string; reasons: string[] }
/** Check `path` or `accelerated` to identify the active implementation. */
export type TinyfusedStatus = TinyfusedAccelerated | TinyfusedOriginal;
// Use bundler resolution for full types. Under NodeNext, extensionless imports
// in parakeet.js 1.4.4 make types derived from fromHub resolve to any.
type AnyMethod = (...args: any[]) => any;
type MethodKeys<M> = { [K in keyof M]-?: M[K] extends AnyMethod ? K : never }[keyof M];
/** The original's model, including the WASM path: parakeet.js's own object, data fields included. */
export type OriginalModel<M> = M & { tinyfused: TinyfusedStatus };
/** The WebGPU model: our `transcribe` and `dispose`, and every other parakeet.js method with its own signature. Those
 *  that return a Promise there run in the original, loaded on first use. parakeet.js declares no data fields
 *  on its model, and neither does this type: undeclared ones such as `tokenizer` read undefined here. */
export type AcceleratedModel<M> = {
  [K in MethodKeys<M>]: M[K];
} & { dispose(): Promise<void>; tinyfused: TinyfusedStatus };
export declare function fromHub(repoIdOrModelKey: string, options?: Parameters<typeof originalFromHub>[1] & { tinyfused?: { accelerate?: boolean; /** Override packed weight handling. Enabled by default on GPUs without shader-f16. */ u16x?: boolean } | null } | null):
  ReturnType<typeof originalFromHub> extends Promise<infer M> ? Promise<OriginalModel<M> | AcceleratedModel<M>> : never;

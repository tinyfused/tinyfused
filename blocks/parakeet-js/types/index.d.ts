// @tinyfused/parakeet — types: every parakeet.js export is re-exported; fromHub adds an optional `tinyfused` option and
// the returned model a `tinyfused` status property.
// SPDX-License-Identifier: MIT
export * from 'parakeet.js';
import { fromHub as originalFromHub } from 'parakeet.js';
/** 0.3.1: the parakeet.js version this release was tested with (peer dependency, exact pin); other export sets fall back. */
export declare const TESTED_PARAKEET_JS: '1.4.4';
/** Diagnostics a status may carry on either path. */
export interface TinyfusedStatusDetail {
  calls?: { accelerated: number; original: number };
  fallbacks?: string[];
  /** Kernel variant of the accelerated path ('mma' | 'fma' | 'fma-noSG' | 'fma-u16x' | 'fma-u16x-noSG'); named `path` in 0.3.0. */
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
/** `model.tinyfused`: discriminate on `path` (or `accelerated`). 0.3.1: `path` was the kernel variant in 0.3.0 (now `kernels`). */
export type TinyfusedStatus = TinyfusedAccelerated | TinyfusedOriginal;
// E947: under moduleResolution nodenext parakeet.js 1.4.4's own declarations do not resolve (extension-less relative
// imports), so everything derived from its fromHub — including our `tinyfused` — is `any` there; bundler resolution
// gives the full types. Not fixable here without dropping the original's types (README limit).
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
export declare function fromHub(repoIdOrModelKey: string, options?: Parameters<typeof originalFromHub>[1] & { tinyfused?: { accelerate?: boolean; /** testing only: force the no-shader-f16 weight path on or off (default: on iff the adapter lacks shader-f16) */ u16x?: boolean } | null } | null):
  ReturnType<typeof originalFromHub> extends Promise<infer M> ? Promise<OriginalModel<M> | AcceleratedModel<M>> : never;

// @tinyfused/piper-tts-web types: the original's types, re-exported, with the two replaced names declared here.
// SPDX-License-Identifier: MIT
// Additions only: `TtsSession#tinyfused` (which path ran and why). Nothing the original declares changes meaning.
export * from '@mintplex-labs/piper-tts-web';
// Types fix (E915, run 170; it had not reached 0.1.3 — E1060 found it, run 289): the original's dist/index.d.ts
// re-exports './inference' etc. without file extensions, so under moduleResolution node16 / nodenext it exports no
// types and a named import from it fails (TS2305). The three names used below are declared here, identical to
// @mintplex-labs/piper-tts-web@1.0.5 dist/types.d.ts (MIT); its VoiceId is `string | <literal voice ids>`, i.e. string.
type VoiceId = string;
type InferenceConfig = { text: string; voiceId: VoiceId };
type ProgressCallback = (progress: { url: string; total: number; loaded: number }) => void;
/** 0.1.4: the @mintplex-labs/piper-tts-web version this package accelerates (exact peer dependency). */
export declare const TESTED_PIPER_TTS_WEB: '1.0.5';
/** Optional: write a gated voice's weight pack to the OPFS cache without creating a GPU device (see README). */
export declare function buildPackCache(voiceId: VoiceId): Promise<{ ok: boolean; bytes?: number; items?: number; why?: string }>;
/** Optional: copy the phonemizer data at `url` into the OPFS cache; `bytes` is -1 if the write failed (see README). */
export declare function buildPhonCache(url: string): Promise<{ bytes: number }>;

/** Diagnostics a state may carry on any path. */
export interface TinyfusedStateDetail {
  calls: { accelerated: number; original: number };
  /** Why single calls went to the original, the first 50. Later calls are accelerated again. */
  fallbacks: string[];
  /** Whether the adapter has shader-f16 (f16 decoder path) or not (f32 path). */
  f16?: boolean;
  /** E1128 packed-weight cache on the last init: 'hit' or 'miss'. */
  packCache?: 'hit' | 'miss';
  /** E1129: whether init read the model bytes or skipped them on a verified pack hit. */
  modelRead?: 'read' | 'skipped';
  /** E1131: where the phonemizer data came from. */
  phonData?: 'http' | 'opfs' | 'http-miss';
  /** E1220: pipeline prewarm time (ms) and bytes freed by it. */
  prewarmMs?: number;
  prewarmFreedBytes?: number;
  /** E1138: stale pack files removed after a pack write (null if the cleanup failed). */
  prunedPacks?: string[] | null;
}
/** init() has not decided yet. */
export interface TinyfusedPending extends TinyfusedStateDetail { path: 'pending'; accelerated: false; reason: null }
/** Our WebGPU kernels run every call. */
export interface TinyfusedWebgpu extends TinyfusedStateDetail { path: 'tinyfused-webgpu'; accelerated: true; reason: null }
/** Bundled apps: the original's pipeline runs with its model call answered by our kernels; `reason` says why the
 *  full path could not be used. ('tinyfused-tap' was missing from this type in 0.1.2–0.1.3 although the code set it.) */
export interface TinyfusedTap extends TinyfusedStateDetail { path: 'tinyfused-tap'; accelerated: true; reason: string }
/** The call goes to @mintplex-labs/piper-tts-web, for `reason` (voice not accelerated, no WebGPU, model bytes differ,
 *  GPU device lost or work refused by it ...). A call that fails for another reason does not change the path. */
export interface TinyfusedOriginal extends TinyfusedStateDetail { path: 'original'; accelerated: false; reason: string }
/** `session.tinyfused`: discriminate on `path` (or `accelerated`). */
export type TinyfusedState = TinyfusedPending | TinyfusedWebgpu | TinyfusedTap | TinyfusedOriginal;

interface TtsSessionOptions {
  voiceId: VoiceId;
  progress?: ProgressCallback;
  logger?: (text: string) => void;
  wasmPaths?: { onnxWasm: string; piperData: string; piperWasm: string };
  /** tinyfused addition: `debug: true` writes E998 `performance.mark('e998:…')` timing marks during init (default off). */
  tinyfused?: { debug?: boolean };
}

export declare class TtsSession {
  #private;
  static WASM_LOCATIONS: { onnxWasm: string; piperData: string; piperWasm: string };
  static _instance: TtsSession | null;
  ready: boolean;
  voiceId: VoiceId;
  waitReady: Promise<void> | boolean;
  /** tinyfused addition. */
  tinyfused: TinyfusedState;
  constructor({ voiceId, progress, logger, wasmPaths }: TtsSessionOptions);
  static create(options: TtsSessionOptions): Promise<TtsSession>;
  init(): Promise<void>;
  predict(text: string): Promise<Blob>;
}
export declare function predict(config: InferenceConfig, callback?: ProgressCallback): Promise<Blob>;

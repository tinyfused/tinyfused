// @tinyfused/piper-tts-web types: the original's types, re-exported, with the two replaced names declared here.
// SPDX-License-Identifier: MIT
// Additions only: `TtsSession#tinyfused` (which path ran and why). Nothing the original declares changes meaning.
export * from '@mintplex-labs/piper-tts-web';
// Node16 and NodeNext cannot resolve the upstream extensionless re-exports.
// These three types mirror @mintplex-labs/piper-tts-web@1.0.5 dist/types.d.ts (MIT).
// Its VoiceId union includes string, so it accepts any string.
type VoiceId = string;
type InferenceConfig = { text: string; voiceId: VoiceId };
type ProgressCallback = (progress: { url: string; total: number; loaded: number }) => void;
/** Supported @mintplex-labs/piper-tts-web peer version. */
export declare const TESTED_PIPER_TTS_WEB: '1.0.5';
/** Cache a supported voice's weights in OPFS without creating a GPU device. */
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
  /** Cache status for packed weights at the last initialization. */
  packCache?: 'hit' | 'miss';
  /** Whether initialization read the model or reused a verified weight pack. */
  modelRead?: 'read' | 'skipped';
  /** Source of the phonemizer data. */
  phonData?: 'http' | 'opfs' | 'http-miss';
  /** Time spent warming up pipelines in milliseconds. */
  prewarmMs?: number;
  /** Bytes released during warmup. */
  prewarmFreedBytes?: number;
  /** Stale packs removed after a cache write, or null if cleanup failed. */
  prunedPacks?: string[] | null;
}
/** init() has not decided yet. */
export interface TinyfusedPending extends TinyfusedStateDetail { path: 'pending'; accelerated: false; reason: null }
/** Our WebGPU kernels run every call. */
export interface TinyfusedWebgpu extends TinyfusedStateDetail { path: 'tinyfused-webgpu'; accelerated: true; reason: null }
/** The original pipeline uses TinyFused kernels for model inference.
 *  `reason` explains why the full WebGPU path was unavailable. */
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
  /** Set `debug: true` to record initialization timing with `performance.mark('e998:…')`. */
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

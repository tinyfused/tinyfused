// @tinyfused/kokoro — types. Same public API as kokoro-js 1.2.1, declared here (0.3.x has no kokoro-js dependency;
// 0.3.0-rc.1's declarations still imported 'kokoro-js-original' and could not resolve — fixed in 0.3.1). Additions
// only: the optional `tinyfused` option, the `tinyfused` status property, and the exports ACCEL_MODEL / VOICES /
// WATCHDOG_MS / TESTED_TRANSFORMERS (0.3.5).
// SPDX-License-Identifier: MIT
import type { RawAudio, Tensor, PreTrainedTokenizer, StyleTextToSpeech2Model } from '@huggingface/transformers';

/** transformers.js's ProgressCallback (not exported by name from 3.5.1), as kokoro-js 1.2.1 types `progress_callback`. */
type ProgressCallback = NonNullable<NonNullable<Parameters<typeof StyleTextToSpeech2Model.from_pretrained>[1]>['progress_callback']>;
/** onnxruntime-web's Env.WasmPrefixOrFilePaths, the type of kokoro-js 1.2.1's `env.wasmPaths`. */
type WasmPrefixOrFilePaths = string | { wasm?: URL | string; mjs?: URL | string };

/** Diagnostics a status may carry on either path. */
export interface TinyfusedStatusDetail {
  /** per-call counters (instances that started accelerated) */
  calls?: { accelerated: number; original: number };
  /** per-call fallbacks to transformers.js (e.g. "speed 1.25 (accelerated: 1 only)") */
  fallbacks?: string[];
  /** text front-end state (0.3.4): bart = "ok" | "loading" | "not loaded" | "off: …" | "unavailable: <reason>" | "failed: <reason>"
   * (then unknown words use Misaki's rule-based fallback instead of the BART G2P) */
  text?: { bart: string; bart_ort?: 'onnxruntime-web/wasm' | 'onnxruntime-web' };
}
/** ids → audio: the original's front part in ONNX Runtime Web, the network on tinyfused's WebGPU kernels. */
export interface TinyfusedAccelerated extends TinyfusedStatusDetail {
  accelerated: true;
  path: 'tinyfused';
  reason: null;
  reasons: [];
}
/** ids → audio runs on transformers.js (kokoro-js's own path), for the reasons given. An accelerated instance moves here
 *  for good when its GPU path is lost (device lost, an uncaptured GPU error, the watchdog); 0.3.x called that `dead`. */
export interface TinyfusedOriginal extends TinyfusedStatusDetail {
  accelerated: false;
  path: 'original';
  /** the reasons joined with '; ' */
  reason: string;
  reasons: string[];
}
/** `tts.tinyfused`: discriminate on `path` (or `accelerated`). */
export type TinyfusedStatus = TinyfusedAccelerated | TinyfusedOriginal;

export interface TinyfusedOptions {
  /** false forces transformers.js */
  accelerate?: boolean;
  /** experimental, default false: accelerate speed ≠ 1 too. The original's front part applies the speed; the sound at
   *  other speeds has not been compared yet. false: speed ≠ 1 runs transformers.js. */
  acceleratedSpeed?: boolean;
  /** false: never load the BART unknown-word G2P; out-of-lexicon words use Misaki's rule-based fallback (0.3.4) */
  bart?: boolean;
  /** base URL of a self-hosted copy of Misaki's `us_gold.json` / `us_silver.json` / `gb_gold.json` / `gb_silver.json`
   *  (default: jsDelivr's mirror of hexgrad/misaki@e409fa7). Every file is checked against its pinned SHA-256. */
  lexicon?: string | URL;
}

export type GenerateOptions = {
  /** The voice (kokoro-js types it as a key of its voice table; any key of `VOICES`) */
  voice?: string;
  /** The speaking speed */
  speed?: number;
};
export type StreamProperties = {
  /** The pattern to split the input text. If unset, the default sentence splitter will be used. */
  split_pattern?: RegExp;
};
export type StreamGenerateOptions = GenerateOptions & StreamProperties;

export declare class TextSplitterStream {
  constructor();
  push(...texts: string[]): void;
  close(): void;
  flush(): void;
  [Symbol.asyncIterator](): AsyncGenerator<string, void, void>;
  [Symbol.iterator](): Iterator<string>;
  readonly sentences: string[];
}

export declare class KokoroTTS {
  static from_pretrained(model_id: string, options?: {
    dtype?: 'fp32' | 'fp16' | 'q8' | 'q4' | 'q4f16';
    device?: 'wasm' | 'webgpu' | 'cpu' | null;
    progress_callback?: ProgressCallback | null;
    tinyfused?: TinyfusedOptions;
  }): Promise<KokoroTTS>;
  constructor(model: StyleTextToSpeech2Model, tokenizer: PreTrainedTokenizer);
  model: StyleTextToSpeech2Model;
  tokenizer: PreTrainedTokenizer;
  readonly voices: Record<string, { name: string; language: string; gender: string; traits?: string; targetQuality?: string; overallGrade?: string }>;
  list_voices(): void;
  _validate_voice(voice: any): 'b' | 'a';
  generate(text: string, options?: GenerateOptions): Promise<RawAudio>;
  generate_from_ids(input_ids: Tensor, options?: GenerateOptions): Promise<RawAudio>;
  stream(text: string | TextSplitterStream, options?: GenerateOptions & { split_pattern?: RegExp | null }):
    AsyncGenerator<{ text: string; phonemes: string; audio: RawAudio }, void, void>;
  tinyfused: TinyfusedStatus;
}
/** kokoro-js's `env`: only `wasmPaths`, forwarded to transformers.js's ONNX backend (declared up to 0.3.x as the whole
 *  transformers.js env, which this object never was). */
export declare const env: { wasmPaths: WasmPrefixOrFilePaths };
export declare const ACCEL_MODEL: 'onnx-community/Kokoro-82M-v1.0-ONNX';
export declare const VOICES: KokoroTTS['voices'];
/** Per-call watchdog in ms for an input of nIds phoneme ids (30000 + 50 · nIds). Declared `number` up to 0.3.4 although
 *  it has always been this function; corrected in 0.3.5. */
export declare const WATCHDOG_MS: (nIds: number) => number;
/** 0.3.5: the transformers.js versions this package accelerates with (any other → the transformers.js path). */
export declare const TESTED_TRANSFORMERS: string[];

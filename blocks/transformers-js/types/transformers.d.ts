// SPDX-License-Identifier: MIT
export * from '@huggingface/transformers';
import type { AllTasks, PipelineType, PretrainedModelOptions } from '@huggingface/transformers';

/** Diagnostics a status may carry on either path. */
export interface TinyfusedStatusDetail {
  /** Compare counts before and after a call. Embeddings count the optional short-text WASM path under `cpu`. */
  calls?: { accelerated: number; original: number; batched?: number; cpu?: number };
  /** Reasons individual calls used another path. */
  fallbacks?: string[];
  /** Short-text embedding path and any reason the CPU option was unavailable. */
  b1?: string;
  /** WASM module loaded for short-text embeddings. */
  b1Module?: string;
  /** SlimSAM counts pixel uploads through a reused staging buffer or directly through `queue.writeBuffer`.
   *  Set `stage = false` to force direct uploads for later calls. */
  upload?: { stage: boolean; staged: number; direct: number };
  /** SlimSAM processor: post_process_masks calls per path */
  counts?: { accelerated: number; original: number };
  /** Weight source or precision selected for the model. */
  weights?: string;
  /** Moonshine WebGPU artifacts. The Tiny path only accepts batches. */
  moonshine?: { repository: string; revision: string; weights: 'fp16' | 'fp32'; arraysOnly: boolean };
  /** Completed MarianMT FP32 forwards. relaxed marks the use of relaxed SIMD. */
  marian?: { encoder: number; decoder: number; relaxed: boolean };
  /** Completed encoder and decoder forwards on Moonshine SIMD128. */
  moonshineWasm?: { encoder: number; decoder: number; relaxed: boolean };
  /** Completed encoder and decoder forwards on Whisper Base SIMD128. */
  whisperWasm?: { encoder: number; decoder: number; relaxed: boolean };
  /** Whisper's actual weight source, file format and WebGPU encoder kernel. */
  whisper?: { repository: string; revision: string; weights: 'f16' | 'fp32'; encoder: string };
  /** WebGPU adapter description, set after a successful WebGPU call for Silero. */
  adapter?: string;
  /** Why WebGPU is unavailable for Silero on this model or host. */
  webgpuUnavailable?: string;
  /** Silero successful calls per device. */
  devices?: { wasm: number; webgpu: number };
  /** Primary MarianMT, Whisper, T5 or embedding backend, or the latest successful Silero backend. */
  backend?: string;
  /** Float32 multiply-add rounding used by the Silero kernel. */
  arithmetic?: 'split' | 'fused';
}
/** TinyFused is active on this object. An individual call can still use the original library. */
export interface TinyfusedAccelerated extends TinyfusedStatusDetail {
  accelerated: true;
  path: 'tinyfused';
  reason: null;
  reasons: [];
}
/** The original (@huggingface/transformers) answers this object's calls, for the reasons given. */
export interface TinyfusedOriginal extends TinyfusedStatusDetail {
  accelerated: false;
  path: '@huggingface/transformers';
  /** the reasons joined with '; ' */
  reason: string;
  reasons: string[];
}
/** `.tinyfused` on supported pipelines and models: discriminate on `path` (or `accelerated`). */
export type TinyfusedStatus = TinyfusedAccelerated | TinyfusedOriginal;
export interface TinyfusedOptions {
  /** Set false to use the original pipeline. Some WASM models require an explicit true. */
  accelerate?: boolean;
  /** false disables the Moonshine continuous batch decoder. */
  batch?: boolean;
  /** Enable FP16 kernel arithmetic where supported. */
  f16Math?: boolean;
  /** Embedding weight format. Defaults to FP16 unless dtype is FP32. */
  weights?: 'fp16' | 't8' | 'u8' | 'q4gpu' | 'fp32';
  /** Choose 'cpu' to run supported single texts of up to 32 tokens with WASM SIMD on cross-origin isolated pages.
   *  Defaults to 'gpu'. Check `.tinyfused.b1` for the selected path. */
  b1?: 'gpu' | 'cpu';
  /** TINYFUSED_VERIFY for this pipeline: true (3 calls) or N runs the original beside the first N accelerated calls and
   *  logs one `tinyfused-verify:` line per call to console.error; false turns it off. Default: TINYFUSED_VERIFY env (Node). */
  verify?: boolean | number;
  /** A call whose accelerated path fails after it started: false (default) replays it on the original (counted in
   *  calls.original, named in fallbacks); true rejects with an Error named 'TinyfusedError' (`cause` = the accelerated
   *  error) and the original is not run, as the Python packages do. Unset: TINYFUSED_STRICT_ERRORS=1 (Node env) turns it on. */
  strictErrors?: boolean;
}
type EmbeddingTask = 'feature-extraction' | 'embeddings';
type SdkEmbedder = AllTasks['feature-extraction'];
type EmbeddingWrapper = Pick<SdkEmbedder, 'task' | 'tokenizer' | 'dispose'> & {
  (...args: Parameters<SdkEmbedder>): ReturnType<SdkEmbedder>;
  /** Model ID. Call the pipeline itself to obtain embeddings. */
  readonly model: string;
};
type PipelineFor<T extends PipelineType> = T extends EmbeddingTask ? AllTasks[T] | EmbeddingWrapper : AllTasks[T];

/** Force the original embedding pipeline to access its underlying model object. */
export declare function pipeline<T extends EmbeddingTask>(
  task: T,
  model: string | undefined,
  options: PretrainedModelOptions & { tinyfused: TinyfusedOptions & { accelerate: false } },
): Promise<AllTasks[T] & { tinyfused: TinyfusedStatus }>;
/** Use the normal Transformers.js inference call. Embedding wrappers may expose a model ID as `pipe.model`.
 *  Check changes in `pipe.tinyfused.calls` for execution and `pipe.tinyfused.fallbacks` for per-call reasons. */
export declare function pipeline<T extends PipelineType>(
  task: T,
  model?: string,
  options?: PretrainedModelOptions & { tinyfused?: TinyfusedOptions },
): Promise<PipelineFor<T> & { tinyfused: TinyfusedStatus }>;
import { SamModel as OriginalSamModel, AutoProcessor as OriginalAutoProcessor } from '@huggingface/transformers';
/** SlimSAM on WebGPU supports calls, forward(), get_image_embeddings() and dispose().
 *  Use these methods directly. The accelerated object need not be an SDK class instance. */
export declare class SamModel extends OriginalSamModel {
  static from_pretrained(id: Parameters<typeof OriginalSamModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalSamModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    Promise<OriginalSamModel & { tinyfused: TinyfusedStatus }>;
}
import { Florence2ForConditionalGeneration as OriginalFlorence2 } from '@huggingface/transformers';
/** Florence-2 base on WebGPU supports greedy generation for a single image with shader-f16.
 *  Set tinyfused.weights to 'fp32' to load full weights instead of the smaller files and patch.
 *  On CPU or WASM with explicit FP32 and acceleration enabled, only the vision encoder runs on TinyFused. */
export declare class Florence2ForConditionalGeneration extends OriginalFlorence2 {
  static from_pretrained(id: Parameters<typeof OriginalFlorence2.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalFlorence2.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; weights?: 'fp32'; strictErrors?: boolean } }):
    Promise<OriginalFlorence2 & { tinyfused: TinyfusedStatus }>;
}
/** For SlimSAM, default mask postprocessing uses the GPU and image preprocessing uses a fused CPU pass.
 *  Set tinyfused.preprocess to false to keep SDK preprocessing or tinyfused.accelerate to false to disable both. */
export declare class AutoProcessor extends OriginalAutoProcessor {
  static from_pretrained(id: Parameters<typeof OriginalAutoProcessor.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoProcessor.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; preprocess?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoProcessor.from_pretrained>;
}
import { AutoTokenizer as OriginalAutoTokenizer, AutoModelForSequenceClassification as OriginalAutoModelForSequenceClassification } from '@huggingface/transformers';
/** Caches exact token IDs for default calls on mixedbread-ai/mxbai-rerank-xsmall-v1.
 *  Set tinyfused.accelerate to false to keep the original tokenizer. */
export declare class AutoTokenizer extends OriginalAutoTokenizer {
  static from_pretrained(id: Parameters<typeof OriginalAutoTokenizer.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoTokenizer.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean } }):
    ReturnType<typeof OriginalAutoTokenizer.from_pretrained>;
}
/** WebGPU rerankers return FP32 logits of shape [B, 1]. The mxbai model accepts right-padded masks
 *  with B ≤ 64 and S ≤ 512. The BGE-M3 reranker needs FP16 and accepts any padding mask. */
export declare class AutoModelForSequenceClassification extends OriginalAutoModelForSequenceClassification {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForSequenceClassification.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForSequenceClassification.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForSequenceClassification.from_pretrained> extends Promise<infer M>
      ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
import { AutoModel as OriginalAutoModel, Dinov2Model as OriginalDinov2Model, AutoModelForDepthEstimation as OriginalAutoModelForDepthEstimation } from '@huggingface/transformers';
/** Supports DINOv2, Silero VAD, text encoders and RMBG. The accelerated model supports calls,
 *  forward() and dispose(). Use the model table for the device, file and precision each model needs. */
export declare class AutoModel extends OriginalAutoModel {
  static from_pretrained(id: Parameters<typeof OriginalAutoModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModel.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** Dinov2Model forwards Xenova/dinov2-small / -base on WebGPU. The verified Small FP32 file
 *  can also run on a WASM worker with dtype 'fp32' on the default or CPU device.
 *  ({ last_hidden_state } float32 [B, 1 + gh·gw, E]; the exports' position table resizes to the 224 px grid only). */
export declare class Dinov2Model extends OriginalDinov2Model {
  static from_pretrained(id: Parameters<typeof OriginalDinov2Model.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalDinov2Model.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalDinov2Model.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
import { CLIPVisionModel as OriginalCLIPVisionModel, CLIPVisionModelWithProjection as OriginalCLIPVisionModelWithProjection, SiglipVisionModel as OriginalSiglipVisionModel } from '@huggingface/transformers';
/** Use a CLIP vision export on WebGPU at the image size defined by its position table.
 *  AutoModel instead loads the original dual-tower model. */
export declare class CLIPVisionModel extends OriginalCLIPVisionModel {
  static from_pretrained(id: Parameters<typeof OriginalCLIPVisionModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalCLIPVisionModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalCLIPVisionModel.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** CLIP vision tower used for image-feature-extraction with projection. */
export declare class CLIPVisionModelWithProjection extends OriginalCLIPVisionModelWithProjection {
  static from_pretrained(id: Parameters<typeof OriginalCLIPVisionModelWithProjection.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalCLIPVisionModelWithProjection.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalCLIPVisionModelWithProjection.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** SigLIP vision towers on WebGPU return last_hidden_state [B, N, E] and pooler_output [B, E] in FP32. */
export declare class SiglipVisionModel extends OriginalSiglipVisionModel {
  static from_pretrained(id: Parameters<typeof OriginalSiglipVisionModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalSiglipVisionModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalSiglipVisionModel.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** Depth Anything V2 Small and Base on WebGPU return predicted_depth [B, H, W] in FP32. */
export declare class AutoModelForDepthEstimation extends OriginalAutoModelForDepthEstimation {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForDepthEstimation.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForDepthEstimation.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForDepthEstimation.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
import { AutoModelForImageSegmentation as OriginalAutoModelForImageSegmentation } from '@huggingface/transformers';
/** RMBG-1.4 accepts a float32 image [1, 3, 1024, 1024] and returns a float32 mask [1, 1, 1024, 1024].
 *  If acceleration is unavailable, the original SDK can reject this model type. */
export declare class AutoModelForImageSegmentation extends OriginalAutoModelForImageSegmentation {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForImageSegmentation.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForImageSegmentation.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForImageSegmentation.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
export declare const MODELS: Record<string, { name: string; pooling: 'mean' | 'cls'; rev: string | null; maxLength: number; weights: string }>;

/* Standalone engines load packed weights or named tensors on first use.
 * They propagate errors directly. Calling dispose() more than once is safe. */
/** A packed plan: the manifest JSON and the weight bytes it indexes. */
export interface TinyfusedPack { manifest: Record<string, unknown>; weights: Uint8Array | ArrayBuffer }
/** Named float tensors (Hugging Face names) with the model's config.json. */
export interface TinyfusedTensors { config: Record<string, any>; tensors: Record<string, Float32Array> | Map<string, Float32Array> }
export interface TinyfusedEngine { dispose(): void }
/** A WebGPU GPUDevice (typed structurally so consumers need no WebGPU lib types). */
export type WebGpuDevice = object;
/** Packed token batch: ids, per-token positions and cumulative sequence offsets (`cu`, length B + 1). */
export interface TextGuardrailsBatch { ids: Uint32Array | ArrayLike<number>; positions?: Int32Array | ArrayLike<number>; cu: Int32Array | ArrayLike<number>; tokenTypes?: ArrayLike<number> }
export interface TextGuardrailsOutput { data: Float32Array; shape: number[] }
export interface TextGuardrails extends TinyfusedEngine {
  readonly backend: string;
  readonly stats: Record<string, unknown>;
  forwardPacked(batch: TextGuardrailsBatch, options?: { normalize?: boolean }): Promise<TextGuardrailsOutput & { cu: Int32Array }>;
  forwardPadded(ids: ArrayLike<number>[], mask: ArrayLike<number>[], options?: { tokenTypeIds?: ArrayLike<number>[]; normalize?: boolean }): Promise<TextGuardrailsOutput>;
  forwardBucketed(sequences: ArrayLike<number>[], options?: { maxTokens?: number; maxBatchSize?: number; tokenTypeIds?: ArrayLike<number>[]; normalize?: boolean }): Promise<TextGuardrailsOutput>;
  close(): void;
}
export interface TextGuardrailsOptions {
  config?: Record<string, unknown>; manifest?: Record<string, unknown>;
  weights: ArrayBuffer | Uint8Array | Record<string, Float32Array>;
  backend?: 'auto' | 'webgpu' | 'wasm'; device?: WebGpuDevice; precision?: 'f16' | 'f32';
  subgroupMatrix?: boolean; forceScalar?: boolean;
}
/** DeBERTa-v3 / BERT-family text classifiers and token classifiers (guardrail heads) on WebGPU or WASM SIMD128. */
export declare function createTextGuardrails(options: TextGuardrailsOptions): Promise<TextGuardrails>;
/** Fetch `<url>` (.tfw) and `<url>.json` (its manifest), then createTextGuardrails. */
export declare function loadTextGuardrails(url: string | URL, options?: Omit<TextGuardrailsOptions, 'weights' | 'manifest' | 'config'>): Promise<TextGuardrails>;
export interface PlanEngineOptions extends TinyfusedPack { device?: WebGpuDevice; precision?: 'f16' | 'f32' | 'mixed'; forceScalar?: boolean }
export interface TurnDetector extends TinyfusedEngine {
  readonly path: string; readonly inputShape: readonly number[];
  /** End-of-turn probability for one preprocessed audio window (Smart Turn) or token sequence (LiveKit). */
  score(input: Float32Array): Promise<number>;
  destroy(): void;
}
export declare function createTurnDetector(options: PlanEngineOptions): Promise<TurnDetector>;
export interface VitPose extends TinyfusedEngine {
  readonly inputShape: readonly number[]; readonly outputShape: readonly number[];
  /** Heatmaps [H, W, K], or [K, 3] (x, y, score) when the pack decodes keypoints. */
  forward(input: Float32Array): Promise<Float32Array>;
  destroy(): void;
}
/** WebGPU only: `device` is required. */
export declare function createVitPose(options: PlanEngineOptions & { device: WebGpuDevice }): Promise<VitPose>;
export interface InsightFace extends TinyfusedEngine {
  readonly inputShape: readonly number[];
  /** SCRFD packs: [x1, y1, x2, y2, score, 5 × (x, y)] per face, in input-image pixels. */
  detect(image: Float32Array, options?: { threshold?: number; iouThreshold?: number }): Promise<number[][]>;
  /** ArcFace packs: the L2-normalized embedding. */
  embed(crop: Float32Array): Promise<Float32Array>;
  destroy(): void;
}
export declare function createInsightFace(options: PlanEngineOptions): Promise<InsightFace>;
export interface DocOcr extends TinyfusedEngine {
  readonly path: string;
  generate(input: { inputIds: ArrayLike<number>; pixelValues?: Float32Array; maxNewTokens?: number; eosTokenIds?: number[];
    temperature?: number; topK?: number; topP?: number; random?: () => number }): Promise<{ tokenIds: Int32Array; text?: string }>;
  close(): void;
}
/** Granite Docling (Idefics3) document OCR on WebGPU or WASM. */
export declare function createDocOcr(options: TinyfusedTensors & { backend?: 'auto' | 'webgpu' | 'wasm'; tokenizer?: { decode(ids: number[]): string | Promise<string> }; maxSequence?: number; precision?: 'f16' | 'f32'; forceScalar?: boolean }): Promise<DocOcr>;
export interface SuryaDetector extends TinyfusedEngine {
  readonly path: string;
  detect(pixels: Float32Array, size: { width: number; height: number }): Promise<{ width: number; height: number; channels: number; heatmaps: Float32Array }>;
  close(): void;
}
/** Surya SegFormer page-layout / text-line heatmaps on WebGPU or WASM. */
export declare function createSuryaDetector(options: TinyfusedTensors & { backend?: 'auto' | 'webgpu' | 'wasm'; forceScalar?: boolean }): Promise<SuryaDetector>;
export interface SuryaRecognizer extends TinyfusedEngine {
  readonly path: string;
  encodeLine(pixels: Float32Array): Promise<unknown> | unknown;
  prefill(ids: ArrayLike<number>, context: unknown): Promise<Float32Array> | Float32Array;
  step(id: number): Promise<Float32Array> | Float32Array;
  close(): void;
}
/** Surya rec2 line recognition with a cached decoder on WebGPU or WASM. */
export declare function createSuryaRecognizer(options: TinyfusedTensors & { backend?: 'auto' | 'webgpu' | 'wasm'; maxSequence?: number; forceScalar?: boolean }): Promise<SuryaRecognizer>;

/** One entry point family of diagnostics(): a drop-in (transformers.js names, falls back to the original) or a
 *  standalone pack-driven engine (no original to fall back to). */
export type TinyfusedDiagnosticsEngine =
  | { id: string; kind: 'drop-in'; entry: string; models: string[]; wasmModels: string[]; status: 'active' | 'skipped'; reason: string; activation: 'default' | 'opt_in' }
  | { id: string; kind: 'standalone'; entry: string; exports: string[]; models: []; status: 'standalone'; reason: string; activation: 'opt_in' };
export interface TinyfusedDiagnostics {
  package: '@tinyfused/transformers';
  transformers: { version: string | null; tested: string[]; reason: string | null };
  webgpu: { available: boolean; reason?: string; features: string[] };
  engines: TinyfusedDiagnosticsEngine[];
}
/** What this package would accelerate here and why the rest goes to transformers.js (the reasons a call would get:
 *  untested version, env guards, no WebGPU adapter). Requests an adapter, never a device; loads no model; never throws. */
export declare function diagnostics(options?: { navigator?: { readonly gpu?: unknown } | null }): Promise<TinyfusedDiagnostics>;

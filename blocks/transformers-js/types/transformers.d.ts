// @tinyfused/transformers — types. Every export is transformers.js's own (re-exported); pipeline() keeps its original
// signature and adds an optional `tinyfused` option and a `tinyfused` status property on the returned pipeline.
// SPDX-License-Identifier: MIT
export * from '@huggingface/transformers';
import type { AllTasks, PipelineType, PretrainedModelOptions } from '@huggingface/transformers';

/** Diagnostics a status may carry on either path. */
export interface TinyfusedStatusDetail {
  calls?: { accelerated: number; original: number; batched?: number; /** 0.7 (embeddings): calls answered by the b1 'cpu' path */ cpu?: number };
  fallbacks?: string[];
  /** 0.7 (embeddings): 'gpu', 'cpu', or 'gpu (b1 'cpu' …: reason)' when the opt-in could not be used */
  b1?: string;
  /** 0.7 (embeddings): the pre-assembled WASM module the b1 'cpu' path loaded */
  b1Module?: string;
  /** 0.7 (SlimSAM, accelerated models only): pixel upload diagnostics. `staged` / `direct` count uploads through the
   *  reused staging buffer / through `queue.writeBuffer`; set `stage = false` to force `writeBuffer` for later calls. */
  upload?: { stage: boolean; staged: number; direct: number };
  /** SlimSAM processor: post_process_masks calls per path */
  counts?: { accelerated: number; original: number };
  /** Wave JS-1 (ViT / depth / VAD): the ONNX file the kernels were built from (the one transformers.js picks for the
   *  same options, read from its cache) and the kernel precision */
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
/** tinyfused's kernels answer this object's calls (per-call fallbacks are listed in `fallbacks`). */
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
/** `.tinyfused` on every pipeline / model / processor this package returns: discriminate on `path` (or `accelerated`). */
export type TinyfusedStatus = TinyfusedAccelerated | TinyfusedOriginal;
export interface TinyfusedOptions {
  /** false forces the original transformers.js pipeline. Whisper Base and Moonshine WASM trials require true. */
  accelerate?: boolean;
  /** false disables the Moonshine continuous batch decoder. */
  batch?: boolean;
  /** advanced: kernel arithmetic (default true = f16 math; E570) */
  f16Math?: boolean;
  /** advanced: weight file of the tinyfused path (default 'fp16'; E570 Equivalence; dtype 'fp32' → 'fp32': f32 weights
   *  and f32 math, matching the original's fp32 output) */
  weights?: 'fp16' | 't8' | 'u8' | 'q4gpu' | 'fp32';
  /** 0.7 (embeddings, opt-in): 'cpu' runs single texts of ≤ 32 tokens on tinyfused's WASM SIMD path (gated ids,
   *  cross-origin-isolated pages only; otherwise WebGPU as before, reason on .tinyfused.b1). Default 'gpu'. */
  b1?: 'gpu' | 'cpu';
  /** TINYFUSED_VERIFY for this pipeline: true (3 calls) or N runs the original beside the first N accelerated calls and
   *  logs one `tinyfused-verify:` line per call to console.error; false turns it off. Default: TINYFUSED_VERIFY env (Node). */
  verify?: boolean | number;
  /** A call whose accelerated path fails after it started: false (default) replays it on the original (counted in
   *  calls.original, named in fallbacks); true rejects with an Error named 'TinyfusedError' (`cause` = the accelerated
   *  error) and the original is not run, as the Python packages do. Unset: TINYFUSED_STRICT_ERRORS=1 (Node env) turns it on. */
  strictErrors?: boolean;
}
// The original's own generic signature: `pipeline('feature-extraction', …)` resolves to FeatureExtractionPipeline, not to
// the union of every pipeline (a `Parameters<typeof pipeline>` rewrite widened T to PipelineType and lost that).
/** Accelerated tasks: feature-extraction (Phase B-2 adds Xenova/all-mpnet-base-v2 and nomic-ai/nomic-embed-text-v1.5;
 *  Xenova/bge-m3 with dtype 'fp16' runs the original; in transformers.js's own FeatureExtractionPipeline), automatic-speech-recognition,
 *  translation for Xenova/opus-mt-en-de FP32, and image-feature-extraction for Xenova/dinov2-small / -base on WebGPU (Small also on WASM with explicit FP32), the CLIP and SigLIP
 *  vision towers and depth-estimation for onnx-community/depth-anything-v2-small / -base (also the
 *  default when `model` is omitted); Phase B-2: background-removal and image-segmentation for briaai/RMBG-1.4 (in
 *  transformers.js's own BackgroundRemovalPipeline / ImageSegmentationPipeline; transformers.js 4.3.2 alone cannot
 *  load that repo for these tasks, so a load that falls back throws as the original does). Outputs are the original pipeline's, with the same types and dims; every other
 *  task, id, option or input runs the original, and `.tinyfused.reason` gives the reason. */
export declare function pipeline<T extends PipelineType>(
  task: T,
  model?: string,
  options?: PretrainedModelOptions & { tinyfused?: TinyfusedOptions },
): Promise<AllTasks[T] & { tinyfused: TinyfusedStatus }>;
import { SamModel as OriginalSamModel, AutoProcessor as OriginalAutoProcessor } from '@huggingface/transformers';
/** 0.3: same static API as transformers.js's SamModel; Xenova/slimsam-77-uniform on WebGPU is accelerated (shader-f16
 *  kernels where the adapter has the feature, exact u32-packed f16 storage (U16X) where it does not, e.g. Chrome on Linux /
 *  NVIDIA),
 *  every other id / option / input runs the original. The accelerated object is callable like the original model and
 *  provides forward(), get_image_embeddings() and dispose(); it is not an `instanceof` the original class. */
export declare class SamModel extends OriginalSamModel {
  static from_pretrained(id: Parameters<typeof OriginalSamModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalSamModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    Promise<OriginalSamModel & { tinyfused: TinyfusedStatus }>;
}
import { Florence2ForConditionalGeneration as OriginalFlorence2 } from '@huggingface/transformers';
/** 0.8-dev: same static API as transformers.js's Florence2ForConditionalGeneration; onnx-community/Florence-2-base-ft
 *  with { device: 'webgpu', dtype: 'fp32' | unset } on an adapter with shader-f16 is accelerated for
 *  generate({ input_ids, pixel_values, attention_mask, max_new_tokens ≤ 270 }) (batch 1; greedy, the original's output);
 *  with { device: 'wasm' in a browser | 'cpu' in Node | unset, dtype: 'fp32' } only the vision encoder is accelerated.
 *  Every other id / option / input runs the original. The accelerated WebGPU object provides generate() and dispose(); it
 *  is not an `instanceof` the original class. */
export declare class Florence2ForConditionalGeneration extends OriginalFlorence2 {
  static from_pretrained(id: Parameters<typeof OriginalFlorence2.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalFlorence2.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    Promise<OriginalFlorence2 & { tinyfused: TinyfusedStatus }>;
}
/** 0.3: the original AutoProcessor; for the accelerated SAM id, post_process_masks runs on the GPU for its default
 *  options (mask_threshold 0, binarize true, 1024 pad), image preprocessing (default call) runs a fused CPU pass whose
 *  pixel_values are bitwise the original's, and counts are reported on `.tinyfused`.
 *  { tinyfused: { accelerate: false } } returns the original processor; { tinyfused: { preprocess: false } } keeps the
 *  original preprocessing only. */
export declare class AutoProcessor extends OriginalAutoProcessor {
  static from_pretrained(id: Parameters<typeof OriginalAutoProcessor.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoProcessor.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; preprocess?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoProcessor.from_pretrained>;
}
import { AutoTokenizer as OriginalAutoTokenizer, AutoModelForSequenceClassification as OriginalAutoModelForSequenceClassification } from '@huggingface/transformers';
/** 0.4: the original AutoTokenizer; for mixedbread-ai/mxbai-rerank-xsmall-v1 its default call goes through an exact memo
 *  (same ids bit for bit; counts on `.tinyfused`). { tinyfused: { accelerate: false } } returns the original untouched. */
export declare class AutoTokenizer extends OriginalAutoTokenizer {
  static from_pretrained(id: Parameters<typeof OriginalAutoTokenizer.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoTokenizer.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean } }):
    ReturnType<typeof OriginalAutoTokenizer.from_pretrained>;
}
/** 0.4: same static API as transformers.js's AutoModelForSequenceClassification; mixedbread-ai/mxbai-rerank-xsmall-v1 on
 *  WebGPU (dtype fp32 / auto / unset) is accelerated for input_ids [B ≤ 64, S ≤ 512] with a right-padded mask, returning
 *  { logits: Tensor float32 [B, 1] } (Phase B-2: also onnx-community/bge-reranker-v2-m3-ONNX with dtype 'fp16', any
 *  padding mask); every other id / option / input runs the original. The accelerated object is
 *  callable like the original model and provides forward() and dispose(); it is not an `instanceof` the original class. */
export declare class AutoModelForSequenceClassification extends OriginalAutoModelForSequenceClassification {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForSequenceClassification.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForSequenceClassification.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForSequenceClassification.from_pretrained> extends Promise<infer M>
      ? Promise<M & { tinyfused: TinyfusedStatus }> : never;   // E836b: the original's own return type (+ status)
}
import { AutoModel as OriginalAutoModel, Dinov2Model as OriginalDinov2Model, AutoModelForDepthEstimation as OriginalAutoModelForDepthEstimation } from '@huggingface/transformers';
/** Wave JS-1: the original AutoModel; Xenova/dinov2-small / -base on WebGPU (Small also on WASM with explicit FP32) and onnx-community/silero-vad (WASM or batched WebGPU,
 *  SIMD with separate products for Web or fused multiply-add for Node, requires explicit `config: { model_type: 'custom' }`) are accelerated when the ONNX file
 *  transformers.js picks for the options is onnx/model.onnx (or model_fp16.onnx for DINOv2). Phase B-2: also
 *  Xenova/all-mpnet-base-v2, nomic-ai/nomic-embed-text-v1.5 (fp32 or fp16 file) and Xenova/bge-m3 (its fp32 export,
 *  which uses external data; dtype 'fp16' runs the original) on WebGPU → { last_hidden_state } float32 [B, S, E], and briaai/RMBG-1.4 (the
 *  model card's `config: { model_type: 'custom' }` accepted) → { output } float32 [1, 1, 1024, 1024]. Returns { last_hidden_state } /
 *  { output, stateN } with the original's names and dims; anything else runs the original. The accelerated object is
 *  callable like the original model and provides forward() and dispose(). */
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
/** Phase B-2: same static API as transformers.js's CLIPVisionModel; Xenova/clip-vit-base-patch32 / -base-patch16 /
 *  -large-patch14 on WebGPU are accelerated on onnx/vision_model(_fp16).onnx (the file the original class loads):
 *  exactly the export's outputs ({ image_embeds } float32 [B, projection_dim]) at the one input size its fixed position
 *  table encodes; anything else runs the original. (AutoModel on these ids loads the dual-tower model.onnx: original.) */
export declare class CLIPVisionModel extends OriginalCLIPVisionModel {
  static from_pretrained(id: Parameters<typeof OriginalCLIPVisionModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalCLIPVisionModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalCLIPVisionModel.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** Phase B-2: as CLIPVisionModel (the class pipeline('image-feature-extraction') picks for CLIP ids). */
export declare class CLIPVisionModelWithProjection extends OriginalCLIPVisionModelWithProjection {
  static from_pretrained(id: Parameters<typeof OriginalCLIPVisionModelWithProjection.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalCLIPVisionModelWithProjection.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalCLIPVisionModelWithProjection.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** Phase B-2: same static API as transformers.js's SiglipVisionModel; Xenova/siglip-base-patch16-224 / -384 on WebGPU
 *  are accelerated on onnx/vision_model(_fp16).onnx: { last_hidden_state [B, N, E], pooler_output [B, E] } float32. */
export declare class SiglipVisionModel extends OriginalSiglipVisionModel {
  static from_pretrained(id: Parameters<typeof OriginalSiglipVisionModel.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalSiglipVisionModel.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalSiglipVisionModel.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
/** Wave JS-1: same static API as transformers.js's AutoModelForDepthEstimation; onnx-community/depth-anything-v2-small /
 *  -base on WebGPU are accelerated ({ predicted_depth } float32 [B, H, W], encoder and DPT head in one GPU submit). */
export declare class AutoModelForDepthEstimation extends OriginalAutoModelForDepthEstimation {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForDepthEstimation.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForDepthEstimation.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForDepthEstimation.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
import { AutoModelForImageSegmentation as OriginalAutoModelForImageSegmentation } from '@huggingface/transformers';
/** Phase B-2: same static API as transformers.js's AutoModelForImageSegmentation; briaai/RMBG-1.4 on WebGPU is
 *  accelerated: { input } (or pixel_values) float32 [1, 3, 1024, 1024] → { output } float32 [1, 1, 1024, 1024];
 *  `.sessions.model` names the export's input / output. (transformers.js 4.3.2's own class rejects that repo's
 *  model_type: a load that falls back is that original class, which still throws.) */
export declare class AutoModelForImageSegmentation extends OriginalAutoModelForImageSegmentation {
  static from_pretrained(id: Parameters<typeof OriginalAutoModelForImageSegmentation.from_pretrained>[0],
    options?: NonNullable<Parameters<typeof OriginalAutoModelForImageSegmentation.from_pretrained>[1]> & { tinyfused?: { accelerate?: boolean; strictErrors?: boolean } }):
    ReturnType<typeof OriginalAutoModelForImageSegmentation.from_pretrained> extends Promise<infer M> ? Promise<M & { tinyfused: TinyfusedStatus }> : never;
}
export declare const MODELS: Record<string, { name: string; pooling: 'mean' | 'cls'; rev: string | null; maxLength: number; weights: string }>;

/* v0.2 standalone engines: they load a tinyfused packed plan (.tfw bytes + its JSON manifest, written by the
 * tinyfused-metal / tinyfused-cuda packers) or named float tensors, not a transformers.js model id, so there is no
 * original to fall back to and errors reach the caller. Each module loads on first call. Every engine has dispose()
 * (idempotent); its older close() / destroy() name stays. */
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

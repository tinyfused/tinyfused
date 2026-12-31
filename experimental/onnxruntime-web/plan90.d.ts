// SPDX-License-Identifier: MIT
import type { InferenceSession } from 'onnxruntime-web';
export { status } from './index.js';

/** Read process.env.TINYFUSED_DISABLE in Node or globalThis.TINYFUSED_DISABLE
 * in browsers. '1' disables all candidates. Comma-separated IDs select
 * wav2vec2, t5bart (t5), vit, text_enc (sentence-transformers, embeddings,
 * bert), ts_fm (granite-tsfm for PatchTST, ts_forecaster, chronos-bolt or
 * autogluon/chronos-bolt-small for Chronos-Bolt), asr_ext (whisper_hf), audio_ext (ast),
 * vocoder (vocos), sam23 (also facebook/sam2.1-hiera-tiny for the complete route),
 * detr_ext (microsoft/table-transformer-detection), unet_sd (diffusers, sd),
 * llm_tts (bark, suno/bark-small), cnn (resnet) or swin_segformer (swin).
 * A session created while disabled
 * stays with ORT. Existing candidate sessions check each new call.
 * For an attached session, reason() checks the live disable switch first,
 * then a permanent refusal, then the latest admitted call's delegation reason.
 * Clearing the switch removes the live 'disabled: TINYFUSED_DISABLE' message
 * immediately. Stored refusal reasons remain readable after release.
 * A failed run without delegation does not itself set a delegation reason. */
export declare function reason(session: InferenceSession): string | undefined;

/** Experimental TRELLIS SSFlow FP32. Inputs x[B,8,16,16,16], t[B], cond[B,1374,1024].
 * Supports the pinned original external checkpoint and a single ORT provider.
 * Disable with trellis3d, trellis, ssflow or microsoft/TRELLIS-image-large. */
export declare function trellisSsflowCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'trellis3d'> & {createTrellisSsflowWasm: Engine; createTrellisSsflowWebGpu?: Engine}
): typeof InferenceSession;
export declare function trellisSsflowWork(session: InferenceSession): {
  readonly dispatches: number; readonly submits: number; readonly runs: number;
} | undefined;

/** Experimental pinned Bark-small FP32 ONNX graphs. The caller owns sampling and KV tensors. */
export declare function barkSmallCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'llm_tts'> & {createBarkSmallWasm: Engine; createBarkSmallWebGpu?: Engine},
  stage: 'semantic' | 'coarse' | 'fine' | 'codec'
): typeof InferenceSession;
export declare function barkSmallWork(session: InferenceSession): {
  readonly dispatches: number; readonly submits: number; readonly runs: number;
} | undefined;

/** Full SD 1.5 U-Net step. Requires the pinned ORT 1.31.1 ONNX graph
 * with one externalData entry for weights.bin, a single provider, disabled
 * graph optimizations, enableCpuMemArena:false and enableMemPattern:false.
 * The FP32 inputs sample [B,4,64,64], timestep [B] and encoder_hidden_states
 * [B,77,768] produce out_sample [B,4,64,64].
 * sliced requires the pinned Slice-based graph in place of the default graph.
 * online opts into online attention on WebGPU. On WASM SIMD select at most
 * one of sdPv (probability-value kernel) and sdPanel (64-query GEMM panels).
 * sdFma enables fused multiply-add on WASM and requires sdPanel:true.
 * sdSoftmax enables SIMD softmax for B=1 on WASM with sdPanel:true and
 * sdFma:true. sdWinograd requires all three flags and adds Winograd
 * convolutions and fused multiply-add for QK and PV attention products.
 * Both sdSoftmax and sdWinograd delegate larger WASM batches to ORT
 * before dispatch.
 * Each provider ignores options specific to the other provider.
 * If the requested kernel is unavailable, ORT runs the supplied graph. */
export declare function unetSd15Candidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'unet_sd'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
  options?: {
    readonly online?: boolean;
    readonly sdPv?: boolean;
    readonly sdPanel?: boolean;
    readonly sdFma?: boolean;
    readonly sdSoftmax?: boolean;
    readonly sdWinograd?: boolean;
    readonly sliced?: boolean;
  },
): typeof InferenceSession;

/** Cumulative dispatches of successful U-Net predictions for this session. */
export declare function unetSd15Work(session: InferenceSession): {
  readonly dispatches: number;
} | undefined;

/** SAM 2.1 Hiera-Tiny, fixed positive point (480, 270).
 * TinyFused runs the image stem and first Hiera block. ORT runs the rest.
 * The FP32 image x [1,3,1024,1024] produces y [1,196611], three IoUs
 * followed by three 256 x 256 mask logits arrays. */
export declare function sam21ImageCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'sam23'>,
  source: { readonly weights: Uint8Array; readonly manifest: object; readonly tail: Uint8Array },
): typeof InferenceSession;

/** Cumulative stage counts. Undefined for sessions without the SAM plan. */
export declare function sam21Work(session: InferenceSession): {
  readonly prefixCalls: number; readonly tailCalls: number; readonly dispatches: number;
} | undefined;

// Structural so that importing the adapter does not require the GPU runtime
// or its ambient GPUDevice types in a WASM-only application.
type Engine = (...args: never[]) => unknown;
interface Plan90Core<Family extends string = 'wav2vec2'> {
  readonly WAV2VEC2_BASE_OUTPUTS?: boolean;
  TfwWeights: new (bytes: Uint8Array, metadata: object) => unknown;
  WasmPlan90Ops: new () => { readonly totalDispatches: number };
  PLAN90_WASM_ENGINES: Readonly<Record<Family, Engine>>;
  runPlan90Wasm: Engine;
  WebGpuPlan90Ops?: new (...args: never[]) => { readonly totalDispatches: number };
  PLAN90_WEBGPU_ENGINES?: Readonly<Record<Family, Engine>>;
  runPlan90WebGpu?: Engine;
}

/** Experimental session class for the pinned Wav2Vec2 Base 960h export.
 * Pass stock ORT and the matching @tinyfused/webgpu-core/plan90 module.
 * The source is the packed .tfw file and its parsed .tfw.json sidecar. */
export declare function wav2vec2Candidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental facebook/wav2vec2-base encoder with the pinned FP32 pack.
 * Unpadded input_values [B,16000] produce last_hidden_state [B,49,768]
 * and extract_features [B,49,512]. Older cores delegate to stock ORT. */
export declare const wav2vec2BaseCandidate: typeof wav2vec2Candidate;

/** Experimental dynamic CTC export for unpadded 52,800-sample windows.
 * Requires the pinned plan90_wav_fp32 pack. */
export declare function wav2vec2BatchCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Opt-in WebGPU Wav2Vec2 batch candidate. Normalize the first features
 * in [batch, channel, time] layout with the pinned FP32 batch export. */
export declare function wav2vec2NclCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Opt-in WebGPU Wav2Vec2 NCL with wide projections for B=8..32. */
export declare const wav2vec2WideCandidate: typeof wav2vec2NclCandidate;
/** WebGPU trial with tiled K2/3 feature convolutions. With resident:true,
 * use wide projections for every batch and retain one layout across calls.
 * With both resident and feature enabled, fuse the first convolution,
 * channel normalization and GELU into one dispatch. */
export declare function wav2vec2K23Candidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core,
  source: { readonly weights: Uint8Array; readonly manifest: object },
  options?: { readonly resident?: boolean; readonly feature?: boolean },
): typeof InferenceSession;

/** Experimental fixed-length encoder/decoder logits. Dynamic batch 1..32. */
export declare function flanT5Candidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'t5bart'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental logits for 12 input tokens and 16 causal decoder positions.
 * Pass 'onnx' to build the pinned FP32 weights from this exact graph on WASM.
 * The existing mixed and plan90_flan_fp32 sources retain their original routes. */
export declare function flanT5GreedyCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'t5bart'>,
  source: 'onnx',
): typeof InferenceSession;
export declare function flanT5GreedyCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'t5bart'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental B×3×224×224 classifier. Dynamic batch 1..32.
 * Requires the pinned plan90_vit_fp32 pack including FP32 projections. */
export declare function vitCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'vit'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental all-MiniLM-L6-v2 FP32 masked mean and L2 normalization.
 * Right-padded int32 input_ids and attention_mask [B,14] produce a
 * float32 sentence_embedding [B,384]. Dynamic batch 1..32. */
export declare function miniLMCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'text_enc'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental Granite PatchTST forecast with the pinned FP32 pack.
 * Complete float32 past_values [B,512,7] yield float32 prediction_outputs
 * [B,96,7]. The candidate requires B in 1..64, absolute values <= 747.24,
 * and population standard deviation <= 103 per 512-step series.
 * Other inputs use the original ORT session. */
export declare function patchTSTCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'ts_fm'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental autogluon/chronos-bolt-small v5 with the original FP32
 * safetensors file and its pinned offset manifest. Use ORT Web 1.31.1,
 * one thread, and only executionProviders with a single 'wasm' or 'webgpu'.
 * Recognized ORT defaults may be reused. Admitted options are copied before
 * loading the graph. The source must have exactly weights and manifest.
 * Finite context [B,96] produces quantile_preds [B,9,12] for B=1,2,4,8,16,32.
 * Other inputs and unsafe normalization go to the original session. */
export declare function chronosBoltCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'ts_fm'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Cumulative dispatches of completed Chronos-Bolt predictions in this session. */
export declare function chronosBoltWork(session: InferenceSession): {
  readonly dispatches: number;
} | undefined;

/** Experimental Whisper Tiny encoder with dynamic batch 1..32.
 * Finite float32 mel [B,80,3000] produces float32 hidden [B,1500,384].
 * With an older core only B=1 is accelerated. Larger batches use ORT.
 * The decoder stays with the caller. */
export declare function whisperTinyEncoderCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'asr_ext'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental Vocos.decode, FP32 mel [B,100,128] to audio [B,32512], B=1..32. */
export declare function vocosCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'vocoder'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental AudioSet classification, FP32 [B,1024,128] to [B,527], B=1..32. */
export declare function astCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'audio_ext'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental microsoft/resnet-50, plan90_resnet_fp32.
 * ImageNet-normalized float32 pixel_values [B,3,224,224] to logits [B,1000], B=1..32. */
export declare function resnetCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'cnn'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental microsoft/swin-tiny-patch4-window7-224, plan90_swin_fp32.
 * ImageNet-normalized float32 pixel_values [B,3,224,224] to logits [B,1000], B=1..32. */
export declare function swinCandidate(
  ort: typeof import('onnxruntime-web'),
  core: Plan90Core<'swin_segformer'>,
  source: { readonly weights: Uint8Array; readonly manifest: object },
): typeof InferenceSession;

/** Experimental WebGPU SAM 2.1 Hiera-Tiny encoder plus the pinned ORT decoder.
 * B1 with one fixed positive point (480,270). Pass raw file bytes. */
export declare function sam21NeckCandidate(
  ort: typeof import('onnxruntime-web'),
  core: { supportsSam21Graph: Engine; createSam21Neck: Engine },
  source: { readonly weights: Uint8Array; readonly layout: Uint8Array;
    readonly position: Uint8Array; readonly decoder: Uint8Array },
): typeof InferenceSession;

export declare function sam21NeckWork(session: InferenceSession): {
  readonly encoderCalls: number; readonly decoderCalls: number;
  readonly dispatches: number; readonly submits: number;
} | undefined;

/** SAM 2.1 Hiera-Tiny, one FP32 NCHW image and the fixed positive
 * point (480,270). Pass pack.bin, layout.json and position.f32 as raw bytes.
 * Use @tinyfused/webgpu-core/plan90/wasm for WASM SIMD or
 * @tinyfused/webgpu-core/plan90 for WebGPU, with one ORT thread.
 * The output y contains three IoU scores followed by three 256x256 masks. */
export declare function sam21CompleteCandidate(
  ort: typeof import('onnxruntime-web'),
  core: { supportsSam21Graph: Engine; createSam21Complete: Engine } | { createSam21CompleteWasm: Engine },
  source: { readonly weights: Uint8Array; readonly layout: Uint8Array; readonly position: Uint8Array },
): typeof InferenceSession;

/** Completed calls and measured backend work, including work before a failure.
 * WASM counts SIMD dispatches with zero GPU submissions. */
export declare function sam21CompleteWork(session: InferenceSession): {
  readonly encoderCalls: number; readonly decoderCalls: number;
  readonly dispatches: number; readonly submits: number;
} | undefined;

/** Complete microsoft/table-transformer-detection with the pinned model.safetensors.
 * Use a single WASM or WebGPU provider and one ORT thread. run(feeds) accepts CPU
 * pixel_values (finite FP32 [B,3,800,618]) and pixel_mask (all ones, int64
 * [B,800,618]) at B=1,2,4,8,16,32. Outputs are logits and pred_boxes. */
export declare function tableTransformerCandidate(
  ort: typeof import('onnxruntime-web'),
  core: { createTableTransformerWebGpu: Engine } | { createTableTransformerWasm: Engine },
  source: { readonly weights: Uint8Array },
): typeof InferenceSession;

/** Cumulative measured work, including work before failure. status() counts batches. */
export declare function tableTransformerWork(session: InferenceSession): {
  readonly dispatches: number; readonly submits: number; readonly pages: number;
} | undefined;

type WhisperCore = { createWhisperTinyWebGpu: Engine } | { createWhisperTinyWasm: Engine };

/** Experimental openai/whisper-tiny with the registered FP32 safetensors.
 * CPU mel [B,80,3000] to CPU hidden [B,1500,384], B=1,2,4,8,16,32.
 * Numerical qualification pending. Requires one thread and a single provider. */
export declare function whisperTinyFp32EncoderCandidate(
  ort: typeof import('onnxruntime-web'), core: WhisperCore,
  source: { readonly weights: Uint8Array },
): typeof InferenceSession;

/** Experimental last-token scores [B,51865] before filtering. The caller
 * supplies int32 tokens [B,L] with the four English transcription prefix IDs
 * and FP32 hidden [B,1500,384]. L=4..67. Other prefixes stay with ORT. */
export declare function whisperTinyDecoderCandidate(
  ort: typeof import('onnxruntime-web'), core: WhisperCore,
  source: { readonly weights: Uint8Array },
): typeof InferenceSession;

/** Physical stage work. A cache extension has one step and no new start. */
export declare function whisperTinyWork(session: InferenceSession): {
  readonly dispatches: number; readonly submits: number; readonly rows: number;
  readonly starts: number; readonly steps: number;
} | undefined;

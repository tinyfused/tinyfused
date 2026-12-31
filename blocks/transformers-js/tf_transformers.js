// @tinyfused/transformers — opt-in acceleration for @huggingface/transformers (transformers.js): keep your own
// `@huggingface/transformers` (a peer dependency, tested versions in tf_status.js TESTED_TRANSFORMERS) and import from
// `@tinyfused/transformers` where you want acceleration. Every export is the original's; pipeline() and a few model /
// processor classes are wrapped. On an untested transformers.js version every call goes to the original (rc.3).
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0, Hugging Face) is imported, not copied.
//
// Explicit FP32 Xenova/all-MiniLM-L6-v2 also uses a verified SDK export
// on CPU/WASM without a GPU. See tf_minilm.js for the exact load contract.
// Accelerated (0.1): pipeline('feature-extraction', <one of MODELS>, { device: 'webgpu', dtype: fp32 | fp16 |
// auto | unset, revision: unset or the pinned one }) on an adapter with shader-f16 + subgroups, called with
// { pooling: <the model's sentence-transformers pooling>, normalize: true } and every input within the model's
// max_seq_length → tinyfused's WGSL embedders (embedder.js, embedders 0.6.0-rc kernels). The output is the original's
// Tensor class, dims [n, dim] float32, as transformers.js returns it.
// Everything else → the original pipeline, automatically: other tasks / models / devices / dtypes, other pooling or
// normalize: false, inputs longer than our max length, model_file_name / a subfolder other than onnx, any
// accelerated-path error (per call; { tinyfused: { strictErrors: true } } or TINYFUSED_STRICT_ERRORS=1 rejects with
// TinyfusedError instead, tf_status.js strictErrors). `pipe.tinyfused` says what ran and why. Option { tinyfused: { accelerate: false } } forces the original.
import * as T from '@huggingface/transformers';
import { embeddingPipeline, MODELS } from './tf_embeddings.js';
export { MODELS };
import { shadowOptions, verifyBudget, verifyPipeline } from './tf_verify.js';
import { bartDeviceReason, cpuDevice, fallbackStatus, groundingDeviceReason, modelGuards, probeAdapter, short, transformersDisableReason, versionReason, announce, lazy, setStatus, tfOptions, TESTED_TRANSFORMERS } from './tf_status.js';

export * from '@huggingface/transformers';

/* rc.3: read once at import. Non-null → every entry point below goes to the original before any tinyfused module or
   weight request, and says why (console.info once per call + .tinyfused). */
const VR = versionReason(T);
const entryGate = () => VR || transformersDisableReason();
const gated = (what, id, why) => { announce(what, id, false, [why]); return fallbackStatus([why]); };
// The options the original receives: the caller's, minus our own `tinyfused` key (never mutates the caller's object).
const stripTf = (options) => {
  if (!options || typeof options !== 'object') return options;
  const { tinyfused: _tf, ...o } = options;
  return o;
};

/* 0.3 (SlimSAM): SamModel and AutoProcessor shadow the star re-export (local exports take precedence in ESM). Both load
   tf_sam.js lazily, so users who never touch SAM never load its modules; any id we do not accelerate goes straight to
   the original class. If tf_sam.js cannot load, the original runs and the reason is reported. */
const SAM_IDS = ['Xenova/slimsam-77-uniform'];
const samModule = (what, id) => lazy(what, id, 'SAM', () => import('./tf_sam.js'));
export class SamModel extends T.SamModel {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('SamModel', id, gate); const r = await T.SamModel.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    const m = SAM_IDS.includes(id) ? await samModule('SamModel', id) : null;
    if (m) return m.SamModel.from_pretrained(id, options);
    const o = stripTf(options);
    const reasons = SAM_IDS.includes(id) ? ['tinyfused SAM module failed to load'] : [`model ${id} (accelerated: ${SAM_IDS.join(', ')})`];
    if (!SAM_IDS.includes(id)) announce('SamModel', id, false, reasons);
    const r = await T.SamModel.from_pretrained(id, o); setStatus(r, fallbackStatus(reasons)); return r;
  }
}
export class AutoProcessor extends T.AutoProcessor {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('AutoProcessor', id, gate); const r = await T.AutoProcessor.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    const m = SAM_IDS.includes(id) ? await samModule('AutoProcessor', id) : WESP_IDS.includes(id) ? await wespModule('AutoProcessor', id) : null;
    if (m) return m.AutoProcessor.from_pretrained(id, options);
    const o = stripTf(options);
    return T.AutoProcessor.from_pretrained(id, o);
  }
}

/* WeSpeaker ResNet34-LM (E1086–E1110): AutoModel shadows the re-export; only WESP_IDS load tf_wesp.js (lazily), every
   other id goes straight to the original AutoModel. tf_wesp.js itself falls back per call (see its header).
   Wave JS-1: VIT_IDS (DINOv2) load tf_vit.js and VAD_IDS (Silero VAD) load tf_vad.js the same way. */
const WESP_IDS = ['onnx-community/wespeaker-voxceleb-resnet34-LM'];
const wespModule = (what, id) => lazy(what, id, 'WeSpeaker', () => import('./tf_wesp.js'));
const VIT_IDS = ['Xenova/dinov2-small', 'Xenova/dinov2-base'];
/* Phase B-2: CLIP / SigLIP vision towers (tf_vit.js, onnx/vision_model*.onnx) */
const CLIP_IDS = ['Xenova/clip-vit-base-patch32', 'Xenova/clip-vit-base-patch16', 'Xenova/clip-vit-large-patch14'];
const SIGLIP_IDS = ['Xenova/siglip-base-patch16-224', 'Xenova/siglip-base-patch16-384'];
const TOWER_IDS = [...CLIP_IDS, ...SIGLIP_IDS];
const vitModule = (what, id) => lazy(what, id, 'ViT', () => import('./tf_vit.js'));
const DEPTH_IDS = ['onnx-community/depth-anything-v2-small', 'onnx-community/depth-anything-v2-base'];
const depthModule = (what, id) => lazy(what, id, 'depth', () => import('./tf_depth.js'));
/* Text embedders (AutoModel, pipeline('feature-extraction')) and the XLM-R reranker
   (AutoModelForSequenceClassification) → tf_text_v4.js, lazily, for their ids only. */
// No accelerated route: fp16 is held (tf_text_v4.js) and the fp32 weights are outside the original's file list.
const ARCTIC_L = 'Snowflake/snowflake-arctic-embed-l-v2.0';
const TEXT_V4_IDS = ['Xenova/all-mpnet-base-v2', 'nomic-ai/nomic-embed-text-v1.5', 'Xenova/bge-m3', ARCTIC_L, 'Snowflake/snowflake-arctic-embed-m-v2.0'];
const RERANK_V4_IDS = ['onnx-community/bge-reranker-v2-m3-ONNX'];
const textV4Module = (what, id) => lazy(what, id, 'text-v4', () => import('./tf_text_v4.js'));
/* Phase B-2: background removal (RMBG-1.4) → tf_rmbg.js, lazily, for its ids only: AutoModel (the model card),
   AutoModelForImageSegmentation, pipeline('background-removal' | 'image-segmentation'). */
const RMBG_IDS = ['briaai/RMBG-1.4'];
const rmbgModule = (what, id) => lazy(what, id, 'RMBG', () => import('./tf_rmbg.js'));
const VAD_IDS = ['onnx-community/silero-vad'];
const vadModule = (what, id) => lazy(what, id, 'VAD', () => import('./tf_vad.js'));
export class AutoModel extends T.AutoModel {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('AutoModel', id, gate); const r = await T.AutoModel.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    const m = WESP_IDS.includes(id) ? await wespModule('AutoModel', id)
      : VIT_IDS.includes(id) ? await vitModule('AutoModel', id)
        : VAD_IDS.includes(id) ? await vadModule('AutoModel', id)
          : TEXT_V4_IDS.includes(id) ? await textV4Module('AutoModel', id)
            : RMBG_IDS.includes(id) ? await rmbgModule('AutoModel', id) : null;
    if (m) return m.AutoModel.from_pretrained(id, options);
    const o = stripTf(options);
    if (TOWER_IDS.includes(id)) {   // AutoModel loads the dual-tower model.onnx (text + vision inputs): not accelerated
      const cls = CLIP_IDS.includes(id) ? 'CLIPVisionModel, CLIPVisionModelWithProjection' : 'SiglipVisionModel';
      const reasons = [`AutoModel loads the dual-tower onnx/model.onnx (accelerated for ${id}: ${cls}, pipeline('image-feature-extraction'))`];
      announce('AutoModel', id, false, reasons);
      const r = await T.AutoModel.from_pretrained(id, o); setStatus(r, fallbackStatus(reasons)); return r;
    }
    const r = await T.AutoModel.from_pretrained(id, o);
    if (WESP_IDS.includes(id) || VIT_IDS.includes(id) || VAD_IDS.includes(id) || TEXT_V4_IDS.includes(id) || RMBG_IDS.includes(id)) setStatus(r, fallbackStatus(['tinyfused module failed to load']));
    return r;
  }
}
// Keep the public SDK subclass and resolve its accelerated implementation lazily.
async function visionModel(name, ids, load, label, id, options) {
  const original = async status => {
    const result = await T[name].from_pretrained(id, stripTf(options));
    setStatus(result, status);
    return result;
  };
  const gate = entryGate();
  if (gate) return original(gated(name, id, gate));
  const supported = ids.includes(id);
  const module = supported ? await load(name, id) : null;
  if (module) return module[name].from_pretrained(id, options);
  const reason = supported ? `tinyfused ${label} module failed to load` : `model ${id} (accelerated: ${ids.join(', ')})`;
  announce(name, id, false, [reason]);
  return original(fallbackStatus([reason]));
}

export class Dinov2Model extends T.Dinov2Model {
  static async from_pretrained(id, options = {}) {
    return visionModel('Dinov2Model', VIT_IDS, vitModule, 'ViT', id, options);
  }
}

function towerClass(name, ids) {
  return class extends T[name] {
    static async from_pretrained(id, options = {}) {
      return visionModel(name, ids, vitModule, 'ViT', id, options);
    }
  };
}
export const CLIPVisionModel = towerClass('CLIPVisionModel', CLIP_IDS);
export const CLIPVisionModelWithProjection = towerClass('CLIPVisionModelWithProjection', CLIP_IDS);
export const SiglipVisionModel = towerClass('SiglipVisionModel', SIGLIP_IDS);

export class AutoModelForImageSegmentation extends T.AutoModelForImageSegmentation {
  static async from_pretrained(id, options = {}) {
    return visionModel('AutoModelForImageSegmentation', RMBG_IDS, rmbgModule, 'RMBG', id, options);
  }
}

export class AutoModelForDepthEstimation extends T.AutoModelForDepthEstimation {
  static async from_pretrained(id, options = {}) {
    return visionModel('AutoModelForDepthEstimation', DEPTH_IDS, depthModule, 'depth', id, options);
  }
}

/* 0.4 (reranker, run 149): AutoTokenizer and AutoModelForSequenceClassification shadow the re-export the same way, for
   mixedbread-ai/mxbai-rerank-xsmall-v1 only (its model-card usage); tf_rerank.js (mxbai.js kernels + tf_tok.js memoised
   tokenizer, E778 / E785 / E786) loads lazily, other ids go straight to the original class. */
const RERANK_IDS = ['mixedbread-ai/mxbai-rerank-xsmall-v1'];
const rerankModule = (what, id) => lazy(what, id, 'reranker', () => import('./tf_rerank.js'));
export class AutoTokenizer extends T.AutoTokenizer {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('AutoTokenizer', id, gate); const r = await T.AutoTokenizer.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    const m = RERANK_IDS.includes(id) ? await rerankModule('AutoTokenizer', id) : null;
    if (m) return m.AutoTokenizer.from_pretrained(id, options);
    const { tinyfused: _tf, opts: o } = tfOptions(options);
    const tok = await T.AutoTokenizer.from_pretrained(id, o);
    // E806 (run 152): the cross-encoder ids get tf_tok_bert.js (per-chunk memo over the original's own encode; bitwise
    // on 1274 / 1274 calls, E806a); anything outside its scope still goes to the original _call. Opt out with
    // { tinyfused: { fastTokenizer: false } }.
    if (CE_IDS.includes(id) && _tf.fastTokenizer !== false && o.revision === undefined && o.subfolder === undefined) {
      // a failed patch leaves the original tokenizer in place and says why (as tf_rerank.js does for its tokenizer)
      try { const { patchTokenizerBert } = await import('./tf_tok_bert.js'); patchTokenizerBert(tok, T); }
      catch (e) { setStatus(tok, { fast: 0, original: 0, disabled: 'patch failed: ' + String(e && e.message || e).slice(0, 160) }); }
    }
    return tok;
  }
}
/* 0.5-dev (cross-encoder, run 151): cross-encoder/ms-marco-MiniLM-L6-v2 and its Xenova port → tf_ce.js (msm.js kernels,
   fp32 original weights, E798 / E800), lazily; its tokenizer gets tf_tok_bert.js (E806, run 152). */
const CE_IDS = ['cross-encoder/ms-marco-MiniLM-L6-v2', 'Xenova/ms-marco-MiniLM-L-6-v2'];
const ceModule = (id) => lazy('AutoModelForSequenceClassification', id, 'cross-encoder', () => import('./tf_ce.js'));
export class AutoModelForSequenceClassification extends T.AutoModelForSequenceClassification {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('AutoModelForSequenceClassification', id, gate); const r = await T.AutoModelForSequenceClassification.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    const m = RERANK_IDS.includes(id) ? await rerankModule('AutoModelForSequenceClassification', id) : CE_IDS.includes(id) ? await ceModule(id)
      : RERANK_V4_IDS.includes(id) ? await textV4Module('AutoModelForSequenceClassification', id) : null;
    if (m) return m.AutoModelForSequenceClassification.from_pretrained(id, options);
    const o = stripTf(options);
    const ACC = [...RERANK_IDS, ...CE_IDS, ...RERANK_V4_IDS];
    const reasons = ACC.includes(id) ? ['tinyfused reranker module failed to load'] : [`model ${id} (accelerated: ${ACC.join(', ')})`];
    announce('AutoModelForSequenceClassification', id, false, reasons);
    const r = await T.AutoModelForSequenceClassification.from_pretrained(id, o); setStatus(r, fallbackStatus(reasons)); return r;
  }
}

/* 0.8-dev (Florence-2, run 281, E1035): Florence2ForConditionalGeneration shadows the re-export for
   onnx-community/Florence-2-base-ft only; tf_florence.js (DaViT + BART kernels, GPU greedy loop) loads lazily, every
   other id goes straight to the original class. Processor / tokenizer / post_process_generation stay the original's. */
const CLAP_IDS = ['Xenova/clap-htsat-unfused'];
const MARIAN_IDS = ['Xenova/opus-mt-en-de'];
const T5_IDS = ['Xenova/t5-small'];
const BART_IDS = ['Xenova/bart-large-mnli'];
const GROUNDING_IDS = ['onnx-community/grounding-dino-tiny-ONNX'];
const FLORENCE_IDS = ['onnx-community/Florence-2-base-ft'];
export class Florence2ForConditionalGeneration extends T.Florence2ForConditionalGeneration {
  static async from_pretrained(id, options = {}) {
    const gate = entryGate();
    if (gate) { const s = gated('Florence2ForConditionalGeneration', id, gate); const r = await T.Florence2ForConditionalGeneration.from_pretrained(id, stripTf(options)); setStatus(r, s); return r; }
    let m = null, why = `model ${id} (accelerated: ${FLORENCE_IDS.join(', ')})`;
    if (FLORENCE_IDS.includes(id)) {
      try { m = await import('./tf_florence.js'); }
      catch (e) { why = 'tinyfused Florence module failed to load: ' + String(e && e.message || e).slice(0, 200); }
    }
    if (m) return m.Florence2ForConditionalGeneration.from_pretrained(id, options);
    announce('Florence2ForConditionalGeneration', id, false, [why]);
    const r = await T.Florence2ForConditionalGeneration.from_pretrained(id, stripTf(options)); setStatus(r, fallbackStatus([why])); return r;
  }
}

/* 0.1 merged package: task 'automatic-speech-recognition' → tf_asr.js (Whisper kernels, E571), imported lazily so that
   embeddings-only users never load the Whisper modules. If that module cannot load, the original pipeline runs. */
// `model = null` as in the original's signature (its pipeline.length is 1; the node gate B2 compares arities). Every
// use below treats null and undefined alike (`??`, table lookups), and null is what the original substitutes itself.
export async function pipeline(task, model = null, options = {}) {
  /* TINYFUSED_VERIFY (tf_verify.js): off → the routed pipeline itself; on → its first N accelerated calls also run the
     original pipeline and log one parity line each to console.error. An invalid setting throws before any load. */
  const budget = verifyBudget(tfOptions(options).tinyfused);
  const p = await routePipeline(task, model, options);
  return verifyPipeline(p, { engine: `${task} ${model ?? '(default model)'}`, budget, original: () => T.pipeline(task, model, shadowOptions(options)) });
}
async function routePipeline(task, model, options) {
  const gate = entryGate();
  if (gate) { const s = gated(task, model, gate); const p = await T.pipeline(task, model, stripTf(options)); setStatus(p, s); return p; }
  if (task === 'zero-shot-object-detection' && GROUNDING_IDS.includes(model)) {
    const grounding = await lazy(task, model, 'Grounding DINO', () => import('./grounding/index.js'));
    if (grounding) return grounding.groundingPipeline(task, model, options);
  }
  if (task === 'zero-shot-audio-classification' && CLAP_IDS.includes(model)) {
    const clap = await lazy(task, model, 'CLAP', () => import('./clap/index.js'));
    if (clap) return clap.clapPipeline(task, model, options);
  }
  if (task === 'zero-shot-classification' && BART_IDS.includes(model)) {
    const bart = await lazy(task, model, 'BART', () => import('./bart/index.js'));
    if (bart) return bart.bartPipeline(task, model, options);
  }
  if (task === 'translation' && MARIAN_IDS.includes(model)) {
    const marian = await lazy(task, model, 'MarianMT', () => import('./marian/index.js'));
    if (marian) return marian.marianPipeline(task, model, options);
  }
  if (task === 'text2text-generation' && T5_IDS.includes(model)) {
    const t5 = await lazy(task, model, 'T5', () => import('./t5/index.js'));
    if (t5) return t5.t5Pipeline(task, model, options);
  }
  if (task === 'automatic-speech-recognition') {
    if ((model === 'onnx-community/moonshine-base-ONNX' || model === 'onnx-community/moonshine-tiny-ONNX') &&
        options?.dtype === 'fp32' && options.device && options.device === cpuDevice(T)) {
      const wasm = await lazy(task, model, 'Moonshine', () => import('./moonshine_wasm/index.js'));
      if (wasm) return wasm.moonshinePipeline(task, model, options);
    }
    if (model === 'onnx-community/whisper-base' && options?.dtype === 'fp32' &&
        options.device && options.device === cpuDevice(T)) {
      const wasm = await lazy(task, model, 'Whisper Base', () => import('./whisper_wasm/index.js'));
      if (wasm) return wasm.whisperPipeline(task, model, options);
    }
    let asr = null, why = '';
    try { asr = (await import('./tf_asr.js')).asrPipeline; } catch (e) { why = 'tinyfused ASR module failed to load: ' + String(e && e.message || e).slice(0, 200); }
    if (asr) return asr(task, model, options);
    const o = stripTf(options);
    announce(task, model, false, [why]);
    const p = await T.pipeline(task, model, o); setStatus(p, fallbackStatus([why])); return p;
  }
  /* Wave JS-1: image-feature-extraction (DINOv2; Phase B-2: CLIP / SigLIP vision towers) and depth-estimation (Depth Anything V2; its default model is ours)
     → tf_vit.js / tf_depth.js, lazily, for their ids only. */
  const visionId = model ?? (task === 'depth-estimation' ? DEPTH_IDS[0] : null);
  const vision = task === 'image-feature-extraction' && (VIT_IDS.includes(visionId) || TOWER_IDS.includes(visionId)) ? ['vit', vitModule]
    : task === 'depth-estimation' && DEPTH_IDS.includes(visionId) ? ['depth', depthModule] : null;
  if (vision) {
    const m = await vision[1](task, visionId);
    if (m) return vision[0] === 'vit' ? m.imageFeaturePipeline(task, visionId, options) : m.depthPipeline(task, visionId, options);
    const reasons = [`tinyfused ${vision[0]} module failed to load`];
    const p = await T.pipeline(task, model, stripTf(options)); setStatus(p, fallbackStatus(reasons)); return p;
  }
  if ((task === 'background-removal' || task === 'image-segmentation') && RMBG_IDS.includes(model)) {
    const m = await rmbgModule(task, model);
    if (m) return m.segmentationPipeline(task, model, options);
    const reasons = ['tinyfused RMBG module failed to load'];
    const p = await T.pipeline(task, model, stripTf(options)); setStatus(p, fallbackStatus(reasons)); return p;
  }
  if ((task === 'feature-extraction' || task === 'embeddings') && TEXT_V4_IDS.includes(model)) {
    const m = await textV4Module(task, model);
    if (m) return m.featurePipeline(task, model, options);
    const reasons = ['tinyfused text-v4 module failed to load'];
    const p = await T.pipeline(task, model, stripTf(options)); setStatus(p, fallbackStatus(reasons)); return p;
  }
  return embeddingPipeline(task, model, options);
}

/* v0.2 standalone engines: text guardrails (text_enc packs), end-of-turn detection, ViTPose, InsightFace, Granite
   Docling and Surya OCR. Each loads a tinyfused packed plan (.tfw + manifest) or named tensors, not a transformers.js
   model id, so there is no original to fall back to: errors reach the caller. Each module loads on first call;
   importing this file loads none of them. Every engine they return has dispose() (idempotent). */
const standalone = (load, name) => async (...args) => (await load())[name](...args);
const guardrails = () => import('./tf_guardrails.js');
const docOcr = () => import('./tf_doc_ocr.js');
export const createTextGuardrails = standalone(guardrails, 'createTextGuardrails');
export const loadTextGuardrails = standalone(guardrails, 'loadTextGuardrails');
export const createTurnDetector = standalone(() => import('./tf_turn_detect.js'), 'createTurnDetector');
export const createVitPose = standalone(() => import('./tf_vitpose.js'), 'createVitPose');
export const createInsightFace = standalone(() => import('./tf_insightface.js'), 'createInsightFace');
export const createDocOcr = standalone(docOcr, 'createDocOcr');
export const createSuryaDetector = standalone(docOcr, 'createSuryaDetector');
export const createSuryaRecognizer = standalone(docOcr, 'createSuryaRecognizer');

/* diagnostics(): what this package would accelerate here and why the rest goes to transformers.js. Built from the id
   lists above (one list per decision); a drop-in engine's reason is the one its calls would get before any weight
   request (loadGuards: untested version, env, WebGPU adapter). Requests an adapter, never a device; loads no model. */
const DROP_IN_ENGINES = [
  ['feature-extraction', "pipeline('feature-extraction' | 'embeddings')", () => Object.keys(MODELS)],
  ['text-embeddings-v4', "pipeline('feature-extraction' | 'embeddings'), AutoModel", () => TEXT_V4_IDS.filter((id) => id !== ARCTIC_L)],
  ['asr', "pipeline('automatic-speech-recognition')", async () => Object.keys((await import('./tf_asr.js')).ASR_MODELS)],
  ['sam', 'SamModel, AutoProcessor', () => SAM_IDS],
  ['wespeaker', 'AutoModel, AutoProcessor', () => WESP_IDS],
  ['dinov2', "Dinov2Model, AutoModel, pipeline('image-feature-extraction')", () => VIT_IDS],
  ['clip-siglip-vision', "CLIPVisionModel, CLIPVisionModelWithProjection, SiglipVisionModel, pipeline('image-feature-extraction')", () => TOWER_IDS],
  ['depth', "AutoModelForDepthEstimation, pipeline('depth-estimation')", () => DEPTH_IDS],
  ['rmbg', "AutoModel, AutoModelForImageSegmentation, pipeline('background-removal' | 'image-segmentation')", () => RMBG_IDS],
  ['silero-vad', 'AutoModel', () => VAD_IDS],
  ['reranker', 'AutoTokenizer, AutoModelForSequenceClassification', () => [...RERANK_IDS, ...RERANK_V4_IDS]],
  ['cross-encoder', 'AutoModelForSequenceClassification', () => CE_IDS],
  ['florence2', 'Florence2ForConditionalGeneration', () => FLORENCE_IDS],
  ['clap', "pipeline('zero-shot-audio-classification')", () => CLAP_IDS, 'opt_in'],
  ['marian', "pipeline('translation')", () => MARIAN_IDS, 'opt_in'],
  ['t5', "pipeline('text2text-generation')", () => T5_IDS, 'opt_in'],
  ['bart', "pipeline('zero-shot-classification')", () => BART_IDS, 'opt_in'],
  ['grounding-dino', "pipeline('zero-shot-object-detection')", () => GROUNDING_IDS, 'opt_in'],
];
const STANDALONE_ENGINES = [
  ['text-guardrails', ['createTextGuardrails', 'loadTextGuardrails']],
  ['turn-detection', ['createTurnDetector']],
  ['vitpose', ['createVitPose']],
  ['insightface', ['createInsightFace']],
  ['doc-ocr', ['createDocOcr', 'createSuryaDetector', 'createSuryaRecognizer']],
];
function reportAdapter({ adapter, reason }) {
  if (!adapter) return { available: false, reason, features: [] };
  try { return { available: true, features: [...adapter.features].map(String).sort() }; }
  catch { return { available: true, features: [] }; }
}

function sdkState() {
  try { return { version: T.env.version ?? null, guards: VR ? [VR] : modelGuards(T, {}) }; }
  catch (error) { return { version: null, guards: ['diagnostics failed: ' + short(error)] }; }
}

// Model lists describe potential routes. Verification of the file, options,
// worker and actual execution remains the responsibility of each loader.
const wasmCandidates = new Map([
  ['dinov2', ['Xenova/dinov2-small']],
  ['feature-extraction', ['Xenova/all-MiniLM-L6-v2']],
  ['silero-vad', VAD_IDS],
  ['clap', CLAP_IDS],
  ['marian', MARIAN_IDS],
  ['t5', T5_IDS],
  ['bart', BART_IDS],
  ['grounding-dino', GROUNDING_IDS],
  ['florence2', FLORENCE_IDS],
]);

async function wasmAvailable(guards) {
  try {
    if (guards.some(reason => !/WebGPU adapter/.test(reason))) return false;
    if (!cpuDevice(T) || typeof WebAssembly === 'undefined') return false;
    const { loaderReasons } = await import('./stock_load.js');
    return loaderReasons(T, {}).length === 0;
  } catch { return false; }
}

const cachedGraphEngines = new Set(['grounding-dino', 'bart', 'clap', 'marian', 't5', 'florence2']);

async function graphRestriction(id, guards) {
  if (!cachedGraphEngines.has(id)) return '';
  const device = cpuDevice(T);
  if (!device && id !== 'florence2') return 'missing or ambiguous ONNX provider';
  const reason = id === 'grounding-dino' ? groundingDeviceReason(T)
    : id === 'bart' ? bartDeviceReason(device) : '';
  if (reason || guards.length) return reason;
  const { loaderReasons } = await import('./stock_load.js');
  return loaderReasons(T, {}).join('; ');
}

async function diagnosticRoute(id, list, guards, wasm) {
  try {
    const restriction = await graphRestriction(id, guards);
    const wasmModels = wasm && !restriction ? Array.from(wasmCandidates.get(id) ?? []) : [];
    const reason = [...guards, restriction].filter(Boolean).join('; ');
    if (reason && wasmModels.length) {
      return { models: [...wasmModels], wasmModels, status: 'active', reason: reason + '. Without WebGPU only Silero VAD in a browser and calls with tinyfused.accelerate: true can accelerate.' };
    }
    return { models: [...await list()], wasmModels, status: reason ? 'skipped' : 'active', reason };
  } catch (error) {
    const failure = 'tinyfused module failed to load: ' + short(error);
    return { models: [], wasmModels: [], status: 'skipped', reason: [...guards, failure].join('; ') };
  }
}

export async function diagnostics(options = {}) {
  const nav = Object.hasOwn(options ?? {}, 'navigator') ? options.navigator : globalThis.navigator;
  const webgpu = reportAdapter(await probeAdapter(nav));
  const { guards, version } = sdkState();
  if (!guards.length && !webgpu.available) guards.push(webgpu.reason);
  const engines = [];
  const wasm = await wasmAvailable(guards);
  for (const [id, entry, models, activation = 'default'] of DROP_IN_ENGINES) {
    const route = await diagnosticRoute(id, models, guards, wasm);
    engines.push({ id, kind: 'drop-in', entry, ...route, activation });
  }
  for (const [id, exports] of STANDALONE_ENGINES) {
    engines.push({ id, kind: 'standalone', entry: exports.join(', '), exports, models: [], status: 'standalone', activation: 'opt_in',
      reason: 'loads a tinyfused pack, not a transformers.js model: no original to fall back to; call it explicitly' });
  }
  return {
    package: '@tinyfused/transformers',
    transformers: { version, tested: [...TESTED_TRANSFORMERS], reason: VR },
    webgpu,
    engines,
  };
}

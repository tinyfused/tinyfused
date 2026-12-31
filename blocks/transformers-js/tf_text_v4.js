// SPDX-License-Identifier: MIT
// tf_text_v4.js — Text embedders and the XLM-R reranker for @tinyfused/transformers, with transformers.js 4.3.2's
// interface: pipeline('feature-extraction') (transformers.js's own FeatureExtractionPipeline around the accelerated
// model: its tokenizer, truncation, `{ pooling, normalize, quantize }`), AutoModel, and (reranker)
// AutoModelForSequenceClassification:
//   const extractor = await pipeline('feature-extraction', 'nomic-ai/nomic-embed-text-v1.5', { device: 'webgpu' });
//   const out = await extractor(['search_query: …'], { pooling: 'mean', normalize: true });   // Tensor [B, 768]
//   const model = await AutoModelForSequenceClassification.from_pretrained('onnx-community/bge-reranker-v2-m3-ONNX', { device: 'webgpu', dtype: 'fp16' });
//   const { logits } = await model(tokenizer(queries, { text_pair: docs, padding: true, truncation: true }));   // [B, 1]
// tinyfused code; transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: the ids in TEXT_V4_MODELS / RERANK_V4_MODELS, device 'webgpu', dtype unset | auto | fp32 | fp16 where the
// file the original would load is onnx/model.onnx (→ f32 kernels) or onnx/model_fp16.onnx (→ f16 kernels) — with the
// external data files the original's own file list names read the same way (Xenova/bge-m3 fp32: model.onnx +
// model.onnx_data) — revision unset | 'main' → text_v4_gpu.js: the encoder parsed from that same file
// (text_v4_weights.js, every node checked), one CommandBatch per forward. Per call: input_ids int64 [B, S] (1 ≤ B ≤
// 64, 1 ≤ S ≤ maxSeq: the export's positions, its baked rotary rows, or config.max_position_embeddings; and the
// (power-of-2 B, S bucket) plan within text_v4_gpu.js's single-plan cap, 4 × its byte budget — over it, that call → the original),
// attention_mask int64 of 0 / 1 with a 1 in every row (absent = all ones), token_type_ids all zero or absent →
// exactly the graph's outputs with the original's names, dims and Tensor class (last_hidden_state / token_embeddings
// float32 [B, S, E], every row; sentence_embedding [B, E]; the reranker's logits [B, labels]). int32 inputs, other
// mask values and an all-zero mask row → the original (its session takes int64; its additive mask treats them
// differently). Everything else → the original model, loaded lazily on the first call that needs it; a load that
// falls back is the original pipeline / model, whole. `.tinyfused` says what ran and why; { tinyfused: { accelerate:
// false } } forces the original.
// Snowflake/snowflake-arctic-embed-m-v2.0 (model_type gte) is loaded by 4.3.2's AutoModel through its base-class
// fallback (a warning), as the original pipeline does; accelerated, the outputs are the same two.
// Not accelerated (→ original, with the reason): Xenova/bge-m3 and Snowflake/snowflake-arctic-embed-l-v2.0 in fp16
// (FP16_HELD), the fp32 exports whose weights live in a model.onnx_data that 4.3.2
// does not list (onnx-community/bge-reranker-v2-m3-ONNX, Snowflake/snowflake-arctic-embed-l-v2.0: the original loads
// model.onnx alone; the reader reports the missing data), onnx-community/bge-m3-ONNX; Xenova/bge-reranker-v2-m3 does
// not exist.
import * as T from '@huggingface/transformers';
import { announce, setStatus, fallbackStatus, tfOptions } from './tf_status.js';
import { loadVision, visionModel, visionReasons } from './tf_vit.js';

export const TEXT_V4_MODELS = {
  'Xenova/all-mpnet-base-v2': { family: 'mpnet' },
  'nomic-ai/nomic-embed-text-v1.5': { family: 'nomic' },
  'Xenova/bge-m3': { family: 'xlmr', fp16: false },
  'Snowflake/snowflake-arctic-embed-l-v2.0': { family: 'xlmr', fp16: false },
  'Snowflake/snowflake-arctic-embed-m-v2.0': { family: 'gte' },
};
export const RERANK_V4_MODELS = {
  'onnx-community/bge-reranker-v2-m3-ONNX': { family: 'xlmr', head: true },
};
/** Models with `fp16: false`: their FP16 answers were 1.0 % and 1.3 %
 *  (relative L2) from the original's in FP16 on 4.3.2 and 4.4.0. The limit there is 1 %. */
export const FP16_HELD = "dtype fp16: the answer differs from the original's FP16 answer by more than 1 % for this model";
const ALL = { ...TEXT_V4_MODELS, ...RERANK_V4_MODELS };
export const MAX_B = 64;

async function textEngine(bytes, device, precision, config, external, M) {
  const [{ readModel }, { extractTextV4 }, { TextV4Gpu }] = await Promise.all([import('./onnx_graph.js'), import('./text_v4_weights.js'), import('./text_v4_gpu.js')]);
  const heads = config?.num_attention_heads ?? config?.n_head;
  const W = extractTextV4(readModel(bytes, { external }), heads ? { heads } : {});
  if (W.family !== M.family) throw new Error(`the export is a ${W.family} encoder, expected ${M.family}`);
  if (!!W.head !== !!M.head) throw new Error(W.head ? 'the export has a classifier head' : 'the export has no classifier head');
  const odd = W.outputs.find((o) => !OUTPUT_DIMS[o.kind]);
  if (odd) throw new Error(`output ${odd.name}: kind ${odd.kind} has no dims`);
  return new TextV4Gpu(device, W, { precision, release: true });
}

// the original's session takes int64 token inputs only (ORT rejects int32): other types → the original, as they are
const i64 = (t) => (t && t.dims && t.dims.length === 2 && t.type === 'int64' ? t : null);
/** The longest sequence the export takes: its position table (RoBERTa / MPNet ids start past the padding id), the
 *  baked rotary tables (GTE), else config.max_position_embeddings (Nomic: rotary computed from positions). */
export function maxSeq(W, config) {
  if (W.emb.pos) return W.emb.pos.rows - (W.emb.padId ?? 0) - 1;
  if (W.rope?.tables) return Math.min(W.rope.tables.rows, config?.max_position_embeddings ?? Infinity);
  return config?.max_position_embeddings ?? 2048;
}
/** Token inputs → { ids, mask, B, S } or { reason }. */
function tokenInput(inputs, maxS) {
  if (!inputs || typeof inputs !== 'object') return { reason: 'inputs is not an object' };
  const x = i64(inputs.input_ids);
  if (!x) return { reason: `input_ids ${inputs.input_ids ? `${inputs.input_ids.type} ${JSON.stringify(inputs.input_ids.dims)}` : 'missing'} (accelerated: int64 [B, S])` };
  const [B, S] = x.dims;
  if (!(B >= 1 && B <= MAX_B)) return { reason: `batch ${B} (accelerated: 1–${MAX_B})` };
  if (!(S >= 1 && S <= maxS)) return { reason: `sequence length ${S} (accelerated: 1–${maxS})` };
  let mask = null;
  if (inputs.attention_mask !== undefined) {
    const m = inputs.attention_mask;
    if (!m?.dims || m.dims.length !== 2 || m.dims[0] !== B || m.dims[1] !== S) return { reason: `attention_mask ${JSON.stringify(m?.dims)} for input_ids [${B}, ${S}]` };
    if (m.type !== 'int64') return { reason: `attention_mask ${m.type} (accelerated: int64)` };
    // the original masks with (1 − mask) · finfo.min: a value other than 0 / 1 and a row without a 1 (a uniform
    // softmax over every key) are what the kernels' 0 / 1 key mask does not reproduce
    for (let b = 0; b < B; b++) {
      let any = false;
      for (let s = 0; s < S; s++) { const v = m.data[b * S + s]; if (v !== 0n && v !== 1n) return { reason: 'attention_mask values other than 0 / 1' }; any ||= v === 1n; }
      if (!any) return { reason: `attention_mask row ${b} has no 1` };
    }
    mask = m.data;
  } else mask = new Int32Array(B * S).fill(1);
  const tt = inputs.token_type_ids;
  if (tt !== undefined && tt !== null) {
    const t = i64(tt);
    if (!t) return { reason: 'token_type_ids type' };
    for (let i = 0; i < t.data.length; i++) if (t.data[i] !== 0n) return { reason: 'token_type_ids not all zero' };
  }
  return { ids: x.data, mask, B, S };
}

/** The dims of each output kind the engine computes (text_v4_weights.js outputs()); a new kind fails here, loudly. */
const OUTPUT_DIMS = {
  last_hidden_state: (W, B, S) => [B, S, W.E],
  sentence_embedding: (W, B) => [B, W.E],
  logits: (W, B) => [B, W.head.labels],
};
/** The accelerated model for (id, options), or { reasons, opts } for the original. */
async function prepare(id, options, Original, models) {
  const { tinyfused, opts } = tfOptions(options);
  const reasons = visionReasons(id, opts, tinyfused, models);
  const M = models[id];
  if (M?.fp16 === false && opts.dtype === 'fp16') reasons.push(FP16_HELD);
  const loaded = await loadVision(id, opts, reasons, (bytes, device, precision, config, external) => textEngine(bytes, device, precision, config, external, M));
  if (!loaded) return { opts, reasons };
  const W = loaded.engine.W, maxS = maxSeq(W, loaded.config);
  const model = visionModel(loaded, {
    tinyfused, name: id,
    loadOriginal: () => Original.from_pretrained(id, opts),
    mainInput: 'input_ids',
    parse: (inputs) => tokenInput(inputs, maxS),
    check: () => null,
    run: async ({ ids: x, mask, B, S }) => {
      const r = await loaded.engine.forward(x, mask, B, S);
      const out = {};
      for (const { name, kind } of W.outputs) out[name] = new T.Tensor('float32', r[kind], OUTPUT_DIMS[kind](W, B, S));
      return out;
    },
  });
  return { opts, model };
}
async function load(what, id, options, Original, models) {
  const { opts, reasons, model } = await prepare(id, options, Original, models);
  if (model) { announce(what, id, true); return model; }
  announce(what, id, false, reasons);
  const m = await Original.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m;
}
export class AutoModel {
  static from_pretrained(id, options = {}) { return load('AutoModel', id, options, T.AutoModel, TEXT_V4_MODELS); }
}
export class AutoModelForSequenceClassification {
  static from_pretrained(id, options = {}) { return load('AutoModelForSequenceClassification', id, options, T.AutoModelForSequenceClassification, RERANK_V4_MODELS); }
}

/** pipeline('feature-extraction' | 'embeddings', id, options): transformers.js's FeatureExtractionPipeline (its
 *  tokenizer and post-processing) around the accelerated model; a load that falls back is the original pipeline. */
export async function featurePipeline(task, id, options = {}) {
  const { opts, reasons, model } = await prepare(id, options, T.AutoModel, TEXT_V4_MODELS);
  if (!model) { announce(task, id, false, reasons); const p = await T.pipeline(task, id, opts); setStatus(p, fallbackStatus(reasons)); return p; }
  let tokenizer;
  try { tokenizer = await T.AutoTokenizer.from_pretrained(id, opts); }
  catch (e) { await model.dispose(); throw e; }
  announce(task, id, true);
  const p = new T.FeatureExtractionPipeline({ task, model, tokenizer });
  setStatus(p, () => model.tinyfused);
  return p;
}
export { ALL as TEXT_V4_ALL };

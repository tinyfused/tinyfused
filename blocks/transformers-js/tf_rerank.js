// tf_rerank.js — mxbai-rerank-xsmall-v1 for @tinyfused/transformers (dev, run 148): a drop-in
// `AutoModelForSequenceClassification` with transformers.js 4.3.2's interface, as the model card uses it:
//   const tokenizer = await AutoTokenizer.from_pretrained(id);
//   const model = await AutoModelForSequenceClassification.from_pretrained(id, { device: 'webgpu', dtype: 'fp32' });
//   const inputs = tokenizer(new Array(docs.length).fill(query), { text_pair: docs, padding: true, truncation: true });
//   const { logits } = await model(inputs);   // Tensor float32 [B, 1]
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: id 'mixedbread-ai/mxbai-rerank-xsmall-v1', device 'webgpu', dtype fp32 | auto | unset, revision unset |
// 'main' | the pinned one, no model_file_name / subfolder → tinyfused's WGSL cross-encoder (mxbai.js, gated config
// f32s17: f16-exact weights, f32 math, f32 position band; E778 gates, E779 5.25x on the M1). U16X storage where the
// adapter lacks shader-f16 (E780).
//   model(inputs) / model.forward(inputs) with input_ids [B, S] (1 ≤ B ≤ 64, S ≤ 512), right-padded attention_mask
//   (absent = all ones) → { logits } [B, 1] float32 (the original's Tensor class). token_type_ids are accepted and
//   unused (DeBERTa-v2 here has type_vocab_size 0, as in the ONNX graph).
// Everything else → the original model, loaded lazily on the first call that needs it. `model.tinyfused` says what ran
// and why; { tinyfused: { accelerate: false } } forces the original.
import * as T from '@huggingface/transformers';
import { fallbackStatus, acceleratedStatus, loadGuards, announce, optionReasons, watchDeviceLost, setStatus, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { createReranker, fetchModel, MODEL } from './mxbai.js';

import { patchTokenizer } from './tf_tok.js';

export const RERANK_MODELS = { [MODEL.id]: { rev: MODEL.rev } };

/* E785: AutoTokenizer.from_pretrained(<this id>) → the original tokenizer with an exact memoised fast path for its call
   (bitwise on 15 706 gate calls); other ids / options → the original untouched. tok.tinyfused reports fast / original. */
export class AutoTokenizer {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const tok = await T.AutoTokenizer.from_pretrained(id, opts);
    if (RERANK_MODELS[id] && tinyfused.accelerate !== false && (opts.revision === undefined || opts.revision === 'main' || opts.revision === RERANK_MODELS[id].rev)) {
      try { patchTokenizer(tok, T); } catch (e) { tok.tinyfused = { fast: 0, original: 0, disabled: 'patch failed: ' + String(e && e.message || e).slice(0, 160) }; }
    }
    return tok;
  }
}
const OK_DTYPES = [undefined, 'fp32', 'auto'];
/* E791: checkExact false — the pinned file's f16 exactness (inexact 0) was checked by E769b / E790 / E791; skipping the
   per-load count is bitwise-neutral and saves ≈ 69 ms of createReranker on the M1 (0.735×). */
/* E792b KEEP: gpuConv true (f32 → f16 on the GPU, pipeline compiled async; bitwise per E792): cold first scores
   648.6 → 550.3 ms median on fresh pages (0.848×, M1). */
const GATED = { gemm32: true, pos32: true, pos32s: true, attRs: 17, checkExact: false, gpuConv: true };


export class AutoModelForSequenceClassification {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const reasons = optionReasons(id, opts, tinyfused, { models: RERANK_MODELS, dtypes: OK_DTYPES });
    let rr = null, config = null;
    if (!reasons.length) reasons.push(...await loadGuards(T, opts)); // E1012: before any weight request
    if (!reasons.length) {
      try {
        const [u8, cfg] = await Promise.all([fetchModel(fetch, opts.progress_callback ? (n, t) => { try { opts.progress_callback({ status: 'progress', name: id, file: MODEL.file, loaded: n, total: t, progress: t ? 100 * n / t : 0 }); } catch (_) {} } : undefined),
          T.AutoConfig.from_pretrained(id, { revision: opts.revision })]);
        rr = await createReranker({ modelBytes: u8, ...GATED }); config = cfg;
      } catch (e) { reasons.push('tinyfused load failed: ' + String(e && e.message || e).slice(0, 200)); }
    }
    if (!rr) { announce('AutoModelForSequenceClassification', id, false, reasons); const m = await T.AutoModelForSequenceClassification.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m; }
    announce('AutoModelForSequenceClassification', id, true);
    return makeModel(id, opts, rr, config, tinyfused);
  }
}

function makeModel(id, opts, rr, config, tinyfused) {
  const original = lazyOriginal(() => T.AutoModelForSequenceClassification.from_pretrained(id, opts));
  const getOriginal = original.get;
  const status = acceleratedStatus({ kernels: rr.stats.kernels, adapter: rr.adapterInfo, calls: { accelerated: 0, original: 0 }, fallbacks: [] });
  watchDeviceLost(rr.device, status);
  function why(inputs) {
    const { input_ids: I, attention_mask: A, ...rest } = inputs || {};
    const extra = Object.keys(rest).filter((k) => k !== 'token_type_ids');
    if (extra.length) return `inputs ${extra.join(', ')}`;
    if (!I || !I.dims || I.dims.length !== 2) return `input_ids dims ${JSON.stringify(I && I.dims)}`;
    const [B, S] = I.dims;
    if (!(B >= 1 && B <= 64)) return `batch ${B} (accelerated: 1–64)`;
    if (!(S >= 1 && S <= 512)) return `sequence ${S} (accelerated: ≤ 512)`;
    if (A && (!A.dims || A.dims.join() !== I.dims.join())) return `attention_mask dims ${JSON.stringify(A.dims)}`;
    if (A) for (let b = 0; b < B; b++) { let seen0 = false; for (let t = 0; t < S; t++) { const z = Number(A.data[b * S + t]) === 0; if (z) seen0 = true; else if (seen0) return 'attention_mask is not right-padded'; } if (Number(A.data[b * S]) === 0) return 'empty row'; }
    return null;
  }
  async function forward(inputs) {
    const dis = transformersDisableReason();
    const w = dis ?? (status.accelerated ? why(inputs) : status.reason);
    if (!w) {
      try {
        const I = inputs.input_ids, [B, S] = I.dims;
        const A = inputs.attention_mask ? inputs.attention_mask.data : new Int32Array(B * S).fill(1);
        const s = await rr.score(I.data, A, B, S);
        status.calls.accelerated++;
        return { logits: new T.Tensor('float32', s, [B, 1]) };
      } catch (e) { throwIfStrict(tinyfused, `AutoModelForSequenceClassification ${id}`, e); status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push('accelerated path failed: ' + String(e && e.message || e).slice(0, 200)); }
    } else { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(w); }
    return (await getOriginal())(inputs);
  }
  const model = (inputs) => forward(inputs);
  Object.assign(model, { config, forward, _call: forward, tinyfused: status, main_input_name: 'input_ids',
    dispose: async () => { rr.release(); await original.dispose(); } });
  return model;
}

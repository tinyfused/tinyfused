// tf_ce.js — cross-encoder/ms-marco-MiniLM-L6-v2 for @tinyfused/transformers (dev, run 151): a drop-in
// `AutoModelForSequenceClassification` with transformers.js 4.3.2's interface, as the Xenova card uses it:
//   const tokenizer = await AutoTokenizer.from_pretrained(id);
//   const model = await AutoModelForSequenceClassification.from_pretrained(id, { device: 'webgpu', dtype: 'fp32' });
//   const inputs = tokenizer(new Array(docs.length).fill(query), { text_pair: docs, padding: true, truncation: true });
//   const { logits } = await model(inputs);   // Tensor float32 [B, 1]
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: id 'cross-encoder/ms-marco-MiniLM-L6-v2' or 'Xenova/ms-marco-MiniLM-L-6-v2', device 'webgpu', dtype
// fp32 | auto | unset, revision unset | 'main' | the pinned one, no model_file_name / subfolder → tinyfused's WGSL
// cross-encoder (msm.js, gated config f32Only: the original's own fp32 weights from cross-encoder/ms-marco-MiniLM-L6-v2
// onnx/model.onnx, f32 math; E798 gates on SQuAD v2 + ArguAna, Equivalence pt 3 at 0.62–0.63× the original's own
// spread; E800 bitwise to the value-matched loader). Needs shader-f16 + subgroups on the adapter (else → original).
//   model(inputs) with input_ids [B, S] (1 ≤ B ≤ 64, S ≤ 512), right-padded attention_mask (absent = all ones),
//   token_type_ids (absent = all zeros, as BERT's default) → { logits } [B, 1] float32 (the original's Tensor class).
// Everything else → the original model, loaded lazily on the first call that needs it. `model.tinyfused` says what ran
// and why; { tinyfused: { accelerate: false } } forces the original.
import * as T from '@huggingface/transformers';
import { fallbackStatus, acceleratedStatus, loadGuards, announce, optionReasons, watchDeviceLost, setStatus, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { createCrossEncoder } from './msm.js';

export const CE_MODELS = {
  'cross-encoder/ms-marco-MiniLM-L6-v2': { rev: '233902d25c440f23af6f7d6e94d2946bac0bee0a' },
  'Xenova/ms-marco-MiniLM-L-6-v2': { rev: 'a09144355adeed5f58c8ed011d209bf8ee5a1fec' },
};
const OK_DTYPES = [undefined, 'fp32', 'auto'];
const WHAT = 'AutoModelForSequenceClassification';


export class AutoModelForSequenceClassification {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const reasons = optionReasons(id, opts, tinyfused, { models: CE_MODELS, dtypes: OK_DTYPES });
    let ce = null, config = null;
    if (!reasons.length) reasons.push(...await loadGuards(T, opts)); // E1012: before any weight request
    if (!reasons.length) {
      try {
        // in parallel; when one side fails, the GPU model the other built is released (its device with it)
        const [m, cfg] = await Promise.allSettled([createCrossEncoder({ f32Only: true }), T.AutoConfig.from_pretrained(id, { revision: opts.revision })]);
        if (m.status === 'rejected' || cfg.status === 'rejected') {
          if (m.status === 'fulfilled') m.value.release();
          throw (m.status === 'rejected' ? m : cfg).reason;
        }
        ce = m.value; config = cfg.value;
      } catch (e) { reasons.push('tinyfused load failed: ' + String(e && e.message || e).slice(0, 200)); }
    }
    if (!ce) { announce(WHAT, id, false, reasons); const m = await T.AutoModelForSequenceClassification.from_pretrained(id, opts); setStatus(m, fallbackStatus(reasons)); return m; }
    announce(WHAT, id, true);
    return makeModel(id, opts, ce, config, tinyfused);
  }
}

function makeModel(id, opts, ce, config, tinyfused) {
  const original = lazyOriginal(() => T.AutoModelForSequenceClassification.from_pretrained(id, opts));
  const getOriginal = original.get;
  const status = acceleratedStatus({ adapter: ce.adapterInfo, attention: ce.attPath /* E811: 'mat' on NVIDIA, 'v3s' elsewhere */, weights: 'cross-encoder/ms-marco-MiniLM-L6-v2 onnx/model.onnx (fp32)', calls: { accelerated: 0, original: 0 }, fallbacks: [] });
  watchDeviceLost(ce.device, status);
  function why(inputs) {
    const { input_ids: I, attention_mask: A, token_type_ids: TT, ...rest } = inputs || {};
    const extra = Object.keys(rest);
    if (extra.length) return `inputs ${extra.join(', ')}`;
    if (!I || !I.dims || I.dims.length !== 2) return `input_ids dims ${JSON.stringify(I && I.dims)}`;
    const [B, S] = I.dims;
    if (!(B >= 1 && B <= 64)) return `batch ${B} (accelerated: 1–64)`;
    if (!(S >= 1 && S <= 512)) return `sequence ${S} (accelerated: ≤ 512)`;
    if (A && (!A.dims || A.dims.join() !== I.dims.join())) return `attention_mask dims ${JSON.stringify(A.dims)}`;
    if (TT && (!TT.dims || TT.dims.join() !== I.dims.join())) return `token_type_ids dims ${JSON.stringify(TT.dims)}`;
    if (TT) for (let i = 0; i < TT.data.length; i++) { const v = Number(TT.data[i]); if (v !== 0 && v !== 1) return `token_type_ids value ${v}`; }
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
        const TT = inputs.token_type_ids ? inputs.token_type_ids.data : new Int32Array(B * S);
        const s = await ce.score(I.data, A, TT, B, S);
        status.calls.accelerated++;
        return { logits: new T.Tensor('float32', s, [B, 1]) };
      } catch (e) { throwIfStrict(tinyfused, `AutoModelForSequenceClassification ${id}`, e); status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push('accelerated path failed: ' + String(e && e.message || e).slice(0, 200)); }
    } else { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(w); }
    return (await getOriginal())(inputs);
  }
  const model = (inputs) => forward(inputs);
  Object.assign(model, { config, forward, _call: forward, tinyfused: status, main_input_name: 'input_ids',
    dispose: async () => { ce.release(); await original.dispose(); } });
  return model;
}

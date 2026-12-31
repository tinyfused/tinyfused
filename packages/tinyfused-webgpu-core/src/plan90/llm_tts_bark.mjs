// SPDX-License-Identifier: MIT
// One window of Bark-small coarse speech generation, without a voice history.
// The stock SDK appends its inference token to the padded semantic sequence.
// The two acoustic codebooks alternate, both sharing the input token table.
const layout = {
  arch_mode: 1, num_codebooks: 1, num_heads_out: 1, d_model: 768, num_layers: 12,
  head_dim: 64, num_heads: 12, num_kv_heads: 12, mlp_dim: 3072, is_rms: 0,
  is_gated: 0, act_type: 1, has_bias: 0, has_ln_bias: 0, has_qkv_bias: 0,
  has_mlp_bias: 0, has_out_bias: 0, has_rope: 0, has_qk_norm: 0, has_pos_emb: 1,
  max_pos: 1024, is_causal: 1, ln_eps: 1e-5, text_vocab: 12096, codec_vocab: 12096,
  codec_vocab_pad: 12096,
};

export function barkCoarse(tfw, { prompt_ids: ids, max_steps: steps }) {
  const c = tfw.config;
  if (c.model_type !== 'coarse_acoustics') return null;
  if (tfw.arch !== 'llm_tts' || tfw.manifest.pack_version !== 'llm_tts_tfw_v2' ||
      Object.entries(layout).some(([k, v]) => c[k] !== v)) {
    throw Error('Unsupported Bark coarse graph');
  }
  if (!(ids instanceof Int32Array) || ids.length < 2 || ids.at(-1) !== 12050 ||
      !ids.subarray(0, -1).every(t => (t >= 0 && t < 10000) || t === 12048) ||
      !Number.isSafeInteger(steps) || steps < 1 || ids.length + steps - 1 > c.max_pos) {
    throw Error('Invalid Bark coarse prompt or generation length');
  }
  const pos = tfw.f16('pos_emb', c.max_pos * c.d_model);
  return {
    addPositions(x, start) {
      const offset = start * c.d_model;
      for (let i = 0; i < x.length; i++) x[i] += pos[offset + i];
    },
    // Same bounds as Transformers' AlternatingCodebooksLogitsProcessor.
    greedy(logits, end) {
      const odd = (end - ids.length) % 2;
      const lo = odd ? 11024 : 10000, hi = odd ? c.codec_vocab : 11024;
      let best = lo;
      for (let i = lo; i < hi; i++) {
        if (!Number.isFinite(logits[i])) throw Error('Non-finite Bark logits');
        if (logits[i] > logits[best]) best = i;
      }
      return Int32Array.of(best);
    },
  };
}

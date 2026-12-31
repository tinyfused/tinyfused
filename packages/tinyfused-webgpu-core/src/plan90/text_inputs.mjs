// SPDX-License-Identifier: MIT
// Plan-90 consumes dense, row-major token IDs. Never silently drop a supplied mask.
function tokens(ids, B, S, c) {
  return Number.isSafeInteger(B) && B > 0 && Number.isSafeInteger(S) && S > 0 &&
    S <= c.max_pos && ids instanceof Int32Array && ids.length === B * S &&
    ids.every(id => id >= 0 && id < c.vocab_size);
}

export function checkT5Inputs(c, inputs) {
  const { B, S, Sd, enc_ids, dec_ids } = inputs;
  const decoder = dec_ids !== undefined;
  if (Object.keys(inputs).some(k => !['B', 'S', 'Sd', 'enc_ids', 'dec_ids'].includes(k)) ||
      !tokens(enc_ids, B, S, c) ||
      (decoder ? !c.dec_layers || !tokens(dec_ids, B, Sd, c) : Sd !== undefined)) {
    throw Error('Invalid or unsupported t5bart input');
  }
}

export function checkTextInputs(tfw, inputs) {
  const c = tfw.config;
  const { B, S, input_ids, attention_mask: mask } = inputs;
  if (Object.keys(inputs).some(k => !['B', 'S', 'input_ids', 'attention_mask'].includes(k)) ||
      !tokens(input_ids, B, S, c) || S + (c.pos_offset || 0) > c.max_pos) {
    throw Error('Invalid or unsupported text_enc input');
  }
  if (c.num_labels === 0 && (
    tfw.arch !== 'bert' || c.pool_mode !== 1 || c.head_mode !== 0 ||
    c.output_dim !== c.hidden_dim || c.hidden_dim !== c.num_heads * c.head_dim ||
    c.n_kv_heads !== c.num_heads || c.pre_norm || c.norm_type || c.is_gated ||
    !c.has_pos_emb || c.pos_mode || c.emb_scale !== 1 || c.has_final_norm ||
    !c.has_qkv_bias || !c.has_o_bias || !c.has_fc1_bias || !c.has_fc2_bias
  )) throw Error('Unsupported text_enc embedding graph');
  if (mask === undefined) return null;
  if (!(mask instanceof Int32Array) || mask.length !== B * S ||
      !mask.every(v => v === 0 || v === 1)) throw Error('Invalid text_enc attention_mask');
  if (!mask.includes(0)) return null;
  const counts = new Int32Array(B);
  for (let b = 0; b < B; b++) {
    for (let s = 0; s < S; s++) counts[b] += mask[b * S + s];
    if (!counts[b]) throw Error('Empty text_enc attention_mask row');
  }
  return { mask, counts };
}

// Internal only. The decoder consumes the scratch view before another op.
export const flanSuffixHeads = new WeakMap();

// Old T5 and BART packs have no storage tag. An explicit tag must
// identify the exact v2 layout before either backend reads a matrix.
export function flanFP32(tfw) {
  const m = tfw.manifest, fp32Bytes = 307847168;
  // TfwWeights permits legacy manifests without total_bytes. Consult the
  // actual view as well so stripping the v2 fields cannot select FP16.
  const fullSize = m?.total_bytes === fp32Bytes || tfw.bytes?.byteLength === fp32Bytes;
  if (m?.format === undefined && m?.version !== 2 && !fullSize) return false;
  if (tfw.arch !== 't5' || m?.version !== 2 || m.format !== 'plan90_flan_fp32' ||
      m.total_bytes !== fp32Bytes || (tfw.bytes && tfw.bytes.byteLength !== fp32Bytes))
    throw Error('Unsupported T5 weight storage');
  return true;
}

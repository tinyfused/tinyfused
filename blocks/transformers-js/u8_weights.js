// Copy of emb-0a-r1/loader_0a.js scalarF / scalarU8 / weightNames / dequantU8 (lines 31–32, 46–65; the web-bench
// serves one dir only). uint8 ONNX initialisers → fp16 inits object { name: { dims, dtype: 10, raw } } for miniLMTensors.
// SPDX-License-Identifier: MIT
const scalarF = (t) => t.fl.length ? t.fl[0] : new Float32Array(t.raw.slice().buffer)[0];
const scalarU8 = (t) => t.i32.length ? t.i32[0] : t.raw[0];
export function weightNames(model) {
  const names = ['embeddings.word_embeddings.weight', 'embeddings.position_embeddings.weight', 'embeddings.token_type_embeddings.weight', 'embeddings.LayerNorm.weight', 'embeddings.LayerNorm.bias'];
  for (let L = 0; L < model.layers; L++) { for (const o of [0, 1, 4, 10, 11, 12]) names.push('onnx::MatMul_' + (model.mmBase + 13 * L + o));
    const P = `encoder.layer.${L}.`; for (const s of ['attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias', 'attention.output.dense.bias', 'attention.output.LayerNorm.weight', 'attention.output.LayerNorm.bias', 'intermediate.dense.bias', 'output.dense.bias', 'output.LayerNorm.weight', 'output.LayerNorm.bias']) names.push(P + s); }
  return names;
}
export function dequantU8(Q, model) {
  return weightNames(model).map((name) => {
    if (Q[name + '_quantized']) {
      const q = Q[name + '_quantized'], s = scalarF(Q[name + '_scale']), zp = scalarU8(Q[name + '_zero_point']);
      if (q.dtype !== 2) throw new Error(name + ': quantized dtype ' + q.dtype);
      const lut = new Uint16Array(Float16Array.from({ length: 256 }, (_, v) => (v - zp) * s).buffer), raw = q.raw, out = new Uint16Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = lut[raw[i]];
      return { name, dims: q.dims, u16: out };
    }
    const t = Q[name]; if (!t || t.dtype !== 1) throw new Error('uint8 file lacks float ' + name);
    return { name, dims: t.dims, u16: new Uint16Array(Float16Array.from(new Float32Array(t.raw.slice().buffer)).buffer) };
  });
}
export function u8AsFp16Inits(Q, model) {
  const out = {}; for (const { name, dims, u16 } of dequantU8(Q, model)) out[name] = { dims, dtype: 10, raw: new Uint8Array(u16.buffer, u16.byteOffset, u16.byteLength) };
  return out;
}

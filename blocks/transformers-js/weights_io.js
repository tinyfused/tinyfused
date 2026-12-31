// tinyfused embedders v0.4 — weight-file helpers: a minimal ONNX initializer reader, a writer for the synthetic f16
// model the kernels read, and the 8-bit dequantisers of the gated weights paths (embedder_webgpu.js).
// SPDX-License-Identifier: MIT
function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) { let p = 0; while (p < u8.length) { let key; [key, p] = varintAt(u8, p); const f = Math.floor(key / 8), w = key & 7;
  if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; } else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
  else if (w === 1) { yield [f, w, u8.subarray(p, p + 8)]; p += 8; } else if (w === 5) { yield [f, w, u8.subarray(p, p + 4)]; p += 4; } else throw new Error('wire ' + w); } }
const td = new TextDecoder();
// ONNX ModelProto bytes → { name: { dims, dtype, raw, fl, i32, rawOff, rawLen } } for the graph initializers
export function inits(u8) {
  const out = {};
  for (const [f, , v] of fields(u8)) { if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) { if (gf !== 5) continue;
      const t = { dims: [], dtype: 0, raw: null, fl: [], i32: [] }; let name = '';
      for (const [tf, tw, tv] of fields(gv)) {
        if (tf === 1) { if (tw === 0) t.dims.push(tv); else { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); t.dims.push(d); } } }
        else if (tf === 2) t.dtype = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) t.raw = tv;
        else if (tf === 4) { if (tw === 2) t.fl.push(...new Float32Array(tv.slice().buffer)); else t.fl.push(new Float32Array(tv.slice().buffer)[0]); }
        else if (tf === 5) { if (tw === 2) { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); t.i32.push(d); } } else t.i32.push(tv); }
      }
      if (t.raw) { t.rawOff = t.raw.byteOffset - u8.byteOffset; t.rawLen = t.raw.length; }
      out[name] = t; } }
  return out;
}
const scalarF = (t) => t.fl.length ? t.fl[0] : new Float32Array(t.raw.slice().buffer)[0];
const scalarU8 = (t) => t.i32.length ? t.i32[0] : t.raw[0];
const vlen = (n) => { let l = 1; while (n >= 128) { n = Math.floor(n / 128); l++; } return l; };
// [{ name, dims, u16 (f16 bits) }] → a graph-less ModelProto holding the tensors as f16 initializers
export function encodeModel(tensors) {
  const enc = new TextEncoder();
  const tm = tensors.map(({ name, dims, u16 }) => { const nb = enc.encode(name), rb = new Uint8Array(u16.buffer, u16.byteOffset, u16.byteLength);
    return { dims, nb, rb, len: dims.reduce((s, d) => s + 1 + vlen(d), 0) + 2 + 1 + vlen(nb.length) + nb.length + 1 + vlen(rb.length) + rb.length }; });
  const glen = tm.reduce((s, m) => s + 1 + vlen(m.len) + m.len, 0), total = 1 + vlen(glen) + glen, out = new Uint8Array(total); let p = 0;
  const vi = (n) => { while (n >= 128) { out[p++] = (n % 128) | 128; n = Math.floor(n / 128); } out[p++] = n; };
  out[p++] = (7 << 3) | 2; vi(glen);
  for (const m of tm) { out[p++] = (5 << 3) | 2; vi(m.len); for (const d of m.dims) { out[p++] = 8; vi(d); } out[p++] = 16; vi(10);
    out[p++] = (8 << 3) | 2; vi(m.nb.length); out.set(m.nb, p); p += m.nb.length; out[p++] = (9 << 3) | 2; vi(m.rb.length); out.set(m.rb, p); p += m.rb.length; }
  if (p !== total) throw new Error('encode length');
  return out;
}
export function weightNames(model) {
  const names = ['embeddings.word_embeddings.weight', 'embeddings.position_embeddings.weight', 'embeddings.token_type_embeddings.weight', 'embeddings.LayerNorm.weight', 'embeddings.LayerNorm.bias'];
  for (let L = 0; L < model.layers; L++) { for (const o of [0, 1, 4, 10, 11, 12]) names.push('onnx::MatMul_' + (model.mmBase + 13 * L + o));
    const P = `encoder.layer.${L}.`; for (const s of ['attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias', 'attention.output.dense.bias', 'attention.output.LayerNorm.weight', 'attention.output.LayerNorm.bias', 'intermediate.dense.bias', 'output.dense.bias', 'output.LayerNorm.weight', 'output.LayerNorm.bias']) names.push(P + s); }
  return names;
}
// Xenova model_uint8.onnx (per-tensor uint8) → f16 tensors: (q − zp)·s through a 256-entry LUT per tensor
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
// 't8' byte layouts at the pinned revisions: model_fp16.onnx with its word table cut out (raw @fpTab, fpTabLen bytes) +
// the per-tensor uint8 word table of model_quantized.onnx (raw @q8Tab; scale = f32 bits, zero point zp). Asserted at
// load against Content-Range totals and the parsed initializer offsets.
const f32 = (bits) => new Float32Array(new Uint32Array([bits]).buffer)[0];
export const T8_LAYOUT = {
  'multilingual-e5-small': { rev: '761b726dd34fb83930e26aab4e9ac3899aa1fa78', fpSize: 235336732, fpTab: 235247, fpTabLen: 192028416, q8Size: 118308185, q8Tab: 566447, scale: f32(0x3c2ccccd), zp: 127 },
  // E274 (layout read from the pinned files; gate PASS on both backends)
  'all-MiniLM-L6-v2': { rev: '751bff37182d3f1213fa05d7196b954e230abad9', fpSize: 45297825, fpTab: 121167, fpTabLen: 23440896, q8Size: 22972370, q8Tab: 288599, scale: f32(0x3c06d997), zp: 128 },
  'bge-small-en-v1.5': { rev: 'ea104dacec62c0de699686887e3f920caeb4f3e3', fpSize: 66749212, fpTab: 235247, fpTabLen: 23440896, q8Size: 34014426, q8Tab: 566448, scale: f32(0x3c393939), zp: 128 },
};

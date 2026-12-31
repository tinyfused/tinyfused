// Copy of emb-0a-r1/loader_0a.js `inits` + `weightNames` (lines 12–30, 46–51; the web-bench serves one dir only).
// SPDX-License-Identifier: MIT
function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) { let p = 0; while (p < u8.length) { let key; [key, p] = varintAt(u8, p); const f = Math.floor(key / 8), w = key & 7;
  if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; } else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
  else if (w === 1) { yield [f, w, u8.subarray(p, p + 8)]; p += 8; } else if (w === 5) { yield [f, w, u8.subarray(p, p + 4)]; p += 4; } else throw new Error('wire ' + w); } }
const td = new TextDecoder();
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
      out[name] = t; } }
  return out;
}
export const MINILM = { layers: 6, mmBase: 787, D: 384, DH: 32, FF: 1536 };
// MiniLM tensors as Float32Array, logical layouts: MatMul B = [K, N] row-major (input index major), Q|K|V
// concatenated by columns (as emb_gpu.js builds qkv), biases / LN as vectors; word table kept as f16 bits or f32 values.
export function miniLMTensors(I, model = MINILM) {
  const fp32 = model.weights === 'fp32';
  const need = name => {
    const tensor = I[name];
    if (tensor?.dtype !== (fp32 ? 1 : 10)) throw new Error('unexpected initializer ' + name);
    const copy = Uint8Array.from(tensor.raw).buffer;
    return fp32 ? new Float32Array(copy) : new Uint16Array(copy);
  };
  const f32 = name => fp32 ? need(name) : Float32Array.from(new Float16Array(need(name).buffer));
  const D = model.D, D3 = 3 * D;
  const out = { word: need('embeddings.word_embeddings.weight'), pos: f32('embeddings.position_embeddings.weight'), typ: f32('embeddings.token_type_embeddings.weight'),
    lnG: f32('embeddings.LayerNorm.weight'), lnB: f32('embeddings.LayerNorm.bias'), layers: [] };
  for (let L = 0; L < model.layers; L++) {
    const id = (o) => 'onnx::MatMul_' + (model.mmBase + 13 * L + o), P = `encoder.layer.${L}.`;
    const q = f32(id(0)), k = f32(id(1)), v = f32(id(4)), qkv = new Float32Array(D * D3);
    for (let r = 0; r < D; r++) { qkv.set(q.subarray(r * D, r * D + D), r * D3); qkv.set(k.subarray(r * D, r * D + D), r * D3 + D); qkv.set(v.subarray(r * D, r * D + D), r * D3 + 2 * D); }
    const bqkv = new Float32Array(D3); bqkv.set(f32(P + 'attention.self.query.bias'), 0); bqkv.set(f32(P + 'attention.self.key.bias'), D); bqkv.set(f32(P + 'attention.self.value.bias'), 2 * D);
    out.layers.push({ m: [[qkv, bqkv], [f32(id(10)), f32(P + 'attention.output.dense.bias')], [f32(id(11)), f32(P + 'intermediate.dense.bias')], [f32(id(12)), f32(P + 'output.dense.bias')]],
      ln: [[f32(P + 'attention.output.LayerNorm.weight'), f32(P + 'attention.output.LayerNorm.bias')], [f32(P + 'output.LayerNorm.weight'), f32(P + 'output.LayerNorm.bias')]] });
  }
  return out;
}

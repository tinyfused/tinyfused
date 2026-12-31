// onnx_tap.js — copied from the lab's onnx_tap.js (MIT) + listGraph() for inventories.
// SPDX-License-Identifier: MIT
// Expose intermediate tensors of an ONNX model as extra graph outputs by editing the protobuf bytes.
// ModelProto.graph = field 7 (len-delimited); GraphProto.node = 1, initializer = 5, input = 11, output = 12;
// NodeProto: input 1, output 2, name 3, op_type 4, attribute 5; ValueInfoProto: name 1, type 2.
// E191: opt-in f16-file hook (null = unchanged behaviour). Set F16.hook = makeHook('enc' | 'dec') from f16_weights.js
// around one loadEncoderWeights / loadDecoderWeights call, then reset it to null.
export const F16 = { hook: null };
// f16 bit pattern -> f32 value, for all 65536 patterns; built once and shared by the f16 weight loaders (f16_weights.js,
// f16w_multi.js, f16w_s.js; the frozen f16w_t.js keeps its own copy).
let LUT = null;
export function f16Lut() { if (LUT) return LUT; LUT = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) { const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const v = e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15); LUT[h] = s ? -v : v; } return LUT; }
function readVarint(b, p) { let v = 0, m = 1, x; do { x = b[p++]; v += (x & 0x7f) * m; m *= 128; } while (x & 0x80); return [v, p]; }
function varint(v) { const o = []; while (v > 127) { o.push((v % 128) | 0x80); v = Math.floor(v / 128); } o.push(v); return o; }
function lenField(key, bytes) { return [...varint(key), ...varint(bytes.length), ...bytes]; }
const enc = new TextEncoder();
export function valueInfo(name, elemType = 1) {
  const tensor = [0x08, ...varint(elemType)];
  const type = lenField(0x0a, tensor);
  return [...lenField(0x0a, [...enc.encode(name)]), ...lenField(0x12, type)];
}
function fields(b, s, e, cb) { let p = s; while (p < e) { let key; [key, p] = readVarint(b, p); const wt = key & 7, f = Math.floor(key / 8);
  if (wt === 0) { let v; const q = p; [v, p] = readVarint(b, p); cb(f, wt, q, p, v); } else if (wt === 2) { let len; [len, p] = readVarint(b, p); cb(f, wt, p, p + len); p += len; }
  else if (wt === 5) { cb(f, wt, p, p + 4); p += 4; } else if (wt === 1) { cb(f, wt, p, p + 8); p += 8; } else throw new Error('wt ' + wt); } }
const dec = new TextDecoder();
function graphRange(b) { let gs = -1, ge = -1; fields(b, 0, b.length, (f, wt, s, e) => { if (f === 7 && wt === 2) { gs = s; ge = e; } }); return [gs, ge]; }
export function readInitializers(buf, names) {
  const b = new Uint8Array(buf), want = names ? new Set(names) : null, out = {};
  const [gs, ge] = graphRange(b);
  fields(b, gs, ge, (f, wt, s, e) => {
    if (f !== 5 || wt !== 2) return;
    let name = null, dims = [], type = 0, raw = null, fd = null;
    fields(b, s, e, (g, w2, s2, e2, v) => {
      if (g === 8) name = dec.decode(b.subarray(s2, e2));
      else if (g === 1) { if (w2 === 0) dims.push(v); else { let p = s2; while (p < e2) { let d; [d, p] = readVarint(b, p); dims.push(d); } } }
      else if (g === 2) type = v; else if (g === 9) raw = [s2, e2]; else if (g === 4 && w2 === 2) fd = [s2, e2];
    });
    if (want && !want.has(name)) return;
    const [rs, re] = raw || fd || [0, 0]; const bytes = b.slice(rs, re).buffer;
    if (type === 10 && F16.hook) { out[name] = { dims, type: 1, data: F16.hook.decode(name, new Uint16Array(bytes)) }; return; }   // E191 f16 files
    out[name] = { dims, type, data: type === 1 ? new Float32Array(bytes) : type === 10 ? new Uint16Array(bytes) : type === 7 ? new BigInt64Array(bytes) : new Uint8Array(bytes) };
  });
  return out;
}
// Inventory: initializers (name, dims, type, nbytes) without copying data; nodes (op, name, inputs, outputs);
// graph inputs / outputs (names).
export function listGraph(buf) {
  const b = new Uint8Array(buf), [gs, ge] = graphRange(b), inits = [], nodes = [], inputs = [], outputs = [];
  fields(b, gs, ge, (f, wt, s, e) => {
    if (wt !== 2) return;
    if (f === 5) { let name = null, dims = [], type = 0, nb = 0;
      fields(b, s, e, (g, w2, s2, e2, v) => { if (g === 8) name = dec.decode(b.subarray(s2, e2)); else if (g === 1) { if (w2 === 0) dims.push(v); else { let p = s2; while (p < e2) { let d; [d, p] = readVarint(b, p); dims.push(d); } } } else if (g === 2) type = v; else if (g === 9 || g === 4) nb = e2 - s2; });
      inits.push({ name, dims, type, nb }); }
    else if (f === 1) { const n = { op: '', name: '', in: [], out: [] };
      fields(b, s, e, (g, w2, s2, e2) => { if (w2 !== 2) return; const str = () => dec.decode(b.subarray(s2, e2)); if (g === 1) n.in.push(str()); else if (g === 2) n.out.push(str()); else if (g === 3) n.name = str(); else if (g === 4) n.op = str(); });
      nodes.push(n); }
    else if (f === 11 || f === 12) { let name = null; fields(b, s, e, (g, w2, s2, e2) => { if (g === 1 && w2 === 2) name = dec.decode(b.subarray(s2, e2)); }); (f === 11 ? inputs : outputs).push(name); }
  });
  return { inits, nodes, inputs, outputs };
}
// Values of Constant nodes by output name (attribute 'value' = TensorProto, field 5 of AttributeProto; float raw_data
// or float_data; also 'value_float'). Returns {outputName: Float32Array}.
export function readConstants(buf, outNames) {
  const b = new Uint8Array(buf), [gs, ge] = graphRange(b), want = new Set(outNames), out = {};
  fields(b, gs, ge, (f, wt, s, e) => {
    if (f !== 1 || wt !== 2) return;
    let op = '', outs = [], attrs = [];
    fields(b, s, e, (g, w2, s2, e2) => { if (w2 !== 2) return; if (g === 4) op = dec.decode(b.subarray(s2, e2)); else if (g === 2) outs.push(dec.decode(b.subarray(s2, e2))); else if (g === 5) attrs.push([s2, e2]); });
    if (op !== 'Constant' || !outs.some((o) => want.has(o))) return;
    if (F16.hook) { const v = F16.hook.consts[outs[0]]; if (v === undefined) throw new Error('f16 mode: no table value for constant ' + outs[0]); out[outs[0]] = new Float32Array([v]); return; }
    for (const [as, ae] of attrs) fields(b, as, ae, (g, w2, s2, e2) => {
      if (g === 2 && w2 === 5) out[outs[0]] = new Float32Array(b.slice(s2, e2).buffer);
      if (g === 5 && w2 === 2) { let raw = null, fd = null, type = 0; fields(b, s2, e2, (h, w3, s3, e3, v) => { if (h === 9) raw = [s3, e3]; else if (h === 4 && w3 === 2) fd = [s3, e3]; else if (h === 2) type = v; });
        const [rs, re] = raw || fd || [0, 0]; out[outs[0]] = type === 1 ? new Float32Array(b.slice(rs, re).buffer) : new Uint8Array(b.slice(rs, re)); }
    });
  });
  return out;
}
export function tapModel(buf, names, elemType = 1) {
  const b = new Uint8Array(buf); let p = 0, gStart = -1, gKey = -1, gEnd = -1;
  while (p < b.length) {
    const k0 = p; let key; [key, p] = readVarint(b, p); const wt = key & 7, field = Math.floor(key / 8);
    if (wt === 0) { [, p] = readVarint(b, p); }
    else if (wt === 2) { let len; [len, p] = readVarint(b, p); if (field === 7) { gKey = k0; gStart = p; gEnd = p + len; } p += len; }
    else if (wt === 1) p += 8; else if (wt === 5) p += 4; else throw new Error('wire type ' + wt);
  }
  if (gStart < 0) throw new Error('no graph field');
  const extra = []; for (const n of names) extra.push(...lenField(0x62, valueInfo(n, elemType)));
  const newLen = gEnd - gStart + extra.length; const hdr = [0x3a, ...varint(newLen)];
  const out = new Uint8Array(gKey + hdr.length + newLen + (b.length - gEnd));
  out.set(b.subarray(0, gKey), 0); out.set(hdr, gKey); out.set(b.subarray(gStart, gEnd), gKey + hdr.length);
  out.set(extra, gKey + hdr.length + (gEnd - gStart)); out.set(b.subarray(gEnd), gKey + hdr.length + newLen);
  return out;
}

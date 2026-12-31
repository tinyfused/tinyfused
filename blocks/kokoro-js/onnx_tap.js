// onnx_tap.js — read tensors from the bytes of an ONNX model, and cut the model at inner tensors.
// SPDX-License-Identifier: MIT
// ModelProto.graph = field 7 (len-delimited); GraphProto.output = field 12 (ValueInfoProto);
// ValueInfoProto: name = 1 (string), type = 2 (TypeProto); TypeProto.tensor_type = 1 (Tensor); Tensor.elem_type = 1.
// Kept parts are copied byte for byte.
function readVarint(b, p) { let v = 0, m = 1, x; do { x = b[p++]; v += (x & 0x7f) * m; m *= 128; } while (x & 0x80); return [v, p]; }
function varint(v) { const o = []; while (v > 127) { o.push((v % 128) | 0x80); v = Math.floor(v / 128); } o.push(v); return o; }
function lenField(key, bytes) { return [...varint(key), ...varint(bytes.length), ...bytes]; }
const enc = new TextEncoder();
export function valueInfo(name, elemType = 1) {
  const tensor = [0x08, ...varint(elemType)];
  const type = lenField(0x0a, tensor);
  return [...lenField(0x0a, [...enc.encode(name)]), ...lenField(0x12, type)];
}
// Read named initializers (GraphProto.initializer = field 5, TensorProto: dims 1, data_type 2, float_data 4, name 8,
// raw_data 9). Returns {name: {dims, type, data: Float32Array | Float16Array-as-Uint16Array | BigInt64Array}}.
function fields(b, s, e, cb) { let p = s; while (p < e) { let key; [key, p] = readVarint(b, p); const wt = key & 7, f = Math.floor(key / 8);
  if (wt === 0) { let v; const q = p; [v, p] = readVarint(b, p); cb(f, wt, q, p, v); } else if (wt === 2) { let len; [len, p] = readVarint(b, p); cb(f, wt, p, p + len); p += len; }
  else if (wt === 5) { cb(f, wt, p, p + 4); p += 4; } else if (wt === 1) { cb(f, wt, p, p + 8); p += 8; } else throw new Error('wt ' + wt); } }
const dec = new TextDecoder();
export function readInitializers(buf, names) {
  const b = new Uint8Array(buf), want = new Set(names), out = {};
  let gs = -1, ge = -1; fields(b, 0, b.length, (f, wt, s, e) => { if (f === 7 && wt === 2) { gs = s; ge = e; } });
  fields(b, gs, ge, (f, wt, s, e) => {
    if (f !== 5 || wt !== 2) return;
    let name = null, dims = [], type = 0, raw = null, fd = null;
    fields(b, s, e, (g, w2, s2, e2, v) => {
      if (g === 8) name = dec.decode(b.subarray(s2, e2));
      else if (g === 1) { if (w2 === 0) dims.push(v); else { let p = s2; while (p < e2) { let d; [d, p] = readVarint(b, p); dims.push(d); } } }
      else if (g === 2) type = v; else if (g === 9) raw = [s2, e2]; else if (g === 4 && w2 === 2) fd = [s2, e2];
    });
    if (!want.has(name)) return;
    const [rs, re] = raw || fd; const bytes = b.slice(rs, re).buffer;
    out[name] = { dims, type, data: type === 1 ? new Float32Array(bytes) : type === 10 ? new Uint16Array(bytes) : type === 7 ? new BigInt64Array(bytes) : new Uint8Array(bytes) };
  });
  return out;
}
/** The part of the model that computes the float tensors `outputs`: their nodes and weights, the graph's inputs. */
export function cutGraph(buf, outputs) {
  const b = new Uint8Array(buf), model = [], graph = [], nodes = new Map(), weights = new Map(), inputs = [];
  const copy = (f, s, e) => [Uint8Array.from([...varint(f * 8 + 2), ...varint(e - s)]), b.subarray(s, e)];
  const names = (s, e, wanted) => { const out = []; fields(b, s, e, (f, wt, p, q) => { if (f === wanted) out.push(dec.decode(b.subarray(p, q))); }); return out; };
  let at = 0;
  fields(b, 0, b.length, (f, wt, s, e) => {
    if (f !== 7) model.push(b.subarray(at, e));   // key, length and content
    else { model.push(graph); fields(b, s, e, part); }
    at = e;
  });
  function part(f, wt, s, e) {
    const field = { order: s, bytes: copy(f, s, e) };
    if (f === 1) { field.needs = names(s, e, 1); for (const name of names(s, e, 2)) nodes.set(name, field); }
    else if (f === 5) weights.set(names(s, e, 8)[0], field);
    else if (f === 11) { inputs.push(names(s, e, 1)[0]); graph.push(...field.bytes); }
    else if (f === 2) graph.push(...field.bytes);
  }
  const kept = new Set(), open = [...outputs], seen = new Set(['', ...inputs]);   // '' = an optional input left out
  while (open.length) {
    const name = open.pop();
    if (seen.has(name)) continue;
    seen.add(name);
    const field = nodes.get(name) ?? weights.get(name);
    if (!field) throw new Error(`onnx: the graph has no tensor ${name}`);
    kept.add(field); open.push(...(field.needs ?? []));
  }
  for (const field of [...kept].sort((x, y) => x.order - y.order)) graph.push(...field.bytes);
  for (const name of outputs) graph.push(Uint8Array.from(lenField(0x62, valueInfo(name))));
  const size = graph.reduce((n, x) => n + x.length, 0);
  graph.unshift(Uint8Array.from([0x3a, ...varint(size)]));
  const parts = model.flat(), out = new Uint8Array(parts.reduce((n, x) => n + x.length, 0));
  let p = 0; for (const x of parts) { out.set(x, p); p += x.length; }
  return out;
}

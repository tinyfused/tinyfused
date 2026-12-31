// onnx_tap.js — copy of web/moon-dev-r1/onnx_tap.js (copy of web/wh-gpu-r1/onnx_tap.js, F16 hook removed) + subgraph listing for If nodes (merged decoders).
// ModelProto.graph = field 7; GraphProto.node = 1, initializer = 5, input = 11, output = 12;
// NodeProto: input 1, output 2, name 3, op_type 4, attribute 5; AttributeProto: name 1, g 6 (GraphProto), graphs 11.
// SPDX-License-Identifier: MIT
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
function readPackedDims(b, s2, e2, dims) {
  let p = s2;
  while (p < e2) { let d; [d, p] = readVarint(b, p); dims.push(d); }
}
const TENSOR_TYPES = { 1: Float32Array, 10: Uint16Array, 7: BigInt64Array };
function parseInitTensor(b, s, e) {
  let name = null, dims = [], type = 0, raw = null, fd = null, nb = 0;
  fields(b, s, e, (g, w2, s2, e2, v) => {
    if (g === 8) name = dec.decode(b.subarray(s2, e2));
    else if (g === 1) { if (w2 === 0) dims.push(v); else readPackedDims(b, s2, e2, dims); }
    else if (g === 2) type = v;
    else if (g === 9) { raw = [s2, e2]; nb = e2 - s2; }
    else if (g === 4 && w2 === 2) { fd = [s2, e2]; nb = e2 - s2; }
  });
  return { name, dims, type, raw, fd, nb };
}
export function readInitializers(buf, names) {
  const b = new Uint8Array(buf), want = names ? new Set(names) : null, out = {};
  const [gs, ge] = graphRange(b);
  fields(b, gs, ge, (f, wt, s, e) => {
    if (f !== 5 || wt !== 2) return;
    const { name, dims, type, raw, fd } = parseInitTensor(b, s, e);
    if (want && !want.has(name)) return;
    const [rs, re] = raw || fd || [0, 0], bytes = Uint8Array.prototype.slice.call(b, rs, re).buffer;
    const Ctor = TENSOR_TYPES[type] || Uint8Array;
    out[name] = { dims, type, data: new Ctor(bytes) };
  });
  return out;
}
function parseSubgraphs(b, s2, e2, depth, n) {
  let an = ''; const subs = [];
  fields(b, s2, e2, (h, w3, s3, e3) => {
    if (w3 !== 2) return;
    if (h === 1) an = dec.decode(b.subarray(s3, e3));
    else if (h === 6 || h === 11) subs.push([s3, e3]);
  });
  for (const [a, z] of subs) { n.sub = n.sub || {}; n.sub[an] = listRange(b, a, z, depth + 1); }
}
function parseNode(b, s, e, depth) {
  const n = { op: '', name: '', in: [], out: [] };
  fields(b, s, e, (g, w2, s2, e2) => {
    if (w2 !== 2) return;
    const str = () => dec.decode(b.subarray(s2, e2));
    if (g === 1) n.in.push(str());
    else if (g === 2) n.out.push(str());
    else if (g === 3) n.name = str();
    else if (g === 4) n.op = str();
    else if (g === 5 && depth < 2) parseSubgraphs(b, s2, e2, depth, n);
  });
  return n;
}
function parseValueInfoName(b, s, e) {
  let name = null;
  fields(b, s, e, (g, w2, s2, e2) => { if (g === 1 && w2 === 2) name = dec.decode(b.subarray(s2, e2)); });
  return name;
}
function listRange(b, gs, ge, depth) {
  const inits = [], nodes = [], inputs = [], outputs = [];
  fields(b, gs, ge, (f, wt, s, e) => {
    if (wt !== 2) return;
    if (f === 5) { const { name, dims, type, nb } = parseInitTensor(b, s, e); inits.push({ name, dims, type, nb }); }
    else if (f === 1) nodes.push(parseNode(b, s, e, depth));
    else if (f === 11) inputs.push(parseValueInfoName(b, s, e));
    else if (f === 12) outputs.push(parseValueInfoName(b, s, e));
  });
  return { inits, nodes, inputs, outputs };
}
export function listGraph(buf) { const b = new Uint8Array(buf), [gs, ge] = graphRange(b); return listRange(b, gs, ge, 0); }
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

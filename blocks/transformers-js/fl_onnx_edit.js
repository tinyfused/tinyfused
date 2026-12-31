// Debug helper (MIT, run 273): find intermediate value names in an ONNX graph and add them as graph outputs.
// SPDX-License-Identifier: MIT
function varint(u8, p) { let r = 0, s = 0, b; do { b = u8[p.i++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return r; }
function encVarint(n) { const o = []; do { let b = n % 128; n = Math.floor(n / 128); if (n) b |= 0x80; o.push(b); } while (n); return o; }
function topFields(u8, s, e) { const p = { i: s }, out = []; while (p.i < e) { const st = p.i, key = varint(u8, p), f = Math.floor(key / 8), wt = key & 7; let a = p.i, n = 0;
  if (wt === 0) varint(u8, p); else if (wt === 1) p.i += 8; else if (wt === 5) p.i += 4; else if (wt === 2) { n = varint(u8, p); a = p.i; p.i += n; } else throw new Error('wt ' + wt);
  out.push({ f, wt, st, end: p.i, a, n }); } return out; }
const td = new TextDecoder(), te = new TextEncoder();
export function graphNodes(u8) {
  const g = topFields(u8, 0, u8.length).find((x) => x.f === 7);
  const nodes = [];
  for (const fl of topFields(u8, g.a, g.a + g.n)) if (fl.f === 1) {
    const n = { in: [], out: [], op: '', val: null };
    for (const x of topFields(u8, fl.a, fl.a + fl.n)) { const s = () => td.decode(u8.subarray(x.a, x.a + x.n)); if (x.f === 1) n.in.push(s()); else if (x.f === 2) n.out.push(s()); else if (x.f === 4) n.op = s();
      else if (x.f === 5) { for (const at of topFields(u8, x.a, x.a + x.n)) if (at.f === 5 && at.wt === 2) { let dt = 0, raw = null;
        for (const tf of topFields(u8, at.a, at.a + at.n)) { if (tf.f === 2) dt = u8[tf.st + 1]; if (tf.f === 9) raw = u8.slice(tf.a, tf.a + tf.n); if (tf.f === 4 && tf.wt === 5) raw = u8.slice(tf.a, tf.a + 4); }
        if (raw && raw.length <= 64) n.val = { dt, v: dt === 1 || raw.length === 4 ? Array.from(new Float32Array(raw.buffer)) : Array.from(raw) }; } } }
    nodes.push(n);
  }
  return nodes;
}
export function findDebugNames(nodes) {
  const r = {};
  for (let s = 1; s < 4; s++) { const c = nodes.find((n) => n.op === 'Conv' && n.in.includes(`vision_tower.convs.${s}.proj.weight`)); if (c) r['conv' + s + 'in'] = c.in[0]; }
  const g = nodes.findIndex((n) => n.in.includes('image_pos_embed.column_embeddings.weight'));
  if (g >= 0) { const D = new Set(nodes[g].out);
    for (let k = g + 1; k < nodes.length; k++) { const n = nodes[k]; if (!n.in.some((i) => D.has(i))) continue;
      if (n.op === 'Add') { const other = n.in.find((i) => !D.has(i)); if (other) { r.backbone = other; r.pos_add_out = n.out[0]; break; } }
      n.out.forEach((o) => D.add(o)); } }
  return r;
}
export function addOutputs(u8, names) {
  const top = topFields(u8, 0, u8.length), g = top.find((x) => x.f === 7);
  const extra = [];
  for (const nm of names) { const nb = te.encode(nm); const vi = [0x0a, ...encVarint(nb.length), ...nb]; extra.push(0x62, ...encVarint(vi.length), ...vi); } // field 12, wt 2
  const newLen = g.n + extra.length, hdr = [0x3a, ...encVarint(newLen)]; // field 7, wt 2
  const out = new Uint8Array(g.st + hdr.length + newLen + (u8.length - g.end));
  out.set(u8.subarray(0, g.st), 0); out.set(hdr, g.st); out.set(u8.subarray(g.a, g.a + g.n), g.st + hdr.length);
  out.set(extra, g.st + hdr.length + g.n); out.set(u8.subarray(g.end), g.st + hdr.length + newLen);
  return out;
}

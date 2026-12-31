// pool.js — replay arena for the per-call builders (run 14, E074). A builder that takes an arena asks for its buffers in
// SPDX-License-Identifier: MIT
// the same order every call; the arena hands out slot k (re-allocating only when the slot is too small or the usage
// differs), so buffers live across calls. Pooled = fresh BY CONSTRUCTION (v1):
//   * every buffer handed out is cleared over exactly the byte range a fresh build would have allocated (fresh buffers
//     are zero); the clears go out in one command buffer BEFORE the call's writes (finish());
//   * writes (mk / uni) are deferred until after the clears, in call order;
//   * bindings use exactly the requested size, so a reused larger buffer looks the same to the kernel.
// Bind groups are cached by (pipeline, entries); entries identify buffers by object id.
import { bindGroup } from './gpu_work.mjs';
export function makeArena(device, { cap = (s) => s, name = 'arena', dropBg = false } = {}) {
  const slots = []; let i = 0;
  const req = new Map(), clears = [], writes = [];
  const ids = new WeakMap(); let nid = 1; const id = (b) => { let v = ids.get(b); if (!v) { v = nid++; ids.set(b, v); } return v; };
  const bgMaps = new Map([['main', new Map()]]), lay = new Map(); let bgc = bgMaps.get('main');
  const st = { alloc: 0, reuse: 0, bgNew: 0, bgHit: 0, clearBytes: 0, allocBytes: 0 };
  // begin({ bgTag, dropBg }): bind-group cache per tag; dropBg clears that tag's cache (E074b: every call = a new T)
  const begin = (o = {}) => { const tag = o.bgTag || 'main'; if (!bgMaps.has(tag)) bgMaps.set(tag, new Map()); bgc = bgMaps.get(tag);
    if (dropBg || o.dropBg) bgc.clear(); i = 0; req.clear(); clears.length = 0; writes.length = 0; for (const k of Object.keys(st)) st[k] = 0; };
  const buffer = (size, usage) => {
    let s = slots[i];
    if (!s || s.usage !== usage || s.buf.size < size) {
      if (s) s.buf.destroy();
      const sz = Math.max(size, cap(size)); s = slots[i] = { usage, buf: device.createBuffer({ size: sz, usage }) }; st.alloc++; st.allocBytes += sz;
    } else st.reuse++;
    i++; req.set(s.buf, size); clears.push([s.buf, size]); st.clearBytes += size; return s.buf;
  };
  const write = (buf, data) => { writes.push([buf, data]); };
  // mkP-compatible: buffer padded to 16 bytes, contents = arr (+ zero tail by the clear)
  const mk = (arr, usage) => { const b = buffer(Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage); write(b, arr); return b; };
  const bg = (p, bufs) => {
    const ent = bufs.map((b) => (b.buffer ? { buffer: b.buffer, offset: b.offset || 0, size: b.size } : { buffer: b, offset: 0, size: req.get(b) }));
    const key = id(p) + '|' + ent.map((e) => `${id(e.buffer)}:${e.offset}:${e.size}`).join(',');
    let g = bgc.get(key);
    if (!g) { let L = lay.get(p); if (!L) { L = p.getBindGroupLayout(0); lay.set(p, L); }
      g = bindGroup(device, 'Kokoro', { layout: L, entries: ent.map((e, k) => ({ binding: k, resource: e })) });
      if (bgc.size > 4000) bgc.clear(); bgc.set(key, g); st.bgNew++; } else st.bgHit++;
    return g;
  };
  // submit the clears (one command buffer), then the deferred writes, in order
  const finish = (work) => {
    if (clears.length) { const ce = device.createCommandEncoder(); for (const [b, n] of clears) ce.clearBuffer(b, 0, n); work.submit(() => [ce.finish()]); }
    for (const [b, d] of writes) device.queue.writeBuffer(b, 0, d);
    return { ...st, slots: slots.length };
  };
  const bytes = () => slots.reduce((s, x) => s + (x ? x.buf.size : 0), 0);
  return { name, begin, buffer, mk, write, bg, finish, bytes, stats: st, destroy: () => slots.forEach((s) => s && s.buf.destroy()) };
}

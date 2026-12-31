// tinyfused Whisper greedy decoder on WebGPU — CONFIG copy of dec_gpu.js for the Whisper family (E469, member 1:
// whisper-tiny multilingual). Identical code except: vocab size V and the first free step (prefix length) are options
// (defaults 51864 / 2 = tiny.en, so the tiny.en path through this file computes exactly what dec_gpu.js computes).
// dec_gpu.js itself (frozen in the tiny.en rc) is not touched.
// SPDX-License-Identifier: MIT
// Step = embed → 4 × [LN → self QKV GEMV → self-attn (cache append) → out GEMV (+res) → LN → cross q GEMV → cross
// attn (NC chunks) → combine → out GEMV (+res) → LN → fc1 GEMV (GELU) → fc2 GEMV (+res)] → LN → logits (tied E) →
// pick (argmax with suppress masks, writes the next id on the GPU). K steps per submit.
// State st = [t, done, n_out, nForced]: ids[0 .. nForced − 1] are preset (the forced prefix).
import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { gemv, ln1, embed, selfAttn, crossAttn, crossCombine, logits, pick, logitsArg, pickPart } from './dec_kernels.js';
import { gemmFallback } from './whisper_kernels.js';
export { loadDecoderWeights } from './dec_gpu.js';
const D = 384, F = 1536, MAXT = 448, MP = 1536;

// gen = { eos, suppress: ids[], beginSuppress: ids[] }; V = vocab rows of the tied embedding; firstFree = prefix length
export function createDecoder(device, W, { NC = 16, w32 = false, e32 = false, gen, fuseLN = false, fusePick = false, V = 51864, firstFree = 2 }) {
  if (W.E.length !== V * D) throw new Error(`decoder: embedding has ${W.E.length / D} rows, config says V = ${V}`);
  const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
  const up = (a) => { const b = device.createBuffer({ size: Math.max(16, a.byteLength), usage: S | CD | CS }); device.queue.writeBuffer(b, 0, a); return b; };
  const mat = (a, f32) => up(f32 ? a : Float16Array.from(a));
  const buf = (n) => device.createBuffer({ size: n * 4, usage: S | CD | CS });
  const mask = new Uint32Array(V); for (const v of gen.suppress) mask[v] |= 1; for (const v of gen.beginSuppress) mask[v] |= 2;
  const B = { E: mat(W.E, e32), P: up(W.P), gF: up(W.lnF.g), bF: up(W.lnF.b), layers: [] };
  for (const L of W.layers) B.layers.push({ qkv: mat(L.qkv, w32), bqkv: up(L.bqkv), o: mat(L.o, w32), bo: up(L.bo), g1: up(L.ln1.g), b1n: up(L.ln1.b), cq: mat(L.cq, w32), bcq: up(L.bcq),
    kv: mat(L.kv, w32), bkv: up(L.bkv), co: mat(L.co, w32), bco: up(L.bco), g2: up(L.ln2.g), b2n: up(L.ln2.b), f1: mat(L.f1, w32), b1: up(L.b1), f2: mat(L.f2, w32), b2: up(L.b2),
    g3: up(L.ln3.g), b3n: up(L.ln3.b), Kc: buf(MAXT * D), Vc: buf(MAXT * D), KV: buf(MP * 2 * D) });
  const A = { x: buf(D), hn: buf(D), qkv: buf(3 * D), ao: buf(D), cq: buf(D), part: buf(6 * NC * 66), ff: buf(F), lg: buf(V), ids: buf(MAXT), st: buf(4), mask: up(mask), Pt: buf(16) };
  const pipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const P = { qkv: pipe(gemv({ K: D, N: 3 * D, bias: true, w32 })), o: pipe(gemv({ K: D, N: D, bias: true, resid: true, w32 })), cq: pipe(gemv({ K: D, N: D, bias: true, w32 })),
    f1: pipe(gemv({ K: D, N: F, bias: true, act: 'gelu', w32 })), f2: pipe(gemv({ K: F, N: D, bias: true, resid: true, w32 })), ln: pipe(ln1(W.eps)), emb: pipe(embed(e32)),
    sa: pipe(selfAttn(W.qscale)), ca: pipe(crossAttn(W.qscale, NC, true)), cc: pipe(crossCombine(NC)), lg: pipe(logits(V, e32)), pk: pipe(pick(V, gen.eos, firstFree, MAXT)),
    kvg: pipe(gemmFallback({ K: D, N: 2 * D, bias: true, wf32: w32 })) };
  if (fuseLN) Object.assign(P, { qkvL: pipe(gemv({ K: D, N: 3 * D, bias: true, w32, ln: W.eps })), cqL: pipe(gemv({ K: D, N: D, bias: true, w32, ln: W.eps })),
    f1L: pipe(gemv({ K: D, N: F, bias: true, act: 'gelu', w32, ln: W.eps })) });
  const bg = (p, ent) => bindGroup(device, 'Whisper', { layout: p.getBindGroupLayout(0), entries: Object.entries(ent).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const G = { emb: bg(P.emb, { 0: A.ids, 1: B.E, 2: B.P, 3: A.x, 7: A.st }), lnF: bg(P.ln, { 0: A.x, 1: B.gF, 2: B.bF, 3: A.hn, 7: A.st }),
    lg: bg(P.lg, { 0: A.hn, 1: B.E, 2: A.lg, 7: A.st }), pk: bg(P.pk, { 0: A.lg, 1: A.mask, 2: A.ids, 7: A.st }), layers: [] };
  const NP = Math.ceil(V / 64);
  if (fusePick) {
    A.pv = buf(NP); A.pi = buf(NP);
    P.lgA = pipe(logitsArg(V, firstFree, e32)); P.pkP = pipe(pickPart(NP, gen.eos, MAXT));
    G.lgA = bg(P.lgA, { 0: A.hn, 1: B.E, 2: A.lg, 3: A.mask, 4: A.pv, 5: A.pi, 7: A.st }); G.pkP = bg(P.pkP, { 0: A.pv, 1: A.pi, 2: A.ids, 7: A.st });
  }
  for (const l of B.layers) G.layers.push({
    ln1: bg(P.ln, { 0: A.x, 1: l.g1, 2: l.b1n, 3: A.hn, 7: A.st }), qkv: bg(P.qkv, { 0: A.hn, 1: l.qkv, 2: A.qkv, 3: l.bqkv, 7: A.st }),
    sa: bg(P.sa, { 0: A.qkv, 1: l.Kc, 2: l.Vc, 3: A.ao, 7: A.st }), o: bg(P.o, { 0: A.ao, 1: l.o, 2: A.x, 3: l.bo, 7: A.st }),
    ln2: bg(P.ln, { 0: A.x, 1: l.g2, 2: l.b2n, 3: A.hn, 7: A.st }), cq: bg(P.cq, { 0: A.hn, 1: l.cq, 2: A.cq, 3: l.bcq, 7: A.st }),
    ca: bg(P.ca, { 0: A.cq, 1: l.KV, 2: l.KV, 3: A.part, 7: A.st }), cc: bg(P.cc, { 0: A.part, 1: A.ao, 7: A.st }), co: bg(P.o, { 0: A.ao, 1: l.co, 2: A.x, 3: l.bco, 7: A.st }),
    ln3: bg(P.ln, { 0: A.x, 1: l.g3, 2: l.b3n, 3: A.hn, 7: A.st }), f1: bg(P.f1, { 0: A.hn, 1: l.f1, 2: A.ff, 3: l.b1, 7: A.st }), f2: bg(P.f2, { 0: A.ff, 1: l.f2, 2: A.x, 3: l.b2, 7: A.st }),
    ...(fuseLN ? { qkvL: bg(P.qkvL, { 0: A.x, 1: l.qkv, 2: A.qkv, 3: l.bqkv, 4: l.g1, 5: l.b1n, 7: A.st }), cqL: bg(P.cqL, { 0: A.x, 1: l.cq, 2: A.cq, 3: l.bcq, 4: l.g2, 5: l.b2n, 7: A.st }),
      f1L: bg(P.f1L, { 0: A.x, 1: l.f1, 2: A.ff, 3: l.b1, 4: l.g3, 5: l.b3n, 7: A.st }) } : {}) });
  const dimsKV = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD }); device.queue.writeBuffer(dimsKV, 0, new Uint32Array([MP, 1, 0, 1500]));
  let encBuf = null, GKV = null;
  function crossKV(enc, encOut) {
    if (encOut !== encBuf) { GKV = B.layers.map((l) => bg(P.kvg, { 0: encOut, 1: l.kv, 2: l.KV, 3: l.bkv, 4: A.Pt, 9: dimsKV })); encBuf = encOut; }
    const ps = enc.beginComputePass();
    for (const g of GKV) { ps.setPipeline(P.kvg); ps.setBindGroup(0, g); ps.dispatchWorkgroups((2 * D) / 64, MP / 64); }
    ps.end();
  }
  function reset(prefix, nForced = firstFree) { const ids = new Uint32Array(MAXT); ids.set(prefix); device.queue.writeBuffer(A.ids, 0, ids); device.queue.writeBuffer(A.st, 0, new Uint32Array([0, 0, 0, nForced])); }
  function steps(enc, K) {
    const ps = enc.beginComputePass();
    const run = (p, g, x = 1, y = 1) => { ps.setPipeline(p); ps.setBindGroup(0, g); ps.dispatchWorkgroups(x, y); };
    for (let k = 0; k < K; k++) {
      run(P.emb, G.emb);
      for (const g of G.layers) {
        if (fuseLN) {
          run(P.qkvL, g.qkvL, (3 * D) / 64); run(P.sa, g.sa, 6); run(P.o, g.o, D / 64);
          run(P.cqL, g.cqL, D / 64); run(P.ca, g.ca, 6, NC); run(P.cc, g.cc, 6); run(P.o, g.co, D / 64);
          run(P.f1L, g.f1L, F / 64); run(P.f2, g.f2, D / 64);
          continue;
        }
        run(P.ln, g.ln1); run(P.qkv, g.qkv, (3 * D) / 64); run(P.sa, g.sa, 6); run(P.o, g.o, D / 64);
        run(P.ln, g.ln2); run(P.cq, g.cq, D / 64); run(P.ca, g.ca, 6, NC); run(P.cc, g.cc, 6); run(P.o, g.co, D / 64);
        run(P.ln, g.ln3); run(P.f1, g.f1, F / 64); run(P.f2, g.f2, D / 64);
      }
      run(P.ln, G.lnF); if (fusePick) { run(P.lgA, G.lgA, NP); run(P.pkP, G.pkP); } else { run(P.lg, G.lg, Math.ceil(V / 64)); run(P.pk, G.pk); }
    }
    ps.end();
  }
  function stepCBs(K, per = 4) { const list = []; for (let k = 0; k < K; k += per) { const enc = device.createCommandEncoder(); steps(enc, Math.min(per, K - k)); list.push(enc.finish()); } return list; }
  return { steps, stepCBs, crossKV, reset, A, B, P, qscale: W.qscale, eps: W.eps, V, firstFree };
}

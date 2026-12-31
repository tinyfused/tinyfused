// tinyfused Whisper tiny.en greedy decoder on WebGPU (one stream).
// SPDX-License-Identifier: MIT
// Step = embed → 4 × [LN → self QKV GEMV → self-attn (cache append) → out GEMV (+res) → LN → cross q GEMV → cross
// attn (NC chunks) → combine → out GEMV (+res) → LN → fc1 GEMV (GELU) → fc2 GEMV (+res)] → LN → logits (tied E) →
// pick (argmax with suppress masks, writes the next id on the GPU). 52 dispatches per step; K steps per submit.
// Cross K / V per window: one fused GEMM per layer on the encoder states (W [384][768] = Wk | Wv, bias [0 | bv]) →
// KV f32 [1536][768], read directly by crossAttn (kv32).
// Flags: w32 = layer matrices stored f32 (correctness arm; else f16), e32 = token embedding / logits matrix f32.
// State st = [t, done, n_out, nForced]: ids[0 .. nForced − 1] are preset (2 = decoder_start + no-timestamps for greedy;
// the full baseline sequence for teacher forcing).
import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { gemv, ln1, embed, selfAttn, crossAttn, crossCombine, logits, pick, logitsArg, pickPart } from './dec_kernels.js';
import { gemmFallback } from './whisper_kernels.js';
import { listGraph, readInitializers, readConstants } from './onnx_tap.js';
const D = 384, F = 1536, V = 51864, MAXT = 448, NL = 4, MP = 1536;

export function loadDecoderWeights(buf) {
  const g = listGraph(buf), mm = {}, byName = {};
  for (const n of g.nodes) { byName[n.name] = n; if (n.op === 'MatMul' && n.in[1] && !n.in[1].startsWith('/')) mm[n.name] = n.in[1]; }
  // graph checks: embed = Gather(E) + positions, no scale Mul; q scale and LN eps from constants
  const gat = g.nodes.find((n) => n.op === 'Gather' && n.in[0] === 'model.decoder.embed_tokens.weight');
  const cons = g.nodes.filter((n) => n.in.includes(gat.out[0]));
  if (cons.length !== 1 || cons[0].op !== 'Add') throw new Error('embed: expected Gather → Add, got ' + cons.map((n) => n.op));
  const mul = byName['/model/decoder/layers.0/self_attn/Mul'], lnAdd = byName['/model/decoder/layers.0/self_attn_layer_norm/Add'];
  if (!mul || mul.in[0] !== '/model/decoder/layers.0/self_attn/q_proj/Add_output_0') throw new Error('decoder q scale node mismatch');
  const C = readConstants(buf, [mul.in[1], lnAdd.in[1]]);
  const qscale = C[mul.in[1]][0], eps = C[lnAdd.in[1]][0];
  const p = 'model.decoder.', names = [p + 'embed_tokens.weight', p + 'embed_positions.weight', p + 'layer_norm.weight', p + 'layer_norm.bias'], L = [];
  for (let l = 0; l < NL; l++) {
    const n = `/model/decoder/layers.${l}/`, b = `${p}layers.${l}.`;
    const w = { sq: mm[n + 'self_attn/q_proj/MatMul'], sk: mm[n + 'self_attn/k_proj/MatMul'], sv: mm[n + 'self_attn/v_proj/MatMul'], so: mm[n + 'self_attn/out_proj/MatMul'],
      cq: mm[n + 'encoder_attn/q_proj/MatMul'], ck: mm[n + 'encoder_attn/k_proj/MatMul'], cv: mm[n + 'encoder_attn/v_proj/MatMul'], co: mm[n + 'encoder_attn/out_proj/MatMul'],
      f1: mm[n + 'fc1/MatMul'], f2: mm[n + 'fc2/MatMul'] };
    for (const [k, v] of Object.entries(w)) if (!v) throw new Error(`decoder layer ${l}: no weight ${k}`);
    Object.assign(w, { bsq: b + 'self_attn.q_proj.bias', bsv: b + 'self_attn.v_proj.bias', bso: b + 'self_attn.out_proj.bias', bcq: b + 'encoder_attn.q_proj.bias', bcv: b + 'encoder_attn.v_proj.bias',
      bco: b + 'encoder_attn.out_proj.bias', b1: b + 'fc1.bias', b2: b + 'fc2.bias', g1: b + 'self_attn_layer_norm.weight', be1: b + 'self_attn_layer_norm.bias',
      g2: b + 'encoder_attn_layer_norm.weight', be2: b + 'encoder_attn_layer_norm.bias', g3: b + 'final_layer_norm.weight', be3: b + 'final_layer_norm.bias' });
    L.push(w); names.push(...Object.values(w));
  }
  const kb = []; for (let l = 0; l < NL; l++) kb.push(`${p}layers.${l}.self_attn.k_proj.bias`, `${p}layers.${l}.encoder_attn.k_proj.bias`);
  const I = readInitializers(buf, names.concat(kb));
  for (const n of names) if (!I[n]) throw new Error('missing decoder initializer ' + n);
  if (kb.some((n) => I[n])) throw new Error('unexpected k_proj bias in the decoder');
  const get = (n) => I[n].data;
  const W = { E: get(p + 'embed_tokens.weight'), P: get(p + 'embed_positions.weight'), lnF: { g: get(p + 'layer_norm.weight'), b: get(p + 'layer_norm.bias') }, eps, qscale, layers: [] };
  for (const w of L) {
    const qkv = new Float32Array(D * 3 * D), bqkv = new Float32Array(3 * D), q = get(w.sq), k = get(w.sk), v = get(w.sv);
    for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) { qkv[r * 3 * D + c] = q[r * D + c]; qkv[r * 3 * D + D + c] = k[r * D + c]; qkv[r * 3 * D + 2 * D + c] = v[r * D + c]; }
    bqkv.set(get(w.bsq), 0); bqkv.set(get(w.bsv), 2 * D);
    const kv = new Float32Array(D * 2 * D), bkv = new Float32Array(2 * D), ck = get(w.ck), cv = get(w.cv);
    for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) { kv[r * 2 * D + c] = ck[r * D + c]; kv[r * 2 * D + D + c] = cv[r * D + c]; }
    bkv.set(get(w.bcv), D);
    W.layers.push({ qkv, bqkv, o: get(w.so), bo: get(w.bso), ln1: { g: get(w.g1), b: get(w.be1) }, cq: get(w.cq), bcq: get(w.bcq), kv, bkv, co: get(w.co), bco: get(w.bco),
      ln2: { g: get(w.g2), b: get(w.be2) }, f1: get(w.f1), b1: get(w.b1), f2: get(w.f2), b2: get(w.b2), ln3: { g: get(w.g3), b: get(w.be3) } });
  }
  return W;
}

// gen = { eos, suppress: ids[], beginSuppress: ids[] }
// fuseLN (E128): the three per-layer LayerNorms are computed inside the consuming GEMVs (qkv, cq, f1): −12 dispatches.
// fusePick (E129): per-WG masked argmax inside logits + pick over the 811 partials (semantics = pick, 11 / 11 cases).
export function createDecoder(device, W, { NC = 16, w32 = false, e32 = false, gen, fuseLN = false, fusePick = false }) {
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
    sa: pipe(selfAttn(W.qscale)), ca: pipe(crossAttn(W.qscale, NC, true)), cc: pipe(crossCombine(NC)), lg: pipe(logits(V, e32)), pk: pipe(pick(V, gen.eos, 2, MAXT)),
    kvg: pipe(gemmFallback({ K: D, N: 2 * D, bias: true, wf32: w32 })) };
  if (fuseLN) Object.assign(P, { qkvL: pipe(gemv({ K: D, N: 3 * D, bias: true, w32, ln: W.eps })), cqL: pipe(gemv({ K: D, N: D, bias: true, w32, ln: W.eps })),
    f1L: pipe(gemv({ K: D, N: F, bias: true, act: 'gelu', w32, ln: W.eps })) });
  const bg = (p, ent) => bindGroup(device, 'Whisper', { layout: p.getBindGroupLayout(0), entries: Object.entries(ent).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const G = { emb: bg(P.emb, { 0: A.ids, 1: B.E, 2: B.P, 3: A.x, 7: A.st }), lnF: bg(P.ln, { 0: A.x, 1: B.gF, 2: B.bF, 3: A.hn, 7: A.st }),
    lg: bg(P.lg, { 0: A.hn, 1: B.E, 2: A.lg, 7: A.st }), pk: bg(P.pk, { 0: A.lg, 1: A.mask, 2: A.ids, 7: A.st }), layers: [] };
  const NP = Math.ceil(V / 64);
  if (fusePick) {
    A.pv = buf(NP); A.pi = buf(NP);
    P.lgA = pipe(logitsArg(V, 2, e32)); P.pkP = pipe(pickPart(NP, gen.eos, MAXT));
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
  // cross K / V for the window: encOut = encoder output buffer [1536][384]
  function crossKV(enc, encOut) {
    if (encOut !== encBuf) { GKV = B.layers.map((l) => bg(P.kvg, { 0: encOut, 1: l.kv, 2: l.KV, 3: l.bkv, 4: A.Pt, 9: dimsKV })); encBuf = encOut; }
    const ps = enc.beginComputePass({ label: 'Whisper cross KV' });
    for (const g of GKV) { ps.setPipeline(P.kvg); ps.setBindGroup(0, g); ps.dispatchWorkgroups((2 * D) / 64, MP / 64); }
    ps.end();
  }
  function reset(prefix, nForced = 2) { const ids = new Uint32Array(MAXT); ids.set(prefix); device.queue.writeBuffer(A.ids, 0, ids); device.queue.writeBuffer(A.st, 0, new Uint32Array([0, 0, 0, nForced])); }
  // mode (profiling only, E123): 'full' (default, the shipped path) | 'nologits' (no lnF / logits / pick) |
  // 'logits' (lnF + logits only) | 'layers' (layers only, no emb)
  function steps(enc, K, mode = 'full') {
    const ps = enc.beginComputePass({ label: 'Whisper decoder' });
    const run = (p, g, x = 1, y = 1) => { ps.setPipeline(p); ps.setBindGroup(0, g); ps.dispatchWorkgroups(x, y); };
    for (let k = 0; k < K; k++) {
      if (mode === 'logits') { run(P.ln, G.lnF); run(P.lg, G.lg, Math.ceil(V / 64)); continue; }
      if (mode === 'lgonly') { run(P.lg, G.lg, Math.ceil(V / 64)); continue; }
      if (mode === 'lnonly') { run(P.ln, G.lnF); continue; }
      if (mode !== 'layers') run(P.emb, G.emb);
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
      if (mode === 'full') { run(P.ln, G.lnF); if (fusePick) { run(P.lgA, G.lgA, NP); run(P.pkP, G.pkP); } else { run(P.lg, G.lg, Math.ceil(V / 64)); run(P.pk, G.pk); } }
    }
    ps.end();
  }
  // K steps as command buffers of `per` steps each (E111: one 32-step CB 4.71 ms / step vs 8 × 4-step CBs 3.40)
  function stepCBs(K, per = 4, mode = 'full') { const list = []; for (let k = 0; k < K; k += per) { const enc = device.createCommandEncoder(); steps(enc, Math.min(per, K - k), mode); list.push(enc.finish()); } return list; }
  return { steps, stepCBs, crossKV, reset, A, B, P, G0: G, Gl: G.layers[0], qscale: W.qscale, eps: W.eps };
}

// tinyfused — BERT cross-encoder (cross-encoder/ms-marco-MiniLM-L6-v2) on WebGPU, dev (E500).
// SPDX-License-Identifier: MIT
// = embedders r5 GpuEmbedder (emb_gpu.js: packed ragged batches, the same GEMM / attention / LayerNorm kernels from the
// byte-identical emb_kernels.js, split-K for short inputs) with: per-row token types (embedLNT), the pooler + classifier
// head on each sequence's CLS row (ceHead), and the Xenova export's names ('bert.' prefix, MatMul base 794, E500a).
// Default Chrome path: fma GEMMs with f16 multiplies (h16, as the shipped embedders) — or h16 false (f32 FMAs).
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { gemmFallback, gemmReduce, layerNorm, attention } from './ce_emb_kernels.js';
import { embedLNT, ceHead, gatherCLS, attCLS, attentionV3S, attMatQK, attMatSt, attMatPV } from './ce_kernels.js';
import { inits } from './onnx_inits.js';

export const CE_MODEL = { repo: 'Xenova/ms-marco-MiniLM-L-6-v2', file: 'onnx/model_fp16.onnx', layers: 6, mmBase: 794, D: 384, DH: 32, FF: 1536, prefix: 'bert.' };
const u16 = (raw) => { const c = raw.slice(); return new Uint16Array(c.buffer, 0, c.byteLength / 2); };

export class CrossEncoderGpu {
  // clsLast (E502, M2): the last layer runs attention / out / FFN / LN on each pair's CLS row only (the head reads nothing else).
  static async create(device, onnxBytes, { model = CE_MODEL, h16 = true, maxB = 64, maxRows = 8192, targetWG = 64, maxSplit = 4, G = 4, poolerTr = true, clsLast = true /* E502 KEPT (−10.3 %) */, att = 'auto' /* E811: mat on NVIDIA, v3s elsewhere */, attOpts = { CH: 32 } /* E504 KEPT (−6.8 %) */, initRows = 1024 /* E508; = maxRows → the old fixed allocation */, f32Bytes = null /* E798: the fp32 original file → exact f32 weights, f32 math */, f32Only = false /* E800 */ } = {}) {
    const g = new CrossEncoderGpu(); Object.assign(g, { device, maxB, maxRows, targetWG, maxSplit, G, model, clsLast });
    const D = model.D, FF = model.FF, D3 = 3 * D, pf = model.prefix; g.D = D; g.H = D / model.DH;
    const I = inits(onnxBytes instanceof Uint8Array ? onnxBytes : new Uint8Array(onnxBytes));
    const pick = (...names) => { for (const n of names) if (I[n]) return I[n]; throw new Error('missing init ' + names.join(' / ')); };
    const need16 = (...names) => { const t = pick(...names); if (t.dtype !== 10) throw new Error('not fp16: ' + names[0]); return u16(t.raw); };
    // E798 w32: every fp16 tensor is replaced by the fp32 original tensor whose f16 rounding equals it bit for bit
    // (names differ between the two exports for the MatMuls, so the match is by value; every element is checked).
    // E800 f32Only: onnxBytes IS the fp32 original (cross-encoder/ms-marco-MiniLM-L6-v2 onnx/model.onnx @233902d); the
    // fp16-export names used below map to it by E800's frozen rule (from E798's value match: 69 names identical, the 36
    // MatMuls renamed 794 + 13L + o → 983 + 13L + {0:0, 1:3, 4:6, 10:10, 11:11, 12:12}[o]); no fp16 file is read.
    const w32 = !!f32Bytes || f32Only; g.w32 = w32; if (w32) h16 = false;
    let byBits = null; g.w32Match = { matched: 0, tensors: 0, f32Only };
    if (f32Only) {
      const OFF = { 0: 0, 1: 3, 4: 6, 10: 10, 11: 11, 12: 12 };
      const remap = (n) => { const m = /^onnx::MatMul_(\d+)$/.exec(n); if (!m) return n; const i = Number(m[1]) - model.mmBase, L = Math.floor(i / 13), o = i % 13;
        if (!(o in OFF) || L < 0 || L >= model.layers) throw new Error('f32Only: no rule for ' + n); return 'onnx::MatMul_' + (983 + 13 * L + OFF[o]); };
      var need = (...names) => { for (const n of names) { const t = I[remap(n)]; if (t) { if (t.dtype !== 1 || !t.raw) throw new Error('f32Only: not fp32: ' + n); g.w32Match.tensors++; g.w32Match.matched++; return new Float32Array(t.raw.slice().buffer); } }
        throw new Error('f32Only: missing init ' + names.join(' / ')); };
    }
    if (f32Bytes) {
      const J = inits(f32Bytes instanceof Uint8Array ? f32Bytes : new Uint8Array(f32Bytes)); byBits = new Map();
      for (const [name, t] of Object.entries(J)) { if (t.dtype !== 1 || !t.raw) continue; const f = new Float32Array(t.raw.slice().buffer); const h = new Uint16Array(new Float16Array(f).buffer);
        const key = String(f.length); if (!byBits.has(key)) byBits.set(key, []); byBits.get(key).push({ f, h, name }); }
      g.w32Match.map = {};
    }
    // match: every element's f16 bits equal, except where |x| < 2^-14 (f16 subnormal range; the export's converter may
    // flush / round those differently) — those are counted in g.w32Match.subnormalDiffs.
    g.w32Match.subnormalDiffs = 0;
    if (!f32Only) var need = (...names) => { const a = need16(...names); if (!w32) return a;
      let sd = 0; const C = (byBits.get(String(a.length)) || []).filter((c) => { let d = 0; for (let i = 0; i < a.length; i++) if (c.h[i] !== a[i]) { if (!(Math.abs(c.f[i]) < 6.103515625e-5)) return false; d++; } c.sd = d; return true; });
      if (C.length) sd = C[0].sd; g.w32Match.subnormalDiffs += sd;
      g.w32Match.tensors++; if (C.length < 1) throw new Error('w32: no fp32 tensor matches ' + names[0]);
      for (const c of C) if (c.f.some((x, i) => x !== C[0].f[i])) throw new Error('w32: ambiguous fp32 match for ' + names[0]);
      g.w32Match.matched++; g.w32Match.map[names.find((n) => I[n])] = C.map((c) => c.name).sort().join('|'); return C[0].f; };
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    g.owned = [];
    const up = (arr) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: S | CD, mappedAtCreation: true }); new arr.constructor(b.getMappedRange(0, arr.byteLength)).set(arr); b.unmap(); g.owned.push(b); return b; };
    const f32a = (...n) => (w32 ? need(...n) : Float32Array.from(new Float16Array(need16(...n).buffer)));
    const f32 = (...n) => up(f32a(...n));
    const w = { word: up(need(pf + 'embeddings.word_embeddings.weight')), pos: f32(pf + 'embeddings.position_embeddings.weight'), typ: f32(pf + 'embeddings.token_type_embeddings.weight'),
      lnG: f32(pf + 'embeddings.LayerNorm.weight'), lnB: f32(pf + 'embeddings.LayerNorm.bias'), layers: [] };
    for (let L = 0; L < model.layers; L++) {
      const id = (o) => 'onnx::MatMul_' + (model.mmBase + 13 * L + o), P = `${pf}encoder.layer.${L}.`;
      const q = need(id(0)), k = need(id(1)), v = need(id(4)), qkv = w32 ? new Float32Array(D * D3) : new Uint16Array(D * D3);
      for (let r = 0; r < D; r++) { qkv.set(q.subarray(r * D, r * D + D), r * D3); qkv.set(k.subarray(r * D, r * D + D), r * D3 + D); qkv.set(v.subarray(r * D, r * D + D), r * D3 + 2 * D); }
      const bqkv = new Float32Array(D3);
      bqkv.set(f32a(P + 'attention.self.query.bias'), 0); bqkv.set(f32a(P + 'attention.self.key.bias'), D); bqkv.set(f32a(P + 'attention.self.value.bias'), 2 * D);
      w.layers.push({ qkv: up(qkv), bqkv: up(bqkv), wo: up(need(id(10))), bo: f32(P + 'attention.output.dense.bias'),
        ln1G: f32(P + 'attention.output.LayerNorm.weight'), ln1B: f32(P + 'attention.output.LayerNorm.bias'),
        w1: up(need(id(11))), b1: f32(P + 'intermediate.dense.bias'), w2: up(need(id(12))), b2: f32(P + 'output.dense.bias'),
        ln2G: f32(P + 'output.LayerNorm.weight'), ln2B: f32(P + 'output.LayerNorm.bias') });
    }
    const bc = new Float32Array(4); bc.set(f32a('classifier.bias'));
    w.head = { Wp: f32(pf + 'pooler.dense.weight', 'pooler.dense.weight'), bp: f32(pf + 'pooler.dense.bias', 'pooler.dense.bias'), wc: f32('classifier.weight'), bc: up(bc) };
    const buf = (n) => { const b = device.createBuffer({ size: Math.ceil(n * 4 / 16) * 16, usage: S | CD | CS }); g.owned.push(b); return b; };
    // E508: row-sized activations live in a grow-only arena (alloc below); these are size-independent
    const a = g.a = { seqs: buf(2 * (maxB + 1)), score: buf(maxB), Pt: buf(2 * targetWG * 4096) };
    g.dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    g.rb = device.createBuffer({ size: maxB * 4, usage: GPUBufferUsage.MAP_READ | CD });
    const GK = { qkv: { K: D, N: D3, bias: true }, out: { K: D, N: D, bias: true, resid: true, alpha: 1 },
      ff1: { K: D, N: FF, bias: true, act: 'gelu' }, ff2: { K: FF, N: D, bias: true, resid: true, alpha: 1 } };
    g.GK = GK;
    const Mc = Math.ceil(maxB / 64) * 64; g.Mc = Mc;
    Object.assign(a, { xc: buf(Mc * D), ctxc: buf(Mc * D), hc: buf(Mc * FF) });
    g.dimsC = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    // E811 'mat': materialised attention; 'auto' = mat on adapter vendor 'nvidia' (E811 screen), else v3s. v3s (attOpts.CH,
    // default 32) stays compiled as the per-call fallback when S does not fit one storage binding.
    if (att === 'auto') att = (device.adapterInfo && device.adapterInfo.vendor === 'nvidia') ? 'mat' : 'v3s';
    g.mat = att === 'mat'; g.attPath = att; if (g.mat) { att = 'v3s'; attOpts = { CH: (attOpts && attOpts.CH) || 32 }; }
    // E1041 (run 281): a device without `subgroups` (Safari 26.1) gets v3s's subgroups-free reductions; plain v3 has none here
    const noSG = !device.features.has('subgroups'); g.noSG = noSG;
    if (noSG && att !== 'v3s') throw new Error(`attention '${att}' needs subgroups`);
    const defs = { embedLNT: embedLNT(D, w32), layerNorm: layerNorm(D), attention: att === 'v3s' ? attentionV3S({ D, DH: model.DH, ...attOpts, noSG }) : attention({ D, DH: model.DH }), head: ceHead(D, poolerTr),
      headC: ceHead(D, poolerTr, true), gather: gatherCLS(D), attCLS: attCLS({ D, DH: model.DH }) };
    if (g.mat) Object.assign(defs, { matQK: attMatQK({ D, DH: model.DH }), matSt: attMatSt({ D, DH: model.DH }), matPV: attMatPV({ D, DH: model.DH }) });
    if (g.mat) { a.sOff = buf(maxB + 2); g.sCap = 0; g.sBuf = null; g.sLimit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize); }
    for (const [k, s] of Object.entries(GK)) { defs['g_' + k] = gemmFallback({ ...s, h16, w32 }); defs['r_' + k] = gemmReduce(s); }
    const P = {};
    await Promise.all(Object.entries(defs).map(async ([k, code]) => {
      const module = device.createShaderModule({ code, label: k });
      const info = await module.getCompilationInfo(); const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) throw new Error(`${k}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ').slice(0, 500));
      P[k] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: k });
    }));
    g.P = P;
    const bg = (p, e) => bindGroup(device, 'MiniLM reranker', { layout: p.getBindGroupLayout(0), entries: Object.entries(e).map(([b, r]) => ({ binding: Number(b), resource: { buffer: r } })) });
    const gm = (k, X, W, Y, B) => ({ k, main: bg(P['g_' + k], { 0: X, 1: W, 2: Y, 3: B, 4: a.Pt, 9: g.dims }), red: bg(P['r_' + k], { 0: a.Pt, 2: Y, 3: B, 9: g.dims }) });
    // E508 grow-only arena: cap rows (multiple of 64); rebuilds every bind group that references a row-sized buffer
    g.rowBufs = [];
    g.alloc = (cap) => {
      for (const b of g.rowBufs) b.destroy(); g.rowBufs = [];
      const M = Math.ceil(cap / 64) * 64, rbuf = (n) => { const b = device.createBuffer({ size: Math.ceil(n * 4 / 16) * 16, usage: S | CD | CS }); g.rowBufs.push(b); return b; };
      Object.assign(a, { ids: rbuf(M), tt: rbuf(M), mask: rbuf(M), pos: rbuf(M), rowSeq: rbuf(M), x: rbuf(M * D), qkv: rbuf(M * D3), ctx: rbuf(M * D), h: rbuf(M * FF) });
      if (g.mat) a.st = rbuf(M * g.H * 2);
      g.cap = M; g.bindAll();
    };
    g.bindAll = () => {
    g.B = {
      embed: bg(P.embedLNT, { 0: a.ids, 1: w.word, 2: w.pos, 3: w.typ, 4: w.lnG, 5: w.lnB, 6: a.x, 7: a.pos, 8: a.tt }),
      head: bg(P.head, { 0: a.x, 1: w.head.Wp, 2: w.head.bp, 3: w.head.wc, 4: w.head.bc, 5: a.score, 11: a.seqs }),
      layers: w.layers.map((l) => ({
        qkv: gm('qkv', a.x, l.qkv, a.qkv, l.bqkv), att: bg(P.attention, { 0: a.qkv, 1: a.mask, 2: a.ctx, 10: a.rowSeq, 11: a.seqs }),
        out: gm('out', a.ctx, l.wo, a.x, l.bo), ln1: bg(P.layerNorm, { 0: a.x, 1: l.ln1G, 2: l.ln1B }),
        ff1: gm('ff1', a.x, l.w1, a.h, l.b1), ff2: gm('ff2', a.h, l.w2, a.x, l.b2), ln2: bg(P.layerNorm, { 0: a.x, 1: l.ln2G, 2: l.ln2B }) })),
    };
    // compact last layer (clsLast): same pipelines, compact buffers, dims = dimsC
    const gmC = (k, X, W, Y, B) => ({ k, main: bg(P['g_' + k], { 0: X, 1: W, 2: Y, 3: B, 4: a.Pt, 9: g.dimsC }), red: bg(P['r_' + k], { 0: a.Pt, 2: Y, 3: B, 9: g.dimsC }) });
    const lL = w.layers[model.layers - 1];
    g.B.last = { gather: bg(P.gather, { 0: a.x, 1: a.xc, 11: a.seqs }), att: bg(P.attCLS, { 0: a.qkv, 1: a.mask, 2: a.ctxc, 11: a.seqs }),
      out: gmC('out', a.ctxc, lL.wo, a.xc, lL.bo), ln1: bg(P.layerNorm, { 0: a.xc, 1: lL.ln1G, 2: lL.ln1B }),
      ff1: gmC('ff1', a.xc, lL.w1, a.hc, lL.b1), ff2: gmC('ff2', a.hc, lL.w2, a.xc, lL.b2), ln2: bg(P.layerNorm, { 0: a.xc, 1: lL.ln2G, 2: lL.ln2B }),
      head: bg(P.headC, { 0: a.xc, 1: w.head.Wp, 2: w.head.bp, 3: w.head.wc, 4: w.head.bc, 5: a.score, 11: a.seqs }) };
    g.bindMat();
    };
    // E811: bind groups of the materialised attention (one set for every layer: qkv / ctx / S are shared)
    g.bindMat = () => { if (!g.mat || !g.sBuf) return;
      g.Bm = { qk: bg(P.matQK, { 0: a.qkv, 1: a.mask, 2: g.sBuf, 11: a.seqs, 12: a.sOff }),
        st: bg(P.matSt, { 2: g.sBuf, 3: a.st, 10: a.rowSeq, 11: a.seqs, 12: a.sOff }),
        pv: bg(P.matPV, { 0: a.qkv, 2: g.sBuf, 3: a.st, 4: a.ctx, 11: a.seqs, 12: a.sOff }) }; };
    g.alloc(Math.min(maxRows, initRows));
    return g;
  }

  // pairs: array of { ids, tt } (real tokens only: [CLS] q [SEP] p [SEP] and their segment ids; 1..512 each). → Float32Array [B] logits.
  async score(pairs) { const c = this.prepare(pairs); return this.finish(c, this.encodeCall(c)); }

  // E501 (dev split of score(), same work and order): prepare = layout + uploads; record(pass, c, only) = the call's
  // dispatches (only: optional Set of labels embed / qkv / att / out / ln1 / ff1 / ff2 / ln2 / head); encodeCall = one
  // pass with everything; finish = readback.
  prepare(pairs) {
    const B = pairs.length, G = this.G;
    if (B < 1 || B > this.maxB) throw new Error(`B ${B} not in 1..${this.maxB}`);
    const seqs = new Uint32Array(2 * (B + 1)); let rows = 0;
    for (let b = 0; b < B; b++) { const n = pairs[b].ids.length; if (n < 1 || n > 512) throw new Error('pair length must be 1..512'); const Lb = Math.max(G, Math.ceil(n / G) * G); seqs[2 * b] = rows; seqs[2 * b + 1] = Lb; rows += Lb; }
    const tail = (32 - (rows % 32)) % 32; seqs[2 * B] = rows; seqs[2 * B + 1] = tail; rows += tail;
    if (rows > this.maxRows) throw new Error(`packed rows ${rows} > maxRows ${this.maxRows}`);
    if (rows > this.cap) { let c = this.cap; while (c < rows) c *= 2; this.alloc(Math.min(this.maxRows, c)); }   // E508 grow-only
    const ids = new Uint32Array(rows), tt = new Uint32Array(rows), mask = new Uint32Array(rows), pos = new Uint32Array(rows), rowSeq = new Uint32Array(rows).fill(B);
    for (let b = 0; b < B; b++) { const s0 = seqs[2 * b], Lb = seqs[2 * b + 1], src = pairs[b]; for (let t = 0; t < Lb; t++) { rowSeq[s0 + t] = b; pos[s0 + t] = t; if (t < src.ids.length) { ids[s0 + t] = Number(src.ids[t]); tt[s0 + t] = Number(src.tt[t]); mask[s0 + t] = 1; } } }
    const d = this.device, q = d.queue, a = this.a, P = this.P, M = Math.ceil(rows / 64) * 64;
    q.writeBuffer(a.ids, 0, ids); q.writeBuffer(a.tt, 0, tt); q.writeBuffer(a.mask, 0, mask); q.writeBuffer(a.pos, 0, pos); q.writeBuffer(a.rowSeq, 0, rowSeq); q.writeBuffer(a.seqs, 0, seqs);
    q.writeBuffer(this.dims, 0, new Uint32Array([M, B, 0, rows]));
    if (this.clsLast) q.writeBuffer(this.dimsC, 0, new Uint32Array([Math.ceil(B / 64) * 64, B, 0, B]));
    const c = { B, rows, M };
    if (this.mat) {   // E811: S offsets (floats), grow-only S buffer; too large for one binding → v3s for this call
      const sOff = new Uint32Array(B + 2); let tot = 0, maxL = 0;
      for (let b = 0; b < B; b++) { const Lb = seqs[2 * b + 1]; sOff[b] = tot; tot += this.H * Lb * Lb; maxL = Math.max(maxL, Lb); }
      sOff[B] = tot;
      if (tot * 4 <= this.sLimit) {
        if (tot > this.sCap) { const cap = Math.min(Math.floor(this.sLimit / 4), Math.max(tot, 2 * this.sCap)); if (this.sBuf) this.sBuf.destroy();
          this.sBuf = d.createBuffer({ size: Math.ceil(cap * 4 / 16) * 16, usage: GPUBufferUsage.STORAGE }); this.sCap = cap; this.bindMat(); }
        q.writeBuffer(a.sOff, 0, sOff); Object.assign(c, { mat: true, maxL, realRows: seqs[2 * B] });
      } else this.matFallbacks = (this.matFallbacks || 0) + 1;
    }
    return c;
  }
  record(pass, { B, rows, M, mat, maxL, realRows }, only = null) {
    const P = this.P, want = (l) => !only || only.has(l);
    const run = (l, p, b, x, y = 1, z = 1) => { if (!want(l)) return; pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); };
    const gop = (l, inst, Mr = M) => { const s = this.GK[inst.k], base = (s.N / 64) * (Mr / 64);
      let S = 1; while (S < this.maxSplit && base * S < this.targetWG && s.K % (64 * 2 * S) === 0) S *= 2;
      run(l, P['g_' + inst.k], inst.main, s.N / 64, Mr / 64, S); if (S > 1) run(l, P['r_' + inst.k], inst.red, Math.ceil((Mr * s.N) / 256), 1, S); };
    run('embed', P.embedLNT, this.B.embed, rows);
    const Ls = this.B.layers, nFull = this.clsLast ? Ls.length - 1 : Ls.length;
    const attn = (b) => { if (!mat) { run('att', P.attention, b.att, rows / 32, this.H); return; }
      const T = Math.ceil(maxL / 64), m = this.Bm; run('att', P.matQK, m.qk, T, T, B * this.H); run('att', P.matSt, m.st, realRows, this.H); run('att', P.matPV, m.pv, T, B * this.H); };
    for (let i = 0; i < nFull; i++) { const b = Ls[i]; gop('qkv', b.qkv); attn(b); gop('out', b.out); run('ln1', P.layerNorm, b.ln1, M); gop('ff1', b.ff1); gop('ff2', b.ff2); run('ln2', P.layerNorm, b.ln2, M); }
    if (this.clsLast) {
      const Mc = Math.ceil(B / 64) * 64, c = this.B.last;
      gop('qkv', Ls[Ls.length - 1].qkv); run('embed', P.gather, c.gather, B); run('att', P.attCLS, c.att, B, this.H);
      gop('out', c.out, Mc); run('ln1', P.layerNorm, c.ln1, Mc); gop('ff1', c.ff1, Mc); gop('ff2', c.ff2, Mc); run('ln2', P.layerNorm, c.ln2, Mc);
      run('head', P.headC, c.head, B);
    } else run('head', P.head, this.B.head, B);
  }
  encodeCall(c) { const ce = this.device.createCommandEncoder(); const pass = ce.beginComputePass(); this.record(pass, c); pass.end(); ce.copyBufferToBuffer(this.a.score, 0, this.rb, 0, c.B * 4); return ce; }
  destroy() { if (this.sBuf) { this.sBuf.destroy(); this.sBuf = null; } for (const b of this.owned) b.destroy(); for (const b of this.rowBufs) b.destroy(); this.rowBufs = []; this.dims.destroy(); this.dimsC.destroy(); this.rb.destroy(); this.owned = []; }
  async finish(c, ce) {
    const work = gpuWork(this.device);
    work.submit(() => [ce.finish()]);
    await work.read(this.rb, 0, c.B * 4); const out = new Float32Array(this.rb.getMappedRange(0, c.B * 4).slice(0)); this.rb.unmap();
    return out;
  }
}

// SPDX-License-Identifier: MIT
// dec_w8_s.js — E556 (whisper-small, the one roofline-moving attempt): int8 weight-only decoder GEMVs.
// Per-output-channel symmetric int8 (s_n = max_k |W[k][n]| / 127, q = round(W / s_n) in [-127, 127]), dequantised in
// the kernel: y_n = s_n · Σ_k x_k q_kn (+ bias, act, resid as before) — f32 accumulation, scale applied once per
// column after the reduction (exact algebra; the only error is the weight rounding). Packing: u32 index k · N/4 + c
// holds columns 4c .. 4c+3 of row k, byte j = column 4c + j (same as the vec4<f16> layout, half the bytes).
// The WGSL is generated from dec_kernels_t.js's gemv() string by three checked replacements, so the loop order and
// reduction tree are those of the f16 kernel. Cross K / V (once per clip), embedding / logits stay as they are.
// applyW8 swaps the decoder's pipelines / bind groups in place (P, G are shared with steps()); on() / off() allow
// A/B in one page. DEV only.
import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { makeDecKernels } from './dec_kernels_t.js';

export function quantW8(Wf, K, N) {
  const S = new Float32Array(N);
  for (let k = 0; k < K; k++) { const o = k * N; for (let n = 0; n < N; n++) { const a = Math.abs(Wf[o + n]); if (a > S[n]) S[n] = a; } }
  for (let n = 0; n < N; n++) S[n] = Math.fround(S[n] / 127) || 1;
  const Q = new Uint32Array(K * N / 4); let maxErr = 0;
  for (let k = 0; k < K; k++) for (let c = 0; c < N / 4; c++) {
    let w = 0;
    for (let j = 0; j < 4; j++) { const n = 4 * c + j, v = Wf[k * N + n]; const q = Math.max(-127, Math.min(127, Math.round(v / S[n])));
      const e = Math.abs(v - q * S[n]); if (e > maxErr) maxErr = e; w |= (q & 255) << (8 * j); }
    Q[k * N / 4 + c] = w >>> 0;
  }
  return { Q, S, maxErr };
}

// E557: CW = vec4 columns per workgroup (16 = the f16 kernel's form; 8 / 4 → 2× / 4× the workgroups, 256 / CW
// K-groups per column). Reduction tree and epilogue follow CW. Summation order changes → gate, not bitwise.
export function cwCode(code, CW) {
  if (CW === 16) return code;
  const KG = 256 / CW; let n = 0;
  const rep = (a, b) => { if (!code.includes(a)) throw new Error('cwCode: not found: ' + a); code = code.replace(a, b); };
  rep('let c = li % 16u; let kg = li / 16u; let col4 = wg.x * 16u + c;', `let c = li % ${CW}u; let kg = li / ${CW}u; let col4 = wg.x * ${CW}u + c;`);
  code = code.replace(/for \(var i = 0u; i < (\d+)u; i\+\+\) \{ let k = kg \+ 16u \* i;/, (_, t) => { n++; return `for (var i = 0u; i < ${(+t * 16) / KG}u; i++) { let k = kg + ${KG}u * i;`; });
  if (n !== 1) throw new Error('cwCode: loop not found');
  rep('for (var s = 128u; s >= 16u; s >>= 1u)', `for (var s = 128u; s >= ${CW}u; s >>= 1u)`);
  rep('  if (li < 16u) {\n    var v', `  if (li < ${CW}u) {\n    var v`);
  return code;
}

export function w8Code(code) {
  const decl = '@group(0) @binding(1) var<storage, read> W: array<vec4<f16>>;';
  if (!code.includes(decl)) throw new Error('w8Code: W declaration not found');
  let out = code.replace(decl, '@group(0) @binding(1) var<storage, read> W: array<u32>;\n@group(0) @binding(6) var<storage, read> SC: array<vec4f>;\n' +
    'fn dq(w: u32) -> vec4f { return vec4f(bitcast<vec4i>(vec4u(w) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u)); }');
  const n0 = (out.match(/vec4f\(W\[/g) || []).length;
  out = out.replace(/vec4f\(W\[([^\]]+)\]\)/g, 'dq(W[$1])');
  if (n0 !== 1) throw new Error('w8Code: expected one W load, found ' + n0);
  if (!out.includes('var v = red[li]')) throw new Error('w8Code: epilogue not found');
  out = out.replace('var v = red[li]', 'var v = red[li] * SC[col4]');
  return out;
}

export function applyW8(device, dec, W, { noF16 = false } = {}) {
  const t0 = performance.now();
  const { D, F } = W, Kn = makeDecKernels({ D, H: D / 64 });
  const S_ = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const up = (a) => { const b = device.createBuffer({ size: Math.max(16, a.byteLength), usage: S_ }); device.queue.writeBuffer(b, 0, a); return b; };
  const pipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: w8Code(code) }), entryPoint: 'main' } });
  const P8 = { qkvL: pipe(Kn.gemv({ K: D, N: 3 * D, bias: true, ln: W.eps })), o: pipe(Kn.gemv({ K: D, N: D, bias: true, resid: true })),
    cqL: pipe(Kn.gemv({ K: D, N: D, bias: true, ln: W.eps })), f1L: pipe(Kn.gemv({ K: D, N: F, bias: true, act: 'gelu', ln: W.eps })),
    f2: pipe(Kn.gemv({ K: F, N: D, bias: true, resid: true })) };
  const bg = (p, ent) => bindGroup(device, 'Whisper', { layout: p.getBindGroupLayout(0), entries: Object.entries(ent).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const { A } = dec; let bytes = 0, maxErr = 0; const G8 = [], Q8 = [];
  W.layers.forEach((L, i) => {
    const l = dec.B.layers[i], q = {}; Q8.push(q);
    for (const [k, K, N] of [['qkv', D, 3 * D], ['o', D, D], ['cq', D, D], ['co', D, D], ['f1', D, F], ['f2', F, D]]) {
      const r = quantW8(L[k], K, N); q[k] = { Q: up(r.Q), S: up(r.S) }; bytes += r.Q.byteLength + r.S.byteLength; if (r.maxErr > maxErr) maxErr = r.maxErr;
    }
    G8.push({ qkvL: bg(P8.qkvL, { 0: A.x, 1: q.qkv.Q, 2: A.qkv, 3: l.bqkv, 4: l.g1, 5: l.b1n, 6: q.qkv.S, 7: A.st }),
      o: bg(P8.o, { 0: A.ao, 1: q.o.Q, 2: A.x, 3: l.bo, 6: q.o.S, 7: A.st }),
      cqL: bg(P8.cqL, { 0: A.x, 1: q.cq.Q, 2: A.cq, 3: l.bcq, 4: l.g2, 5: l.b2n, 6: q.cq.S, 7: A.st }),
      co: bg(P8.o, { 0: A.ao, 1: q.co.Q, 2: A.x, 3: l.bco, 6: q.co.S, 7: A.st }),
      f1L: bg(P8.f1L, { 0: A.x, 1: q.f1.Q, 2: A.ff, 3: l.b1, 4: l.g3, 5: l.b3n, 6: q.f1.S, 7: A.st }),
      f2: bg(P8.f2, { 0: A.ff, 1: q.f2.Q, 2: A.x, 3: l.b2, 6: q.f2.S, 7: A.st }) });
  });
  const keys = ['qkvL', 'o', 'cqL', 'co', 'f1L', 'f2'], pk = ['qkvL', 'o', 'cqL', 'f1L', 'f2'];
  const P16 = Object.fromEntries(pk.map((k) => [k, dec.P[k]])), G16 = dec.G.layers.map((g) => Object.fromEntries(keys.map((k) => [k, g[k]])));
  let state = 'f16';
  const steps0 = dec.stepCBs;
  const on = () => { Object.assign(dec.P, P8); dec.G.layers.forEach((g, i) => Object.assign(g, G8[i])); dec.stepCBs = steps0; state = 'w8'; };
  const off = () => { if (released) throw new Error('f16 decoder weights were released'); Object.assign(dec.P, P16); dec.G.layers.forEach((g, i) => Object.assign(g, G16[i])); dec.stepCBs = steps0; state = 'f16'; };
  // E557: a w8 variant with its own CW per GEMV ({ qkv, o, cq, co, f1, f2 }, default 16) and its own step loop
  // (= dec_gpu_t.js steps() for fuseLN, !fuseCC, screen8 — the shipped configuration; throws otherwise).
  // E559: f16 cross K / V (tiny.en's E151 / E152 'kv16' idea in the per-call path). After the f32 cross-K/V GEMM
  // (unchanged, into l.KV [1536][2D]) one pass per clip rounds rows 0..1499 to f16 K [1500][D] and V [1500][D]; the
  // cross-attention kernel is dec_kernels_t.js's crossAttn(qscale, 16, kv32 = false) — the existing f16 form.
  let KV16 = null;
  function kv16() {
    if (KV16) return KV16;
    const D4 = D / 4, n = 1500 * 2 * D4;
    const cvt = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: `enable f16;
@group(0) @binding(0) var<storage, read> S: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<f16>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 256u; if (i >= ${n}u) { return; }
  let j = i / ${2 * D4}u; let c = i % ${2 * D4}u; let v = vec4<f16>(S[i]);
  if (c < ${D4}u) { K[j * ${D4}u + c] = v; } else { V[j * ${D4}u + c - ${D4}u] = v; }
}` }), entryPoint: 'main' } });
    const ca = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: Kn.crossAttn(W.qscale, 16, false) }), entryPoint: 'main' } });
    const mk = () => device.createBuffer({ size: 1500 * D * 2, usage: GPUBufferUsage.STORAGE });
    const L = dec.B.layers.map((l) => { const K = mk(), V = mk();
      return { K, V, cvt: bg(cvt, { 0: l.KV, 1: K, 2: V }), ca: bg(ca, { 0: A.cq, 1: K, 2: V, 3: A.part, 7: A.st }) }; });
    const crossKV0 = dec.crossKV, wgs = Math.ceil(n / 256);
    dec.crossKV = (enc, out) => { crossKV0(enc, out); const ps = enc.beginComputePass(); ps.setPipeline(cvt);
      for (const x of L) { ps.setBindGroup(0, x.cvt); ps.dispatchWorkgroups(wgs); } ps.end(); };
    // E565 shareKV(): the same GEMM (dec.P.kvg, same dims uniform, same bind layout) per layer into ONE shared f32
    // scratch, each followed by its conversion → bitwise the same K / V as above; the 12 per-layer f32 l.KV buffers
    // (1536 × 2D × 4 B each) are destroyed. Release path only (afterwards the f32 cross-attention arms cannot run).
    function shareKV() {
      const S = device.createBuffer({ size: 1536 * 2 * D * 4, usage: GPUBufferUsage.STORAGE });
      const dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(dims, 0, new Uint32Array([1536, 1, 0, 1500]));
      const Ks = L.map((x, i) => { const l = dec.B.layers[i]; return { cvt: bg(cvt, { 0: S, 1: x.K, 2: x.V }) }; });
      let encBuf = null, GK = null;
      dec.crossKV = (enc, out) => {
        if (out !== encBuf) { GK = dec.B.layers.map((l) => bg(dec.P.kvg, { 0: out, 1: l.kv, 2: S, 3: l.bkv, 4: A.Pt, 9: dims })); encBuf = out; }
        const ps = enc.beginComputePass();
        GK.forEach((g, i) => { ps.setPipeline(dec.P.kvg); ps.setBindGroup(0, g); ps.dispatchWorkgroups((2 * D) / 64, 1536 / 64);
          ps.setPipeline(cvt); ps.setBindGroup(0, Ks[i].cvt); ps.dispatchWorkgroups(wgs); });
        ps.end();
      };
      let freed = 0; for (const l of dec.B.layers) { freed += l.KV.size; l.KV.destroy(); }
      return freed - S.size;
    }
    KV16 = { ca, L, shareKV, bytes: L.length * 2 * 1500 * D * 2 };
    return KV16;
  }
  // E565 release16(): destroys the f16 copies of the six decoder GEMV weights once the int8 ones are in use (f16 path
  // unusable afterwards; off() throws). Returns the bytes freed.
  let released = noF16;   // E566: never uploaded → treated as released
  function release16() {
    let freed = 0;
    for (const l of dec.B.layers) for (const k of ['qkv', 'o', 'cq', 'co', 'f1', 'f2']) { freed += l[k].size; l[k].destroy(); }
    released = true; return freed;
  }
  function variant(cw = {}, skip = [], vo = {}) {   // skip (E558 profile only): stage names left out of the step loop
    const sk = new Set(skip); const K16 = vo.kv16 ? kv16() : null;
    // E562 (vo.scr): logitsScreen8 with interleaved quarters (c = k·4 + part: the 4 lanes of a token read consecutive
    // u32 words). Only the screen's summation order changes; its bound c_r carries the f32 rounding term for any order
    // (E484 proof), and the rescore (exact f16 arithmetic) is untouched → picks identical by construction.
    let SCR = null;
    if (vo.scr) {
      const P4 = D / 16; let code = Kn.logitsScreen8(dec.V, dec.firstFree); const a = `let c = part * ${P4}u + k;`;
      if (!code.includes(a)) throw new Error('scr: index line not found');
      code = code.replace(a, 'let c = k * 4u + part;');
      const p = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
      SCR = { p, g: bg(p, { 0: A.hn, 1: dec.B.E8, 2: dec.B.RS, 3: A.mask, 4: A.U, 5: A.Lm, 7: A.st }) };
    }
    if (!dec.P.lgS || dec.G.layers[0].coC) throw new Error('variant: needs screen8 on and fuseCC off');
    const c = (k) => cw[k] || 16;
    const pc = (code, k) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: w8Code(cwCode(code, c(k))) }), entryPoint: 'main' } });
    const PV = { qkv: pc(Kn.gemv({ K: D, N: 3 * D, bias: true, ln: W.eps }), 'qkv'), o: pc(Kn.gemv({ K: D, N: D, bias: true, resid: true }), 'o'),
      cq: pc(Kn.gemv({ K: D, N: D, bias: true, ln: W.eps }), 'cq'), co: pc(Kn.gemv({ K: D, N: D, bias: true, resid: true }), 'co'),
      f1: pc(Kn.gemv({ K: D, N: F, bias: true, act: 'gelu', ln: W.eps }), 'f1'), f2: pc(Kn.gemv({ K: F, N: D, bias: true, resid: true }), 'f2') };
    const GV = Q8.map((q, i) => { const l = dec.B.layers[i];
      return { qkv: bg(PV.qkv, { 0: A.x, 1: q.qkv.Q, 2: A.qkv, 3: l.bqkv, 4: l.g1, 5: l.b1n, 6: q.qkv.S, 7: A.st }),
        o: bg(PV.o, { 0: A.ao, 1: q.o.Q, 2: A.x, 3: l.bo, 6: q.o.S, 7: A.st }),
        cq: bg(PV.cq, { 0: A.x, 1: q.cq.Q, 2: A.cq, 3: l.bcq, 4: l.g2, 5: l.b2n, 6: q.cq.S, 7: A.st }),
        co: bg(PV.co, { 0: A.ao, 1: q.co.Q, 2: A.x, 3: l.bco, 6: q.co.S, 7: A.st }),
        f1: bg(PV.f1, { 0: A.x, 1: q.f1.Q, 2: A.ff, 3: l.b1, 4: l.g3, 5: l.b3n, 6: q.f1.S, 7: A.st }),
        f2: bg(PV.f2, { 0: A.ff, 1: q.f2.Q, 2: A.x, 3: l.b2, 6: q.f2.S, 7: A.st }) }; });
    const H = D / 64, NC = 16, NP = Math.ceil(dec.V / 64), P = dec.P, G = dec.G;
    const grid = { qkv: (3 * D) / (4 * c('qkv')), o: D / (4 * c('o')), cq: D / (4 * c('cq')), co: D / (4 * c('co')), f1: F / (4 * c('f1')), f2: D / (4 * c('f2')) };
    function steps(enc, K) {
      const ps = enc.beginComputePass();
      const run0 = (p, g, x = 1, y = 1) => { ps.setPipeline(p); ps.setBindGroup(0, g); ps.dispatchWorkgroups(x, y); };
      const run = sk.size ? (n, p, g, x, y) => { if (!sk.has(n)) run0(p, g, x, y); } : (n, p, g, x, y) => run0(p, g, x, y);
      for (let k = 0; k < K; k++) {
        run('emb', P.emb, G.emb);
        G.layers.forEach((g, i) => { const v = GV[i];
          run('qkv', PV.qkv, v.qkv, grid.qkv); run('sa', P.sa, g.sa, H); run('o', PV.o, v.o, grid.o);
          run('cq', PV.cq, v.cq, grid.cq); if (K16) run('ca', K16.ca, K16.L[i].ca, H, NC); else run('ca', P.ca, g.ca, H, NC); run('cc', P.cc, g.cc, H); run('co', PV.co, v.co, grid.co);
          run('f1', PV.f1, v.f1, grid.f1); run('f2', PV.f2, v.f2, grid.f2); });
        run('lnF', P.ln, G.lnF); if (SCR) run('lgS', SCR.p, SCR.g, NP); else run('lgS', P.lgS, G.lgS, NP); run('lgR', P.lgR, G.lgR, NP); run('pk', P.pkP, G.pkP);
      }
      ps.end();
    }
    const stepCBs = (K, per = 4) => { const list = []; for (let k = 0; k < K; k += per) { const enc = device.createCommandEncoder(); steps(enc, Math.min(per, K - k)); list.push(enc.finish()); } return list; };
    return { use: () => { dec.stepCBs = stepCBs; state = 'cw' + JSON.stringify(cw); }, grid, stepCBs, K16 };
  }
  return { on, off, variant, release16, state: () => state, bytes, maxErr, quantMs: performance.now() - t0 };
}

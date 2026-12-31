// fwd7_leader.js (E279, 0a): fwd5_leader.js with the model widths taken from the worker name as well:
// SPDX-License-Identifier: MIT
// 'leader-L12-S512-H768' → H 768, DH 64, 12 heads, FF 3072 (bge-base). Without an H part it is fwd5_leader.js
// (H 384, DH 32, same PAGES / SLOT / jobs / reference), so the 384 models' outputs must stay bit-identical (E279 checks).
// The page must build the binary with fwd6_wat.forwardWatP(PAGES, fma, shared, { H, DH, SM }) using pagesFor7 below.
const NP = (self.name || 'leader').split('-'), SHARED = NP[0] !== 'noshare', LAYERS = Number((NP[1] || 'L6').slice(1));
const BIG = NP.includes('S512'), HP = NP.find((x) => /^H\d+$/.test(x)), H = HP ? Number(HP.slice(1)) : 384;
const DH = H === 768 ? 64 : 32, NH = H / DH, FF = 4 * H, H3 = 3 * H;
if (![384, 768].includes(H)) throw new Error('H ' + H);
// pages: 384 as fwd5; 768: 12 layers × 7 077 888 f32 weights (339.7 MB) + activations / scratch ≈ 360 MB → 5600
const PAGES = H === 768 ? 5600 : (BIG ? (LAYERS > 6 ? 1600 : 900) : (LAYERS > 6 ? 1450 : 760));
const SMAX = BIG ? 515 : 260, SLIM = BIG ? 512 : 256;
const SHAPES = [[H, H3], [H, H], [H, FF], [FF, H]];
const now = () => performance.now(), r4 = (x) => +x.toFixed(4);
const mem = new WebAssembly.Memory({ initial: PAGES, maximum: PAGES, shared: SHARED });
const c = new Int32Array(mem.buffer, 0, 32), F = new Float32Array(mem.buffer), I = new Int32Array(mem.buffer);
let off = 4096; const alloc = (bytes) => { const o = off; off = Math.ceil((off + bytes) / 64) * 64; return o; };
// slot: 384 as fwd5 (81 920 / 155 648); 768 = fwd6 layout(64, SM).slot (143 360 / 286 720)
const SLOT = H === 768 ? (BIG ? 286720 : 143360) : (BIG ? 155648 : 81920), CANARY = 0x5ca1ab1e | 0;
const JOBS = alloc(64 * 64 * 2), SCR = alloc(8 * SLOT);
const A = { H: alloc(SMAX * H * 4), HT: alloc(SMAX * H * 4), H2: alloc(SMAX * H * 4), QKV: alloc(SMAX * H3 * 4), CT: alloc(SMAX * H * 4), GT: alloc(SMAX * FF * 4) };
const P = { lnE: [alloc(H * 4), alloc(H * 4)], layers: [] };
let wElems = 0;
for (let l = 0; l < LAYERS; l++) P.layers.push({ m: SHAPES.map(([K, N]) => { const o = { K, N, b: alloc(N * 4), goff: wElems }; wElems += K * N; return o; }), ln: [[alloc(H * 4), alloc(H * 4)], [alloc(H * 4), alloc(H * 4)]] });
const W = alloc(wElems * 4); for (const L of P.layers) for (const m of L.m) m.w = W + m.goff * 4;
if (off > PAGES * 65536) throw new Error('memory too small ' + off);
let T = null;
function load() {
  if (T.layers.length !== LAYERS) throw new Error(`tensors have ${T.layers.length} layers, leader ${LAYERS}`);
  F.fill(0, 0, off / 4); F.set(T.lnG, P.lnE[0] / 4); F.set(T.lnB, P.lnE[1] / 4);
  T.layers.forEach((L, l) => { const PL = P.layers[l];
    L.m.forEach(([w, b], s) => { const m = PL.m[s], { K, N } = m, base = m.w / 4; if (w.length !== K * N || b.length !== N) throw new Error(`shape l${l} m${s}`);
      F.set(b, m.b / 4); for (let p = 0; p < N / 16; p++) for (let k = 0; k < K; k++) F.set(w.subarray(k * N + p * 16, k * N + p * 16 + 16), base + (p * K + k) * 16); });
    L.ln.forEach(([g, b], i) => { F.set(g, PL.ln[i][0] / 4); F.set(b, PL.ln[i][1] / 4); }); });
}
const jobs = []; const job = (o) => { const t = jobs.length, b = (JOBS + t * 64) / 4; jobs.push(o);
  I[b] = o.in | 0; I[b + 1] = o.w | 0; I[b + 2] = o.b | 0; I[b + 3] = o.y | 0; I[b + 4] = o.K | 0; I[b + 5] = o.N | 0; I[b + 6] = o.np | 0; I[b + 7] = o.res | 0; I[b + 8] = o.type; I[b + 9] = o.g | 0; I[b + 10] = o.be | 0; I[b + 11] = o.yT | 0; };
function writeJobs() { jobs.length = 0;
  job({ type: 4, name: 'ln', in: A.H2, y: A.H, yT: A.HT, g: P.lnE[0], be: P.lnE[1] });
  for (const L of P.layers) { const [q, o, w1, w2] = L.m;
    job({ type: 0, name: 'qkv', in: A.HT, w: q.w, b: q.b, y: A.QKV, K: H, N: H3, np: H3 / 16 });
    job({ type: 3, name: 'attn', in: A.QKV, y: A.CT, np: NH });
    job({ type: 1, name: 'wo', in: A.CT, w: o.w, b: o.b, y: A.H2, res: A.H, K: H, N: H, np: H / 16 });
    job({ type: 4, name: 'ln', in: A.H2, y: A.H, yT: A.HT, g: L.ln[0][0], be: L.ln[0][1] });
    job({ type: 2, name: 'w1', in: A.HT, w: w1.w, b: w1.b, y: A.GT, K: H, N: FF, np: FF / 16 });
    job({ type: 1, name: 'w2', in: A.GT, w: w2.w, b: w2.b, y: A.H2, res: A.H, K: FF, N: H, np: H / 16 });
    job({ type: 4, name: 'ln', in: A.H2, y: A.H, yT: A.HT, g: L.ln[1][0], be: L.ln[1][1] }); }
  if (jobs.length > 128) throw new Error('job table'); }
let mod = null, pool = null, run = null, word16 = null;
const row = (id, n) => (word16 ? word16[id * H + n] : T.word[id * H + n]);
function gather(ids) { const S = ids.length, o = A.H2 / 4;
  for (let m = 0; m < S; m++) { const p = m * H, r = o + m * H; for (let n = 0; n < H; n++) F[r + n] = row(ids[m], n) + T.pos[p + n] + T.typ[n]; } }
const region = (t) => { const Pn = pool.P;
  Atomics.store(c, 3, 0);
  if (Pn > 1) { Atomics.store(c, 1, 0); Atomics.store(c, 2, JOBS + t * 64); Atomics.add(c, 0, 1); Atomics.notify(c, 0); }
  run(JOBS + t * 64, 12, SCR);
  if (Pn > 1) while (Atomics.load(c, 1) < Pn - 1) {} };
function forward(ids, prof) {
  const S = ids.length; if (S < 1 || S > SLIM) throw new Error('S ' + S + ' (D path: 1..' + SLIM + ' tokens)');
  const Sp = Math.ceil(S / 5) * 5; I[16] = S; I[17] = Sp;
  if (!prof) { gather(ids); for (let t = 0; t < jobs.length; t++) region(t); return S; }
  let t0 = now(); gather(ids); prof.gather = now() - t0;
  for (let t = 0; t < jobs.length; t++) { t0 = now(); region(t); const k = jobs[t].name; prof[k] = (prof[k] || 0) + (now() - t0); }
  return S;
}
async function startPool(Pn, spin, spinMs) {
  if (pool) await stopPool();
  if (!SHARED && Pn !== 1) throw new Error('non-shared memory: P must be 1');
  const inst = new WebAssembly.Instance(mod, { env: { mem } }); run = inst.exports.run;
  Atomics.store(c, 0, 0); Atomics.store(c, 1, 0); Atomics.store(c, 4, 0); Atomics.store(c, 5, Pn - 1);
  // E921: helpers from inlined source (a bundler copies this leader as an asset but never its string-URL helpers, and a
  // missing helper used to hang here forever); start-up now rejects on a helper error or after 10 s.
  const hurl = URL.createObjectURL(new Blob([spinMs ? HELPER2_SRC : HELPER_SRC], { type: 'text/javascript' }));
  const hs = []; for (let i = 1; i < Pn; i++) hs.push(new Worker(hurl));
  try {
    await Promise.all(hs.map((w, i) => new Promise((ok, bad) => { const to = setTimeout(() => bad(new Error('helper start timeout (10 s)')), 10000);
      w.onerror = (ev) => { clearTimeout(to); bad(new Error('helper failed: ' + (ev.message || 'load error'))); };
      w.onmessage = (m) => { clearTimeout(to); w.onerror = null; ok(m); };
      w.postMessage({ mod, mem, spin, spinMs: Array.isArray(spinMs) ? (spinMs[i] ?? spinMs[spinMs.length - 1]) : spinMs, scr: SCR + (i + 1) * SLOT }); })));   // r12 / r21: per-helper spinMs
  } catch (err) { hs.forEach((w) => w.terminate()); throw err; } finally { URL.revokeObjectURL(hurl); }
  pool = { P: Pn, hs };
}
async function stopPool() { if (!pool) return; Atomics.store(c, 4, 1); Atomics.add(c, 0, 1); Atomics.notify(c, 0);
  await Promise.all(pool.hs.map((w) => new Promise((ok) => { w.onmessage = ok; setTimeout(ok, 500); }))); pool.hs.forEach((w) => w.terminate()); pool = null; }
function erf(x) { const a = Math.abs(x); let r;
  if (a < 2.5) { let s = 0, t = a; const x2 = a * a; for (let n = 0; n < 80; n++) { s += t / (2 * n + 1); t *= -x2 / (n + 1); } r = 2 / Math.sqrt(Math.PI) * s; }
  else { let fr = a; for (let k = 60; k >= 1; k--) fr = a + (k / 2) / fr; r = 1 - Math.exp(-a * a) / (Math.sqrt(Math.PI) * fr); }
  return x < 0 ? -r : r; }
function reference(ids) {
  const S = ids.length;
  const mm = (x, [w, b], K, N) => { const y = new Float64Array(S * N); for (let i = 0; i < S; i++) for (let n = 0; n < N; n++) y[i * N + n] = b[n];
    for (let k = 0; k < K; k++) { const ro = k * N; for (let i = 0; i < S; i++) { const xv = x[i * K + k], o = i * N; for (let n = 0; n < N; n++) y[o + n] += xv * w[ro + n]; } } return y; };
  const ln = (x, g, b) => { const y = new Float64Array(S * H); for (let i = 0; i < S; i++) { let mu = 0; for (let n = 0; n < H; n++) mu += x[i * H + n]; mu /= H; let v = 0; for (let n = 0; n < H; n++) v += (x[i * H + n] - mu) ** 2; v /= H; const rs = 1 / Math.sqrt(v + 1e-12); for (let n = 0; n < H; n++) y[i * H + n] = (x[i * H + n] - mu) * rs * g[n] + b[n]; } return y; };
  let h = new Float64Array(S * H); for (let m = 0; m < S; m++) for (let n = 0; n < H; n++) h[m * H + n] = Math.fround(row(ids[m], n) + T.pos[m * H + n] + T.typ[n]);
  h = ln(h, T.lnG, T.lnB);
  for (const L of T.layers) { const qkv = mm(h, L.m[0], H, H3), ctx = new Float64Array(S * H);
    for (let hd = 0; hd < NH; hd++) for (let i = 0; i < S; i++) { const sc = new Float64Array(S); let mx = -Infinity;
      for (let j = 0; j < S; j++) { let s = 0; for (let d = 0; d < DH; d++) s += qkv[i * H3 + hd * DH + d] * qkv[j * H3 + H + hd * DH + d]; sc[j] = s / Math.sqrt(DH); mx = Math.max(mx, sc[j]); }
      let sum = 0; for (let j = 0; j < S; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
      for (let d = 0; d < DH; d++) { let a = 0; for (let j = 0; j < S; j++) a += sc[j] * qkv[j * H3 + 2 * H + hd * DH + d]; ctx[i * H + hd * DH + d] = a / sum; } }
    const a1 = mm(ctx, L.m[1], H, H); for (let i = 0; i < a1.length; i++) a1[i] += h[i]; h = ln(a1, L.ln[0][0], L.ln[0][1]);
    const g = mm(h, L.m[2], H, FF); for (let i = 0; i < g.length; i++) g[i] = 0.5 * g[i] * (1 + erf(g[i] / Math.SQRT2));
    const a2 = mm(g, L.m[3], FF, H); for (let i = 0; i < a2.length; i++) a2[i] += h[i]; h = ln(a2, L.ln[1][0], L.ln[1][1]); }
  return h;
}
function hidden(S) { return F.slice(A.H / 4, A.H / 4 + S * H); }
function compare(hid, ref, S) { let ma = 0, mr = 0, cmin = 1;
  for (let i = 0; i < S; i++) { let dot = 0, na = 0, nb = 0; for (let n = 0; n < H; n++) { const a = hid[i * H + n], b = ref[i * H + n]; ma = Math.max(ma, Math.abs(a - b)); mr = Math.max(mr, Math.abs(b)); dot += a * b; na += a * a; nb += b * b; } cmin = Math.min(cmin, dot / Math.sqrt(na * nb)); }
  const U = new Uint32Array(hid.buffer, hid.byteOffset, S * H); let hsh = 0x811c9dc5; for (let i = 0; i < U.length; i++) hsh = Math.imul(hsh ^ U[i], 16777619);
  return { S, max_abs: ma, max_ref: mr, rel: ma / mr, min_cos: cmin, hash: (hsh >>> 0).toString(16), finite: hid.every(Number.isFinite) }; }
onmessage = async (e) => {
  const d = e.data;
  try {
    if (d.cmd === 'embed') { const prof = d.prof ? {} : null; const S = forward(d.ids, prof); const h = hidden(S); postMessage({ hidden: h, prof }, [h.buffer]); return; }
    if (d.cmd === 'init') { mod = await WebAssembly.compile(d.bin); T = d.tensors;
      word16 = T.word instanceof Uint16Array ? new Float16Array(T.word.buffer, T.word.byteOffset, T.word.length) : null;
      const t0 = now(); load(); writeJobs();
      // E547: the layer weights now live in wasm memory; drop the transferred f32 copies (only the dev 'check' read them)
      T = { word: T.word, pos: T.pos, typ: T.typ, lnG: T.lnG, lnB: T.lnB, layers: null }; for (let s = 0; s < 8; s++) I[(SCR + (s + 1) * SLOT) / 4 - 1] = CANARY; postMessage({ inited: { layers: LAYERS, H, DH, pages: PAGES, big: BIG, slim: SLIM, jobs: jobs.length, w_mb: r4(wElems * 4 / 1e6), mem_end: off, pack_ms: r4(now() - t0) } }); return; }
    if (d.cmd === 'pool') { await startPool(d.P, d.spin, d.spinMs); postMessage({ pool: d.P, shared: SHARED }); return; }
    if (d.cmd === 'canary') { const ok = []; for (let s = 0; s < 8; s++) ok.push(I[(SCR + (s + 1) * SLOT) / 4 - 1] === CANARY); postMessage({ canary: ok }); return; }
    if (d.cmd === 'stop') { await stopPool(); postMessage({ stopped: 1 }); return; }
    if (d.cmd === 'check') { if (!T.layers) throw new Error('check: layer tensors released after init (E547)'); const S = forward(d.ids); const h = hidden(S); const t0 = now(); const ref = reference(d.ids); postMessage({ check: { ...compare(h, ref, S), ref_ms: r4(now() - t0) } }); return; }
    throw new Error('unknown cmd ' + d.cmd);
  } catch (err) { postMessage({ error: String(err && err.stack || err) }); }
};
// E921: verbatim bodies of fwd_helper.js (E238d) and fwd2_helper.js (E240); keep in sync with those files.
const HELPER_SRC = `onmessage = (e) => {
  const { mod, mem, spin, scr } = e.data;
  const run = new WebAssembly.Instance(mod, { env: { mem } }).exports.run;
  const c = new Int32Array(mem.buffer, 0, 16);
  let gen = Atomics.load(c, 0);
  postMessage('ready');
  for (;;) {
    let k = 0; while (Atomics.load(c, 0) === gen && k < spin) k++;
    while (Atomics.load(c, 0) === gen) Atomics.wait(c, 0, gen);
    gen = Atomics.load(c, 0);
    if (Atomics.load(c, 4) === 1) { postMessage('stopped'); return; }
    run(Atomics.load(c, 2), 12, scr);
    if (Atomics.add(c, 1, 1) + 1 === Atomics.load(c, 5)) Atomics.notify(c, 1);
  }
};
`;
const HELPER2_SRC = `onmessage = (e) => {
  const { mod, mem, spinMs, scr } = e.data;
  const run = new WebAssembly.Instance(mod, { env: { mem } }).exports.run;
  const c = new Int32Array(mem.buffer, 0, 16);
  let gen = Atomics.load(c, 0);
  postMessage('ready');
  for (;;) {
    const t0 = performance.now();
    outer: for (;;) { for (let k = 0; k < 1024; k++) if (Atomics.load(c, 0) !== gen) break outer; if (performance.now() - t0 > spinMs) break; }
    while (Atomics.load(c, 0) === gen) Atomics.wait(c, 0, gen);
    gen = Atomics.load(c, 0);
    if (Atomics.load(c, 4) === 1) { postMessage('stopped'); return; }
    run(Atomics.load(c, 2), 12, scr);
    if (Atomics.add(c, 1, 1) + 1 === Atomics.load(c, 5)) Atomics.notify(c, 1);
  }
};
`;

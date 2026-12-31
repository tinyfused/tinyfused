// tinyfused Moonshine base — WebGPU speech-to-text (UsefulSensors/moonshine-base, MIT; weights from
// onnx-community/moonshine-base-ONNX @ b1e9b6aa, *_fp16.onnx files by default, stored f16 on the GPU). Greedy decoding, English.
//   const asr = await createMoonshine({ onProgress });
//   const text  = await asr.transcribe(pcm16k);          // one clip, M-1 decoder
//   const texts = await asr.transcribeMany([pcm, ...]);  // many clips, continuous batching over 16 decoder slots
// Clips: Float32Array, 16 kHz mono, ≤ 30 s each. checkSupport() runs before any download.
// transcribeMany batches only with createMoonshine({ many: true }) (more GPU memory); otherwise it runs clips one by one.
// SPDX-License-Identifier: MIT
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { weightMap } from './moon_ref.js';
import { createEncoder, frames } from './moon_enc.js';
import { createDecoder } from './moon_dec.js';
import { makeDetok } from './moon_detok.js';
import { ownDevice } from './tf_status.js';

import { BASE as MODEL } from './moonshine_models.js';
export { MODEL };
const URL_ = (f) => `https://huggingface.co/${MODEL.repo}/resolve/${MODEL.rev}/${f}`;
export const MAX_SECONDS = 30;
const SR = 16000, M = 16, SLOT_ROWS = 1280, CKV_BYTES_PER_ROW = 6656 * 2;
const CKV_ROWS = M * SLOT_ROWS;   // E872 DROP: a pool < 20480 slows long-clip arrays 13–26 % → stays 16 × 1280 (allocator exact there)
const ENC_ROWS = 4096;   // E871 KEEP 4096 (−75 MB, 0.992×; 2048 = 0.979× missed the bar); ≥ one 30-s clip = 1248 rows
const maxNew = (n) => Math.floor(n / SR * 6.5) + 4;   // token budget per clip (same rule as the gate pages)
// DEV (memo 7a, E682): directEnc = bind E.outB straight into D1.setup (no encOne copy). PROF: manyIds counters.
export const DEV = { directEnc: true, oneEnc: true };   // r14: E682 (3) KEEP folded in (exact 73 / 73, −2 MB); E870 oneEnc KEEP (rc.1: the __MOON_DEV page hook used for the E870–E872 A/Bs is baked away)
export const PROF = { stemCpuMs: 0, stemSubmits: 0, refills: 0, steps: 0, mapWaitMs: 0, rbBytes: 0 };

// What this module needs from the browser. Returns { ok, missing: [...], adapter, info } — never throws.
// E1042 (Safari lever): no 'subgroups' feature (or noSG: true) → noSG profile = the barrier-tree small-M GEMM ('red', LN
// in-kernel) and the 4-thread logits ('v0'); no subgroup size needed. Not bitwise vs the SG kernels → transcript gate.
export async function checkSupport({ many = false, noSG = false } = {}) {
  const missing = [];
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, missing: ['WebGPU (navigator.gpu)'] };
  let adapter = null; try { adapter = await navigator.gpu.requestAdapter(); } catch (e) {}
  if (!adapter) return { ok: false, missing: ['a WebGPU adapter'] };
  if (!adapter.features.has('shader-f16')) missing.push(`WebGPU feature 'shader-f16'`);
  const info = adapter.info || {};
  const sg = !noSG && adapter.features.has('subgroups');
  if (sg && info.subgroupMinSize !== undefined && (info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)) missing.push(`subgroup size 32 (adapter reports ${info.subgroupMinSize}–${info.subgroupMaxSize})`);
  else if (sg && info.subgroupMinSize === undefined && !missing.length) {   // E394: adapter does not report sizes → measure them (one 64-thread dispatch)
    const sizes = await probeSubgroupSizes(adapter).catch((e) => null);
    if (!sizes) missing.push('subgroup size 32 (could not be measured)');
    else if (sizes.some((s) => s !== 32)) missing.push(`subgroup size 32 (measured ${[...new Set(sizes)].join(', ')})`);
  }
  const need = many ? M * SLOT_ROWS * CKV_BYTES_PER_ROW : 0;   // the one-clip path stays under the default 128-MB binding limit
  if (adapter.limits.maxStorageBufferBindingSize < need || adapter.limits.maxBufferSize < need) missing.push(`storage buffers of ${(need / 2 ** 20).toFixed(0)} MB (adapter allows ${(adapter.limits.maxStorageBufferBindingSize / 2 ** 20).toFixed(0)} MB)`);
  return { ok: missing.length === 0, missing, adapter, sg, info: { vendor: info.vendor, architecture: info.architecture, description: info.description } };
}

async function probeSubgroupSizes(adapter) {   // subgroup_size seen by each of 256 invocations (4 workgroups × 64)
  const dev = await adapter.requestDevice({ requiredFeatures: ['subgroups'] });
  try {
    const code = `enable subgroups;\n@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(subgroup_size) s: u32) { o[g.x] = s; }`;
    const pl = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    const U = GPUBufferUsage, b = dev.createBuffer({ size: 1024, usage: U.STORAGE | U.COPY_SRC }), r = dev.createBuffer({ size: 1024, usage: U.MAP_READ | U.COPY_DST });
    const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pl);
    p.setBindGroup(0, bindGroup(dev, 'Moonshine', { layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: b } }] })); p.dispatchWorkgroups(4); p.end();
    e.copyBufferToBuffer(b, 0, r, 0, 1024); const work = gpuWork(dev); work.submit(() => [e.finish()]);
    await work.read(r); return [...new Uint32Array(r.getMappedRange())];
  } finally { dev.destroy(); }
}

async function fetchBytes(url, onBytes) {
  const r = await fetch(url); if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
  const n = +r.headers.get('content-length') || 0, rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onBytes && onBytes(value.length, n); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out.buffer;
}

export async function createMoonshine({ onProgress = () => {}, many = false, one = true, weights = 'fp16', noSG = false } = {}) {   // E390: fp16 files, same ids as fp32 on 73 / 73, 127 vs 250 MB
  // E392: many-clip decoding (16 slots, 272-MB cross K/V, encoder for 16 × 30 s) is opt-in; default = one-clip path only
  if (!one && !many) throw new Error('createMoonshine: one and many cannot both be false');
  const sup = await checkSupport({ many, noSG });
  if (!sup.ok) { const e = new Error('tinyfused/moonshine cannot run here: missing ' + sup.missing.join(', ')); e.missing = sup.missing; throw e; }
  const t = { start: performance.now() }; let bytes = 0;
  const onBytes = (k) => { bytes += k; onProgress({ stage: 'download', bytes }); };
  const sfx = weights === 'fp16' ? '_fp16' : '';   // E389: *_fp16.onnx = RNE casts except 32 tiny values clamped to ±1.2e-7
  const [eb, db, tj] = await Promise.all([fetchBytes(URL_(`onnx/encoder_model${sfx}.onnx`), onBytes), fetchBytes(URL_(`onnx/decoder_model${sfx}.onnx`), onBytes),
    fetchBytes(URL_('tokenizer.json'), onBytes).then((b) => JSON.parse(new TextDecoder().decode(b)))]);
  t.downloaded = performance.now();
  const a = sup.adapter;
  const SG = sup.sg, gkMany = SG ? 'sgf' : 'red', gkOne = SG ? 'sgv' : 'red', lgMany = SG ? '4x4' : 'v0';   // E1042
  // the device is ours from here: destroyed if the build fails, else returned as .device (and destroy())
  return ownDevice(a, { requiredFeatures: SG ? ['shader-f16', 'subgroups'] : ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize, maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize } }, async (dev) => {
    const WE = weightMap(eb), WD = weightMap(db);
    for (const W of [WE, WD]) { const g0 = W.get, cache = new Map();   // FLOAT16 initializers → Float32Array (exact upcast)
      W.get = (n) => { const t = g0(n); if (!(t instanceof Uint16Array)) return t; if (!cache.has(n)) cache.set(n, Float32Array.from(new Float16Array(t.buffer, t.byteOffset, t.length))); return cache.get(n); }; }
    const gm = WE.nodes.find((n) => n.op === 'Mul' && n.in[0].startsWith('/groupnorm/')), ga = WE.nodes.find((n) => n.op === 'Add' && n.in[0] === gm.out[0]);
    WE.gnMul = WE.get(gm.in[1]); WE.gnAdd = WE.get(ga.in[1]);
    WE.encNorm = WE.inits.map((i) => i.name).find((n) => !n.startsWith('/') && /norm/.test(n) && !/^layers\./.test(n));
    const maxS = MAX_SECONDS * SR, ML = maxNew(maxS) + 2;
    let E = createEncoder(dev, WE, { att: 'gemm', convK: 'jc', TY: 'f16', maxSamples: maxS, maxRows: many ? ENC_ROWS : 0, maxClips: many ? M : 1 });   // E392: one-clip encoder sized to one 30-s clip
    /* E862 (r14): the many-clip encoder Em + decoder DC can also be built later on the same device (ensureMany) */
    let DC = many ? createDecoder(dev, WD, { M, ML, TY: 'f16', gemmK: gkMany, LG: lgMany, CT: 'dense', RC: CKV_ROWS }) : null, Em = many ? E : null;
    const D1 = one ? createDecoder(dev, WD, { M: 1, ML, TY: 'f16', gemmK: gkOne, CT: 'dense', RC: 1536 }) : null;
    const detok = makeDetok(tj);
    const rbC = dev.createBuffer({ size: (ML + 1) * M * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const rb1 = dev.createBuffer({ size: (ML + 1) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encOne = dev.createBuffer({ size: frames(maxS).T * 416 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    t.built = performance.now();
    let busy = Promise.resolve();
    const serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
    const check = (pcm) => { if (!(pcm instanceof Float32Array)) throw new Error('pcm must be a Float32Array (16 kHz mono)');
      if (pcm.length > maxS) throw new Error(`clip of ${(pcm.length / SR).toFixed(1)} s exceeds ${MAX_SECONDS} s; split it first`);
      if (frames(pcm.length).T < 1) throw new Error('clip too short'); };
    const finish = (seq) => detok.decode(seq).trim();

    async function oneIds(pcm, budget) {   // M-1 decoder, chunked early stop (first chunk ≈ 3 tokens / audio s, then 4)
      const work = gpuWork(dev);
      const enc = dev.createCommandEncoder(); const f = E.encode(enc, pcm); if (!DEV.directEnc) enc.copyBufferToBuffer(E.outB, 0, encOne, 0, f.T * 416 * 4);
      work.submit(() => [enc.finish()]);   // E387: submit the encoder first so the GPU runs it while the CPU records the first decode chunk
      /* E861: budget = generated tokens incl. EOS (= generate's max_new_tokens); default = this module's own rule */
      const lim = budget ?? maxNew(pcm.length), first = Math.max(4, Math.floor(pcm.length / SR * 3)); let steps = 0, e0 = dev.createCommandEncoder();
      D1.setup(e0, [{ buf: DEV.directEnc ? E.outB : encOne, off: 0, T: f.T }]);   // E682 (memo 7a.3): setup copies into its own encB anyway
      for (;;) {
        const n = Math.min(steps === 0 ? first : 4, lim - steps); D1.step(e0, n); steps += n;
        e0.copyBufferToBuffer(D1.idsB, 0, rb1, 0, (steps + 1) * 4); work.submit(() => [e0.finish()]);
        await work.read(rb1, 0, (steps + 1) * 4); const ids = new Uint32Array(rb1.getMappedRange(0, (steps + 1) * 4)).slice(); rb1.unmap();
        const seq = [1]; for (let s = 1; s <= steps; s++) { const tk = ids[s]; seq.push(tk); if (tk === 2 || seq.length - 1 >= lim) return seq; }
        if (steps >= lim) return seq;
        e0 = dev.createCommandEncoder();
      }
    }
    // E388 (pipelining chunk k + 1 before mapping chunk k) gave nothing at M 1 and was removed: the b1 loop is GPU-bound.
    async function manyIds(pcms, budgets) {   // continuous batching: a slot refills with the next longest clip when its clip ends
      const E = Em;   // E862: the many-sized encoder (= the shared one when built with many: true)
      const T = pcms.map((p) => frames(p.length).T), order = [...pcms.keys()].sort((x, y) => pcms[y].length - pcms[x].length);
      const queue = [...order], slots = Array(M).fill(null), out = new Array(pcms.length);
      const work = gpuWork(dev);
      /* E872: cross-K/V rows come from one shared pool (first fit over a sorted free list); a clip that does not fit waits */
      const pool = [[0, CKV_ROWS]], r0s = [];
      const alloc = (n) => { for (let j = 0; j < pool.length; j++) { const [a, b] = pool[j]; if (b - a >= n) { if (b - a === n) pool.splice(j, 1); else pool[j] = [a + n, b]; return a; } } return -1; };
      const release = (a, n) => { pool.push([a, a + n]); pool.sort((x, y) => x[0] - y[0]);
        for (let j = pool.length - 1; j > 0; j--) if (pool[j - 1][1] === pool[j][0]) { pool[j - 1][1] = pool[j][1]; pool.splice(j, 1); } };
      for (;;) {
        const free = slots.map((s, k) => s ? -1 : k).filter((k) => k >= 0), take = []; let rows = 0; r0s.length = 0;
        while (take.length < free.length && queue.length && rows + T[queue[0]] <= ENC_ROWS) { const r0 = alloc(T[queue[0]]); if (r0 < 0) break; r0s.push(r0); rows += T[queue[0]]; take.push(queue.shift()); }
        let enc;
        if (take.length) { let row = 0; const Ts = [];
          const tS = performance.now();
          for (const i of take) { const e = dev.createCommandEncoder(); const f = E.stem(e, pcms[i], row); work.submit(() => [e.finish()]); Ts.push(f.T); row += f.T; }
          PROF.stemCpuMs += performance.now() - tS; PROF.stemSubmits += take.length; PROF.refills++;
          enc = dev.createCommandEncoder(); E.layers(enc, Ts); let off = 0;
          take.forEach((i, k) => { const s = free[k]; DC.fillSlot(enc, s, { buf: E.outB, off: off * 416 * 4, T: Ts[k] }, r0s[k]); off += Ts[k]; slots[s] = { i, lim: budgets ? budgets[i] : maxNew(pcms[i].length), n: 0, r0: r0s[k], T: Ts[k] }; });
        } else enc = dev.createCommandEncoder();
        for (const k of free.slice(take.length)) DC.idle(k);
        if (slots.every((s) => !s)) break;
        DC.step(enc, 4); slots.forEach((s) => { if (s) s.n += 4; });
        enc.copyBufferToBuffer(DC.idsB, 0, rbC, 0, (ML + 1) * M * 4); work.submit(() => [enc.finish()]);
        const tM = performance.now();
        await work.read(rbC); const ids = new Uint32Array(rbC.getMappedRange()).slice(); rbC.unmap();
        PROF.mapWaitMs += performance.now() - tM; PROF.steps++; PROF.rbBytes += (ML + 1) * M * 4;
        slots.forEach((s, k) => { if (!s) return; const seq = [1]; let done = false;
          for (let p = 1; p <= s.n; p++) { const tk = ids[p * M + k]; seq.push(tk); if (tk === 2 || seq.length - 1 >= s.lim) { done = true; break; } }
          if (done) { out[s.i] = seq; slots[k] = null; release(s.r0, s.T); } });
      }
      return out;
    }
    const api = {
      adapter: sup.info, profile: SG ? 'subgroups' : 'noSG', timings: t, bytesDownloaded: () => bytes, device: dev,
      async transcribe(pcm, { maxNewTokens } = {}) { check(pcm);
        if (maxNewTokens !== undefined && !(Number.isInteger(maxNewTokens) && maxNewTokens >= 1 && maxNewTokens <= ML - 2)) throw new Error(`maxNewTokens must be an integer in 1..${ML - 2}`);
        if (maxNewTokens !== undefined && !D1) throw new Error('maxNewTokens needs the one-clip decoder (one: true)');
        return serial(async () => { const seq = await (D1 ? oneIds(pcm, maxNewTokens) : manyIds([pcm]).then((o) => o[0])); return finish(seq); }); },
      async idsBudget(pcm, maxNewTokens) { check(pcm); return serial(() => oneIds(pcm, maxNewTokens)); },
      /* E862: opts.maxNewTokens = array of per-clip budgets (generate's max_new_tokens); opts.batch = build the many-clip
         decoder now if absent (ensureMany) instead of running clips one by one */
      async transcribeMany(pcms, { maxNewTokens, batch = false } = {}) { pcms.forEach(check);
        if (maxNewTokens !== undefined && !(Array.isArray(maxNewTokens) && maxNewTokens.length === pcms.length && maxNewTokens.every((b) => Number.isInteger(b) && b >= 1 && b <= ML - 2))) throw new Error('maxNewTokens must be one integer in 1..' + (ML - 2) + ' per clip');
        if (batch && !DC) await ensureMany();
        return serial(async () => { const o = DC ? await manyIds(pcms, maxNewTokens) : await (async () => { const r = []; for (let i = 0; i < pcms.length; i++) r.push(await oneIds(pcms[i], maxNewTokens && maxNewTokens[i])); return r; })(); return o.map(finish); }); },
      ensureMany: () => ensureMany(), hasMany: () => !!DC,
      async ids(pcm) { check(pcm); return serial(() => D1 ? oneIds(pcm) : manyIds([pcm]).then((o) => o[0])); },
      async idsMany(pcms) { pcms.forEach(check); return serial(async () => { if (DC) return manyIds(pcms); const r = []; for (const p of pcms) r.push(await oneIds(p)); return r; }); },
      device: dev, destroy() { dev.destroy(); },   // .device: tf_asr watches device.lost and destroys it on dispose()
    };
    let manyP = null;
    function ensureMany() {   // E862: build Em + DC on this device once (serialised with running calls), warm it on 1 s of silence
      return manyP ??= serial(async () => {
        if (DC) return;
        const need = CKV_ROWS * CKV_BYTES_PER_ROW;
        if (dev.limits.maxStorageBufferBindingSize < need || dev.limits.maxBufferSize < need) throw new Error(`many-clip decoder needs ${(need / 2 ** 20).toFixed(0)} MB storage buffers`);
        const t1 = performance.now();
        const Em2 = createEncoder(dev, WE, { att: 'gemm', convK: 'jc', TY: 'f16', maxSamples: maxS, maxRows: ENC_ROWS, maxClips: M });
        const DC2 = createDecoder(dev, WD, { M, ML, TY: 'f16', gemmK: gkMany, LG: lgMany, CT: 'dense', RC: CKV_ROWS });
        Em = Em2; DC = DC2; await manyIds([new Float32Array(SR)]);
        /* E870: single calls now run on Em (same shaders; grids use the live rows); the one-clip encoder is freed. Runs
           inside serial(), so no submitted command uses the old E; wait for the queue before destroying anyway. */
        if (DEV.oneEnc && E !== Em2) { const old = E; E = Em2; await dev.queue.onSubmittedWorkDone(); old.destroy(); }
        t.manyBuiltMs = performance.now() - t1;
      });
    }
    // warm-up: compile every pipeline path once on 1 s of silence (pipelines are created at build; first dispatch still costs)
    const z = new Float32Array(SR); if (D1) await oneIds(z); if (DC) await manyIds([z]);
    t.ready = performance.now(); onProgress({ stage: 'ready', bytes });
    return api;
  });
}

// helper: decode an audio file (ArrayBuffer) to 16 kHz mono Float32Array
export async function decodeAudio(buf) { const ac = new OfflineAudioContext(1, SR, SR); const ab = await ac.decodeAudioData(buf); return ab.getChannelData(0).slice(); }

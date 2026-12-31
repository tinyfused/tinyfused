// tinyfused Moonshine TINY — WebGPU speech-to-text (UsefulSensors/moonshine-tiny, MIT; weights from
// onnx-community/moonshine-tiny-ONNX @ a6da1241, *_fp16.onnx files by this module's defaults; the package calls it all-f32, tf_asr.js:40). Greedy decoding, English.
// Build #5: the base rc module (the lab's Moonshine rc moonshine.js 717b1de5…) with the dims passed to the
// parameterised encoder / decoder (TINY_DIMS / TINY_DEC_DIMS, E435 / E437); every other line unchanged.
//   const asr = await createMoonshine({ onProgress });
//   const text  = await asr.transcribe(pcm16k);          // one clip, M-1 decoder
//   const texts = await asr.transcribeMany([pcm, ...]);  // many clips, continuous batching over 16 decoder slots
// SPDX-License-Identifier: MIT
// r14 (run 159): copied into @tinyfused/transformers as moont_*.js; + per-call budget and lazy many-clip build (E865,
// same changes as moonshine.js for base, E861 / E862).
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
import { weightMap } from './moont_ref.js';
import { createEncoder, frames, TINY_DIMS } from './moont_enc.js';
import { createDecoder, TINY_DEC_DIMS } from './moont_dec.js';
import { makeDetok } from './moont_detok.js';
import { ownDevice } from './tf_status.js';

import { TINY as MODEL } from './moonshine_models.js';
export { MODEL };
const URL_ = (f) => `https://huggingface.co/${MODEL.repo}/resolve/${MODEL.rev}/${f}`;
export const MAX_SECONDS = 30;
const H = TINY_DIMS.H, DD = TINY_DEC_DIMS;
const SR = 16000, M = 16, SLOT_ROWS = 1280, ENC_ROWS = 8192, CKV_ROW_VALUES = DD.L * 2 * DD.H;
const ckvBytesPerRow = (manyCT) => CKV_ROW_VALUES * (manyCT === 'dense32' ? 4 : 2);   // E880: dense32 stores f32 (run 163 fix)
const maxNew = (n) => Math.floor(n / SR * 6.5) + 4;   // token budget per clip (same rule as the gate pages)

// E1042 (Safari lever): no 'subgroups' (or noSG: true) → noSG profile ('red' GEMMs, 'v0' logits); transcript gate.
export async function checkSupport({ many = false, manyCT = 'dense', needF16 = true, noSG = false } = {}) {
  const missing = [];
  if (typeof navigator === 'undefined' || !navigator.gpu) return { ok: false, missing: ['WebGPU (navigator.gpu)'] };
  let adapter = null; try { adapter = await navigator.gpu.requestAdapter(); } catch (e) {}
  if (!adapter) return { ok: false, missing: ['a WebGPU adapter'] };
  if (needF16 && !adapter.features.has('shader-f16')) missing.push(`WebGPU feature 'shader-f16'`);   // E882: all-f32 configs need no shader-f16
  const info = adapter.info || {};
  const sg = !noSG && adapter.features.has('subgroups');
  if (sg && info.subgroupMinSize !== undefined && (info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)) missing.push(`subgroup size 32 (adapter reports ${info.subgroupMinSize}–${info.subgroupMaxSize})`);
  else if (sg && info.subgroupMinSize === undefined && !missing.length) {
    const sizes = await probeSubgroupSizes(adapter).catch((e) => null);
    if (!sizes) missing.push('subgroup size 32 (could not be measured)');
    else if (sizes.some((s) => s !== 32)) missing.push(`subgroup size 32 (measured ${[...new Set(sizes)].join(', ')})`);
  }
  const need = many ? M * SLOT_ROWS * ckvBytesPerRow(manyCT) : 0;
  if (adapter.limits.maxStorageBufferBindingSize < need || adapter.limits.maxBufferSize < need) missing.push(`storage buffers of ${(need / 2 ** 20).toFixed(0)} MB (adapter allows ${(adapter.limits.maxStorageBufferBindingSize / 2 ** 20).toFixed(0)} MB)`);
  return { ok: missing.length === 0, missing, adapter, sg, info: { vendor: info.vendor, architecture: info.architecture, description: info.description } };
}

async function probeSubgroupSizes(adapter) {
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

/* E866 probe options (defaults = the rc configuration): encTY / decTY storage type ('f16' | 'f32') of weights and GEMM
   tiles, CT = one-clip decoder cross-K/V cache ('dense' = f16 | 'f32') */
/* E867 (r15, dev): manyTY = storage type of the many-clip decoder ('f16' = rc; 'f32' = the arrays-only route) */
/* E880 (r15, dev): manyCT = cross-K/V cache of the many-clip decoder ('dense' = f16 = rc; 'dense32' = f32, same layout) */
export async function createMoonshine({ onProgress = () => {}, many = false, one = true, weights = 'fp16', encTY = 'f16', decTY = 'f16', CT = 'dense', manyTY = 'f16', manyCT = 'dense', noSG = false } = {}) {
  if (!one && !many) throw new Error('createMoonshine: one and many cannot both be false');
  const allF32 = weights === 'fp32' && encTY === 'f32' && !one && manyTY === 'f32' && manyCT === 'dense32';   // E882
  const sup = await checkSupport({ many, manyCT, needF16: !allF32, noSG });
  if (!sup.ok) { const e = new Error('tinyfused/moonshine cannot run here: missing ' + sup.missing.join(', ')); e.missing = sup.missing; throw e; }
  const t = { start: performance.now() }; let bytes = 0;
  const onBytes = (k) => { bytes += k; onProgress({ stage: 'download', bytes }); };
  const sfx = weights === 'fp16' ? '_fp16' : '';
  const [eb, db, tj] = await Promise.all([fetchBytes(URL_(`onnx/encoder_model${sfx}.onnx`), onBytes), fetchBytes(URL_(`onnx/decoder_model${sfx}.onnx`), onBytes),
    fetchBytes(URL_('tokenizer.json'), onBytes).then((b) => JSON.parse(new TextDecoder().decode(b)))]);
  t.downloaded = performance.now();
  const a = sup.adapter;
  const SG = sup.sg, gkMany = SG ? 'sgf' : 'red', gkOne = SG ? 'sgv' : 'red', lgMany = SG ? '4x4' : 'v0';   // E1042
  // the device is ours from here: destroyed if the build fails, else returned as .device (and destroy())
  return ownDevice(a, { requiredFeatures: [...(a.features.has('shader-f16') ? ['shader-f16'] : []), ...(SG ? ['subgroups'] : [])], requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize, maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize } }, async (dev) => {
    const WE = weightMap(eb), WD = weightMap(db);
    for (const W of [WE, WD]) { const g0 = W.get, cache = new Map();
      W.get = (n) => { const t = g0(n); if (!(t instanceof Uint16Array)) return t; if (!cache.has(n)) cache.set(n, Float32Array.from(new Float16Array(t.buffer, t.byteOffset, t.length))); return cache.get(n); }; }
    const gm = WE.nodes.find((n) => n.op === 'Mul' && n.in[0].startsWith('/groupnorm/')), ga = WE.nodes.find((n) => n.op === 'Add' && n.in[0] === gm.out[0]);
    WE.gnMul = WE.get(gm.in[1]); WE.gnAdd = WE.get(ga.in[1]);
    WE.encNorm = WE.inits.map((i) => i.name).find((n) => !n.startsWith('/') && /norm/.test(n) && !/^layers\./.test(n));
    const maxS = MAX_SECONDS * SR, ML = maxNew(maxS) + 2;
    const E = createEncoder(dev, WE, { dims: TINY_DIMS, att: 'gemm', convK: 'jc', TY: encTY, maxSamples: maxS, maxRows: many ? ENC_ROWS : 0, maxClips: many ? M : 1 });
    let DC = many ? createDecoder(dev, WD, { dims: DD, M, ML, TY: manyTY, gemmK: gkMany, LG: lgMany, CT: manyCT, RC: M * SLOT_ROWS }) : null, Em = many ? E : null;
    const D1 = one ? createDecoder(dev, WD, { dims: DD, M: 1, ML, TY: decTY, gemmK: gkOne, CT, RC: 1536, ...(CT === 'dense' ? {} : { TM: frames(maxS).T }) }) : null;
    const detok = makeDetok(tj);
    const rbC = dev.createBuffer({ size: (ML + 1) * M * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const rb1 = dev.createBuffer({ size: (ML + 1) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encOne = dev.createBuffer({ size: frames(maxS).T * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    t.built = performance.now();
    let busy = Promise.resolve();
    const serial = (f) => { const p = busy.then(f, f); busy = p.catch(() => {}); return p; };
    const check = (pcm) => { if (!(pcm instanceof Float32Array)) throw new Error('pcm must be a Float32Array (16 kHz mono)');
      if (pcm.length > maxS) throw new Error(`clip of ${(pcm.length / SR).toFixed(1)} s exceeds ${MAX_SECONDS} s; split it first`);
      if (frames(pcm.length).T < 1) throw new Error('clip too short'); };
    const finish = (seq) => detok.decode(seq).trim();

    async function oneIds(pcm, budget) {
      const work = gpuWork(dev);
      const enc = dev.createCommandEncoder(); const f = E.encode(enc, pcm); enc.copyBufferToBuffer(E.outB, 0, encOne, 0, f.T * H * 4);
      work.submit(() => [enc.finish()]);
      const lim = budget ?? maxNew(pcm.length), first = Math.max(4, Math.floor(pcm.length / SR * 3)); let steps = 0, e0 = dev.createCommandEncoder();
      D1.setup(e0, [{ buf: encOne, off: 0, T: f.T }]);
      for (;;) {
        const n = Math.min(steps === 0 ? first : 4, lim - steps); D1.step(e0, n); steps += n;
        e0.copyBufferToBuffer(D1.idsB, 0, rb1, 0, (steps + 1) * 4); work.submit(() => [e0.finish()]);
        await work.read(rb1, 0, (steps + 1) * 4); const ids = new Uint32Array(rb1.getMappedRange(0, (steps + 1) * 4)).slice(); rb1.unmap();
        const seq = [1]; for (let s = 1; s <= steps; s++) { const tk = ids[s]; seq.push(tk); if (tk === 2 || seq.length - 1 >= lim) return seq; }
        if (steps >= lim) return seq;
        e0 = dev.createCommandEncoder();
      }
    }
    async function manyIds(pcms, budgets) {
      const E = Em, T = pcms.map((p) => frames(p.length).T), order = [...pcms.keys()].sort((x, y) => pcms[y].length - pcms[x].length);
      const queue = [...order], slots = Array(M).fill(null), out = new Array(pcms.length);
      const work = gpuWork(dev);
      for (;;) {
        const free = slots.map((s, k) => s ? -1 : k).filter((k) => k >= 0), take = []; let rows = 0;
        while (take.length < free.length && queue.length && rows + T[queue[0]] <= ENC_ROWS) { rows += T[queue[0]]; take.push(queue.shift()); }
        let enc;
        if (take.length) { let row = 0; const Ts = [];
          for (const i of take) { const e = dev.createCommandEncoder(); const f = E.stem(e, pcms[i], row); work.submit(() => [e.finish()]); Ts.push(f.T); row += f.T; }
          enc = dev.createCommandEncoder(); E.layers(enc, Ts); let off = 0;
          take.forEach((i, k) => { const s = free[k]; DC.fillSlot(enc, s, { buf: E.outB, off: off * H * 4, T: Ts[k] }); off += Ts[k]; slots[s] = { i, lim: budgets ? budgets[i] : maxNew(pcms[i].length), n: 0 }; });
        } else enc = dev.createCommandEncoder();
        for (const k of free.slice(take.length)) DC.idle(k);
        if (slots.every((s) => !s)) break;
        DC.step(enc, 4); slots.forEach((s) => { if (s) s.n += 4; });
        enc.copyBufferToBuffer(DC.idsB, 0, rbC, 0, (ML + 1) * M * 4); work.submit(() => [enc.finish()]);
        await work.read(rbC); const ids = new Uint32Array(rbC.getMappedRange()).slice(); rbC.unmap();
        slots.forEach((s, k) => { if (!s) return; const seq = [1]; let done = false;
          for (let p = 1; p <= s.n; p++) { const tk = ids[p * M + k]; seq.push(tk); if (tk === 2 || seq.length - 1 >= s.lim) { done = true; break; } }
          if (done) { out[s.i] = seq; slots[k] = null; } });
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
    function ensureMany() {
      return manyP ??= serial(async () => {
        if (DC) return;
        const need = M * SLOT_ROWS * ckvBytesPerRow(manyCT);
        if (dev.limits.maxStorageBufferBindingSize < need || dev.limits.maxBufferSize < need) throw new Error(`many-clip decoder needs ${(need / 2 ** 20).toFixed(0)} MB storage buffers`);
        const t1 = performance.now();
        const Em2 = createEncoder(dev, WE, { dims: TINY_DIMS, att: 'gemm', convK: 'jc', TY: encTY, maxSamples: maxS, maxRows: ENC_ROWS, maxClips: M });   // run 163: was 'f16' hard-coded
        const DC2 = createDecoder(dev, WD, { dims: DD, M, ML, TY: manyTY, gemmK: gkMany, LG: lgMany, CT: manyCT, RC: M * SLOT_ROWS });
        Em = Em2; DC = DC2; await manyIds([new Float32Array(SR)]);
        t.manyBuiltMs = performance.now() - t1;
      });
    }
    const z = new Float32Array(SR); if (D1) await oneIds(z); if (DC) await manyIds([z]);
    t.ready = performance.now(); onProgress({ stage: 'ready', bytes });
    return api;
  });
}

export async function decodeAudio(buf) { const ac = new OfflineAudioContext(1, SR, SR); const ab = await ac.decodeAudioData(buf); return ab.getChannelData(0).slice(); }

// tinyfused Whisper family on WebGPU — TEMPLATED dev entry (E478): any onnx-community Whisper export with 80 mel bins
// and D ≤ 1024 (tiny / base / small / medium and their .en variants). fp32 files from `main` (dev; pinned f16 files per
// member come later, as f16w_multi.js did for tiny).
// SPDX-License-Identifier: MIT
// Path = whisper_multi.js's (GPU log-mel → encoder H16 → cross K / V → GPU greedy decoder) through enc_gpu_t.js /
// dec_gpu_t.js. Prefix from generation_config: multilingual [sot, lang, task, notimestamps]; English-only (.en, no
// lang_to_id) [sot, notimestamps] (= tiny.en's 2-token prefix).
//   const asr = await createWhisperT({ model: 'onnx-community/whisper-base', window, melFilters });
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' });
import { gpuWork } from './webgpu_core/gpu_work.mjs';
import { createMel } from './mel.js';
import { createEncoderT, loadEncoderWeightsT } from './enc_gpu_t.js';
import { createDecoderT, loadDecoderWeightsT } from './dec_gpu_t.js';
import { makeDetokenizer } from './whisper_webgpu.js';
import * as F16W from './f16_weights.js';
import { PINS, loadF16T } from './f16w_t.js';

const MAXT = 448;
const LANG = { english: 'en', german: 'de', spanish: 'es', french: 'fr', italian: 'it', portuguese: 'pt', dutch: 'nl', polish: 'pl', russian: 'ru', japanese: 'ja', chinese: 'zh', korean: 'ko' };

export async function createWhisperT(opts = {}) {
  const get = opts.fetchBuf || (async (u) => (await fetch(u)).arrayBuffer());
  const t0 = performance.now();
  let device = opts.device;
  if (!device) {
    const adapter = await F16W.requireWebGPU();
    device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  }
  const model = opts.model; if (!model) throw new Error('createWhisperT: opts.model is required');
  // E494: opts.weights 'f16' = the pinned published fp16 files (f16w_t.js; fallback to fp32 on any guard failure)
  const useF16 = opts.weights === 'f16' && PINS[model];
  const rev = opts.rev || (PINS[model] ? PINS[model].rev : 'main');   // pinned members read the pinned revision for fp32 too
  const R = `https://huggingface.co/${model}/resolve/${rev}/`;
  const [gcfg, tokJson] = await Promise.all([
    get(R + 'generation_config.json').then((b) => JSON.parse(new TextDecoder().decode(b))),
    get(R + 'tokenizer.json').then((b) => JSON.parse(new TextDecoder().decode(b)))]);
  let encW, decW, weightsInfo;
  if (useF16) {
    try { ({ encW, decW, weightsInfo } = await loadF16T(model, get, { loadEnc: loadEncoderWeightsT, loadDec: loadDecoderWeightsT })); }
    catch (e) { weightsInfo = { fallback: 'f16 weights unusable (' + (e && e.message || e) + '); loaded the fp32 files' }; console.warn(weightsInfo.fallback); }
  }
  if (!encW) { const [eb, db] = await Promise.all([get(R + 'onnx/encoder_model.onnx'), get(R + 'onnx/decoder_model.onnx')]);
    encW = loadEncoderWeightsT(eb); decW = loadDecoderWeightsT(db); weightsInfo = { ...(weightsInfo || {}), weights: 'fp32', rev, bytes: eb.byteLength + db.byteLength }; }
  if (encW.D !== decW.D) throw new Error(`encoder D ${encW.D} ≠ decoder D ${decW.D}`);
  weightsInfo.dims = { D: encW.D, F: encW.F, encNL: encW.NL, decNL: decW.NL };
  const multi = !!gcfg.lang_to_id;
  if (gcfg.no_timestamps_token_id === undefined || (multi && !gcfg.task_to_id)) throw new Error('generation_config lacks no_timestamps_token_id / task_to_id');
  const V = decW.E.length / decW.D;
  const gen = { eos: gcfg.eos_token_id, suppress: gcfg.suppress_tokens, beginSuppress: gcfg.begin_suppress_tokens };
  const prefixFor = (language = 'english', task = 'transcribe') => {
    if (!multi) return [gcfg.decoder_start_token_id, gcfg.no_timestamps_token_id];
    const code = LANG[language] || language; const lid = gcfg.lang_to_id[`<|${code}|>`];
    if (lid === undefined) throw new Error('unknown language ' + language);
    const tid = gcfg.task_to_id[task]; if (tid === undefined) throw new Error('unknown task ' + task);
    return [gcfg.decoder_start_token_id, lid, tid, gcfg.no_timestamps_token_id];
  };
  const firstFree = multi ? 4 : 2;
  const mel = createMel(device, { window: opts.window, melFilters: opts.melFilters });
  const E = createEncoderT(device, encW, { arm: opts.encArm || 'H16' });
  const dec = createDecoderT(device, decW, { NC: 16, gen, fuseLN: true, fusePick: true, screen8: opts.screen8 !== false /* E484 KEPT (bitwise picks) */, fuseCC: !!opts.fuseCC, V, firstFree });
  const detok = makeDetokenizer(tokJson);
  const rb = (bytes) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const rbSt = rb(16), rbIds = rb(MAXT * 4);
  const readSt = async (work) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.st, 0, rbSt, 0, 16); work.submit(() => [enc.finish()]);
    await work.read(rbSt); const s = new Uint32Array(rbSt.getMappedRange().slice(0)); rbSt.unmap(); return s; };
  const readIds = async (work, n) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.ids, 0, rbIds, 0, MAXT * 4); work.submit(() => [enc.finish()]);
    await work.read(rbIds); const s = Array.from(new Uint32Array(rbIds.getMappedRange()).slice(0, n)); rbIds.unmap(); return s; };
  const rbS2 = [rb(16), rb(16)];
  const copySt = (work, i) => { const e = device.createCommandEncoder(); e.copyBufferToBuffer(dec.A.st, 0, rbS2[i], 0, 16); work.submit(() => [e.finish()]); return i; };
  const mapSt = async (work, i) => { await work.read(rbS2[i]); const s = new Uint32Array(rbS2[i].getMappedRange().slice(0)); rbS2[i].unmap(); return s; };
  async function run(pcm, o = {}) {
    const work = gpuWork(device);
    const prefix = prefixFor(o.language, o.task);
    dec.reset(prefix, prefix.length);
    const enc = device.createCommandEncoder(); const { out } = mel.encode(pcm, enc); dec.crossKV(enc, E.encode(out, enc));
    // E487 (L2) schedule: first round k0 steps, then k; spec = submit the next round before waiting on the state
    // (finished steps are gated no-ops, so outputs are identical; only GPU idle time / wasted steps change).
    const { k0 = 8, k = 8, spec = true } = o.sched || {};   // E487: spec KEPT (EN −4.6 %, DE −8.3 %, outputs identical)
    work.submit(() => [enc.finish(), ...dec.stepCBs(k0, 4)]);
    if (spec) {   // depth-2: the state copy of round r is awaited while round r + 1 already runs
      const q = [copySt(work, 0)]; let slot = 1, rounds = 1;
      work.submit(() => dec.stepCBs(k, 4)); q.push(copySt(work, slot)); slot ^= 1; rounds++;
      for (;;) {
        const s = await mapSt(work, q.shift());
        if (s[1]) break;
        if (rounds > (MAXT >> 3) + 3) throw new Error('decoder did not finish (state ' + Array.from(s) + ')');
        work.submit(() => dec.stepCBs(k, 4)); q.push(copySt(work, slot)); slot ^= 1; rounds++;
      }
      while (q.length) await mapSt(work, q.shift());
      const st2 = await readSt(work); const ids = await readIds(work, st2[0] + 1);
      return { text: detok(ids), ids, rounds };
    }
    let st = await readSt(work), rounds = 1;
    while (!st[1]) { if (rounds > (MAXT >> 3) + 2) throw new Error('decoder did not finish (state ' + Array.from(st) + ')'); work.submit(() => dec.stepCBs(k, 4)); st = await readSt(work); rounds++; }
    const ids = await readIds(work, st[0] + 1);
    return { text: detok(ids), ids, rounds };
  }
  // dev profiling (E480): the same work as run(), with a wait after the encoder submit → { encMs, decMs, tokens, rounds }
  async function profile(pcm, o = {}) {
    const work = gpuWork(device);
    const prefix = prefixFor(o.language, o.task); dec.reset(prefix, prefix.length);
    const t1 = performance.now();
    const enc = device.createCommandEncoder(); const { out } = mel.encode(pcm, enc); dec.crossKV(enc, E.encode(out, enc));
    work.submit(() => [enc.finish()]); await device.queue.onSubmittedWorkDone();
    const t2 = performance.now();
    work.submit(() => dec.stepCBs(8, 4)); let st = await readSt(work), rounds = 1;
    while (!st[1]) { work.submit(() => dec.stepCBs(8, 4)); st = await readSt(work); rounds++; }
    const ids = await readIds(work, st[0] + 1); const t3 = performance.now();
    return { encMs: t2 - t1, decMs: t3 - t2, tokens: st[2], rounds, text: detok(ids) };
  }
  // dev probe (E483): one decoder step per submit; after each step read the final-LN hidden state A.hn (the logits
  // input) and st → { hs: [Float32Array(D)], ids }. Same kernels as run(); only the submit granularity differs.
  const rbH = rb(dec.D * 4);
  async function trace(pcm, o = {}) {
    const work = gpuWork(device);
    const prefix = prefixFor(o.language, o.task); dec.reset(prefix, prefix.length);
    const enc = device.createCommandEncoder(); const { out } = mel.encode(pcm, enc); dec.crossKV(enc, E.encode(out, enc)); work.submit(() => [enc.finish()]);
    const hs = []; let st = [0, 0];
    for (let k = 0; k < MAXT && !st[1]; k++) {
      work.submit(() => dec.stepCBs(1, 1));
      const e2 = device.createCommandEncoder(); e2.copyBufferToBuffer(dec.A.hn, 0, rbH, 0, dec.D * 4); work.submit(() => [e2.finish()]);
      await work.read(rbH); const h = new Float32Array(rbH.getMappedRange().slice(0)); rbH.unmap();
      st = await readSt(work); hs.push(h);
    }
    const ids = await readIds(work, st[0] + 1);
    return { hs, ids, prefixLen: prefix.length };
  }
  let chain = Promise.resolve();
  function transcribe(pcm, o) { const p = chain.then(() => run(pcm, o)); chain = p.catch(() => {}); return p; }
  await transcribe(new Float32Array(16000));
  return { transcribe, profile, trace, _dev: { D: decW.D, gen, firstFree, dec, packMs: dec.packMs, enc: E, mel } /* fp32 E table no longer kept (−106 MB JS heap); l3probe.js E483 needed it */, detok, device, loadMs: performance.now() - t0, encArm: E.arm, weightsInfo, V, model, multi };
}

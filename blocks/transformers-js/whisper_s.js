// whisper_s.js — DEV copy of whisper_t.js (frozen in the whisper-base rc) whose only change is importing PINS /
// loadF16T from f16w_s.js (adds the whisper-small pin). E554, run 80. Everything below line 14 = whisper_t.js.
// tinyfused Whisper family on WebGPU — TEMPLATED dev entry (E478): any onnx-community Whisper export with 80 mel bins
// and D ≤ 1024 (tiny / base / small / medium and their .en variants).
// SPDX-License-Identifier: MIT
//   const asr = await createWhisperT({ model: 'onnx-community/whisper-small', window, melFilters, weights: 'f16' });
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' });
import { gpuWork } from './webgpu_core/gpu_work.mjs';
import { createMel } from './mel.js';
import { createEncoderT, loadEncoderWeightsT } from './enc_gpu_t.js';
import { createDecoderT, loadDecoderWeightsT } from './dec_gpu_t.js';
import { makeDetokenizer } from './whisper_webgpu.js';
import * as F16W from './f16_weights.js';
import { PINS, loadF16T } from './f16w_s.js';
import { ownDevice } from './tf_status.js';

const MAXT = 448;
const LANG = { english: 'en', german: 'de', spanish: 'es', french: 'fr', italian: 'it', portuguese: 'pt', dutch: 'nl', polish: 'pl', russian: 'ru', japanese: 'ja', chinese: 'zh', korean: 'ko' };

export async function createWhisperT(opts = {}) {
  const get = opts.fetchBuf || (async (u) => (await fetch(u)).arrayBuffer());
  const t0 = performance.now();
  if (!opts.device) {
    // the device we create is ours: destroyed if the download or build fails, else returned as .device
    const adapter = await F16W.requireWebGPU();
    return ownDevice(adapter, { requiredFeatures: ['shader-f16', ...(adapter.features.has('subgroups') ? ['subgroups'] : [])] /* E561: subgroups when present */, requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } }, (device) => createWhisperT({ ...opts, device }));
  }
  const device = opts.device;
  const model = opts.model; if (!model) throw new Error('createWhisperT: opts.model is required');
  const useF16 = opts.weights === 'f16' && PINS[model];
  const rev = opts.rev || (PINS[model] ? PINS[model].rev : 'main');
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
  // E566: with w8 + noF16, the six f16 decoder GEMV weights are never uploaded (16-byte placeholders; the int8 step
  // loop never binds them and the warm-up below already runs on int8). The f16 path (w8.off) is unavailable then.
  const Z = new Float32Array(4);
  const decUp = opts.w8 && opts.noF16 ? { ...decW, layers: decW.layers.map((L) => ({ ...L, qkv: Z, o: Z, cq: Z, co: Z, f1: Z, f2: Z })) } : decW;
  const dec = createDecoderT(device, decUp, { NC: 16, gen, fuseLN: true, fusePick: true, screen8: opts.screen8 !== false /* E484 KEPT (bitwise picks) */, fuseCC: !!opts.fuseCC, V, firstFree });
  let w8 = null;   // E556 (dev): int8 weight-only decoder GEMVs; default off = E554 behaviour
  if (opts.w8) { const { applyW8 } = await import('./dec_w8_s.js'); w8 = applyW8(device, dec, decW, { noF16: !!opts.noF16 }); w8.on(); weightsInfo.w8 = { bytes: w8.bytes, maxErr: w8.maxErr, quantMs: Math.round(w8.quantMs), noF16: !!opts.noF16 }; }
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
    const { k0 = 8, k = 8, spec = true } = o.sched || {};
    work.submit(() => [enc.finish(), ...dec.stepCBs(k0, 4)]);
    if (spec) {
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
  let chain = Promise.resolve();
  function transcribe(pcm, o) { const p = chain.then(() => run(pcm, o)); chain = p.catch(() => {}); return p; }
  await transcribe(new Float32Array(16000));
  return { transcribe, profile, _dev: { w8, D: decW.D, gen, firstFree, dec, packMs: dec.packMs, enc: E, mel }, detok, device, loadMs: performance.now() - t0, encArm: E.arm, weightsInfo, V, model, multi };
}

// tinyfused Whisper (family, member 1: whisper-tiny MULTILINGUAL) on WebGPU — E469 dev module.
// SPDX-License-Identifier: MIT
// = whisper_webgpu.js's path (GPU log-mel → encoder H16 → cross K / V → GPU greedy decoder) with the decoder from
// dec_gpu_cfg.js (V and the prefix length by config) and a per-call forced prefix
//   [decoder_start (<|startoftranscript|>), <|lang|>, <|transcribe|>, <|notimestamps|>]
// built from generation_config.json (lang_to_id, task_to_id, no_timestamps_token_id). Frozen tiny.en files untouched.
//   const asr = await createWhisperMulti({ window, melFilters });   // model default onnx-community/whisper-tiny
//   const { text } = await asr.transcribe(pcm16k, { language: 'german' });   // or 'de'; default 'english'
import { gpuWork } from './webgpu_core/gpu_work.mjs';
import { createMel } from './mel.js';
import { createEncoder } from './enc_gpu.js';
import { createDecoder } from './dec_gpu_cfg.js';
import { makeDetokenizer } from './whisper_webgpu.js';
import * as F16W from './f16_weights.js';
import { loadWhisperMultiWeights } from './f16w_multi.js';
import { ownDevice } from './tf_status.js';

const MAXT = 448;
const LANG = { english: 'en', german: 'de', spanish: 'es', french: 'fr', italian: 'it', portuguese: 'pt', dutch: 'nl', polish: 'pl', russian: 'ru', japanese: 'ja', chinese: 'zh', korean: 'ko' };

export async function createWhisperMulti(opts = {}) {
  const get = opts.fetchBuf || (async (u) => (await fetch(u)).arrayBuffer());
  const t0 = performance.now();
  if (!opts.device) {
    // the device we create is ours: destroyed if the download or build fails, else returned as .device
    const adapter = await F16W.requireWebGPU();
    return ownDevice(adapter, { requiredFeatures: ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } }, (device) => createWhisperMulti({ ...opts, device }));
  }
  const device = opts.device;
  // E472: default = the pinned lossless f16 files (f16w_multi.js, ≈ 75.9 MB); opts.weights 'fp32' = the pinned fp32 files;
  // opts.model (another repo) = F16W's unpinned fp32 path from main (dev only)
  const model = opts.model || 'onnx-community/whisper-tiny';
  const { gcfg, tokJson, encW, decW, weightsInfo } = opts.model ? await F16W.loadWhisperWeights(get, { weights: 'fp32', model })
    : await loadWhisperMultiWeights(get, { weights: opts.weights });
  if (!gcfg.lang_to_id || !gcfg.task_to_id || gcfg.no_timestamps_token_id === undefined) throw new Error('generation_config lacks lang_to_id / task_to_id / no_timestamps_token_id (not a multilingual Whisper?)');
  const V = decW.E.length / 384;
  const gen = { eos: gcfg.eos_token_id, suppress: gcfg.suppress_tokens, beginSuppress: gcfg.begin_suppress_tokens };
  const prefixFor = (language = 'english', task = 'transcribe') => {
    const code = LANG[language] || language; const lid = gcfg.lang_to_id[`<|${code}|>`];
    if (lid === undefined) throw new Error('unknown language ' + language);
    const tid = gcfg.task_to_id[task]; if (tid === undefined) throw new Error('unknown task ' + task);
    return [gcfg.decoder_start_token_id, lid, tid, gcfg.no_timestamps_token_id];
  };
  const mel = createMel(device, { window: opts.window, melFilters: opts.melFilters });
  const E = createEncoder(device, encW, { arm: opts.encArm || 'H16' });
  const dec = createDecoder(device, decW, { NC: 16, gen, fuseLN: true, fusePick: true, V, firstFree: 4 });
  const detok = makeDetokenizer(tokJson);
  const rb = (bytes) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const rbSt = rb(16), rbIds = rb(MAXT * 4);
  const readSt = async (work) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.st, 0, rbSt, 0, 16); work.submit(() => [enc.finish()]);
    await work.read(rbSt); const s = new Uint32Array(rbSt.getMappedRange().slice(0)); rbSt.unmap(); return s; };
  const readIds = async (work, n) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.ids, 0, rbIds, 0, MAXT * 4); work.submit(() => [enc.finish()]);
    await work.read(rbIds); const s = Array.from(new Uint32Array(rbIds.getMappedRange()).slice(0, n)); rbIds.unmap(); return s; };
  async function run(pcm, o = {}) {
    const work = gpuWork(device);
    const prefix = prefixFor(o.language, o.task);
    dec.reset(prefix, prefix.length);
    const enc = device.createCommandEncoder(); const { out } = mel.encode(pcm, enc); dec.crossKV(enc, E.encode(out, enc));
    work.submit(() => [enc.finish(), ...dec.stepCBs(8, 4)]);
    let st = await readSt(work), rounds = 1;
    while (!st[1]) { if (rounds > (MAXT >> 3) + 2) throw new Error('decoder did not finish (state ' + Array.from(st) + ')'); work.submit(() => dec.stepCBs(8, 4)); st = await readSt(work); rounds++; }
    const ids = await readIds(work, st[0] + 1);
    return { text: detok(ids), ids, rounds };
  }
  let chain = Promise.resolve();
  function transcribe(pcm, o) { const p = chain.then(() => run(pcm, o)); chain = p.catch(() => {}); return p; }
  await transcribe(new Float32Array(16000));
  return { transcribe, detok, device, loadMs: performance.now() - t0, encArm: E.arm, weightsInfo, V, model };
}

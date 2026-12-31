// @tinyfused/transformers — automatic-speech-recognition part (dev; merged into the package's tf_transformers.js at
// packaging). pipeline('automatic-speech-recognition', id, opts) with the same call signature and output ({ text }) as
// transformers.js; accelerated by tinyfused's Whisper WebGPU kernels (tiny.en v0.3, tiny, base / base.en, small rcs)
// when the request is one they were gated on; everything else → the original pipeline, automatically.
// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { moonshineModels, moonshinePipeline } from './moonshine_route.js';
import { fallbackStatus, acceleratedStatus, loadGuards, announce, watchDeviceLost, setStatus, tfOptions, lazyOriginal, throwIfStrict, transformersDisableReason, pipelineLifetime, disposeAll, optionReasons } from './tf_status.js';
import { REV as tinyEnglishRevision } from './f16_weights.js';
import { REV as tinyRevision } from './f16w_multi.js';
import { PINS as basePins } from './f16w_t.js';
import { PINS as smallPins } from './f16w_s.js';
import { createWhisperTinyEn } from './whisper_tiny_en.js';
import { createWhisperTiny } from './whisper_tiny.js';
import { createWhisperBase } from './whisper_base.js';
import { createWhisperSmall } from './whisper_small.js';

// Keep language gates with the implementation shared by both repository aliases.
const whisper = {
  'whisper-tiny.en': { create: () => createWhisperTinyEn(), english: true },
  'whisper-tiny': { create: () => createWhisperTiny(), english: false, langs: ['english', 'spanish'] },
  'whisper-base': { create: () => createWhisperBase(), english: false },
  'whisper-base.en': { create: () => createWhisperBase({ english: true }), english: true },
  'whisper-small': { create: () => createWhisperSmall(), english: false, langs: ['english', 'german'] },
};

// The kernels read onnx-community artifacts, even for an unpinned Xenova alias.
// A revision belongs to its repository and cannot transfer to the alias.
const revisions = {
  'whisper-tiny.en': tinyEnglishRevision,
  'whisper-tiny': tinyRevision,
  'whisper-base': basePins['onnx-community/whisper-base'].rev,
  'whisper-base.en': basePins['onnx-community/whisper-base.en'].rev,
  'whisper-small': smallPins['onnx-community/whisper-small'].rev,
};

function whisperRoutes([name, spec]) {
  const repository = 'onnx-community/' + name;
  return [
    [repository, { ...spec, repository, rev: revisions[name] }],
    ['Xenova/' + name, { ...spec, repository }],
  ];
}

export const ASR_MODELS = {
  ...Object.fromEntries(Object.entries(whisper).flatMap(whisperRoutes)),
  ...moonshineModels,
};
/* gated languages (LibriSpeech EN, FLEURS DE / ES); names and codes as transformers.js accepts them */
const GATED = { english: 'english', en: 'english', german: 'german', de: 'german', spanish: 'spanish', es: 'spanish' };
function allWebGPU(device) {
  if (device === 'webgpu') return true;
  if (!device || typeof device !== 'object' || Array.isArray(device)) return false;
  // Transformers.js resolves by file name. An omitted session defaults to CPU or WASM.
  return ['encoder_model', 'decoder_model_merged'].every(
    name => Object.hasOwn(device, name) && device[name] === 'webgpu',
  );
}
const SR = 16000;
/* rc.2 (E738): the path is reported once per pipeline() call on the console (release contract), and on .tinyfused */

export async function asrPipeline(task, model, options = {}) {
  const { tinyfused, opts } = tfOptions(options);
  const M = ASR_MODELS[model];
  const reasons = optionReasons(model, { ...opts, device: allWebGPU(opts.device) ? 'webgpu' : opts.device }, tinyfused, {
    models: ASR_MODELS, dtypes: [undefined, 'auto', 'fp32', 'fp16'], dtypeObjects: true,
  });
  let asr = null;
  if (!reasons.length) reasons.push(...await loadGuards(T, opts)); // E1012: before any weight request
  if (Object.hasOwn(moonshineModels, model)) return moonshinePipeline(T, task, M, opts, tinyfused, reasons);
  if (!reasons.length) { try { asr = await M.create(); } catch (e) { reasons.push('tinyfused load failed: ' + String(e && e.message || e).slice(0, 200)); } }
  if (asr && M.rev && opts.revision === M.rev && asr.weightsInfo?.rev !== M.rev) {
    asr.device?.destroy?.();
    reasons.push('Whisper weight revision does not match the requested revision');
    asr = null;
  }
  if (!asr) { announce(task, model, false, reasons); const p = await T.pipeline(task, model, opts); setStatus(p, fallbackStatus(reasons)); return p; }
  const original = lazyOriginal(() => T.pipeline(task, model, opts));
  const getOriginal = original.get;
  const status = acceleratedStatus({ calls: { accelerated: 0, original: 0 }, fallbacks: [] });
  if (M.repository && asr.weightsInfo) {
    status.whisper = {
      repository: M.repository,
      revision: asr.weightsInfo.rev,
      weights: asr.weightsInfo.weights,
      encoder: asr.encArm,
    };
  }
  const fallback = async (why, input, callOpts) => { status.calls.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); return (await getOriginal())(input, callOpts); };
  watchDeviceLost(asr.device, status);
  async function one(input, callOpts) {
    const dis0 = transformersDisableReason();
    if (dis0) return fallback(dis0, input, callOpts);
    if (!status.accelerated) return fallback(status.reason, input, callOpts);
    const { language = null, task: t = null, return_timestamps = false, chunk_length_s = 0, stride_length_s, num_beams, top_k, do_sample, max_new_tokens, ...rest } = callOpts;
    const why = [];
    if (return_timestamps) why.push('return_timestamps');
    if (chunk_length_s) why.push('chunk_length_s');
    if (t !== null && t !== 'transcribe') why.push(`task ${t}`);
    if ((num_beams ?? 1) !== 1 || top_k !== undefined || do_sample || max_new_tokens !== undefined) why.push('generation options');
    if (Object.keys(rest).length) why.push('options ' + Object.keys(rest).join(', '));
    /* E571 run 1: on English-only models the original THROWS for any language / task option → hand those calls to it
       so the user gets the original's error, not our transcript */
    if (M.english && (language !== null || t !== null)) why.push('language / task on an English-only model (the original rejects it)');
    let lang = M.english ? 'english' : (language === null ? null : GATED[String(language).toLowerCase()]);
    /* per-model language list = the E571 drop-in parity verdicts (whisper-tiny German failed its WER bound there) */
    if (lang && M.langs && !M.langs.includes(lang)) { why.push(`language ${language} not gated for ${model} (E571)`); lang = null; }
    else if (!lang) why.push(language === null ? 'language unset (the original auto-detects; accelerated: given language)' : `language ${language} (accelerated: english, german, spanish)`);
    if (why.length) return fallback(why.join('; '), input, callOpts);
    let pcm;
    if (typeof input === 'string' || input instanceof URL) pcm = await T.read_audio(String(input), SR);
    else if (input instanceof Float32Array) pcm = input;
    else if (input instanceof Float64Array) pcm = Float32Array.from(input);
    else return fallback('input type', input, callOpts);
    // The device can be lost or disabled while an address is read.
    const dis1 = transformersDisableReason();
    if (dis1) return fallback(dis1, input, callOpts);
    if (!status.accelerated) return fallback(status.reason, input, callOpts);
    if (pcm.length > 30 * SR) return fallback(`audio ${(pcm.length / SR).toFixed(1)} s > 30 s (no chunking requested)`, input, callOpts);
    const callArg = M.english ? {} : { language: lang };
    try {
      const r = await asr.transcribe(pcm, callArg), text = typeof r === 'string' ? r : r.text;
      if (typeof text !== 'string') throw new TypeError('Expected transcript text');
      status.calls.accelerated++;
      return { text };
    } catch (e) { throwIfStrict(tinyfused, `${task} ${model}`, e); return fallback('accelerated path failed: ' + String(e && e.message || e).slice(0, 200), input, callOpts); }
  }
  async function transcribe(input, callOpts = {}) {
    if (Array.isArray(input)) {
      const out = []; for (const x of input) out.push(await one(x, callOpts)); return out;
    }
    return one(input, callOpts);
  }
  announce(task, model, true);
  const lifetime = pipelineLifetime(() => disposeAll([
    { dispose: () => asr.device?.destroy?.() }, original,
  ]));
  const pipe = (input, callOpts) => lifetime.run(() => transcribe(input, callOpts));
  return Object.assign(pipe, { task, model, tinyfused: status, dispose: lifetime.dispose });
}

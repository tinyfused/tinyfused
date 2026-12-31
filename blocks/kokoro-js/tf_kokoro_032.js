// @tinyfused/kokoro 0.3.0-dev — GPL-free drop-in for kokoro-js 1.2.1 (same exports, same API).
// SPDX-License-Identifier: MIT
// (tinyfused code). Written to kokoro-js 1.2.1's published types (types/*.d.ts); no
// kokoro-js code is copied or imported. The API design, the voice table and the voice URLs come from kokoro-js
// (Apache-2.0, hexgrad / Xenova) — credited in ATTRIBUTION. The text path is Kokoro's own G2P (Misaki, ported to JS,
// Apache-2.0) with cisco-ai/mini-bart-g2p (Apache-2.0) for unknown words — no eSpeak NG (GPL-3) anywhere in the
// import graph, accelerated path and fallback alike.
//
// Deliberate differences from kokoro-js 1.2.1 (README compatibility table):
//   1. phonemes come from Misaki (Kokoro's own G2P) instead of eSpeak NG, so ids / audio differ by design (gate E690);
//   2. stream(string) closes its splitter: it yields every sentence and ends (kokoro-js 1.2.1 never ends and withholds
//      the last sentence, E692);
//   3. generate(text) longer than one 510-phoneme chunk returns all chunks concatenated (kokoro-js truncates).
import { StyleTextToSpeech2Model, AutoTokenizer, Tensor, RawAudio, env as hfEnv } from '@huggingface/transformers';
import { TextSplitterStream } from './tf_splitter.js';
import { TextPath } from './tf_text_path.js';
import { acceleratedStatus, kokoroDisableReason, originalStatus, toOriginal, versionReason } from './kokoro_status.js';
import { readFile } from './tf_files.js';
import { deviceEnd, lostReason } from './gpu_work.mjs';
import { checkGraph, loadRuntime, openFront } from './kokoro_front.js';
import { createNetwork } from './kokoro_network.js';

export const ACCEL_MODEL = 'onnx-community/Kokoro-82M-v1.0-ONNX';
const HF = `https://huggingface.co/${ACCEL_MODEL}/resolve/main/`;
const VOICE_URL = (id) => `${HF}voices/${id}.bin`;
export const WATCHDOG_MS = (nIds) => 30000 + 50 * nIds;
// Tested transformers.js versions and the check: kokoro_status.js. Read once, at import.
export { TESTED_TRANSFORMERS } from './kokoro_status.js';
const VERSION_REASON = versionReason({ env: hfEnv });

// Voice table: kokoro-js 1.2.1 (Apache-2.0), same keys, order and fields. Traits are the original's emoji, as
// code points, so this file stays ASCII.
const V = (name, language, gender, targetQuality, overallGrade, traits) => Object.freeze({ name, language, gender, ...(traits ? { traits } : {}), targetQuality, overallGrade });
const HEART = '❤️', FIRE = '🔥', PHONES = '🎧', WOMAN = '🚺', MAN = '🚹';
export const VOICES = Object.freeze({
  af_heart: V('Heart', 'en-us', 'Female', 'A', 'A', HEART),
  af_alloy: V('Alloy', 'en-us', 'Female', 'B', 'C'),
  af_aoede: V('Aoede', 'en-us', 'Female', 'B', 'C+'),
  af_bella: V('Bella', 'en-us', 'Female', 'A', 'A-', FIRE),
  af_jessica: V('Jessica', 'en-us', 'Female', 'C', 'D'),
  af_kore: V('Kore', 'en-us', 'Female', 'B', 'C+'),
  af_nicole: V('Nicole', 'en-us', 'Female', 'B', 'B-', PHONES),
  af_nova: V('Nova', 'en-us', 'Female', 'B', 'C'),
  af_river: V('River', 'en-us', 'Female', 'C', 'D'),
  af_sarah: V('Sarah', 'en-us', 'Female', 'B', 'C+'),
  af_sky: V('Sky', 'en-us', 'Female', 'B', 'C-'),
  am_adam: V('Adam', 'en-us', 'Male', 'D', 'F+'),
  am_echo: V('Echo', 'en-us', 'Male', 'C', 'D'),
  am_eric: V('Eric', 'en-us', 'Male', 'C', 'D'),
  am_fenrir: V('Fenrir', 'en-us', 'Male', 'B', 'C+'),
  am_liam: V('Liam', 'en-us', 'Male', 'C', 'D'),
  am_michael: V('Michael', 'en-us', 'Male', 'B', 'C+'),
  am_onyx: V('Onyx', 'en-us', 'Male', 'C', 'D'),
  am_puck: V('Puck', 'en-us', 'Male', 'B', 'C+'),
  am_santa: V('Santa', 'en-us', 'Male', 'C', 'D-'),
  bf_emma: V('Emma', 'en-gb', 'Female', 'B', 'B-', WOMAN),
  bf_isabella: V('Isabella', 'en-gb', 'Female', 'B', 'C'),
  bm_george: V('George', 'en-gb', 'Male', 'B', 'C'),
  bm_lewis: V('Lewis', 'en-gb', 'Male', 'C', 'D+'),
  bf_alice: V('Alice', 'en-gb', 'Female', 'C', 'D', WOMAN),
  bf_lily: V('Lily', 'en-gb', 'Female', 'C', 'D', WOMAN),
  bm_daniel: V('Daniel', 'en-gb', 'Male', 'C', 'D', MAN),
  bm_fable: V('Fable', 'en-gb', 'Male', 'B', 'C', MAN),
});

// kokoro-js's `env` (wasmPaths proxy onto transformers.js's ONNX backend), same shape.
export const env = {
  set wasmPaths(p) { hfEnv.backends.onnx.wasm.wasmPaths = p; },
  get wasmPaths() { return hfEnv.backends.onnx.wasm.wasmPaths; },
};

// Voices, kept in memory and in kokoro-js's browser cache.
const VOICE_CACHE = new Map();
function loadVoice(id) {
  if (!VOICE_CACHE.has(id)) VOICE_CACHE.set(id, readFile(VOICE_URL(id), { cacheName: 'kokoro-voices' })
    .then((bytes) => new Float32Array(bytes), (e) => { VOICE_CACHE.delete(id); throw e; }));
  return VOICE_CACHE.get(id);
}
// The style row of a text of n ids, as kokoro-js 1.2.1 picks it.
async function styleOf(voice, n) {
  const at = 256 * Math.min(Math.max(n - 2, 0), 509);
  return (await loadVoice(voice)).slice(at, at + 256);
}

async function gpuDevice() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return { why: 'navigator.gpu is missing' };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { why: 'no GPU adapter' };
  const { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage } = adapter.limits;
  return { device: await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage: Math.min(10, maxStorageBuffersPerShaderStage) } }) };
}

/** Both parts of the accelerated path, from the model.onnx that the original loads. */
async function loadParts(device, progress_callback) {
  const ort = await loadRuntime(hfEnv.backends.onnx.wasm); // before the download: a page may lack the runtime
  const file = 'onnx/model.onnx';
  const model = await readFile(HF + file, {
    cacheName: hfEnv.useBrowserCache ? 'transformers-cache' : null,
    onProgress: (loaded, total) => progress_callback?.({ status: 'progress', name: ACCEL_MODEL, file, loaded, total, progress: total ? (100 * loaded) / total : 0 }),
  });
  // the runtime first: it fetches and compiles while createNetwork() keeps this thread busy
  const parts = await Promise.allSettled([checkGraph(model), openFront(ort, model), createNetwork({ device, model })]);
  const [, front, network] = parts.map((part) => part.value), failed = parts.find((part) => part.status === 'rejected');
  if (failed) {
    front?.release().catch(() => {});
    throw failed.reason;
  }
  return { network, front };
}

export class KokoroTTS {
  constructor(model, tokenizer) { this.model = model; this.tokenizer = tokenizer; }

  static async from_pretrained(model_id, options = {}) {
    const { dtype = 'fp32', device = null, progress_callback = null, tinyfused: tfIn } = options || {};
    const tinyfused = tfIn && typeof tfIn === 'object' ? tfIn : {};   // missing, null or not an object: no settings
    const text = new TextPath(tinyfused);
    const textReady = text.load('a').catch(() => {});   // US text path loads beside the model; errors surface on use
    const reasons = [];
    const disabled = kokoroDisableReason();
    if (disabled) reasons.push(disabled);
    if (tinyfused.accelerate === false) reasons.push('tinyfused.accelerate is false');
    if (VERSION_REASON) reasons.push(VERSION_REASON);
    if (model_id !== ACCEL_MODEL) reasons.push(`model ${model_id} is not ${ACCEL_MODEL}`);
    if (dtype !== 'fp32') reasons.push(`dtype ${dtype} (accelerated: fp32 only)`);
    if (device !== 'webgpu') reasons.push(`device ${device} (accelerated: 'webgpu' only)`);
    let g = null;
    if (!reasons.length) { try { g = await gpuDevice(); } catch (e) { g = { why: 'requestDevice failed: ' + (e && e.message || e) }; } if (!g.device) reasons.push(g.why); }
    const original = async (why) => {
      const [model, tokenizer] = await Promise.all([
        StyleTextToSpeech2Model.from_pretrained(model_id, { progress_callback, dtype, device }),
        AutoTokenizer.from_pretrained(model_id, { progress_callback })]);
      const o = new KokoroTTS(model, tokenizer);
      o._text = text; o.tinyfused = originalStatus(why, { text: text.status });
      await textReady;
      console.info('tinyfused kokoro: not accelerated (' + why.join('; ') + '); running transformers.js with the GPL-free text path');
      return o;
    };
    if (reasons.length) return original(reasons);
    // The device exists from here on: any failure (tokenizer, weights HTTP error, kernel setup) destroys it and loads
    // the original instead of rejecting.
    const loading = loadParts(g.device, progress_callback);
    let tokenizer, parts;
    try {
      [tokenizer, parts] = await Promise.all([AutoTokenizer.from_pretrained(model_id, { progress_callback }), loading]);
    } catch (e) {
      loading.then(({ front }) => front.release()).catch(() => {});
      try { g.device.destroy(); } catch (_) {}
      return original(['accelerated load failed: ' + String(e && e.message || e).slice(0, 200)]);
    }
    const tts = new KokoroTTS({ dispose: () => tts._tfDispose() }, tokenizer);
    tts._text = text;
    tts._tf = { device: g.device, ...parts, queue: Promise.resolve(), original: null, options: { dtype, device, progress_callback }, model_id, warned: false, speedOne: tinyfused.acceleratedSpeed !== true };   // E913b: speed ≠ 1 opt-in until gate v3's PyTorch anchor runs at s ≠ 1
    tts.tinyfused = acceleratedStatus({ calls: { accelerated: 0, original: 0 }, fallbacks: [], text: text.status });
    tts._tfEnds();
    await textReady;
    console.info('tinyfused kokoro: accelerated (front part in ONNX Runtime Web, network on tinyfused WebGPU kernels)');
    return tts;
  }

  get voices() { return VOICES; }
  list_voices() { console.table(VOICES); }
  _validate_voice(voice) {
    if (!Object.hasOwn(VOICES, voice)) {
      console.error(`Voice "${voice}" not found. Available voices:`); console.table(VOICES);
      throw new Error(`Voice "${voice}" not found. Should be one of: ${Object.keys(VOICES).join(', ')}.`);
    }
    return voice.at(0);
  }

  /* A lost device, ours or that of the front part, or refused GPU work ends the accelerated path. */
  _tfEnds() {
    const { device, front } = this._tf;
    Promise.race([deviceEnd(device), front.lost]).then((info) => this._tfKill(lostReason(info)));
  }

  _tfKill(why) {
    if (!this.tinyfused || this.tinyfused.path !== 'tinyfused') return;
    toOriginal(this.tinyfused, String(why).slice(0, 300));
    console.warn('tinyfused kokoro: accelerated path disabled, using transformers.js from now on: ' + this.tinyfused.reason);
    this._tfFree().catch(() => {});
  }

  /* Frees the session, both sets of weights and the network's device. */
  _tfFree() {
    try { this._tf.device.destroy(); } catch (_) {}
    return this._tf.front.release();
  }

  /* `tts.model.dispose()` of kokoro-js. */
  async _tfDispose() {
    if (this.tinyfused.path === 'tinyfused') {
      toOriginal(this.tinyfused, 'the model was disposed');
      await this._tfFree();
    }
    const original = await this._tf.original;
    this._tf.original = null;
    return original?.dispose();
  }

  _tfSynth(ids, voice, speed = 1) {
    const { front, network } = this._tf;
    const run = async () => {
      const style = await styleOf(voice, ids.length);
      return network.synthesize(await front.run(ids, style, speed), style);
    };
    const p = this._tf.queue.then(run); this._tf.queue = p.catch(() => {});
    let timer = null;
    const ms = WATCHDOG_MS(ids.length);
    const dog = new Promise((_, rej) => { timer = setTimeout(() => { this._tfKill(`watchdog: no result after ${ms} ms`); rej(new Error(`watchdog ${ms} ms`)); }, ms); });
    return Promise.race([p, dog]).finally(() => clearTimeout(timer));
  }

  // The fallback model (transformers.js), loaded once on first need; same weights and settings the user asked for.
  // A failed load is forgotten, so the next call that needs it retries (as transformers.js itself would).
  async _tfOriginal() {
    if (!this._tf.original) {
      this._tf.original = StyleTextToSpeech2Model.from_pretrained(this._tf.model_id, this._tf.options)
        .catch((e) => { this._tf.original = null; throw e; });
    }
    return this._tf.original;
  }

  // transformers.js path = kokoro-js 1.2.1's generate_from_ids semantics (style row = min(max(n − 2, 0), 509)).
  async _runModel(model, input_ids, voice, speed) {
    const style = await styleOf(voice, input_ids.dims.at(-1));
    const { waveform } = await model({ input_ids, style: new Tensor('float32', style, [1, 256]), speed: new Tensor('float32', [speed], [1]) });
    return new RawAudio(waveform.data, 24000);
  }

  async generate_from_ids(input_ids, { voice = 'af_heart', speed = 1 } = {}) {
    this._validate_voice(voice);
    if (!this._tf) return this._runModel(this.model, input_ids, voice, speed);
    const dis = kokoroDisableReason();
    const why = dis ?? (this.tinyfused.path !== 'tinyfused' ? 'accelerated path disabled: ' + this.tinyfused.reason
      : !(typeof speed === 'number' && Number.isFinite(speed) && speed > 0) ? `speed ${speed} (accelerated: finite > 0)`
      : (this._tf.speedOne && speed !== 1) ? `speed ${speed} (accelerated: 1 only unless tinyfused.acceleratedSpeed)` : null);
    if (!why) {
      try {
        const ids = Array.from(input_ids.data, Number);
        const { wave } = await this._tfSynth(ids, voice, speed);
        if (this.tinyfused.path !== 'tinyfused') throw new Error('path died during the call: ' + this.tinyfused.reason);
        if (!(wave instanceof Float32Array) || !wave.length) throw new TypeError('Expected a nonempty float32 waveform');
        const audio = new RawAudio(wave, 24000);
        this.tinyfused.calls.accelerated++;
        return audio;
      } catch (e) {
        if (!this._tf.warned) { console.warn('tinyfused kokoro: accelerated path failed, using transformers.js: ' + (e && e.message || e)); this._tf.warned = true; }
        if (this.tinyfused.fallbacks.length < 50) this.tinyfused.fallbacks.push(String(e && e.message || e).slice(0, 200));
      }
    }
    const model = await this._tfOriginal();
    this.tinyfused.calls.original++;
    if (why && this.tinyfused.fallbacks.length < 50) this.tinyfused.fallbacks.push(why);
    return this._runModel(model, input_ids, voice, speed);
  }

  // One RawAudio for the chunks of `text` (one chunk = one model call, as kokoro-js; more = concatenated).
  async _speak(chunks, voice, speed) {
    const parts = [];
    for (const c of chunks) {
      const ids = new Tensor('int64', BigInt64Array.from(c.ids, BigInt), [1, c.ids.length]);
      parts.push((await this.generate_from_ids(ids, { voice, speed })).audio);
    }
    if (parts.length === 1) return new RawAudio(parts[0], 24000);
    const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
    let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    return new RawAudio(out, 24000);
  }

  async generate(text, { voice = 'af_heart', speed = 1 } = {}) {
    const lang = this._validate_voice(voice);
    const chunks = await this._text.chunks(text, lang);
    if (!chunks.length) return this._speak([{ ids: [0, 0] }], voice, speed);   // empty text: kokoro-js runs [0, 0] too
    return this._speak(chunks, voice, speed);
  }

  async *stream(text, { voice = 'af_heart', speed = 1, split_pattern = null } = {}) {
    const lang = this._validate_voice(voice);
    let splitter;
    if (text instanceof TextSplitterStream) splitter = text;
    else if (typeof text === 'string') {
      splitter = new TextSplitterStream();
      const chunks = split_pattern ? text.split(split_pattern).map((s) => s.trim()).filter((s) => s.length > 0) : [text];
      splitter.push(...chunks);
      splitter.close();   // difference 2 (E692)
    } else throw new Error('Invalid input type. Expected string or TextSplitterStream.');
    for await (const sentence of splitter) {
      const chunks = await this._text.chunks(sentence, lang);
      if (!chunks.length) continue;
      const audio = await this._speak(chunks, voice, speed);
      yield { text: sentence, phonemes: chunks.map((c) => c.phonemes).join(' '), audio };
    }
  }
}
export { TextSplitterStream };

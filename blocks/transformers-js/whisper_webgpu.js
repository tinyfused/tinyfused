// tinyfused Whisper tiny.en on WebGPU — transcribe() module (dev v0).
// SPDX-License-Identifier: MIT
// Path (all gated, unchanged): GPU log-mel (mel.js, E102 / E102b) → encoder (enc_gpu.js, arm 'H16' or 'W16'; W16 =
// F32X bitwise, E111) → cross K / V (one fused GEMM per layer) → GPU greedy decoder (dec_gpu.js, E109 / E109b) with
// the first window CB + 8 steps in one submit, then rounds of 8 steps as 4-step CBs (step8 'C4'), one 16-byte state
// readback per round. Text = byte-level BPE decode of the ids (special tokens skipped) inside the call.
// Calls are queued (one in flight). Audio: Float32Array, 16 kHz mono; > 30 s is truncated to the first 30 s (Whisper's
// window; the long-form path = one call per consecutive 30 s window, done by the caller).
// Not yet self-contained: `window` (periodic Hann 400) and `melFilters` ([80][201] slaney) are taken from the caller
// (the dev pages pass tjs's WhisperFeatureExtractor tables, which E102 was gated on).
import { gpuWork } from './webgpu_core/gpu_work.mjs';
import { createMel } from './mel.js';
import { createEncoder } from './enc_gpu.js';
import { createDecoder } from './dec_gpu.js';
import * as F16W from './f16_weights.js';
import { ownDevice } from './tf_status.js';

const MAXT = 448;

// GPT-2 byte-level decode table (bytes_to_unicode inverse).
function byteDecoder() {
  const bs = []; for (let b = 33; b <= 126; b++) bs.push(b); for (let b = 161; b <= 172; b++) bs.push(b); for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice(); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const m = new Map(); bs.forEach((b, i) => m.set(String.fromCodePoint(cs[i]), b)); return m;
}

export function makeDetokenizer(tokJson) {
  const vocab = []; for (const [t, id] of Object.entries(tokJson.model.vocab)) vocab[id] = t;
  const special = new Set();
  for (const a of tokJson.added_tokens || []) { vocab[a.id] = a.content; if (a.special) special.add(a.id); }
  const bd = byteDecoder(), td = new TextDecoder('utf-8');
  return (ids) => {
    const bytes = [];
    for (const id of ids) { if (special.has(id)) continue; const t = vocab[id]; if (t === undefined) continue;
      for (const ch of t) { const b = bd.get(ch); if (b !== undefined) bytes.push(b); } }
    return td.decode(new Uint8Array(bytes));
  };
}

// opts: { device?, encArm = 'H16', model = 'onnx-community/whisper-tiny.en', window, melFilters, fetchBuf?, weights? ('f16' | 'fp32') }
export async function createWhisper(opts) {
  const get = opts.fetchBuf || (async (u) => (await fetch(u)).arrayBuffer());
  const t0 = performance.now();
  if (!opts.device) {   // r3: plain message before any download when WebGPU / shader-f16 is missing
    // the device we create is ours: destroyed if the download or build fails, else returned as .device
    const adapter = await F16W.requireWebGPU();
    return ownDevice(adapter, { requiredFeatures: ['shader-f16'], requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } }, (device) => createWhisper({ ...opts, device }));
  }
  const device = opts.device;
  // r3 (E212): one shared loader (f16_weights.js); opts.weights 'f16' = lossless fp16 files + patch, guarded, fp32 fallback
  const { gcfg, tokJson, encW, decW, weightsInfo } = await F16W.loadWhisperWeights(get, { weights: opts.weights, model: opts.model });
  const gen = { eos: gcfg.eos_token_id, suppress: gcfg.suppress_tokens, beginSuppress: gcfg.begin_suppress_tokens };
  const prefix = [gcfg.decoder_start_token_id, gcfg.forced_decoder_ids[0][1]];
  const mel = createMel(device, { window: opts.window, melFilters: opts.melFilters });
  const E = createEncoder(device, encW, { arm: opts.encArm || 'H16' });
  const dec = createDecoder(device, decW, { NC: 16, gen, fuseLN: true, fusePick: true });   // E128 fused LN, E129 argmax fold — both bitwise / ids identical
  const detok = makeDetokenizer(tokJson);
  // grow-only readback buffers (one for state, one for ids)
  const rb = (bytes) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const rbSt = rb(16), rbIds = rb(MAXT * 4);
  const readSt = async (work) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.st, 0, rbSt, 0, 16); work.submit(() => [enc.finish()]);
    await work.read(rbSt); const s = new Uint32Array(rbSt.getMappedRange().slice(0)); rbSt.unmap(); return s; };
  const readIds = async (work, n) => { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(dec.A.ids, 0, rbIds, 0, MAXT * 4); work.submit(() => [enc.finish()]);
    await work.read(rbIds); const s = Array.from(new Uint32Array(rbIds.getMappedRange()).slice(0, n)); rbIds.unmap(); return s; };

  async function run(pcm) {
    const work = gpuWork(device);
    dec.reset(prefix, 2);
    const enc = device.createCommandEncoder(); const { out } = mel.encode(pcm, enc); dec.crossKV(enc, E.encode(out, enc));
    work.submit(() => [enc.finish(), ...dec.stepCBs(8, 4)]);
    let st = await readSt(work), rounds = 1;
    // pick sets done on EOS or at the 448 cap; the round bound is a guard against a stuck state
    while (!st[1]) { if (rounds > (MAXT >> 3) + 2) throw new Error('decoder did not finish (state ' + Array.from(st) + ')'); work.submit(() => dec.stepCBs(8, 4)); st = await readSt(work); rounds++; }
    const ids = await readIds(work, st[0] + 1);
    return { text: detok(ids), ids, rounds };
  }
  let chain = Promise.resolve();
  function transcribe(pcm) { const p = chain.then(() => run(pcm)); chain = p.catch(() => {}); return p; }
  // warm-up: compile + first-use of every pipeline (one silent window)
  await transcribe(new Float32Array(16000));
  const loadMs = performance.now() - t0;
  return { transcribe, detok, device, loadMs, encArm: E.arm, weightsInfo };
}

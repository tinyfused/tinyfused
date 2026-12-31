// tf_vad.js — Silero VAD v5 for @tinyfused/transformers: a drop-in AutoModel for onnx-community/silero-vad with
// transformers.js 4.3.2's interface (the model card's usage; the repo has no config.json, so the caller passes one):
//   const model = await AutoModel.from_pretrained('onnx-community/silero-vad', { config: { model_type: 'custom' }, dtype: 'fp32' });
//   let state = new Tensor('float32', new Float32Array(2 * 128), [2, 1, 128]);
//   const sr = new Tensor('int64', [16000n], []);
//   const { output, stateN } = await model({ input: new Tensor('float32', chunk, [1, 512]), sr, state });
//   state = stateN;   // output: Tensor float32 [B, 1] (speech probability), stateN: Tensor float32 [2, B, 128]
// SPDX-License-Identifier: MIT
// (tinyfused code); transformers.js (Apache-2.0) is imported (peer dependency `@huggingface/transformers`).
//
// Accelerated: the pinned FP32 export on the default backend, CPU for
// native ORT or WASM for ORT Web. Large browser batches can use WebGPU.
// A quantized file or an explicit GPU device stays on the SDK.
// The caller owns the recurrent state and passes it back. Per call: input float32 [B, N] (1 ≤ B ≤ 64), state float32 [2, B, 128], sr int64 scalar 16000 or 8000, N a
// chunk the export runs as one LSTM step (16 kHz: 192–703 samples, the 512 the model card uses included; 8 kHz:
// 96–351) → { output, stateN } with the original's names and dims. Anything else → the original model, loaded lazily on
// the first call that needs it. `.tinyfused` says what ran and why; { tinyfused: { accelerate: false } } forces it.
import { batchEngine, platformReason } from './vad_batch.js';
import * as T from '@huggingface/transformers';
import { cpuDevice, cpuReason, fallbackStatus, acceleratedStatus, announce, versionReason, setStatus, tfOptions, lazyOriginal, pipelineLifetime, disposeAll, throwIfStrict, transformersDisableReason } from './tf_status.js';
import { loaderReasons, stockFile, stockBytes } from './stock_load.js';

export const VAD_MODELS = { 'onnx-community/silero-vad': {} };
const WHAT = 'AutoModel';

function configReasons(opts) {
  const reasons = [];
  if (opts.config?.model_type !== 'custom' || opts.config['transformers.js_config'] !== undefined) {
    reasons.push('config (accelerated: explicit custom model with default file selection)');
  }
  if (opts.local_files_only === true) reasons.push('local_files_only');
  if (opts.session_options !== undefined) reasons.push('session_options');
  if (![undefined, 'fp32', 'auto'].includes(opts.dtype)) {
    reasons.push(`dtype ${JSON.stringify(opts.dtype)} (accelerated: fp32, auto)`);
  }
  return reasons;
}

export function vadReasons(id, opts, tinyfused) {
  const version = versionReason(T);
  if (version) return [version];
  const disabled = transformersDisableReason();
  if (disabled) return [disabled];
  const reasons = configReasons(opts);
  if (tinyfused.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (!Object.hasOwn(VAD_MODELS, id)) reasons.push(`model ${id} (accelerated: ${Object.keys(VAD_MODELS).join(', ')})`);
  if (T.env?.allowRemoteModels === false) reasons.push('env.allowRemoteModels is false');
  // ORT Web has a cost per call that these small calls avoid. Native ORT in Node does not.
  const slower = cpuDevice(T) === 'cpu' && cpuReason(T, opts.device, tinyfused);
  if (slower) reasons.push(slower);
  return reasons.concat(loaderReasons(T, opts, { config: true }));
}

// A known graph layout alone cannot prove the exported recurrence still
// has the same wiring. Qualify new exports against both SDKs before use.
const SILERO_SHA256 = 'a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808';

async function verifyExport(bytes) {
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
  if (hex !== SILERO_SHA256) throw new Error('unverified Silero ONNX export');
}

function arithmeticFor(device) {
  const expected = cpuDevice(T);
  if (!expected) throw new Error('unknown or ambiguous ORT backend');
  if (device !== undefined && device !== expected) {
    throw new Error(`unqualified Silero device (expected ${expected})`);
  }
  return expected === 'wasm' ? 'split' : 'fused';
}

async function projectionCore(arithmetic) {
  const { createOrderedGemv } = await import('./webgpu_core/wasm/ordered_gemv.mjs');
  const core = await createOrderedGemv({ split: arithmetic === 'split' });
  if (core.path !== 'simd128') throw new Error('required WASM SIMD arithmetic unavailable');
  return core;
}

async function loadBatchGPU(model, status) {
  const { createSileroGPU } = await import('./vad_gpu.js');
  return createSileroGPU(model, reason => { status.webgpuUnavailable = reason; });
}

async function loadVad(id, opts) {
  const arithmetic = arithmeticFor(opts.device);
  const { file } = await stockFile(T, id, opts);
  if (file !== 'onnx/model.onnx') throw new Error(`the original would load ${file} (accelerated: onnx/model.onnx)`);
  const [{ bytes, cached }, { readModel }, { extractSilero, createSilero, sileroReason }] = await Promise.all([
    stockBytes(T, id, file), import('./onnx_graph.js'), import('./vad_core.js'),
  ]);
  await verifyExport(bytes);
  const model = extractSilero(readModel(bytes));
  const hidden = (model[16000] ?? model[8000]).lstm.H;
  if (model[8000] && model[8000].lstm.H !== hidden) throw new Error('the two rates have different state widths');
  const core = await projectionCore(arithmetic);
  const vad = createSilero(model, core);
  const webgpuUnavailable = platformReason(opts.device, T.env.backends.onnx.versions.web, globalThis.navigator);
  const status = vadStatus({ file, cached, vad, webgpuUnavailable, arithmetic: core.split ? 'split' : 'fused' });
  const batches = batchEngine(vad, webgpuUnavailable ? null : () => loadBatchGPU(model, status));
  return { model, hidden, batches, status, sileroReason };
}

export class AutoModel {
  static async from_pretrained(id, options = {}) {
    const { tinyfused, opts } = tfOptions(options);
    const reasons = vadReasons(id, opts, tinyfused);
    if (!reasons.length) {
      try {
        const engine = await loadVad(id, opts);
        const model = makeVad(id, opts, engine, tinyfused);
        announce(WHAT, id, true, [], model.tinyfused.backend);
        return model;
      } catch (e) {
        reasons.push('tinyfused load failed: ' + String(e?.message ?? e).slice(0, 200));
      }
    }
    announce(WHAT, id, false, reasons);
    const model = await T.AutoModel.from_pretrained(id, opts);
    setStatus(model, fallbackStatus(reasons));
    return model;
  }
}

function inputReason({ type, dims }) {
  if (type !== 'float32' || dims?.length !== 2) {
    return `input ${type} ${JSON.stringify(dims)} (accelerated: float32 [B, N])`;
  }
  if (!dims.every(Number.isSafeInteger)) return 'invalid input dimensions';
}

function stateReason({ type, dims }, batch, hidden) {
  if (type !== 'float32' || dims?.join() !== `2,${batch},${hidden}`) {
    return `state ${type} ${JSON.stringify(dims)} (accelerated: float32 [2, ${batch}, ${hidden}])`;
  }
}

function rateReason({ type, dims, data }) {
  const scalar = dims?.length === 0 || (dims?.length === 1 && dims[0] === 1);
  if (type !== 'int64' || !scalar || data?.length !== 1) {
    return `sr ${type} ${JSON.stringify(dims)} (accelerated: an int64 scalar)`;
  }
}

function parseCall({ input, state, sr }, engine) {
  const [B, N] = input.dims;
  const rate = Number(sr.data[0]);
  const reason = engine.sileroReason(engine.model, rate, B, N);
  if (reason) return { reason };
  const x = input.data, previous = state.data;
  if (x?.length !== B * N || previous?.length !== 2 * B * engine.hidden) {
    return { reason: 'input or state length differs from its dimensions' };
  }
  return { x, state: previous, sr: rate, B, N };
}

/** Return a reason before reading the samples, or the validated call. */
export function vadCall(inputs, engine) {
  if (!inputs || typeof inputs !== 'object') return { reason: 'inputs is not an object' };
  const missing = ['input', 'state', 'sr'].filter(key => !inputs[key]);
  if (missing.length) return { reason: `missing ${missing.join(', ')}` };
  const reason = inputReason(inputs.input)
    || stateReason(inputs.state, inputs.input.dims[0], engine.hidden)
    || rateReason(inputs.sr);
  return reason ? { reason } : parseCall(inputs, engine);
}

function checkedCall(inputs, engine) {
  try {
    return vadCall(inputs, engine);
  } catch {
    return { reason: 'cannot read input tensor data' };
  }
}

function vadStatus({ file, cached, vad, arithmetic, webgpuUnavailable }) {
  return acceleratedStatus({
    backend: `wasm ${vad.path}`, arithmetic,
    devices: { wasm: 0, webgpu: 0 }, webgpuUnavailable,
    weights: `${file} (fp32, read from the transformers.js cache${cached ? '' : ' after one fetch'})`,
    calls: { accelerated: 0, original: 0 },
    fallbacks: [],
  });
}

function makeVad(id, opts, engine, tinyfused) {
  const original = lazyOriginal(() => T.AutoModel.from_pretrained(id, opts));
  const { status } = engine;
  function note(why) {
    status.calls.original++;
    if (status.fallbacks.length < 50) status.fallbacks.push(why);
  }

  async function predict(inputs) {
    const dis = transformersDisableReason();
    const c = dis ? { reason: dis } : checkedCall(inputs, engine);
    if (c.reason) {
      note(c.reason);
    } else {
      try {
        const { output, stateN, backend, adapter } = await engine.batches.run(c);
        const result = {
          output: new T.Tensor('float32', output, [c.B, 1]),
          stateN: new T.Tensor('float32', stateN, [2, c.B, engine.hidden]),
        };
        status.backend = backend;
        status.adapter = adapter;
        status.devices[backend === 'webgpu' ? 'webgpu' : 'wasm']++;
        status.calls.accelerated++;
        return result;
      } catch (e) {
        throwIfStrict(tinyfused, `AutoModel ${id}`, e);
        note('accelerated path failed: ' + String(e?.message ?? e).slice(0, 200));
      } finally {
        if (engine.batches.unavailable) status.webgpuUnavailable = engine.batches.unavailable;
      }
    }
    return (await original.get())(inputs);
  }

  const lifetime = pipelineLifetime(async () => {
    const { batches } = engine;
    engine = null;
    await disposeAll([batches, original]);
  });
  const forward = inputs => lifetime.run(() => predict(inputs));
  return Object.assign(inputs => forward(inputs), {
    config: new T.PretrainedConfig(opts.config), forward, _call: forward,
    tinyfused: status, main_input_name: 'input', dispose: lifetime.dispose,
  });
}

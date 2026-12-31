// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { validImage } from './inputs.js';
import { sdkSource } from './source.js';
import { loaderReasons } from '../stock_load.js';
import {
  acceleratedStatus,
  announce,
  cpuDevice,
  cpuReason,
  fallbackStatus,
  pipelineLifetime,
  setStatus,
  short,
  throwIfStrict,
  transformersDisableReason,
} from '../tf_status.js';

const modelClass = 'Florence2ForConditionalGeneration';
const unsupportedDevice = 'unsupported Florence device';

function qualify(opts, settings, revision) {
  const disabled = transformersDisableReason();
  if (disabled) return [disabled];
  const reasons = loaderReasons(T, opts, { browserRevision: revision });
  const cpu = cpuDevice(T);
  if (!cpu || (opts.device ?? cpu) !== cpu) reasons.push(unsupportedDevice);
  if (opts.dtype !== 'fp32') {
    const other = opts.device == null && opts.dtype === undefined ? " (device 'webgpu' is accelerated as well)" : '';
    reasons.push('Florence SIMD requires explicit fp32' + other);
  }
  const allowed = ['dtype', 'device', 'revision', 'progress_callback', 'subfolder'];
  for (const key of Object.keys(opts)) if (!allowed.includes(key)) reasons.push(key);
  const slower = cpuReason(T, opts.device, settings);
  if (slower && !reasons.length) reasons.push(slower);
  return reasons;
}

export async function load(id, opts, settings, revision) {
  const reasons = qualify(opts, settings, revision);
  const source = reasons.length ? { options: opts } : sdkSource(T.env, id, opts);
  const model = await T.Florence2ForConditionalGeneration.from_pretrained(id, source.options);
  // transformers.js_config of the model can name a device when the caller does not. The SDK records its choice.
  if (!reasons.length && opts.device == null && model.sessions?.vision_encoder?.config?.device !== cpuDevice(T))
    reasons.push(unsupportedDevice);
  if (!reasons.length) {
    try {
      const { vision } = await import('./vision.js');
      const bytes = await source.graph('vision_encoder');
      attach(model, await vision(bytes), settings);
      announce(modelClass, id, true, [], 'WASM SIMD');
      return model;
    } catch (error) {
      reasons.push('Florence vision: ' + short(error));
    }
  }
  announce(modelClass, id, false, reasons);
  setStatus(model, fallbackStatus(reasons));
  return model;
}

function pixels(inputs) {
  if (!inputs || Object.getPrototypeOf(inputs) !== Object.prototype || Reflect.ownKeys(inputs).length !== 1)
    return null;
  const t = Object.getOwnPropertyDescriptor(inputs, 'pixel_values')?.value;
  return validImage(t) ? t.data : null;
}

function validFeatures(y) {
  return y instanceof Float32Array && y.length === 577 * 768 && y.every(Number.isFinite);
}

export function attach(model, run, settings) {
  const { sessions, encode_image, dispose } = model;
  const session = sessions.vision_encoder;
  const calls = { accelerated: 0, original: 0 },
    fallbacks = [];
  const lifetime = pipelineLifetime(() => {
    run = null;
    return dispose.call(model);
  });
  function original(self, args, reason) {
    calls.original++;
    if (!fallbacks.includes(reason)) fallbacks.push(reason);
    return encode_image.apply(self, args);
  }
  async function route(self, args) {
    const dis = transformersDisableReason();
    if (dis) return original(self, args, dis);
    const x =
      self === model &&
      model.sessions === sessions &&
      sessions.vision_encoder === session &&
      args.length === 1 &&
      pixels(args[0]);
    if (!x) return original(self, args, 'unsupported Florence image inputs');
    try {
      const y = await run(x);
      if (!validFeatures(y)) throw Error('invalid Florence image features');
      const tensor = new T.Tensor('float32', y, [1, 577, 768]);
      calls.accelerated++;
      return tensor;
    } catch (error) {
      throwIfStrict(settings, 'Florence vision', error);
      return original(self, args, 'Florence vision: ' + short(error));
    }
  }
  model.encode_image = async function (inputs) {
    return lifetime.run(() => route(this, arguments));
  };
  model.dispose = lifetime.dispose;
  setStatus(model, () =>
    Object.freeze(
      acceleratedStatus({
        backend: 'wasm',
        weights: 'fp32',
        calls: Object.freeze({ ...calls }),
        fallbacks: Object.freeze([...fallbacks]),
      }),
    ),
  );
}

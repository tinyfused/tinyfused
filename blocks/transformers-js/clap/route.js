// SPDX-License-Identifier: MIT
import {
  acceleratedStatus,
  disposeAll,
  pipelineLifetime,
  setStatus,
  short,
  throwIfStrict,
  transformersDisableReason,
} from '../tf_status.js';
import { encode, results } from './model.js';

function matrix(Tensor, x) {
  return (
    x instanceof Tensor &&
    x.type === 'int64' &&
    x.data instanceof BigInt64Array &&
    x.dims.length === 2 &&
    x.data.length === x.dims[0] * x.dims[1]
  );
}
function sample(Tensor, x) {
  return (
    x instanceof Tensor &&
    x.type === 'float32' &&
    x.data instanceof Float32Array &&
    x.dims.join(',') === '1,1,1001,64' &&
    x.data.length === 64064 &&
    x.data.every(Number.isFinite)
  );
}
function row(ids, mask) {
  const firstPad = mask.indexOf(0n);
  const end = firstPad < 0 ? ids.length : firstPad;
  if (end < 2 || ids[0] !== 0n || ids[end - 1] !== 2n) return null;
  for (let i = 0; i < ids.length; i++) {
    if (i >= end) {
      if (mask[i] !== 0n || ids[i] !== 1n) return null;
    } else if (mask[i] !== 1n || ids[i] < 0n || ids[i] >= 50265n || ids[i] === 1n) return null;
  }
  return Int32Array.from(ids.subarray(0, end), Number);
}
export function captions(Tensor, input) {
  if (
    !input ||
    Object.getPrototypeOf(input) !== Object.prototype ||
    Reflect.ownKeys(input).length !== 3
  )
    return null;
  for (const key of ['input_ids', 'attention_mask', 'input_features']) {
    const field = Object.getOwnPropertyDescriptor(input, key);
    if (!field || !Object.hasOwn(field, 'value')) return null;
  }
  const { input_ids: ids, attention_mask: mask, input_features: audio } = input;
  if (!matrix(Tensor, ids) || !matrix(Tensor, mask) || !sample(Tensor, audio)) return null;
  const [count, width] = ids.dims;
  if (
    !Number.isInteger(count) ||
    !Number.isInteger(width) ||
    count < 1 ||
    count > 8 ||
    width < 2 ||
    width > 77 ||
    count !== mask.dims[0] ||
    width !== mask.dims[1]
  )
    return null;
  const tokens = [];
  for (let offset = 0; offset < ids.data.length; offset += width) {
    const value = row(
      ids.data.subarray(offset, offset + width),
      mask.data.subarray(offset, offset + width),
    );
    if (!value) return null;
    tokens.push(value);
  }
  return tokens;
}

export function attach(Tensor, pipe, backend, weights, device, settings) {
  const { model } = pipe;
  const { forward, dispose, _forward, sessions } = model;
  const session = sessions.model;
  const calls = { accelerated: 0, original: 0 },
    fallbacks = [];
  const lifetime = pipelineLifetime(async () => {
    const resources = [backend, { dispose: () => dispose.call(model) }];
    backend = weights = null;
    await disposeAll(resources);
  });
  function original(self, args, reason) {
    calls.original++;
    if (!fallbacks.includes(reason)) fallbacks.push(reason);
    return forward.apply(self, args);
  }
  async function run(self, args) {
    const dis = transformersDisableReason();
    if (dis) return original(self, args, dis);
    if (
      self !== model ||
      model._forward !== _forward ||
      model.sessions !== sessions ||
      sessions.model !== session ||
      args.length !== 1
    )
      return original(self, args, 'changed CLAP forward');
    const ids = captions(Tensor, args[0]);
    if (!ids) return original(self, args, 'unsupported CLAP input');
    try {
      const data = args[0].input_features.data.slice();
      const embeddings = await backend.run((ops) => encode(ops, weights, data, ids));
      const output = results(
        Tensor,
        embeddings.audio,
        ids.map((_, i) => embeddings[i]),
        weights.scales,
      );
      calls.accelerated++;
      return output;
    } catch (error) {
      throwIfStrict(settings, 'CLAP', error);
      return original(self, args, 'CLAP execution: ' + short(error));
    }
  }
  model.forward = async function (model_inputs) {
    return lifetime.run(() => run(this, arguments));
  };
  model.dispose = lifetime.dispose;
  setStatus(pipe, acceleratedStatus({ calls, fallbacks, backend: device, weights: 'fp32' }));
}

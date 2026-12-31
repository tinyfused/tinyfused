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
import { classify } from './stack.js';

function vector(Tensor, x) {
  return (
    x instanceof Tensor &&
    x.type === 'int64' &&
    x.location === 'cpu' &&
    x.dims.length === 2 &&
    x.dims[0] === 1 &&
    x.data instanceof BigInt64Array &&
    x.data.length === x.dims[1]
  );
}
function fields(input) {
  if (!input || Object.getPrototypeOf(input) !== Object.prototype || Reflect.ownKeys(input).length !== 2)
    return false;
  return ['input_ids', 'attention_mask'].every((key) => {
    const field = Object.getOwnPropertyDescriptor(input, key);
    return field && Object.hasOwn(field, 'value');
  });
}
export function eligible(Tensor, input) {
  if (!fields(input)) return false;
  const { input_ids: ids, attention_mask: mask } = input;
  if (!vector(Tensor, ids) || !vector(Tensor, mask)) return false;
  const tokens = ids.data;
  return (
    tokens.length >= 2 &&
    tokens.length <= 160 &&
    tokens.length === mask.data.length &&
    tokens.at(-1) === 2n &&
    tokens.every((v) => v >= 0n && v < 50265n && v !== 1n) &&
    mask.data.every((v) => v === 1n)
  );
}

export function attach(Tensor, pipe, backend, weights, device, settings) {
  const { model } = pipe;
  const { forward, dispose, _forward, sessions } = model;
  const session = sessions.model;
  const calls = { accelerated: 0, original: 0 },
    fallbacks = [];
  const status = acceleratedStatus({ calls, fallbacks, backend: device, weights: 'fp32' });
  const lifetime = pipelineLifetime(async () => {
    const resources = [backend, { dispose: () => dispose.call(model) }];
    backend = null;
    weights = null;
    await disposeAll(resources);
  });
  function original(self, args, reason) {
    calls.original++;
    if (!fallbacks.includes(reason)) fallbacks.push(reason);
    return forward.apply(self, args);
  }
  async function routed(self, args) {
    const dis = transformersDisableReason();
    if (dis) return original(self, args, dis);
    if (
      self !== model ||
      model._forward !== _forward ||
      model.sessions !== sessions ||
      sessions.model !== session ||
      args.length !== 1 ||
      !eligible(Tensor, args[0])
    )
      return original(self, args, 'unsupported BART forward');
    try {
      const ids = args[0].input_ids.data.slice();
      const { logits } = await backend.run((ops) => classify(ops, weights, ids));
      const result = { logits: new Tensor('float32', logits, [1, 3]) };
      calls.accelerated++;
      return result;
    } catch (error) {
      throwIfStrict(settings, 'BART', error);
      return original(self, args, 'BART execution: ' + short(error));
    }
  }
  model.forward = async function (model_inputs) {
    return lifetime.run(() => routed(this, arguments));
  };
  model.dispose = lifetime.dispose;
  setStatus(pipe, status);
}

// SPDX-License-Identifier: MIT
import { decode, encode, heads } from './stack.js';
import {
  acceleratedStatus,
  pipelineLifetime,
  disposeAll,
  setStatus,
  throwIfStrict,
  transformersDisableReason,
  short,
} from '../tf_status.js';

function vector(Tensor, x) {
  if (!(x instanceof Tensor) || x.type !== 'int64' || x.location !== 'cpu') return false;
  const [rows, n] = x.dims;
  return (
    x.dims.length === 2 &&
    rows === 1 &&
    n >= 1 &&
    n <= 160 &&
    x.data instanceof BigInt64Array &&
    x.data.length === x.dims[1]
  );
}
const options = new Set(['input_ids', 'attention_mask', 'max_new_tokens', 'do_sample']);
function validOptions(opts) {
  if (!opts || Object.getPrototypeOf(opts) !== Object.prototype) return false;
  if (
    !Reflect.ownKeys(opts).every(
      (k) => options.has(k) && Object.hasOwn(Object.getOwnPropertyDescriptor(opts, k), 'value'),
    )
  )
    return false;
  const { max_new_tokens: n, do_sample = false } = opts;
  return do_sample === false && Number.isInteger(n) && n > 0 && n <= 256;
}
export function eligible(Tensor, opts) {
  if (!validOptions(opts)) return false;
  const { input_ids: ids, attention_mask: mask } = opts;
  return (
    vector(Tensor, ids) &&
    vector(Tensor, mask) &&
    ids.data.length === mask.data.length &&
    ids.data.every((v) => v >= 0n && v < 32128n) &&
    mask.data.every((v) => v === 1n)
  );
}

function results(Tensor, output, session) {
  const result = {};
  for (const name of session.outputNames) {
    const x = output[name];
    if (name === 'logits' || name === 'last_hidden_state') {
      result[name] = new Tensor(
        'float32',
        x,
        name === 'logits' ? [1, 1, 32128] : [1, x.length / 512, 512],
      );
    } else if (x) {
      result[name] = new Tensor('float32', heads(x), [1, 8, x.length / 512, 64]);
    } else {
      // Cached steps retain the original encoder KV. The merged ONNX branch
      // reports an empty batch for those twelve outputs.
      if (!name.includes('.encoder.')) throw Error('Missing ' + name);
      result[name] = new Tensor('float32', new Float32Array(0), [0, 8, 1, 64]);
    }
  }
  return result;
}

export function forwards(Tensor, model, backend, weights) {
  const enc = model.sessions.model,
    dec = model.sessions.decoder_model_merged;
  return {
    async _prepare_encoder_decoder_kwargs_for_generation({ model_inputs }) {
      const ids = model_inputs.input_ids.data;
      const outputs = await backend.run((ops) => encode(ops, weights.encoder, ids));
      model_inputs.encoder_outputs = results(Tensor, outputs, enc).last_hidden_state;
      return model_inputs;
    },
    async forward({ decoder_input_ids, encoder_outputs, past_key_values }) {
      const feeds = { ids: decoder_input_ids, hidden: encoder_outputs, cache: past_key_values };
      const outputs = await backend.run((ops) => decode(ops, weights.decoder, feeds));
      return results(Tensor, outputs, dec);
    },
  };
}

function unchanged(model, snapshot) {
  return snapshot.every(([key, value]) => model[key] === value);
}

// The inherited SDK loop sees private forwards only during a qualified request.
// The application's model, original sessions and ordinary forward stay usable.
export function attach(Tensor, pipe, backend, weights, device, settings) {
  const { model } = pipe;
  const { generate, dispose } = model;
  const snapshot = ['sessions', 'forward', '_forward', 'prepare_inputs_for_generation'].map((key) => [
    key,
    model[key],
  ]);
  const calls = { accelerated: 0, original: 0 },
    fallbacks = [];
  const status = acceleratedStatus({ calls, fallbacks, backend: device, weights: 'fp32' });

  let prepared = forwards(Tensor, model, backend, weights);
  const lifetime = pipelineLifetime(async () => {
    const resources = [backend, { dispose: () => dispose.call(model) }];
    prepared = null;
    backend = null;
    await disposeAll(resources);
  });
  function original(self, args, reason) {
    calls.original++;
    if (!fallbacks.includes(reason)) fallbacks.push(reason);
    return generate.apply(self, args);
  }
  async function routed(self, args) {
    const dis = transformersDisableReason();
    if (dis) return original(self, args, dis);
    if (self !== model || !unchanged(model, snapshot) || args.length !== 1 || !eligible(Tensor, args[0]))
      return original(self, args, 'unsupported generation');
    const view = Object.assign(Object.create(model), prepared);

    try {
      const out = await generate.call(view, args[0]);
      calls.accelerated++;
      return out;
    } catch (error) {
      throwIfStrict(settings, 'T5', error);
      return original(model, args, 'T5 execution: ' + short(error));
    }
  }
  model.generate = function (...args) {
    return lifetime.run(() => routed(this, args));
  };
  model.dispose = lifetime.dispose;
  setStatus(pipe, status);
  return pipe;
}

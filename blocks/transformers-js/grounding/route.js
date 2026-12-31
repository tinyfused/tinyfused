// SPDX-License-Identifier: MIT
import { acceleratedStatus, disposeAll, pipelineLifetime, setStatus, short, throwIfStrict, transformersDisableReason } from '../tf_status.js';

function singlePhrase(ids) {
  // BERT CLS, one nonempty phrase, full stop, SEP. Embedded terminators
  // would start a second phrase in the detector's attention mask.
  return ids[0] === 101n && ids.at(-2) === 1012n && ids.at(-1) === 102n &&
    ids.subarray(1, -2).every((v) =>
      v > 0n && v < 30522n && v !== 101n && v !== 102n && v !== 1012n && v !== 1029n);
}

function cpuTensor(Tensor, value, shape, dtype, Storage) {
  if (!(value instanceof Tensor) || value.type !== dtype || value.location !== 'cpu') return false;
  if (!Array.isArray(value.dims) || value.dims.join() !== shape.join()) return false;
  const length = shape.reduce((a, b) => a * b, 1);
  return value.data instanceof Storage && value.data.length === length;
}

function predictions(Tensor, result, tokens) {
  const logits = result?.logits, boxes = result?.pred_boxes;
  const valid = (value, columns) => cpuTensor(Tensor, value, [1, 900, columns], 'float32', Float32Array);
  if (!valid(logits, 256) || !valid(boxes, 4)) return false;
  if (!boxes.data.every(Number.isFinite)) return false;
  // The SDK masks unused vocabulary columns, including the last row.
  const data = logits.data;
  for (let i = 0; i < data.length; ++i) {
    if (i % 256 < tokens ? !Number.isFinite(data[i]) : data[i] !== -Infinity) return false;
  }
  return true;
}

function validMasks(text, mask, types) {
  if (!text(mask) || !mask.data.every((v) => v === 1n)) return false;
  return types === undefined || (text(types) && types.data.every((v) => v === 0n));
}

function validPrompt(Tensor, ids, mask, types) {
  if (!(ids instanceof Tensor)) return false;
  const n = ids.dims?.[1];
  if (!Number.isInteger(n) || n < 4 || n > 256) return false;
  const text = (value) => cpuTensor(Tensor, value, [1, n], 'int64', BigInt64Array);
  return text(ids) && singlePhrase(ids.data) && validMasks(text, mask, types);
}

const fields = new Set(['input_ids', 'attention_mask', 'token_type_ids', 'pixel_values']);
function eligible(Tensor, inputs) {
  if (!inputs || Object.getPrototypeOf(inputs) !== Object.prototype) return false;
  for (const key of Reflect.ownKeys(inputs)) {
    if (!fields.has(key) || Object.getOwnPropertyDescriptor(inputs, key).value === undefined) return false;
  }
  const pixels = cpuTensor(Tensor, inputs.pixel_values, [1, 3, 800, 800], 'float32', Float32Array);
  return pixels && validPrompt(Tensor, inputs.input_ids, inputs.attention_mask, inputs.token_type_ids);
}

async function infer(Tensor, forward, optimized, inputs) {
  const tokens = inputs.input_ids.dims[1];
  let failure, executions = 0;
  // SDK 4.3.2 queues the next inference on fulfillment only. Surface any
  // failure outside its queue so a later valid request can still run.
  const graph = {
    inputNames: optimized.inputNames,
    async run(feeds) {
      try {
        const value = await optimized.run(feeds);
        executions++;
        return value;
      } catch (error) {
        failure = { error };
        return {};
      }
    },
  };
  const result = await forward({ sessions: { model: graph } }, inputs);
  if (failure) throw failure.error;
  if (executions !== 1) throw Error('expected one optimized Grounding DINO inference');
  if (!predictions(Tensor, result, tokens)) throw Error('invalid Grounding DINO predictions');
  return result;
}

export function attach(Tensor, pipe, optimized, device, settings) {
  const { model } = pipe;
  const { forward, dispose, _forward, sessions } = model;
  const session = sessions.model;
  const calls = { accelerated: 0, original: 0 }, fallbacks = [];
  const lifetime = pipelineLifetime(() => disposeAll([
    { dispose: () => optimized.release() },
    { dispose: () => dispose.call(model) },
  ]));
  function original(self, args, reason) {
    calls.original++;
    if (!fallbacks.includes(reason)) fallbacks.push(reason);
    return forward.apply(self, args);
  }
  async function route(self, args) {
    const dis = transformersDisableReason();
    if (dis) return original(self, args, dis);
    if (self !== model || model._forward !== _forward || model.sessions !== sessions ||
        sessions.model !== session || args.length !== 1 || !eligible(Tensor, args[0]))
      return original(self, args, 'unsupported Grounding DINO forward');
    try {
      const result = await infer(Tensor, _forward, optimized, args[0]);
      calls.accelerated++;
      return result;
    } catch (error) {
      throwIfStrict(settings, 'Grounding DINO', error);
      return original(self, args, 'Grounding DINO graph: ' + short(error));
    }
  }
  model.forward = async function (model_inputs) {
    return lifetime.run(() => route(this, arguments));
  };
  model.dispose = lifetime.dispose;
  setStatus(pipe, () => Object.freeze(acceleratedStatus({
    calls: Object.freeze({ ...calls }), fallbacks: Object.freeze([...fallbacks]),
    backend: device, weights: 'fp32',
  })));
}

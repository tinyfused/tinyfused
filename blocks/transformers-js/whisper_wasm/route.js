// SPDX-License-Identifier: MIT
import { speechRoute } from '../seq2seq/speech.js';
import { encode, decode } from './stack.js';

const keys = new Set([
  'inputs',
  'language',
  'task',
  'return_timestamps',
  'num_frames',
  'do_sample',
  'max_new_tokens',
]);
export function eligible(Tensor, opts) {
  if (!opts || Object.getPrototypeOf(opts) !== Object.prototype) return false;
  if (
    !Reflect.ownKeys(opts).every(
      (k) => keys.has(k) && Object.hasOwn(Object.getOwnPropertyDescriptor(opts, k), 'value'),
    )
  )
    return false;
  const {
    inputs: x,
    language,
    task,
    return_timestamps = false,
    num_frames = 0,
    do_sample = false,
    max_new_tokens = 444,
  } = opts;
  return (
    (language === undefined || language === 'en' || language === 'english') &&
    (task === undefined || task === 'transcribe') &&
    return_timestamps === false &&
    do_sample === false &&
    Number.isInteger(num_frames) &&
    num_frames >= 0 &&
    num_frames <= 3000 &&
    Number.isInteger(max_new_tokens) &&
    max_new_tokens > 0 &&
    max_new_tokens <= 444 &&
    x instanceof Tensor &&
    x.type === 'float32' &&
    x.location === 'cpu' &&
    x.dims.length === 3 &&
    x.dims[0] === 1 &&
    x.dims[1] === 80 &&
    x.dims[2] === 3000 &&
    x.data instanceof Float32Array &&
    x.data.length === 240000
  );
}

export function forwards(Tensor, backend, weights, work) {
  return {
    async _prepare_encoder_decoder_kwargs_for_generation({ model_inputs, inputs_tensor }) {
      const hidden = encode(backend, weights.encoder, inputs_tensor.data);
      model_inputs.encoder_outputs = new Tensor('float32', hidden, [1, 1500, 512]);
      work.encoder++;
      return model_inputs;
    },
    async forward({ decoder_input_ids, encoder_outputs, past_key_values }) {
      const ids = decoder_input_ids.data;
      const { logits, present } = decode(
        backend,
        weights.decoder,
        ids,
        encoder_outputs.data,
        past_key_values,
      );
      const out = { logits: new Tensor('float32', logits, [1, ids.length, 51865]) };
      for (const [name, values] of Object.entries(present)) {
        const shape = values.length ? [1, 8, values.length / 512, 64] : [0, 8, 1, 64];
        out[name] = new Tensor('float32', values, shape);
      }
      work.decoder++;
      return out;
    },
  };
}

export const attach = speechRoute({ name: 'Whisper Base', counter: 'whisperWasm', eligible, forwards });

// SPDX-License-Identifier: MIT
import { speechRoute } from '../seq2seq/speech.js';
import { encode, decode } from './stack.js';

export function eligible(Tensor, opts) {
  if (!opts || Object.getPrototypeOf(opts) !== Object.prototype) return false;
  const keys = Reflect.ownKeys(opts);
  if (keys.length !== 2 || !keys.includes('input_values') || !keys.includes('max_new_tokens')) return false;
  const x = Object.getOwnPropertyDescriptor(opts, 'input_values').value;
  const budget = Object.getOwnPropertyDescriptor(opts, 'max_new_tokens').value;
  return (
    Number.isInteger(budget) &&
    budget >= 1 &&
    budget <= 180 &&
    x instanceof Tensor &&
    x.type === 'float32' &&
    x.location === 'cpu' &&
    x.dims.length === 2 &&
    x.dims[0] === 1 &&
    x.dims[1] >= 16000 &&
    x.dims[1] <= 480000 &&
    x.data instanceof Float32Array &&
    x.data.length === x.dims[1]
  );
}
function forwards(Tensor, backend, weights, work) {
  const { H, HD, NH, V } = backend.config;
  return {
    async _prepare_encoder_decoder_kwargs_for_generation({ model_inputs, inputs_tensor }) {
      const hidden = encode(backend, weights.encoder, inputs_tensor.data);
      model_inputs.encoder_outputs = new Tensor('float32', hidden, [1, hidden.length / H, H]);
      work.encoder++;
      return model_inputs;
    },
    async forward({ decoder_input_ids, encoder_outputs, past_key_values }) {
      if (decoder_input_ids.data.length !== 1) throw Error('Moonshine expects a single decoder token');
      const { logits, present } = decode(
        backend,
        weights.decoder,
        Number(decoder_input_ids.data[0]),
        encoder_outputs.data,
        past_key_values,
      );
      const out = { logits: new Tensor('float32', logits, [1, 1, V]) };
      for (const [name, values] of Object.entries(present)) {
        const dims = values.length ? [1, NH, values.length / H, HD] : [0, NH, 1, HD];
        out[name] = new Tensor('float32', values, dims);
      }
      work.decoder++;
      return out;
    },
  };
}
export const attach = speechRoute({ name: 'Moonshine', counter: 'moonshineWasm', eligible, forwards });

// SPDX-License-Identifier: MIT
import { heads } from '../seq2seq/heads.js';
import { speechRoute } from '../seq2seq/speech.js';
import { encode, decode } from './stack.js';

function row(Tensor, x) {
  return (
    x instanceof Tensor &&
    x.type === 'int64' &&
    x.location === 'cpu' &&
    x.data instanceof BigInt64Array &&
    x.dims.length === 2 &&
    x.dims[0] === 1 &&
    x.dims[1] === x.data.length &&
    x.data.length > 0 &&
    x.data.length <= 160
  );
}
const allowed = new Set([
  'input_ids',
  'attention_mask',
  'max_new_tokens',
  'num_beams',
  'do_sample',
]);
// Match the order of SDK 4.3.2 _prepare_generation_config, including
// model defaults stored in a nested decoder or generator config.
function samples(model) {
  const config = { ...model?.config };
  for (const key of ['decoder', 'generator', 'text_config']) Object.assign(config, config[key]);
  Object.assign(config, model?.generation_config ?? model?.configs?.generation_config);
  return config.do_sample ?? false;
}

export function eligible(Tensor, opts, model) {
  if (!opts || Object.getPrototypeOf(opts) !== Object.prototype) return false;
  for (const key of Reflect.ownKeys(opts)) {
    const property = Object.getOwnPropertyDescriptor(opts, key);
    if (!allowed.has(key) || !property.enumerable || !Object.hasOwn(property, 'value'))
      return false;
  }
  const {
    input_ids: ids,
    attention_mask: mask,
    max_new_tokens: n,
    num_beams,
    do_sample = samples(model),
  } = opts;
  return (
    num_beams === 1 &&
    do_sample === false &&
    Number.isInteger(n) &&
    n > 0 &&
    n <= 256 &&
    row(Tensor, ids) &&
    row(Tensor, mask) &&
    ids.data.length === mask.data.length &&
    ids.data.every((v) => v >= 0n && v < 58101n) &&
    mask.data.every((v) => v === 1n)
  );
}

function forwards(Tensor, backend, { encoder, decoder }, work) {
  return {
    async _prepare_encoder_decoder_kwargs_for_generation({ model_inputs }) {
      const ids = model_inputs.input_ids.data;
      const out = await backend.run((ops) => encode(ops, encoder, ids));
      model_inputs.encoder_outputs = new Tensor('float32', out.last_hidden_state, [
        1,
        ids.length,
        512,
      ]);
      work.encoder++;
      return model_inputs;
    },
    async forward({ decoder_input_ids, encoder_outputs, past_key_values }) {
      const ids = decoder_input_ids.data;
      if (ids.length !== 1 || ids[0] < 0n || ids[0] >= 58101n)
        throw Error('Unsupported decoder input');
      const out = await backend.run((ops) =>
        decode(ops, decoder, ids, encoder_outputs.data, past_key_values),
      );
      const result = { logits: new Tensor('float32', out.logits, [1, 1, 58101]) };
      for (const [name, data] of Object.entries(out)) {
        if (name.startsWith('present.'))
          result[name] = new Tensor('float32', heads(data), [1, 8, data.length / 512, 64]);
      }
      // SDK getPastKeyValues retains cross attention KV for empty encoder outputs.
      if (past_key_values) {
        for (const key of Object.keys(past_key_values)) {
          if (key.includes('.encoder.'))
            result[key.replace('past_key_values.', 'present.')] = new Tensor(
              'float32',
              new Float32Array(0),
              [0, 8, 1, 64],
            );
        }
      }
      work.decoder++;
      return result;
    },
  };
}

export const attach = speechRoute({ name: 'MarianMT', counter: 'marian', eligible, forwards });

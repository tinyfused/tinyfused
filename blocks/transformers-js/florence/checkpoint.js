// SPDX-License-Identifier: MIT
// Both the SDK and the WGSL files must match the same Florence revision.
import { loaderReasons } from '../stock_load.js';

const digests = {
  // SDK PretrainedConfig at e88a44ea, top-level keys sorted, derived state removed.
  'config.json': '78afa6d16a23e604d27056fcab5ac8b7077bb0433aca00b2a76514c4257d8332',
  'vision_encoder.onnx': 'd67258cdfdebfa21285dad9e7bd4bd99725236d0aaef9e474a1b24a6ec471351',
  'embed_tokens.onnx': '90cae3deb6406938c676a35b5246db02b478c9cc8cf93508361be80c05babf95',
  'encoder_model.onnx': 'cb0bccc232c64290397f5e1235eb3e1fa6ccf8c5afed9216480ee4eed80737fc',
  'decoder_model_merged.onnx': '5207affad8815294233b8679ee9ecb614906f819a1890d95a01b9ca68c392a79',
  'vision_encoder_fp16.onnx': 'a7abcd77199c5d0089cf985ede4dd8089acd84f30fb3fb1462d5930345c688b3',
  'embed_tokens_fp16.onnx': 'da2607930eea5e21e4a2bd5fd069de550f1acc30316a4e8f824551a95232ba39',
  'encoder_model_fp16.onnx': '0d1d929f282963e983b8ac5ac4957f19a8fa48233eab41166951b769e5cf2fd2',
  'decoder_model_fp16.onnx': 'ce583853b630f230eaa1ef201e35001cdda968c84749d67c18ce3707171cfa0c',
  'decoder_model.onnx': '16b40ea746ea09802a549be74c2eedc937c76025a1ea9baa040617ba0605306d',
};

export async function verified(file, bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('');
  if (hex !== digests[file]) throw Error(`Florence ${file} digest`);
  return bytes;
}

const profile = {
  _from_model_config: true,
  bos_token_id: 0,
  decoder_start_token_id: 2,
  early_stopping: true,
  eos_token_id: 2,
  forced_bos_token_id: 0,
  forced_eos_token_id: 2,
  no_repeat_ngram_size: 3,
  num_beams: 3,
  pad_token_id: 1,
  transformers_version: '4.38.2',
};

export async function sdkWeights(T, source, model, revision) {
  const reasons = loaderReasons(T, source.options, { browserRevision: revision });
  if (reasons.length) throw Error(reasons.join(', '));
  for (const name of ['vision_encoder', 'embed_tokens', 'encoder_model', 'decoder_model_merged']) {
    await verified(`${name}.onnx`, await source.graph(name));
  }
  const config = model.generation_config;
  if (
    !config ||
    Object.keys(config).length !== Object.keys(profile).length ||
    Object.keys(profile).some((key) => config[key] !== profile[key])
  ) {
    throw Error('unrecognized Florence generation config');
  }
  // The SDK merges decoder, generator and text_config defaults before the
  // generation file. Confirm their source even when all weights match.
  const { normalized_config, ...raw } = model.config;
  const ordered = Object.fromEntries(Object.keys(raw).sort().map((key) => [key, raw[key]]));
  await verified('config.json', new TextEncoder().encode(JSON.stringify(ordered)));
}

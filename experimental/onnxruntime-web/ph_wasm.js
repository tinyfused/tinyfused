// SPDX-License-Identifier: MIT
import { Tensor } from 'onnxruntime-web';
import { arena } from './arena.js';
import { fusedProducts } from './rf_encoder.js';
import { binary } from './ph_kernel.js';
import { readPrompt, readFrame } from './ph_inputs.js';
import { matrices } from './ph_linear.js';
import { generator } from './ph_model.js';
import { weights } from './ph_weights.js';

function outputs({ z, eos, cache }) {
  const values = [z, eos, ...cache];
  if (!values.every(x => x.every(Number.isFinite))) throw Error('Non-finite Phonon result');
  const result = {
    z: new Tensor('float32', z, [1, 1, 32]),
    eos: new Tensor('float32', eos, [1, 1]),
  };
  for (const [i, data] of cache.entries())
    result['out' + i] = new Tensor('float32', data, [1, 8, data.length / 512, 64]);
  return result;
}

export async function compile(bytes, session) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports;
  if (!fusedProducts(f)) return;
  const params = weights(bytes, matrices(f, arena(f.memory)));
  const prompt = session.inputNames[0] === 'voice';
  const predict = generator(params, prompt);
  // All weights are now copied or packed. Drop protobuf views of the ONNX file.
  params.release();
  return {
    backend: 'wasm',
    readInputs: prompt ? readPrompt : readFrame,
    run: data => outputs(predict(data)),
  };
}

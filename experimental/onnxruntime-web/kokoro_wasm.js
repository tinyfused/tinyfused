// SPDX-License-Identifier: MIT
import { usingTensors } from './speech_queue.js';
import { styleInputs, speechPlan } from './speech_sessions.js';
import * as ort from 'onnxruntime-web';
import { binary } from './kokoro_kernel.js';
import { prepare, noise, upsample, mix } from './kokoro_graph.js';
import { decode, reserve } from './kokoro_decoder.js';

// The model has 512 positions, and its voices have a style for up to 510 phonemes.
// The original graph applies the speed, so the decoder sees only the duration.
export const readInputs = (feeds) => styleInputs(feeds, [3, 512], [0.5, 2]);

function mixStage(session, f, layout, stage, src, up) {
  const input = src[noise[stage]];
  const buffer = decode(f, layout, stage, src, input, up);
  const tensor = new ort.Tensor('float32', buffer, input.dims);
  const run = () => session.run({ [mix[stage]]: tensor });
  return usingTensors([tensor], run, upsample[stage + 1] ?? 'waveform');
}

// The prefix has consumed the call by the time the true duration is known.
export async function predict(sessions, f, layout, feeds) {
  const src = await sessions.front.run(feeds);
  const owned = Object.values(src);
  async function run() {
    if (!reserve(f.memory, layout.base, noise.map((key) => src[key].dims)))
      throw new RangeError('Kokoro decoder workspace unavailable after ORT prefix');
    const outputs = await mixStage(sessions.up, f, layout, 0, src, src[upsample[0]]);
    owned.push(...Object.values(outputs));
    return mixStage(sessions.tail, f, layout, 1, src, outputs[upsample[1]]);
  }
  return usingTensors(owned, run, 'waveform');
}

export async function compile(bytes) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports;
  const { base, blocks, part } = prepare(bytes, f.memory);
  return speechPlan({
    stages: ['front', 'up', 'tail'],
    part,
    readInputs,
    predict: (sessions, feeds) => predict(sessions, f, { base, blocks }, feeds),
  });
}

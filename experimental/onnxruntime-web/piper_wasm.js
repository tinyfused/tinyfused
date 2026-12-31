// SPDX-License-Identifier: MIT
import { usingTensors } from './speech_queue.js';
import { cpuInput, speechPlan, threeInputs } from './speech_sessions.js';
import * as ort from 'onnxruntime-web';
import proto from 'onnx-proto';
import { partition } from './partition.js';
import { binary } from './piper_kernel.js';
import { prepare, mix, reserve, mostFrames } from './piper_decoder.js';

const upsample = [0, 1, 2].map((i) => '/dec/ups.' + i + '/ConvTranspose_output_0');
const mixed = ['/dec/Div_output_0', '/dec/Div_1_output_0', '/dec/Div_2_output_0'];

const shaped = (tensor, ...dims) => tensor?.dims.join() === dims.join();
const noises = [
  [0, 0],
  [0.667, 0.8],
].map((pair) => Float32Array.from(pair));

// The model has embeddings for 256 ids. The original graph applies the length scale,
// so the decoder sees only the duration.
function accepted(input, [length], [noise, rate, width]) {
  return (
    length === BigInt(input.length) &&
    input.every((x) => x >= 0n && x < 256n) &&
    rate >= 0.5 &&
    rate <= 2 &&
    noises.some(([a, b]) => noise === a && width === b)
  );
}

// Frames that a text will need. For 16 English texts this was 2.5% below to 9% above the
// true number. A text that is clearly too long goes to the original before ORT computes
// its durations for nothing. `reserve` checks the true number of all others.
const expected = (ids, rate) => ids * (0.5 + 1.56 * rate);

export function readInputs(feeds) {
  if (!threeInputs(feeds)) return;
  const ids = cpuInput(feeds, 'input', 'int64'),
    lengths = cpuInput(feeds, 'input_lengths', 'int64'),
    scales = cpuInput(feeds, 'scales', 'float32');
  const n = ids?.dims[1];
  if (!shaped(ids, 1, n) || !shaped(lengths, 1) || !shaped(scales, 3)) return;
  // Every id lasts for at least one frame, so more ids than frames cannot fit.
  if (n < 3 || n > mostFrames) return;
  const copy = [
    new BigInt64Array(ids.data),
    new BigInt64Array(lengths.data),
    new Float32Array(scales.data),
  ];
  if (!accepted(...copy) || expected(n, copy[2][1]) > 1.15 * mostFrames) return;
  return {
    input: new ort.Tensor('int64', copy[0], [1, n]),
    input_lengths: new ort.Tensor('int64', copy[1], [1]),
    scales: new ort.Tensor('float32', copy[2], [3]),
  };
}

// ORT has already computed the durations. Replaying a failed call would run
// that work twice, potentially sampling different noise on the second pass.
export async function predict(plan, sessions, feeds) {
  let result = await sessions[0].run(feeds);
  let work;
  for (const [stage, key] of upsample.entries()) {
    const owned = Object.values(result);
    function run() {
      const source = result[key];
      if (stage === 0) {
        work = reserve(source.dims);
        if (!work) throw new RangeError('Piper decoder workspace unavailable after ORT prefix');
      }
      const tensor = new ort.Tensor('float32', mix(plan, stage, source, work), source.dims);
      owned.push(tensor);
      return sessions[stage + 1].run({ [mixed[stage]]: tensor });
    }
    result = await usingTensors(owned, run, upsample[stage + 1] ?? 'output');
  }
  return result;
}

export async function compile(bytes) {
  const { instance } = await WebAssembly.instantiate(binary);
  const model = proto.onnx.ModelProto.decode(bytes);
  const plan = prepare(instance.exports, model.graph);
  return speechPlan({
    stages: [0, 1, 2, 3],
    readInputs,
    part(i) {
      const inputs = i === 0 ? ['input', 'input_lengths', 'scales'] : [mixed[i - 1]];
      const outputs = i === 3 ? ['output'] : [upsample[i]];
      return partition(model, 'piper' + i, inputs, outputs);
    },
    predict: predict.bind(null, plan),
  });
}

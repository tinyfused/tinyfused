// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { Tensor } from 'onnxruntime-web';
import { validated } from './fixed_graph.js';
import { floats } from './onnx.js';
import { cpuInput, speechPlan } from './speech_sessions.js';

function check(ok) {
  if (!ok) throw Error('Unexpected MOSS Nano layout');
}

// The next stage reads [time, channel, phase] as [time, phase, channel].
// Apply the permutation to constant columns once. Every dot product keeps
// the same operands in the same order, including for dynamic frame counts.
function reorder(weight) {
  check(weight.dims.join() === '256,768');
  const w = floats(weight);
  const packed = new Float32Array(w.length);
  for (let channel = 256; channel--; ) {
    const row = channel * 768;
    for (let d = 384; d--; ) {
      packed[row + d] = w[row + 2 * d];
      packed[row + 384 + d] = w[row + 2 * d + 1];
    }
  }
  weight.rawData = new Uint8Array(packed.buffer);
  weight.floatData = [];
}

export function rewrite(graph) {
  const weights = new Map(graph.initializer.map(t => [t.name, t]));
  const source = new Map(graph.node.map(op => [op.output[0], op]));
  const projections = graph.node.filter(op =>
    op.opType === 'MatMul' && weights.get(op.input[1])?.dims.join() === '384,256');
  check(projections.length === 3);
  const drop = new Set();
  for (const op of projections) {
    const flat = source.get(op.input[0]);
    const flip = source.get(flat.input[0]);
    const split = source.get(flip.input[0]);
    const product = source.get(split?.input[0]);
    check(flat.opType === 'Reshape' && split?.opType === 'Reshape');
    check(flip.opType === 'Transpose' && product.opType === 'MatMul');
    check(flip.attribute.find(a => a.name === 'perm').ints.join() === '0,2,1');
    reorder(weights.get(product.input[1]));
    flat.input[0] = product.output[0];
    drop.add(split);
    drop.add(flip);
  }
  graph.node = graph.node.filter(n => !drop.has(n));
}

function codeMatrix(x) {
  if (!x || x.dims.length !== 2 || x.dims[0] !== 16) return false;
  const frames = x.dims[1];
  if (!Number.isInteger(frames) || frames < 1 || frames > 32) return false;
  return x.data instanceof BigInt64Array && x.data.length === 16 * frames;
}

export function inputs(feeds) {
  if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype) return;
  if (Reflect.ownKeys(feeds).length !== 1) return;
  const x = cpuInput(feeds, 'codes', 'int64');
  if (!codeMatrix(x)) return;
  const frames = x.dims[1];
  const values = new BigInt64Array(x.data);
  if (!values.every(v => v >= 0n && v < 1024n)) return;
  return { codes: new Tensor('int64', values, [16, frames]) };
}

export async function predict({ decoder }, feeds) {
  const samples = 3840 * feeds.codes.dims[1];
  return validated(await decoder.run(feeds), {
    model: 'MOSS Nano', output: 'pcm', resultShape: [samples],
  });
}

export async function compile(bytes, _session, backend) {
  const model = proto.onnx.ModelProto.decode(bytes);
  rewrite(model.graph);
  return speechPlan({
    backend,
    stages: ['decoder'],
    part: () => proto.onnx.ModelProto.encode(model).finish(),
    readInputs: inputs,
    predict,
  });
}

// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import * as ort from 'onnxruntime-web';
import { encoder } from './rf_encoder.js';
import { selectProposals } from './rf_nano.js';
import { imageNetCrop } from './plans.js';
import { validated } from './fixed_graph.js';

const result = { model: 'RF-DETR Nano', output: 'y', resultShape: [1, 300, 95] };

export async function decode(session, features, check) {
  const feeds = {};
  try {
    for (const [key, values] of Object.entries(features))
      feeds[key] = new ort.Tensor('float32', values, [4, 145, 384]);
    return check(await session.run(feeds));
  } finally {
    for (const value of Object.values(feeds)) value.dispose();
  }
}

export function plan(session, encode) {
  let ready = Promise.resolve();
  return {
    input: 'x', shape: [1, 3, 384, 384], backend: 'wasm', accepts: imageNetCrop,
    dispose: () => session.release(),
    run(data) {
      const pixels = new Float32Array(data);
      const next = ready.then(() => decode(session, encode(pixels), out => validated(out, result)));
      ready = next.then(() => {}, () => {});
      return next;
    },
  };
}

export async function compile(bytes) {
  const { ModelProto } = proto.onnx;
  const model = ModelProto.decode(bytes);
  selectProposals(model.graph);
  const encode = await encoder(model.graph);
  const tail = await ort.InferenceSession.create(ModelProto.encode(model).finish(), {
    executionProviders: ['wasm'],
  });
  return plan(tail, encode);
}

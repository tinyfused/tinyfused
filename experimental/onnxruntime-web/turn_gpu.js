// SPDX-License-Identifier: MIT
import { lower, layout } from './turn.js';
import { graph } from './gpu_graph.js';
import * as shader from './turn_shaders.js';

import { encoder, softmax } from './gpu_encoder.js';

function builder(context) {
  const ops = encoder(context, layout);
  const { emit } = ops;
  return {
    ...ops,
    gather(x, stride, depth) {
      return emit((800 / stride) * 3 * depth, shader.gather(stride, depth), [x]);
    },
    pool(enc, hidden, [w, b]) {
      const scores = emit(400, shader.dense(256, 400), [
        w,
        hidden,
        new Float32Array(400).fill(b[0]),
      ]);
      const weights = emit(400, softmax(1, 400), [scores], 1);
      return emit(384, shader.pool, [enc, weights]);
    },
    dense(x, [w, b], act) {
      return emit(b.length, shader.dense(w.length / b.length, b.length, act), [x, w, b]);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}

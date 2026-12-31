// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { checked } from './gpu.js';
import { linear, attention, norm } from './kitten_shaders.js';
import { layers } from './kitten_albert.js';

const maxTokens = 64;
function programs({ constant, dispatch }, length) {
  function projection(w, b, activate) {
    const n = b.length,
      k = w.length / n;
    const args = [constant(w), constant(b)];
    const shader = linear(k, n, activate);
    return (x, y) => dispatch(shader, [x, ...args, y, length], n / 128, maxTokens / 2);
  }
  function normalize(w, b) {
    const args = [constant(w), constant(b)];
    return (x, prev, y) => dispatch(norm, [x, prev, ...args, length, y], maxTokens / 32, 1);
  }
  return { projection, normalize };
}

// Reuse the same workspace across all layers. Only the valid token
// prefix participates in any computation, including the attention reduction.
function encoderSteps({ allocate, dispatch }, ops, length) {
  const scratch = () => allocate(maxTokens * 384);
  const input = scratch(),
    state = scratch(),
    Q = scratch(),
    K = scratch(),
    V = scratch();
  const C = scratch(),
    tmp = scratch(),
    r = scratch(),
    ff = allocate(maxTokens * 1024);
  for (let layer = 0; layer < 12; layer++) {
    const x = layer === 0 ? input : state;
    ops.q(x, Q);
    ops.k(x, K);
    ops.v(x, V);
    dispatch(attention, [Q, K, V, length, C], maxTokens, 6);
    ops.o(C, tmp);
    ops.post(tmp, x, r);
    ops.a(r, ff);
    ops.b(ff, tmp);
    ops.final(tmp, r, state);
  }
  return { input, output: state };
}

function encoder(device, plan, { embed, finish }, length) {
  return {
    async encode(ids) {
      const x = embed(ids);
      await checked(device, () =>
        device.queue.writeBuffer(length, 0, Float32Array.of(ids.length)),
      );
      const y = await plan.predict(x);
      return finish(y.subarray(0, x.length));
    },
    dispose: plan.dispose,
  };
}

export async function gpuAlbert(device, source) {
  let length, ops;
  const plan = await graph(device, (ctx) => {
    length = ctx.allocate(1);
    const { projection, normalize } = programs(ctx, length);
    ops = layers(source, projection, normalize);
    return encoderSteps(ctx, ops, length);
  });
  // The recorded graph needs only the live buffers and boundary projections.
  source = undefined;
  const result = encoder(device, plan, ops, length);
  ops = undefined;
  return result;
}

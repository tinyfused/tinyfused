// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';
import { matrixSession } from './gpu_session.js';
import { dense, norm } from './vg_gpu_shaders.js';
import { rotary, scores, mask, probabilities, context, geglu } from './ly_shaders.js';

const tokens = 128, width = 1024, size = tokens * width;

function attention({ allocate, dispatch }) {
  const q = allocate(size), k = allocate(size), v = allocate(size);
  const logits = allocate(16 * tokens * tokens);
  return (layer, x, y) => {
    dispatch(rotary, [x, layer.cos, layer.sin, q, k, v], tokens, 16);
    dispatch(scores, [q, k, logits], 8, 8, 16);
    if (layer.local) dispatch(mask, [logits], 4096, 1);
    dispatch(probabilities, [logits], tokens, 16);
    dispatch(context, [logits, v, y], 4, 8, 16);
  };
}

function build(ctx, layers) {
  const { allocate, constant, dispatch } = ctx;
  const attend = attention(ctx);
  const state = allocate(size), temp = allocate(size), residual = allocate(size);
  // QKV is dead by the time the two halves of the MLP projection are needed.
  const projected = allocate(tokens * 5248), gated = allocate(tokens * 2624);
  // ModernBERT has no biases or learned scales on its residual paths.
  const zero = constant(new Float32Array(5248));
  const unit = constant(new Float32Array(width).fill(1));

  function normalize(x, w) {
    dispatch(norm(false), [x, w, zero, temp], tokens, 1);
    return temp;
  }
  function project(x, w, n, y, skip) {
    const args = skip ? [x, w, zero, skip, unit, y] : [x, w, zero, y];
    dispatch(dense(w.length / n, n, skip ? 1 : 0), args, n / 64, tokens / 64);
  }
  for (const layer of layers) {
    const input = layer.attnNorm ? normalize(state, layer.attnNorm) : state;
    project(input, layer.qkv, 3072, projected);
    attend(layer, projected, temp);
    project(temp, layer.out, width, residual, state);
    project(normalize(residual, layer.mlpNorm), layer.up, 5248, projected);
    dispatch(geglu, [projected, gated], tokens * 2624 / 64, 1);
    project(gated, layer.down, width, state, residual);
  }
  return { input: state, output: state };
}

export const stage = matrixSession(build, snapshots(size, 'Laya'));

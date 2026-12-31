// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';
import { matrixSession } from './gpu_session.js';
import { dense } from './vg_gpu_shaders.js';
import { patches, transpose, scores, probabilities, context, gelu, norm } from './gr_shaders.js';

const tokens = 1024, width = 768, size = tokens * width;

function build({ allocate, constant, dispatch }, { patch, pos, layers, final }) {
  const tile = () => allocate(size);
  const input = tile(), state = tile(), temp = tile(), residual = tile();
  const q = tile(), k = tile(), v = tile();
  const attention = allocate(12 * tokens * tokens);
  const expanded = allocate(4 * size);

  // The shared dense kernel supports LayerScale. Granite's skips have
  // unit scale, including the addition of the positional embedding.
  const unit = constant(new Float32Array(width).fill(1));
  function project(x, [w, b], y, skip) {
    const n = b.length;
    const args = skip ? [x, w, b, skip, unit, y] : [x, w, b, y];
    dispatch(dense(w.length / n, n, skip ? 1 : 0), args, n / 64, tokens / 64);
  }
  function normalize(x, pair) {
    dispatch(norm, [x, ...pair, temp], tokens, 1);
  }

  dispatch(patches, [input, temp], size / 256, 1);
  project(temp, patch, state, pos);
  for (const layer of layers) {
    normalize(state, layer.first);
    project(temp, layer.q, q);
    project(temp, layer.k, k);
    project(temp, layer.v, v);
    // The transposed keys expire before the output projection needs
    // residual. The softmax scales each 64-wide head's scores by 1/8.
    dispatch(transpose, [k, residual], size / 64, 1);
    dispatch(scores, [q, residual, attention], 64, 64, 12);
    dispatch(probabilities, [attention], tokens, 12);
    dispatch(context, [attention, v, temp], 4, 64, 12);
    project(temp, layer.out, residual, state);
    normalize(residual, layer.second);
    project(temp, layer.expand, expanded);
    dispatch(gelu, [expanded], size / 64, 1);
    project(expanded, layer.reduce, state, residual);
  }
  normalize(state, final);
  return { input, output: temp };
}

export const vision = matrixSession(build, snapshots(size, 'Granite vision'));

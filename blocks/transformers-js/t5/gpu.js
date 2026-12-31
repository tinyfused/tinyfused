// SPDX-License-Identifier: MIT
import { createGpu } from '../seq2seq/gpu.js';
import { kernels } from './shaders.js';
import { gemmParams } from '../webgpu_core/wgsl/gemm.mjs';
import { gemvParams } from '../webgpu_core/wgsl/gemv.mjs';

function operations({ input, weight, alloc, point, dense, dispatch, device, encoder }) {
  return {
    input,
    add: (x, y) => point('add', x, y),
    relu: (x) => point('relu', x),
    norm(x, w) {
      const out = alloc(x.size);
      dispatch('norm', [x, weight(w), out], [x.size / 2048]);
      return out;
    },
    attention(q, k, v, rel) {
      const out = alloc(q.size);
      dispatch('attention', [q, k, v, rel, out], [8, q.size / 2048]);
      return out;
    },
    linear(x, w, K) {
      const M = x.size / (4 * K),
        N = w.length / K;
      const out = alloc(M * N * 4);
      dense('matrix', gemmParams({ M, N, K, aligned: true }), [x, weight(w), out]);
      return out;
    },
    append(past, next) {
      const out = alloc(past.byteLength + next.size);
      device.queue.writeBuffer(out, 0, past);
      encoder.copyBufferToBuffer(next, 0, out, past.byteLength, next.size);
      return out;
    },
    head(x, table) {
      const y = alloc(32128 * 4);
      dense('head', gemvParams({ N: 32128, K: 512 }), [point('scale', x), y, x, weight(table)]);
      return y;
    },
  };
}

export function gpu() {
  return createGpu('T5', kernels, operations);
}

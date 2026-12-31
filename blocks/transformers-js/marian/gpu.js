// SPDX-License-Identifier: MIT
import { createGpu } from '../seq2seq/gpu.js';
import { attentionShader } from '../seq2seq/shaders.js';
import { layerNormKernel, normParams } from '../webgpu_core/wgsl/norms_rope.mjs';
import { gemmKernel, gemmParams } from '../webgpu_core/wgsl/gemm.mjs';
import { gemvKernel, gemvParams } from '../webgpu_core/wgsl/gemv.mjs';

const matrix = (epilogue) => gemmKernel({ aligned: true, epilogue });
const kernels = {
  norm: layerNormKernel({ vec4: true }),
  attention: attentionShader(8, 0.125),
  bias: matrix('BIAS'),
  silu: matrix('BIAS_SILU'),
  residual: matrix('BIAS_RESIDUAL_ADD'),
  head: gemvKernel(),
};

function operations({ input, weight, alloc, dense, dispatch, device, encoder }) {
  return {
    input,
    norm(x, [w, b]) {
      const out = alloc(x.size);
      dense('norm', normParams({ rows: x.size / 2048, D: 512 }), [x, out, weight(w), weight(b)]);
      return out;
    },
    attention(q, k, v, mask) {
      const out = alloc(q.size);
      dispatch('attention', [q, k, v, mask, out], [8, q.size / 2048]);
      return out;
    },
    linear(x, [w, b], kind = 'bias', residual) {
      const N = b.length,
        K = w.length / N,
        M = x.size / (4 * K);
      const out = alloc(4 * M * N);
      const buffers = [x, weight(w), out, weight(b)];
      if (residual) buffers.push(residual);
      dense(kind, gemmParams({ M, N, K, aligned: true }), buffers);
      return out;
    },
    append(past, next) {
      const out = alloc(past.byteLength + next.size);
      device.queue.writeBuffer(out, 0, past);
      encoder.copyBufferToBuffer(next, 0, out, past.byteLength, next.size);
      return out;
    },
    head(x, table, bias) {
      const out = alloc(bias.byteLength);
      const params = gemvParams({ N: bias.length, K: 512, hasBias: true });
      dense('head', params, [x, out, weight(bias), weight(table)]);
      return out;
    },
  };
}

export function gpu() {
  return createGpu('MarianMT', kernels, operations);
}

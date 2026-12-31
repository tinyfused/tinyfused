// SPDX-License-Identifier: MIT
// Ordered implementations of one complete, normalized sentence embedding.
// A match is synchronous and side-effect free. The pipeline owns all resources.
import { loadEmbedder } from './embedder.js';

/**
 * @typedef {object} EmbeddingVariant
 * @property {string} name
 * @property {'cpu'|'accelerated'} counter
 * @property {(lengths: readonly number[]) => boolean} supports
 * @property {(texts: string[]) => Promise<Float32Array[]>} embed
 * @property {() => void | Promise<void>} dispose
 */

const B1_MODELS = ['all-MiniLM-L6-v2', 'bge-small-en-v1.5', 'multilingual-e5-small', 'bge-base-en-v1.5'];

export function loadPrimary(model, options, weights, onProgress) {
  return loadEmbedder({
    model: model.name, backend: 'webgpu', weights, onProgress,
    f16Math: weights === 'fp32' ? false : options.f16Math ?? model.f16Math ?? true,
  });
}

// E848–E855 cover a single short sentence on shared-memory WASM only.
function cpuDecline(model, weights) {
  if (weights === 'fp32') return "gpu (b1 'cpu' runs fp16 weights; this pipeline runs fp32)";
  if (!B1_MODELS.includes(model.name)) return `gpu (b1 'cpu': ${model.name} is not gated on the CPU path)`;
}

/** @returns {Promise<EmbeddingVariant | undefined>} */
async function shortSentence(model, options, status) {
  if (options.b1 !== 'cpu') return;
  const reason = cpuDecline(model, status.weights);
  if (reason) {
    status.b1 = reason;
    return;
  }
  try {
    const cpu = await loadEmbedder({
      model: model.name, backend: 'wasm', weights: 'fp16', threads: 4, spinMs: [100, 1, 1],
    });
    if (!cpu.path?.shared) {
      status.b1 = "gpu (b1 'cpu': no shared memory — page not cross-origin isolated)";
      await cpu.dispose();
      return;
    }
    status.b1 = 'cpu';
    status.b1Module = cpu.path.module;
    return {
      name: 'cpu b1', counter: 'cpu',
      supports: lengths => lengths.length === 1 && lengths[0] <= 32,
      embed: texts => cpu.embed(texts),
      dispose: () => cpu.dispose(),
    };
  } catch (error) {
    status.b1 = `gpu (b1 'cpu' load failed: ${String(error?.message ?? error).slice(0, 160)})`;
  }
}

export const variants = Object.freeze([shortSentence]);

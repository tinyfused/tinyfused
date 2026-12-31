// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { matrix } from './gr_step_gpu_shaders.js';
import {
  attention, audioPlane, cache, cm, embed, frames, heads, plane, position, positions,
  replace, rms, swiglu, token, vocab, width,
} from './co_step_shaders.js';

const lengthOf = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Float32Array.prototype), 'length').get;

function index(value, limit) {
  if (!Number.isInteger(value) || value < 0 || value >= limit) throw Error('Cohere step index');
  return value;
}

function snapshot(feeds) {
  const data = new Float32Array(position + 1);
  function put(x, start, size) {
    if (!(x instanceof Float32Array) || lengthOf.call(x) !== size) throw Error('Cohere step shape');
    data.set(x, start);
  }
  put(feeds.history, 0, cache);
  put(feeds.cross, cache, 8 * audioPlane);
  put(feeds.cm, cm, frames);
  data[token] = index(feeds.token, vocab);
  data[position] = index(feeds.position, positions);
  return data;
}

// MatMul initializers are [input, output]. Transpose in strips, packing
// Q/K/V and gate/up together. Each GPU upload consumes the staging view
// before it is reused for another matrix.
function packer(read) {
  const staging = new Float32Array(6144 * width);
  return (layer, depth, parts) => {
    let base = 0;
    for (const [name, rows] of parts) {
      const w = read(layer + name, rows, depth);
      for (let k = 0; k < depth; k += 32)
        for (let r = 0; r < rows; r++)
          for (let j = k; j < k + 32; j++) staging[base + r * depth + j] = w[j * rows + r];
      base += rows * depth;
    }
    return staging.subarray(0, base);
  };
}

function build(read, { allocate, constant, dispatch }) {
  const input = allocate(position + 1), output = allocate(vocab + cache);
  const table = constant(read('emb', vocab, width));
  const cosine = constant(read('cos', positions, 128)), sine = constant(read('sin', positions, 128));
  const pack = packer(read);
  const self = attention(true), cross = attention(false);
  const rotated = allocate(1536), projections = allocate(6144), tmp = allocate(3072);
  let x = allocate(width), residual = allocate(width);
  const normalize = (source, name) => dispatch(rms, [source, read(name, width), tmp], 1, 1);

  dispatch(embed, [input, table, x], 4, 1);
  for (let i = 0; i < 4; i++) {
    // Layer offsets in vec4s into the packed history and encoder input.
    const offsets = constant(Float32Array.of(i * plane / 2, cache / 4 + i * audioPlane / 2, 0, 0));
    const gains = new Float32Array(256);
    gains.set(read(i + 'sq', 128));
    gains.set(read(i + 'sk', 128), 128);
    normalize(x, i + 'ln1');
    const qkv = pack(i, width, [['q', width], ['k', 512], ['v', 512]]);
    dispatch(matrix(width), [tmp, qkv, projections], 512, 1);
    dispatch(heads(true), [projections, gains, cosine, sine, input, rotated], 12, 1);
    dispatch(replace, [input, rotated, projections, offsets, output], 128, 1);
    dispatch(self, [rotated, output, offsets, tmp, input], 8, 1);
    dispatch(matrix(width, true), [tmp, pack(i, width, [['so', width]]), residual, x], 256, 1);

    normalize(residual, i + 'ln2');
    dispatch(matrix(width), [tmp, pack(i, width, [['cq', width]]), projections], 256, 1);
    dispatch(heads(false), [projections, read(i + 'cn', 128), rotated], 8, 1);
    dispatch(cross, [rotated, input, offsets, tmp], 8, 1);
    dispatch(matrix(width, true), [tmp, pack(i, width, [['co', width]]), x, residual], 256, 1);

    normalize(x, i + 'ln3');
    const ff = pack(i, width, [['gate', 3072], ['up', 3072]]);
    dispatch(matrix(width), [tmp, ff, projections], 1536, 1);
    dispatch(swiglu, [projections, tmp], 12, 1);
    dispatch(matrix(3072, true), [tmp, pack(i, 3072, [['down', width]]), residual, x], 256, 1);
    [x, residual] = [residual, x];
  }
  normalize(x, 'final');
  dispatch(matrix(width), [tmp, table, output], vocab / 4, 1);
  return { input, output };
}

export async function decoder(read, device) {
  return managed(device, async () => {
    const plan = await graph(device, ctx => build(read, ctx));
    read = undefined;
    return {
      async predict(feeds) {
        const data = await plan.predict(snapshot(feeds));
        return { logits: data.slice(0, vocab), next: data.subarray(vocab) };
      },
      dispose: plan.dispose,
    };
  });
}

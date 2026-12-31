// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { norm } from './vg_gpu_shaders.js';
import {
  attention, cache, combine, embed, mask, matrix, plane, pos, slot, sparse, token, update, vocab, width,
} from './cn_step_shaders.js';

const lengthOf = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Float32Array.prototype), 'length').get;

function snapshot(feeds) {
  const id = feeds.token;
  if (!Number.isInteger(id) || id < 0 || id >= vocab) throw Error('Canary token id');
  const data = new Float32Array(token + 4);
  function put(x, start, size) {
    if (!(x instanceof Float32Array) || lengthOf.call(x) !== size) throw Error('Canary step shape');
    data.set(x, start);
  }
  put(feeds.past, 0, cache);
  put(feeds.cross, cache, 2 * cache);
  put(feeds.pos, pos, width);
  put(feeds.mask, mask, 64);
  put(feeds.slot, slot, 64);
  data[token] = id;
  return data;
}

// queue.writeBuffer copies each upload synchronously. Use the same CPU
// staging array for QKV concatenation and the transposed sparse weights.
function packing(read) {
  const staging = new Float32Array(width * 4096);
  function qkv(prefix, suffix, ...dims) {
    const size = dims.reduce((a, b) => a * b);
    for (const [j, key] of ['q', 'k', 'v'].entries())
      staging.set(read(prefix + key + '_proj.' + suffix, ...dims), j * size);
    return staging.subarray(0, 3 * size);
  }
  function transpose(name) {
    const src = read(name, width, 4096);
    for (let c = 0; c < width; c += 32)
      for (let j = 0; j < 4096; j++)
        for (let i = c; i < c + 32; i++) staging[j * width + i] = src[i * 4096 + j];
    return staging;
  }
  return { qkv, transpose };
}

function build(read, { allocate, constant, dispatch }) {
  const input = allocate(token + 4), output = allocate(cache + vocab);
  const table = constant(read('dec.embed_tokens.weight', vocab, width));
  const temp = allocate(width), projected = allocate(4096), partial = allocate(64 * width);
  let x = allocate(width), residual = allocate(width);
  const { qkv, transpose } = packing(read);
  const normalize = norm(false); // Canary uses 1024 channels with epsilon 1e-5.
  const self = attention(true), cross = attention(false);

  function ln(src, key, dest = temp) {
    dispatch(normalize, [src, read(key + '.weight', width), read(key + '.bias', width), dest], 1, 1);
  }
  function project(key, dest, skip) {
    const n = skip ? width : 4096;
    const args = [temp, read(key + '.weight', n, width), read(key + '.bias', n), dest];
    if (skip) args.push(skip);
    dispatch(matrix(skip ? 'residual' : 'relu'), args, n / 4, 1);
  }

  dispatch(embed, [input, table, residual], 4, 1);
  ln(residual, 'dec.embedding_layernorm', x);
  for (let i = 0; i < 8; i++) {
    const layer = 'dec.layers.' + i + '.';
    const a = layer + 'self_attn.', b = layer + 'encoder_attn.';
    // Offsets are in vec4s. Cross keys start after the entire past cache.
    const offsets = constant(Float32Array.of(i * plane / 2, cache / 4 + i * plane, 0, 0));
    ln(x, layer + 'input_layernorm');
    const w = constant(qkv(a, 'weight', width, width));
    dispatch(matrix(), [temp, w, qkv(a, 'bias', width), projected], 768, 1);
    dispatch(update, [input, projected, offsets, output], 256, 1);
    dispatch(self, [projected, output, offsets, temp, input], 8, 1);
    project(a + 'o_proj', residual, x);

    ln(residual, layer + 'post_attention_layernorm');
    dispatch(matrix(), [temp, read(b + 'q_proj.weight', width, width),
      read(b + 'q_proj.bias', width), projected], 256, 1);
    dispatch(cross, [projected, input, offsets, temp], 8, 1);
    project(b + 'o_proj', x, residual);

    ln(x, layer + 'final_layernorm');
    project(layer + 'mlp.fc1', projected);
    dispatch(sparse, [projected, transpose(layer + 'mlp.fc2.weight'), partial], 4, 64);
    dispatch(combine, [partial, read(layer + 'mlp.fc2.bias', width), x, residual], 4, 1);
    [x, residual] = [residual, x];
  }
  ln(x, 'dec.norm');
  dispatch(matrix('logits'), [temp, table, read('out.bias', vocab), output], vocab / 4, 1);
  return { input, output };
}

export async function decoder(read, device) {
  return managed(device, async () => {
    const plan = await graph(device, ctx => build(read, ctx));
    read = undefined;
    return {
      async predict(feeds) {
        const data = await plan.predict(snapshot(feeds));
        return { logits: data.slice(cache), present: data.subarray(0, cache) };
      },
      dispose: plan.dispose,
    };
  });
}

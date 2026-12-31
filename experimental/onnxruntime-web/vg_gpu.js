// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { point, product } from './gpu_matrix.js';
import { dense, norm, pack, softmax } from './vg_gpu_shaders.js';
import { rotary } from './vg_weights.js';

const rows = 384, width = 1024, size = rows * width;

function attention({ allocate, constant, dispatch }, dino) {
  const q = allocate(size), k = allocate(size), v = allocate(size);
  const scores = allocate(size / 64 * (dino ? 192 : 384));
  const tables = dino ? [] : rotary().map(constant);

  return (layer, input, output) => {
    const tokens = layer.global ? 384 : 192;
    const heads = layer.global ? 16 : 32;
    const args = [input];
    if (!dino) {
      const [qw, qb] = layer.norm('attn.q_norm');
      const [kw, kb] = layer.norm('attn.k_norm');
      args.push(Float32Array.of(...qw, ...kw), Float32Array.of(...qb, ...kb), ...tables);
    }
    dispatch(pack(dino, tokens), [...args, q, k, v], rows, 16);
    const layout = { mode: 'batched', inputRows: tokens };
    const tiles = tokens / 16;
    dispatch(product(64, tokens, null, layout), [q, k, scores], tiles, tiles, heads);
    dispatch(softmax(tokens), [scores], tokens, heads);
    // Reuse Q for the attended values before restoring interleaved heads.
    dispatch(product(tokens, 64, null, layout), [scores, v, q], 4, tiles, heads);
    const merge = point(['x'], size / 4, `
      let row = i / 256u;
      let head = row / ${tokens}u * 16u + i / 16u % 16u;
      y[i] = x[(head * ${tokens}u + row % ${tokens}u) * 16u + i % 16u];`, true);
    dispatch(merge, [q, output], size / 256, 1);
  };
}

function build(ctx, layers) {
  const { allocate, dispatch } = ctx;
  const dino = layers[0].dino;
  const attend = attention(ctx, dino);
  const state = allocate(size), residual = allocate(size), temp = allocate(size);
  // The QKV and feed-forward projections have disjoint lifetimes.
  const large = allocate(4 * size);
  const frame = dino ? undefined : allocate(size);
  const normalize = (x, args) => dispatch(norm(dino), [x, ...args, temp], rows, 1);
  let input = state;

  for (const layer of layers) {
    function project(j, name, x, y, skip) {
      const [w, b, k, n] = layer.matrix(j, name);
      const args = [x, w, b];
      if (skip) args.push(skip, layer.scale(j === 1 ? 'ls1' : 'ls2'));
      dispatch(dense(k, n, j), [...args, y], n / 64, rows / 64);
    }
    normalize(input, layer.norm('norm1'));
    project(0, 'attn.qkv', temp, large);
    attend(layer, large, temp);
    project(1, 'attn.proj', temp, residual, input);
    normalize(residual, layer.norm('norm2'));
    project(2, 'mlp.fc1', temp, large);
    input = layer.frameOut ? frame : state;
    project(3, 'mlp.fc2', large, input, residual);
    if (layer.last) {
      normalize(state, [layer.read('norm.weight'), layer.read('norm.bias')]);
      const replace = point(['x', 'special'], size / 4, `
        let j = i % 49152u;
        if (j < 1280u) { y[i] = special[i / 49152u * 1280u + j]; }
        else { y[i] = x[i]; }`, true);
      dispatch(replace, [temp, layer.read('special'), state], size / 256, 1);
    }
  }

  if (dino) return { input: state, output: state };
  const output = allocate(2 * size);
  const concat = point(['frame', 'x'], size / 4, `
    let dst = i / 256u * 512u + i % 256u;
    y[dst] = frame[i];
    y[dst + 256u] = x[i];`, true);
  dispatch(concat, [frame, state, output], size / 256, 1);
  return { input: state, output };
}

// The alternating segment's global tokens are the second half of each
// feature row. Recover the next segment's input from the same readback.
function unpack(features) {
  const x = new Float32Array(size);
  for (let i = 0; i < size; i += width)
    x.set(features.subarray(2 * i + width, 2 * i + 2 * width), i);
  return { x, features };
}

export async function transformer(layers, device) {
  const dino = layers[0].dino;
  return managed(device, async () => {
    const plan = await graph(device, ctx => build(ctx, layers));
    layers = undefined;
    return {
      async predict(input) {
        const data = input instanceof Float32Array ? new Float32Array(input) : undefined;
        if (data?.length !== size) throw new Error('VGGT input shape');
        const out = await plan.predict(data);
        return dino ? { x: out } : unpack(out);
      },
      dispose: plan.dispose,
    };
  });
}

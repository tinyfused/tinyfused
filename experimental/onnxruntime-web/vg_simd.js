// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { heads } from './simd_encoder.js';
import { gelu, multiply } from './simd_linear.js';
import { binary } from './vg_kernel.js';
import { rotary } from './vg_weights.js';

const width = 1024, depth = 64, tokens = 192, rows = 2 * tokens, size = rows * width;
const [cos, sin] = rotary();

// Pack each matrix once. Reuse a 2 MiB panel across all query rows before
// moving on to the next output columns. Q, K and V land in separate planes.
function projection(f, alloc, [weight, bias, k, n], stride = n) {
  const b = alloc(n, bias), w = alloc(weight.length);
  const m = new Float32Array(f.memory.buffer);
  for (let col = 0; col < n; col += 16) {
    let dst = w + col * k;
    for (let src = col; src < weight.length; src += n)
      for (let j = 0; j < 16; j++) m[dst++] = weight[src + j];
  }
  const block = 524288 / k;
  return (x, y) => {
    for (let col = 0; col < n; col += block) {
      const out = y + Math.floor(col / stride) * size + col % stride;
      multiply(f, x, w + col * k, b + col, out, rows, k, block, k, stride);
    }
  };
}

function normalize(m, x, y, [gain, bias], eps) {
  const d = gain.length;
  for (let row = 0; row < size; row += d) {
    const start = x + row;
    let mean = 0, variance = 0;
    for (let j = 0; j < d; j++) mean += m[start + j];
    mean /= d;
    for (let j = 0; j < d; j++) variance += (m[start + j] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / d + eps);
    for (let j = 0; j < d; j++)
      m[y + row + j] = (m[start + j] - mean) * scale * gain[j] + bias[j];
  }
}

function rotate(m, start, norm) {
  normalize(m, start, start, norm, 1e-5);
  for (let r = 0; r < rows; r++) {
    for (let h = 0; h < width; h += depth) {
      for (let axis = 0; axis < depth; axis += 32) {
        const pos = r % tokens * depth + axis, x = start + r * width + h + axis;
        for (let j = 0; j < 16; j++) {
          const a = m[x + j], b = m[x + j + 16];
          m[x + j] = a * cos[pos + j] + b * sin[pos + j];
          m[x + j + 16] = b * cos[pos + j] + a * sin[pos + j + 16];
        }
      }
    }
  }
}

function residual(m, x, delta, gain) {
  for (let i = 0; i < size; i++) m[x + i] += m[delta + i] * gain[i % width];
}

// Copy the small affine parameters so the original ONNX buffer can be released.
function block(f, alloc, layer) {
  const { dino, global, frameOut, globalOut, norm, scale, matrix, read } = layer;
  const pair = key => norm(key).map(a => a.slice());
  return {
    dino, global, frameOut, globalOut,
    first: pair('norm1'), second: pair('norm2'),
    q: dino ? null : pair('attn.q_norm'), k: dino ? null : pair('attn.k_norm'),
    ls1: scale('ls1').slice(), ls2: scale('ls2').slice(),
    qkv: projection(f, alloc, matrix(0, 'attn.qkv'), width),
    project: projection(f, alloc, matrix(1, 'attn.proj')),
    expand: projection(f, alloc, matrix(2, 'mlp.fc1')),
    contract: projection(f, alloc, matrix(3, 'mlp.fc2')),
    final: layer.last && [read('norm.weight').slice(), read('norm.bias').slice()],
    special: layer.last && read('special').slice(),
  };
}

function runBlock(workspace, layer) {
  const { m, x, tmp, q, k, v, local, global } = workspace;
  const eps = layer.dino ? 1e-6 : 1e-5;
  normalize(m, x, tmp, layer.first, eps);
  layer.qkv(tmp, q);
  if (!layer.dino) {
    rotate(m, q, layer.q);
    rotate(m, k, layer.k);
  }
  if (layer.global) global(m, q, k, v, tmp);
  else {
    local(m, q, k, v, tmp);
    const half = size / 2;
    local(m, q + half, k + half, v + half, tmp + half);
  }
  layer.project(tmp, q);
  residual(m, x, q, layer.ls1);
  normalize(m, x, tmp, layer.second, eps);
  layer.expand(tmp, q);
  for (let i = q; i < q + 4 * size; i++) m[i] = gelu(m[i]);
  layer.contract(q, tmp);
  residual(m, x, tmp, layer.ls2);
  if (layer.final) {
    normalize(m, x, x, layer.final, 1e-6);
    m.set(layer.special.subarray(0, 5 * width), x);
    m.set(layer.special.subarray(5 * width), x + size / 2);
  }
}

// The final frame/global pair contributes adjacent channels for each token.
function captureFeatures(m, x, layer, features) {
  if (layer.frameOut) features = new Float32Array(2 * size);
  if (layer.frameOut || layer.globalOut) {
    const offset = layer.globalOut ? width : 0;
    for (let i = 0; i < size; i += width)
      features.set(m.subarray(x + i, x + i + width), 2 * i + offset);
  }
  return features;
}

function copyInput(input) {
  if (!(input instanceof Float32Array) || input.length !== size) throw Error('VGGT input shape');
  const data = new Float32Array(input);
  if (data.length !== size) throw Error('VGGT input storage');
  return data;
}

export async function transformer(layers) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, alloc = arena(f.memory);
  const blocks = layers.map(layer => block(f, alloc, layer));
  const local = heads(f, alloc, { tokens, depth, width });
  const global = heads(f, alloc, { tokens: rows, depth, width });
  // Attention and the expanded MLP never overlap. Share the four-plane buffer.
  const x = alloc(size), tmp = alloc(size), q = alloc(size * 4), k = q + size, v = k + size;
  const m = new Float32Array(f.memory.buffer);
  const workspace = { m, x, tmp, q, k, v, local, global };

  return {
    predict(input) {
      m.set(copyInput(input), x);
      let features;
      for (const layer of blocks) {
        runBlock(workspace, layer);
        features = captureFeatures(m, x, layer, features);
      }
      return { x: m.slice(x, x + size), features };
    },
  };
}

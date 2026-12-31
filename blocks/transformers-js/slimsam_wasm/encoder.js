// SPDX-License-Identifier: MIT
import { geluRef, layerNormRows } from '../vit_ref.js';

const tokens = 64 * 64;
function transpose(x, rows, cols, stride = rows) {
  const out = new Float32Array(cols * stride);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) out[c * stride + r] = x[r * cols + c];
  }
  return out;
}

// ViT's projection accepts whole 16-channel panels. SlimSAM widths
// (168, 504 and 696) need one partial panel.
function projection(project, w, name, n) {
  const weight = w[name + '.weight'], k = weight.length / n;
  const padded = Math.ceil(n / 16) * 16;
  const matrix = transpose(weight, n, k, padded);
  const bias = new Float32Array(padded);
  if (w[name + '.bias']) bias.set(w[name + '.bias']);
  return (input, residual) => {
    const y = project(input, tokens, k, matrix, padded, bias);
    if (padded !== n) {
      for (let i = 1; i < tokens; i++) y.copyWithin(i * n, i * padded, i * padded + n);
    }
    const result = y.subarray(0, tokens * n);
    if (residual) for (let i = 0; i < result.length; i++) result[i] += residual[i];
    return result;
  };
}

function patches(px) {
  const x = new Float32Array(px.length);
  for (let p = 0; p < tokens; p++) {
    const base = Math.floor(p / 64) * 16 * 1024 + (p % 64) * 16;
    for (let c = 0; c < 3; c++) {
      for (let row = 0; row < 16; row++) {
        const offset = base + c * 1024 ** 2 + row * 1024;
        x.set(px.subarray(offset, offset + 16), p * 768 + c * 256 + row * 16);
      }
    }
  }
  return x;
}

// 3x3 with one pixel of zero padding, in PyTorch's [channel,y,x] order.
function neighborhoods(x) {
  const out = new Float32Array(tokens * 256 * 9);
  for (let p = 0; p < tokens; p++) {
    for (let j = 0; j < 9; j++) {
      const col = p % 64 + j % 3 - 1, row = Math.floor(p / 64) + Math.floor(j / 3) - 1;
      if (row < 0 || row >= 64 || col < 0 || col >= 64) continue;
      const base = (row * 64 + col) * 256;
      for (let c = 0; c < 256; c++) out[(p * 256 + c) * 9 + j] = x[base + c];
    }
  }
  return out;
}

function layer(w, linear, norm, attention, prefix) {
  const qkv = linear(prefix + 'attn.qkv', 504), project = linear(prefix + 'attn.proj', 168);
  const up = linear(prefix + 'mlp.lin1', 696), down = linear(prefix + 'mlp.lin2', 168);
  const params = ['qkv.bias', 'rel_pos_h', 'rel_pos_w'].map(k => w[prefix + 'attn.' + k]);
  return x => {
    const vectors = qkv(norm(x, prefix + 'layer_norm1'));
    const y = project(attention(vectors, ...params), x);
    const hidden = up(norm(y, prefix + 'layer_norm2'));
    for (let i = 0; i < hidden.length; i++) hidden[i] = geluRef(hidden[i]);
    return down(hidden, y);
  };
}

export function createEncoder(w, project, attention) {
  const linear = (name, n) => projection(project, w, name, n);
  const norm = (x, name) => layerNormRows(x, tokens, x.length / tokens, w[name + '.weight'], w[name + '.bias'], 1e-6);
  const patch = linear('patch_embed.projection', 168);
  const blocks = Array.from({ length: 12 }, (_, i) => layer(w, linear, norm, attention, 'layers.' + i + '.'));
  const conv1 = linear('neck.conv1', 256), conv2 = linear('neck.conv2', 256);
  return pixels => {
    let x = patch(patches(pixels), w.pos_embed);
    for (const block of blocks) x = block(x);
    const neck = norm(conv1(x), 'neck.layer_norm1');
    return transpose(norm(conv2(neighborhoods(neck)), 'neck.layer_norm2'), tokens, 256);
  };
}

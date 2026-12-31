// SPDX-License-Identifier: MIT
import { parseOnnx } from '../fl_onnx_inits.js';
import { geluRef, layerNormRows } from '../vit_ref.js';
import { createProjection } from '../vit_projection.js';
import { attention, transpose } from './attention.js';
import { verified } from './checkpoint.js';

export async function vision(bytes) {
  if (bytes.length !== 366549825) throw Error('Florence vision graph size');
  await verified('vision_encoder.onnx', bytes);
  const { named } = parseOnnx(bytes);
  const get = (name) => named[name].data;
  const project = await createProjection();
  return (pixels) => forward(pixels, get, project);
}

function norm(x, get, key) {
  const scale = get(key + '.weight');
  return layerNormRows(x, x.length / scale.length, scale.length, scale, get(key + '.bias'), 1e-5);
}

function linear(x, get, key, project) {
  const w = get(key + '.weight_kn');
  const b = get(key + '.bias');
  const k = w.length / b.length;
  return project(x, x.length / k, k, w, b.length, b);
}

// Only the first stage takes planar input. All later stages operate on
// interleaved pixels. Gather in OIHW filter order with implicit zero padding.
function inside(row, col, n) {
  return row >= 0 && col >= 0 && row < n && col < n;
}

export function patches(x, side, channels, first) {
  const kernel = first ? 7 : 3;
  const stride = (kernel + 1) / 2;
  const input = side * stride;
  const pad = (kernel - 1) / 2;
  const y = new Float32Array(side * side * channels * kernel * kernel);
  let i = 0;
  for (let r = 0; r !== side; r++) {
    for (let c = 0; c < side; c++) {
      for (let ch = 0; ch < channels; ch++) {
        for (let u = -pad; u <= pad; u++) {
          const row = r * stride + u;
          for (let v = -pad; v <= pad; v++, i++) {
            const col = c * stride + v;
            if (!inside(row, col, input)) continue;
            const p = row * input + col;
            y[i] = x[first ? ch * input * input + p : p * channels + ch];
          }
        }
      }
    }
  }
  return y;
}

export function downsample(x, get, project, stage, side, width) {
  const key = 'vision_tower.convs.' + stage;
  const channels = stage === 0 ? 3 : width / 2;
  const a = patches(stage ? norm(x, get, key + '.norm') : x, side, channels, !stage);
  const w = get(key + '.proj.weight');
  const k = w.length / width;
  const matrix = transpose(w, width, k);
  const y = project(a, side * side, k, matrix, width, get(key + '.proj.bias'));
  return stage ? y : norm(y, get, key + '.norm');
}

export function depthwise(x, side, w, b) {
  const width = b.length;
  const y = new Float32Array(x.length);
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const base = (r * side + c) * width;
      y.set(b, base);
      for (let u = -1; u <= 1; u++) {
        for (let v = -1; v <= 1; v++) {
          if (!inside(r + u, c + v, side)) continue;
          const from = base + (u * side + v) * width;
          const pos = (u + 1) * 3 + v + 1;
          for (let j = 0; j !== width; j++) y[base + j] += x[from + j] * w[j * 9 + pos];
        }
      }
    }
  }
  return residual(y, x);
}

function residual(x, skip) {
  for (let i = 0; i !== x.length; i++) x[i] += skip[i];
  return x;
}

export function block(x, get, project, { stage, side, width }, index, channel) {
  const prefix =
    'vision_tower.blocks.' + stage + '.' + index + '.' + (channel ? 'channel_block.' : 'spatial_block.');
  const att = prefix + (channel ? 'channel_attn.' : 'window_attn.');
  const conv = (a, key) =>
    depthwise(a, side, get(prefix + key + '.fn.dw.weight'), get(prefix + key + '.fn.dw.bias'));
  const skip = conv(x, 'conv1');
  const qkv = linear(norm(skip, get, att + 'norm'), get, att + 'fn.qkv', project);
  // This export froze the channel-attention scale at the 224-pixel trace.
  const scale = channel
    ? get('/blocks.' + stage + '/blocks.' + stage + '.0/channel_block/channel_attn/fn/Constant_6_output_0')[0]
    : 1 / Math.sqrt(32);
  const mixed = attention(project, qkv, side, width, channel, scale);
  const y = residual(linear(mixed, get, att + 'fn.proj', project), skip);
  const z = conv(y, 'conv2');
  const hidden = linear(norm(z, get, prefix + 'ffn.norm'), get, prefix + 'ffn.fn.net.fc1', project);
  for (let i = 0; i !== hidden.length; i++) hidden[i] = geluRef(hidden[i]);
  return residual(linear(hidden, get, prefix + 'ffn.fn.net.fc2', project), z);
}

export function pool(x, get) {
  const col = get('image_pos_embed.column_embeddings.weight');
  const row = get('image_pos_embed.row_embeddings.weight');
  const temporal = get('visual_temporal_embed.pos_idx_to_embed');
  const y = new Float32Array(577 * 1024);
  for (let i = 0; i < 576; i++) {
    for (let j = 0; j < 1024; j++) {
      const position = j < 512 ? col[(i % 24) * 512 + j] : row[Math.floor(i / 24) * 512 + j - 512];
      const index = i * 1024 + j;
      y[1024 + index] = x[index] + position + temporal[j];
      y[j] += y[1024 + index];
    }
  }
  for (let i = 0; i < 1024; i++) y[i] /= 576;
  return y;
}

export function backbone(x, get, project, stem, branch) {
  for (const [stage, depth] of [1, 1, 9, 1].entries()) {
    const shape = { stage, side: 192 >> stage, width: 128 << stage };
    x = stem(x, get, project, stage, shape.side, shape.width);
    for (let i = 0; i < depth; i++) {
      x = branch(x, get, project, shape, i, false);
      x = branch(x, get, project, shape, i, true);
    }
  }
  return x;
}

function forward(x, get, project) {
  x = backbone(x, get, project, downsample, block);
  const features = project(pool(x, get), 577, 1024, get('image_projection'), 768);
  return norm(features, get, 'image_proj_norm');
}

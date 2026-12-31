// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { floats } from './onnx.js';

export const layout = { tokens: 256, depth: 512, width: 512 };

function requireLayout(condition) {
  if (!condition) throw Error('Unexpected SDXL decoder layout');
}

// Read the original export. Torch folds the normalization vectors into
// broadcast constants and transposes the attention projections for MatMul.
export function parameters(graph) {
  const values = new Map(graph.initializer.map((t) => [t.name, t]));
  const ops = new Map(graph.node.map((n) => [n.name, n]));
  function parameter(name, shape) {
    const value = values.get(name);
    requireLayout(value?.dataType === 1 && value.dims.join() === shape.join());
    const data = floats(value);
    requireLayout(data.length === shape.reduce((a, b) => a * b));
    return data;
  }
  function op(path, kind) {
    const node = ops.get(path + '/' + kind);
    requireLayout(node?.opType === kind);
    return node.input;
  }
  return {
    norm(path, c, attention = false) {
      const shape = attention ? [c, 1] : [c, 1, 1];
      return ['Mul', 'Add'].map((kind) => parameter(op(path, kind)[1], shape));
    },
    conv(path, c, n, k) {
      const [, w, b] = op(path, 'Conv');
      return [parameter(w, [n, c, k, k]), parameter(b, [n])];
    },
    linear(path) {
      const w = op(path, 'MatMul')[1], b = op(path, 'Add')[0];
      return [parameter(w, [512, 512]), parameter(b, [512])];
    },
  };
}

function tensor(handle, side, channels) {
  return { handle, side, channels, count: side * side * channels };
}

function spatial(weights, ops) {
  // Largest map is 128 x 128 x 256. Two alternating residual buffers
  // preserve the skip branch while the other three hold block temporaries.
  const slots = Array.from({ length: 5 }, () => ops.allocate(128 * 128 * 256));
  function norm(src, path, attention = false) {
    const dst = tensor(slots[1], src.side, src.channels);
    ops.norm(dst, src, weights.norm(path, src.channels, attention), !attention);
    return dst;
  }
  function conv(src, path, n, slot, kernel = 3) {
    const [w, b] = weights.conv(path, src.channels, n, kernel);
    const dst = tensor(slots[slot], src.side, n === 3 ? 16 : n);
    // The final three output planes occupy a full SIMD panel.
    dst.stride = 1;
    dst.kernel = kernel;
    const pad = (v) => {
      if (n !== 3) return v;
      const out = new Float32Array(v.length / 3 * 16);
      out.set(v);
      return out;
    };
    ops.conv(dst, src, [pad(w), pad(b)]);
    return dst;
  }
  function block(x, path, n) {
    const a = conv(norm(x, path + '/norm1'), path + '/conv1', n, 2);
    const b = conv(norm(a, path + '/norm2'), path + '/conv2', n, 3);
    const skip = x.channels === n ? x : conv(x, path + '/conv_shortcut', n, 1, 1);
    const dst = tensor(x.handle === slots[0] ? slots[4] : slots[0], x.side, n);
    ops.add(dst, skip, b, { scale: 1 });
    return dst;
  }
  function up(x, path) {
    const larger = tensor(slots[1], x.side * 2, x.channels);
    ops.up(larger, x);
    return conv(larger, path + '/upsamplers.0/conv', x.channels, 0);
  }
  return { norm, conv, block, up };
}

function mid(x, norm, weights, attention) {
  const path = '/1/mid_block/attentions.0/';
  const z = norm(x, path + 'group_norm', true);
  const project = (src, key) => attention.linear(src, weights.linear(path + 'to_' + key), 256);
  const [q, k, v] = ['q', 'k', 'v'].map((name) => project(z.handle, name));
  const a = attention.attention(q, k, v);
  return tensor(attention.add(project(a, 'out.0'), x.handle), 16, 512);
}

export function schedule(weights, ops, attention) {
  const input = ops.allocate(1024);
  const z = tensor(ops.allocate(1024), 16, 4);
  ops.post(z.handle, input, weights.conv('/0', 4, 4, 1));
  const { norm, conv, block, up } = spatial(weights, ops);
  let x = conv(z, '/1/conv_in', 512, 0);
  x = block(x, '/1/mid_block/resnets.0', 512);
  x = block(mid(x, norm, weights, attention), '/1/mid_block/resnets.1', 512);
  for (const [i, channels] of [512, 512, 256, 128].entries()) {
    const path = '/1/up_blocks.' + i;
    for (let j = 0; j < 3; j++) x = block(x, path + '/resnets.' + j, channels);
    if (i < 3) x = up(x, path);
  }
  const padded = conv(norm(x, '/1/conv_norm_out'), '/1/conv_out', 3, 2);
  const count = 3 * 128 * 128, output = ops.allocate(count);
  ops.rgb(tensor(output, 128, 3), padded);
  return { input, output, count };
}

export function lower(bytes, ops, attention) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  requireLayout(graph.node.length === 459 && graph.initializer.length === 140);
  return schedule(parameters(graph), ops, attention);
}

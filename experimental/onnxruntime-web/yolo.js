// SPDX-License-Identifier: MIT
// Fixed FP32 YOLO11n export. Inputs are NCHW. The feature pyramid uses
// channels last, and the dense head writes directly into [1,84,8400].
import proto from 'onnx-proto';
import { floats } from './onnx.js';

export const attentionLayout = { tokens: 400, width: 128, depth: 64 };

function layers(params, ops) {
  function tensor(side, channels) {
    const count = side * side * channels;
    return { side, channels, count, handle: ops.allocate(count) };
  }
  function cv(x, key, stride = 1, act = true, head = false) {
    const prefix = 'model.' + key + (head ? '.' : '.conv.');
    const filter = params.get(prefix + 'weight');
    const [n, c, k] = filter.dims.map(Number);
    const dst = tensor(x.side / stride, n);
    const args = [floats(filter), floats(params.get(prefix + 'bias'))];
    if (c === 1) ops.depth(x, dst, args);
    else ops.conv(x, { ...dst, kernel: k, stride }, args);
    if (act) ops.silu(dst);
    return dst;
  }
  function cat(...xs) {
    const dst = tensor(
      xs.at(-1).side,
      xs.reduce((sum, x) => sum + x.channels, 0),
    );
    ops.concat(xs, dst);
    return dst;
  }
  function add(x, y) {
    const dst = tensor(x.side, x.channels);
    ops.add(x, y, dst);
    return dst;
  }
  function half(x, second = true) {
    const dst = tensor(x.side, x.channels / 2);
    ops.split(x, dst, second ? dst.channels : 0);
    return dst;
  }
  function residual(x, key) {
    return add(x, cv(cv(x, key + '.cv1'), key + '.cv2'));
  }
  function deep(x, key) {
    const y = residual(residual(cv(x, key + '.cv1'), key + '.m.0'), key + '.m.1');
    return cv(cat(y, cv(x, key + '.cv2')), key + '.cv3');
  }
  function block(x, key, body = residual) {
    const z = cv(x, key + '.cv1');
    return cv(cat(z, body(half(z), key + '.m.0')), key + '.cv2');
  }
  function pyramid(x) {
    const levels = [cv(x, '9.cv1')];
    for (let i = 0; i < 3; i++) {
      const dst = tensor(20, 128);
      ops.pool(levels[i], dst);
      levels.push(dst);
    }
    return cv(cat(...levels), '9.cv2');
  }
  function attention(x) {
    const z = cv(x, '10.cv1'),
      right = half(z);
    const key = '10.m.0.attn.';
    const qkv = cv(right, key + 'qkv', 1, false);
    const [q, k, v] = [0, 32, 64].map((offset) => {
      const dst = tensor(20, 128);
      ops.heads(qkv, dst, offset);
      return dst;
    });
    const context = ops.attention(q.handle, k.handle, v.handle);
    const mix = add({ ...v, handle: context }, cv(v, key + 'pe', 1, false));
    const a = add(right, cv(mix, key + 'proj', 1, false));
    const y = add(a, cv(cv(a, '10.m.0.ffn.0'), '10.m.0.ffn.1', 1, false));
    return cv(cat(half(z, false), y), '10.cv2');
  }
  function detect(x, index, output, base) {
    const key = '23.cv2.' + index + '.',
      classes = '23.cv3.' + index + '.';
    const boxes = cv(cv(cv(x, key + 0), key + 1), key + 2, 1, false, true);
    let scores = x;
    for (const suffix of ['0.0', '0.1', '1.0', '1.1']) scores = cv(scores, classes + suffix);
    scores = cv(scores, classes + 2, 1, false, true);
    ops.decode(boxes, scores, output, base, 8 << index);
  }
  return { tensor, cv, cat, block, deep, pyramid, attention, detect };
}

function named(bytes) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  return new Map(graph.initializer.map((t) => [t.name, t]));
}

// Takes our own export, or the weights of another one by the names of ours.
export function lower(model, ops) {
  const params = model instanceof Map ? model : named(model);
  const { tensor, cv, cat, block, deep, pyramid, attention, detect } = layers(params, ops);
  const input = tensor(640, 3);
  const first = block(cv(cv(input, 0, 2), 1, 2), 2);
  const low = block(cv(first, 3, 2), 4);
  const mid = block(cv(low, 5, 2), 6, deep);
  const high = block(cv(mid, 7, 2), 8, deep);
  const coarse = attention(pyramid(high));
  const middle = block(cat(coarse, mid), 13);
  const fine = block(cat(middle, low), 16);
  const second = block(cat(cv(fine, 17, 2), middle), 19);
  const third = block(cat(cv(second, 20, 2), coarse), 22, deep);
  const count = 84 * 8400,
    output = ops.allocate(count);
  detect(fine, 0, output, 0);
  detect(second, 1, output, 6400);
  detect(third, 2, output, 8000);
  return { input: input.handle, output, count };
}

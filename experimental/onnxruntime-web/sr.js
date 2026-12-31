// SPDX-License-Identifier: MIT
// Spandrel RRDBNet, Real-ESRGAN x4plus anime 6B. The digest fixes the
// number of blocks, parameter names, LeakyReLU slope and resize modes.
import proto from 'onnx-proto';
import { floats } from './onnx.js';

function architecture() {
  const ops = [];
  function tensor(side, channels) {
    return { side, channels, count: side * side * channels, reads: 0 };
  }
  function emit(op, inputs, channels, side = inputs[0].side, options) {
    const dst = tensor(side, channels);
    for (const input of inputs) input.reads++;
    ops.push({ op, inputs, dst, options });
    return dst;
  }
  const conv = (x, name, n, leaky = false) => emit('conv', [x], n, x.side, { name, leaky });
  const skip = (x, residual, scale = 0.2) => emit('add', [x, residual], 64, x.side, { scale });
  const up = (x) => emit('up', [x], 64, 2 * x.side);
  function dense(x, key) {
    let z = x;
    for (let i = 1; i <= 4; i++) {
      const t = conv(z, key + i + '.0', 32, true);
      z = emit('append', [z, t], z.channels + 32);
    }
    return skip(x, conv(z, key + '5.0', 64));
  }
  const input = tensor(64, 3);
  const first = conv(input, '0', 64);
  let x = first;
  for (let i = 0; i < 6; i++) {
    const previous = x;
    for (let j = 1; j <= 3; j++) x = dense(x, '1.sub.' + i + '.RDB' + j + '.conv');
    x = skip(previous, x);
  }
  const body = skip(first, conv(x, '1.sub.6', 64), 1);
  const mid = conv(up(body), '3', 64, true);
  const high = conv(up(mid), '6', 64, true);
  const detail = conv(high, '8', 64, true);
  // SIMD produces full 16-channel panels. Only the first three are RGB.
  const tail = conv(detail, '10', 16);
  const output = emit('rgb', [tail], 3);
  return { input, ops, output };
}

// An activation can be reused only after its last scheduled reader.
// GPU dispatch order and the synchronous WASM step order are identical.
export function schedule(allocate, record) {
  const { input, ops, output } = architecture();
  const free = new Map();
  input.handle = allocate(input.count);
  for (const { op, inputs, dst, options } of ops) {
    dst.handle = free.get(dst.count)?.pop() ?? allocate(dst.count);
    record(op, inputs, dst, options);
    for (const src of inputs) {
      if (--src.reads !== 0) continue;
      if (!free.has(src.count)) free.set(src.count, []);
      free.get(src.count).push(src.handle);
    }
  }
  return { input: input.handle, output: output.handle, count: output.count };
}

function extend(values, length) {
  if (values.length === length) return values;
  const out = new Float32Array(length);
  out.set(values);
  return out;
}

export function lower(bytes, builder) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const params = new Map(graph.initializer.map((t) => [t.name, t]));
  return schedule(builder.allocate, (op, inputs, dst, options) => {
    if (op !== 'conv') return builder[op](dst, ...inputs, options);
    const [src] = inputs;
    const get = (suffix) => floats(params.get('model.' + options.name + '.' + suffix));
    const weights = extend(get('weight'), 9 * src.channels * dst.channels);
    const bias = extend(get('bias'), dst.channels);
    builder.conv({ ...dst, kernel: 3, stride: 1, leaky: options.leaky }, src, [weights, bias]);
  });
}

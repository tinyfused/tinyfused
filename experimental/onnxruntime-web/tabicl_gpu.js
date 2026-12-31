// SPDX-License-Identifier: MIT
import { lower } from './tabicl.js';
import { graph } from './gpu_graph.js';
import { point, product, projection } from './gpu_matrix.js';
import { norm, softmax } from './gpu_encoder.js';

// Change [batch, token, head, channel] to contiguous matrices per head.
// K alone needs transposition and the 1/sqrt(depth) scale.
function attend(emit, q, k, v, { batches, queries, keys, width, depth }) {
  const heads = width / depth;
  const count = batches * heads;
  function pack(x, len, transpose = false) {
    const size = count * len * depth;
    const pos = transpose ? `i%${len}u` : `i/${depth}u%${len}u`;
    const channel = transpose ? `i/${len}u%${depth}u` : `i%${depth}u`;
    const code = point(
      ['x'],
      size,
      `
      let h=i/${len * depth}u;
      let row=h/${heads}u*${len}u+${pos};
      let col=h%${heads}u*${depth}u+${channel};
      y[i]=x[row*${width}u+col]*${transpose ? 1 / Math.sqrt(depth) : '1.0'};`,
    );
    return emit(size, code, [x]);
  }
  function multiply(a, b, inner, cols) {
    const code = product(inner, cols, null, { mode: 'batched', inputRows: queries });
    return emit(count * queries * cols, code, [a, b], cols / 16, queries / 16, count);
  }
  const scores = multiply(pack(q, queries), pack(k, keys, true), depth, keys);
  const rows = count * queries;
  const weights = emit(rows * keys, softmax(rows, keys), [scores], Math.ceil(rows / 64));
  const result = multiply(weights, pack(v, keys), keys, depth);
  const size = rows * depth;
  const unpack = point(
    ['x'],
    size,
    `
    let h=i/${width * queries}u*${heads}u+i%${width}u/${depth}u;
    let row=h*${queries}u+i/${width}u%${queries}u;
    y[i]=x[row*${depth}u+i%${depth}u];`,
  );
  return emit(size, unpack, [result]);
}

function builder({ allocate, constant, dispatch }) {
  function emit(size, code, args, x = Math.ceil(size / 64), y = 1, z = 1) {
    const out = allocate(size);
    dispatch(code, [...args, out], x, y, z);
    return out;
  }
  function map(size, inputs, body) {
    return emit(size, point(Object.keys(inputs), size, body), Object.values(inputs));
  }
  return {
    allocate,
    constant,
    linear: projection(emit),
    add: (a, b, n) => map(n, { a, b }, 'y[i]=a[i]+b[i];'),
    norm(x, [w, b], rows) {
      return emit(
        rows * w.length,
        norm(rows, w.length, null, 1e-5),
        [x, w, b],
        Math.ceil(rows / 64),
      );
    },
    slice(x, batches, stride, size, offset) {
      return map(batches * size, { x }, `y[i]=x[i/${size}u*${stride}u+i%${size}u+${offset}u];`);
    },
    embed(x, [w, b]) {
      return map(
        1920 * 128,
        { x, w, b },
        `
        let j=i/128u;
        y[i]=x[j/160u+j%160u*12u]*w[i%128u]+b[i%128u];`,
      );
    },
    rows(x, w, b, cls) {
      return map(
        160 * 2048,
        { x, w, b, cls },
        `
        let j=i%2048u;
        if(j<512u){y[i]=cls[j];return;}
        let r=i/2048u;
        let c=j/128u-4u;
        let pos=(c*160u+r)*128u+i%128u;
        y[i]=x[r*12u+c]*w[pos]+b[pos];`,
      );
    },
    rotate(x, angles) {
      return map(
        160 * 2048,
        { x, angles },
        `
        let j=i/128u%16u*16u+(i&14u);
        let signum=select(-1.0,1.0,i%2u==1u);
        y[i]=x[i]*angles[j]+signum*x[i^1u]*angles[j+1u];`,
      );
    },
    attention: (...args) => attend(emit, ...args),
    label(x, encoded, labels, bias) {
      return map(
        160 * 512,
        { x, encoded, labels, bias },
        `
        var z=encoded[i];
        if(i<65536u){z+=labels[u32(x[1920u+i/512u])*512u+i%512u]+bias[i%512u];}
        y[i]=z;`,
      );
    },
    probabilities(x) {
      const logits = map(96, { x }, 'y[i]=x[i/3u*16u+i%3u]/0.9;');
      return emit(96, softmax(32, 3), [logits], 1);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}

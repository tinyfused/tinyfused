// SPDX-License-Identifier: MIT
import { ADD, GEU, I32, V128, get, set, i32, inc, loop, moduleBytes, uleb, vld, vst } from './encoder.mjs';

const rows = 4,
  columns = 16;
const pair = [0xfd, 0x09, 2, 0]; // v128.load32_splat
const dot = [0xfd, ...uleb(0xba)]; // i32x4.dot_i16x8_s
const add = [0xfd, ...uleb(0xae)]; // i32x4.add

// Each weight vector holds two successive K values for four output columns.
// Center in i16 first: unsigned zero points can be as far as 255 from a sample.
function tile() {
  const x = 0,
    w = 1,
    y = 2,
    end = 3,
    xs = 4,
    ys = 5;
  const weight = 6,
    input = 10,
    acc = 11;
  const body = [],
    stores = [];
  const row = (base, stride, i) => [...get(base), ...get(stride), ...i32(i), 0x6c, ADD];
  for (let j = 0; j < 4; j++) body.push(...get(w), ...i32(16 * j), ADD, ...vld, ...set(weight + j));
  for (let i = 0; i < rows; i++) {
    body.push(...row(x, xs, i), ...pair, ...set(input));
    for (let j = 0; j < 4; j++) {
      const index = acc + i * 4 + j;
      body.push(...get(index), ...get(input), ...get(weight + j), ...dot, ...add, ...set(index));
      stores.push(...row(y, ys, i), ...i32(j * 16), ADD, ...get(index), ...vst);
    }
  }
  body.push(...inc(w, 64), ...inc(x, 4));
  return {
    name: 'tile',
    type: [Array(6).fill(I32), []],
    locals: [[21, V128]],
    body: [...loop([...get(w), ...get(end), GEU], body), ...stores],
  };
}

function pack(dst, w, zero, k, n) {
  let p = 0;
  for (let j = 0; j < n; j += columns)
    for (let t = 0; t < k; t += 2)
      for (let c = 0; c < columns; c++) {
        const at = t * n + j + c;
        dst[p++] = w[at] - zero;
        dst[p++] = w[at + n] - zero;
      }
}

export async function createProduct() {
  const { instance } = await WebAssembly.instantiate(moduleBytes([tile()]));
  const { memory, tile: run } = instance.exports;
  return (a, za, w, zw, k, n) => {
    const m = a.length / k;
    if (!Number.isInteger(m) || m < 1 || k % 2 || n % columns || w.length !== k * n)
      throw Error('Invalid projection shape');
    const padded = Math.ceil(m / rows) * rows;
    const wb = padded * k * 2,
      yb = wb + w.length * 2;
    const needed = yb + padded * n * 4;
    if (memory.buffer.byteLength < needed)
      memory.grow(Math.ceil((needed - memory.buffer.byteLength) / 65536));
    const input = new Int16Array(memory.buffer, 0, a.length);
    for (let i = 0; i < a.length; i++) input[i] = a[i] - za;
    pack(new Int16Array(memory.buffer, wb, w.length), w, zw, k, n);
    for (let j = 0; j < n; j += columns) {
      const start = wb + j * k * 2;
      for (let i = 0; i < m; i += rows)
        run(i * k * 2, start, yb + 4 * (i * n + j), start + columns * k * 2, 2 * k, 4 * n);
    }
    return new Int32Array(memory.buffer, yb, m * n).slice();
  };
}

// SPDX-License-Identifier: MIT
import { binary as scalarBinary } from './kernel.js';
import { binary } from './forest_kernel.js';
import { BLOCK, map, tables } from './forest_tables.js';

let compiled;
async function scalar({ nodes, bias }) {
  compiled ??= WebAssembly.compile(scalarBinary);
  const { exports } = await WebAssembly.instantiate(await compiled);
  const { memory, run } = exports;
  new Uint32Array(memory.buffer, 0, nodes.length).set(nodes);
  const input = new Float32Array(memory.buffer, nodes.byteLength, 4096 * 32);
  const output = new Float32Array(memory.buffer, input.byteOffset + input.byteLength, 4096);
  return (data) => {
    input.set(data);
    run(bias, data.length / 32);
    return output.slice(0, data.length / 32);
  };
}

async function simd({ kernel, parts }, { rows, bias }) {
  const { instance } = await WebAssembly.instantiate(binary);
  const { memory, [kernel]: run } = instance.exports;
  for (const [offset, part] of parts) new part.constructor(memory.buffer, offset, part.length).set(part);
  const input = new Float32Array(memory.buffer, map.x, rows * 32);
  const output = new Float32Array(memory.buffer, map.y, rows);
  return (data) => {
    input.set(data);
    run(bias, Math.ceil(rows / BLOCK));
    return output.slice();
  };
}

export async function compile(layout) {
  const plan = tables(layout);
  return plan ? simd(plan, layout) : scalar(layout);
}

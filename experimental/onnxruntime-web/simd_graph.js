// SPDX-License-Identifier: MIT
import { binary } from './simd_kernel.js';
import { arena } from './arena.js';

// Allocating the graph may grow WASM memory and invalidate typed arrays.
// Create the final view only after all weights and workspaces are reserved.
export async function simdGraph(build, module = binary, snapshot = (data) => data) {
  const { instance } = await WebAssembly.instantiate(module);
  const f = instance.exports,
    steps = [];
  const { input, output, count } = build(f, arena(f.memory), steps);
  let memory = new Float32Array(f.memory.buffer);
  return {
    // The steps hold the exports, and with them the module's memory.
    dispose() {
      steps.length = 0;
      memory = undefined;
    },
    predict(data) {
      if (!memory) throw Error('SIMD graph disposed');
      memory.set(snapshot(data), input);
      for (const run of steps) run(memory);
      return memory.slice(output, output + count);
    },
  };
}

// A session for a fixed graph with one input matrix, like matrixSession on
// the GPU. `build` records the steps, `snapshot` validates each input.
export function simdSession(build, snapshot, module) {
  return (weights) =>
    simdGraph((f, reserve, steps) => build(f, reserve, steps, weights), module, snapshot);
}

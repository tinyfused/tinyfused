// SPDX-License-Identifier: MIT
export function arena(memory) {
  let end = 0;
  return function allocate(size, values) {
    const start = end, next = start + size;
    const extra = next * 4 - memory.buffer.byteLength;
    // A refused growth throws and must leave the arena unchanged.
    if (extra > 0) memory.grow(Math.ceil(extra / 65536));
    end = next;
    if (values) new Float32Array(memory.buffer, start * 4, size).set(values);
    return start;
  };
}

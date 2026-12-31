// SPDX-License-Identifier: MIT
// Identical blocks allocate the same activations in the same order, so each
// block can overwrite the previous one's. Only the residual stream crosses a
// block boundary, and the next block consumes it before writing its last slot.
export function recycled(reserve) {
  const slots = [];
  let next = 0;
  return {
    allocate(count, data) {
      if (data) return reserve(count, data);
      return (slots[next++] ??= reserve(count));
    },
    repeat(items, x, run) {
      const start = next;
      for (const item of items) {
        next = start;
        x = run(x, item);
      }
      return x;
    },
  };
}

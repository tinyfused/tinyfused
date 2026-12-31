// SPDX-License-Identifier: MIT
const multiple = (n, unit) => Number.isSafeInteger(n) && n > 0 && n % unit === 0;

// Head dimensions use full 16-column tiles. Scores can end on a vec4
// boundary, provided there are enough frames for the SIMD row kernel.
// K and V may be narrower than Q. Consecutive query heads then share one.
export function checkedLayout(layout) {
  const { tokens, depth, width, keyWidth = width } = layout;
  if (!multiple(tokens, 4) || tokens < 5) throw new RangeError('Invalid encoder frame count');
  if (![depth, width, keyWidth].every((n) => multiple(n, 16)))
    throw new RangeError('Encoder dimensions require complete 16-element tiles');
  // Rotary pairs are found by flipping one bit of the channel index.
  if (depth & (depth - 1)) throw new RangeError('Head size must be a power of two');
  if (!multiple(width, depth)) throw new RangeError('Incomplete attention head');
  if (!multiple(keyWidth, depth) || !multiple(width, keyWidth)) throw new RangeError('Incomplete key group');
  return { ...layout, keyWidth };
}

// Read the element count from the copy. The length of a view can be shadowed.
export function snapshots(size, label) {
  return function snapshot(input) {
    const copy = input instanceof Float32Array && new Float32Array(input);
    if (copy.length !== size) throw Error(label + ' input');
    return copy;
  };
}

// SPDX-License-Identifier: MIT
// Token-major [steps, 8 * lanes] inside the stack, [1, 8, steps, lanes] at ORT boundaries.
function reorder(x, toHeads, lanes) {
  const out = new Float32Array(x.length),
    steps = x.length / (8 * lanes);
  for (let t = 0; t < steps; t++)
    for (let h = 0; h < 8; h++) {
      const i = (t * 8 + h) * lanes,
        j = (h * steps + t) * lanes;
      const start = toHeads ? i : j;
      out.set(x.subarray(start, start + lanes), toHeads ? j : i);
    }
  return out;
}
export const heads = (x, lanes = 64) => reorder(x, true, lanes);
export const tokens = (x, lanes = 64) => reorder(x, false, lanes);

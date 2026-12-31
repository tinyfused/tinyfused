// SPDX-License-Identifier: MIT
// Decoder projections always have one row. Keep their panels in WASM
// memory instead of copying the matrix and padding four rows at each step.
export function prepareToken(gemv, { matrix, bias, cols }) {
  const k = matrix.length / cols;
  const project = gemv.prepare(matrix, cols, k, { inputMajor: true });
  return (x) => {
    const out = project(x).slice();
    if (bias) for (let i = 0; i < cols; i++) out[i] += bias[i];
    return out;
  };
}

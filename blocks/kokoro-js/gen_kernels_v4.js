// gen_kernels_v4.js (E630b, dev) = gen_kernels.js with ONE change: packWinoU rewritten for speed (E630 microbench:
// 3–19× faster, bitwise identical on k 3 / 7 / 11). Same per-element arithmetic in the same order (s = 0; s += cf_j ·
// W_j in tm.u order, in doubles, one store into the f16 / f32 array). Everything else is re-exported unchanged
// (MEMO stays the single shared object of gen_kernels.js; a local export shadows the star re-export by spec).
// SPDX-License-Identifier: MIT
export * from './gen_kernels.js';
export function packWinoU(W, Cout, Cin, k, terms, wt = 'f16') {
  const o = wt === 'f16' ? new Float16Array(terms.length * Cin * Cout) : new Float32Array(terms.length * Cin * Cout);
  for (let ti = 0; ti < terms.length; ti++) {
    const u = terms[ti].u, n = u.length, taps = new Int32Array(n), cfs = new Float64Array(n);
    for (let j = 0; j < n; j++) { taps[j] = u[j][0]; cfs[j] = u[j][1]; }
    const base = ti * Cin * Cout;
    if (n === 1) { const t0 = taps[0], c0 = cfs[0];
      for (let co = 0; co < Cout; co++) { const wr = co * Cin * k; for (let c = 0; c < Cin; c++) { let s = 0; s += c0 * W[wr + c * k + t0]; o[base + c * Cout + co] = s; } } }
    else if (n === 2) { const t0 = taps[0], c0 = cfs[0], t1 = taps[1], c1 = cfs[1];
      for (let co = 0; co < Cout; co++) { const wr = co * Cin * k; for (let c = 0; c < Cin; c++) { const w = wr + c * k; let s = 0; s += c0 * W[w + t0]; s += c1 * W[w + t1]; o[base + c * Cout + co] = s; } } }
    else if (n === 3) { const t0 = taps[0], c0 = cfs[0], t1 = taps[1], c1 = cfs[1], t2 = taps[2], c2 = cfs[2];
      for (let co = 0; co < Cout; co++) { const wr = co * Cin * k; for (let c = 0; c < Cin; c++) { const w = wr + c * k; let s = 0; s += c0 * W[w + t0]; s += c1 * W[w + t1]; s += c2 * W[w + t2]; o[base + c * Cout + co] = s; } } }
    else { for (let co = 0; co < Cout; co++) for (let c = 0; c < Cin; c++) { let s = 0; for (let j = 0; j < n; j++) s += cfs[j] * W[(co * Cin + c) * k + taps[j]]; o[base + c * Cout + co] = s; } }
  }
  return o;
}

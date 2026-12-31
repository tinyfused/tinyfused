// SPDX-License-Identifier: MIT
// LoudKit HiFT pitch subgraph only. Its output is one f0 value in Hz per frame.
export function checkHiftF0(tfw, { B, T, mel }) {
  const c = tfw.config;
  if (tfw.arch !== 'loudkit_hift_f0' || c.n_mels !== 80 || c.num_layers !== 5 || c.channels !== 512 ||
      !Number.isSafeInteger(B) || !Number.isSafeInteger(T) || B <= 0 || T <= 0 ||
      !(mel instanceof Float32Array) || mel.length !== B * 80 * T) {
    throw Error('Invalid HiFT F0 graph or mel input');
  }
}

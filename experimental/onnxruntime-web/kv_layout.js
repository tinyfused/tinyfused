// SPDX-License-Identifier: MIT
import { decoderModel } from './gd_layout.js';

// A padded prompt of 24 tokens. Eight query heads share two key and value
// heads. Their channels add up to twice the width of the residual stream.
export const model = decoderModel('Kev', { tokens: 24, width: 1024, inner: 3584, heads: 16, keyWidth: 512 });

// Three recurrent layers share their buffers. The attention layer after them
// needs others.
export function decode({ recurrent, attention }, repeat, x, { cos, sin, layers, last }) {
  const attend = attention({ cos, sin });
  return attend(repeat(layers, x, recurrent), last);
}

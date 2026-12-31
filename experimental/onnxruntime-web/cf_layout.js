// SPDX-License-Identifier: MIT
import { decoderModel } from './gd_layout.js';

// A padded prompt of 260 tokens. Sixteen query heads share four key and value
// heads. In the recurrent layers two value heads share one key head. Errors of
// 32 layers add up, so long sums run in blocks.
export const model = decoderModel('Clef', {
  tokens: 260, width: 4096, inner: 12288, heads: 32, keyHeads: 16, keyWidth: 1024, blocks: true,
});

// A graph holds one layer, because its FP32 weights take 0.87 GB.
export const decode = {
  recurrent: ({ recurrent }, repeat, x, layer) => recurrent(x, layer),
  attention: ({ attention }, repeat, x, { cos, sin, ...layer }) => attention({ cos, sin })(x, layer),
};

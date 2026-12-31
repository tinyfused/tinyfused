// SPDX-License-Identifier: MIT
// The text of token ids as ParakeetTokenizer.decode of parakeet.js 1.4.4 writes it (MIT, ysdede). The original does not
// export that class. \w covers only ASCII, so the space before a word like "été" goes away too. That is the original's
// behaviour, and equal tokens have to give equal text.
export const transcriptText = (vocab, ids) =>
  ids
    .map((id) => (vocab[id] === '<blk>' ? '' : (vocab[id] ?? '')))
    .join('')
    .replace(/▁/g, ' ')
    .replace(/^\s+/, '')
    .replace(/\s+(?=[^\w\s])/g, '')
    .replace(/\s+/g, ' ')
    .trim();

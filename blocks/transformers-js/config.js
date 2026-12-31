// tinyfused — supported models (weights fetched at runtime from these pinned revisions).
// SPDX-License-Identifier: MIT
export const CONFIGS = {
  'all-MiniLM-L6-v2': { repo: 'Xenova/all-MiniLM-L6-v2', revision: '751bff37182d3f1213fa05d7196b954e230abad9', maxLength: 256, display: 'sentence-transformers/all-MiniLM-L6-v2' },
  'bge-small-en-v1.5': { repo: 'Xenova/bge-small-en-v1.5', revision: 'ea104dacec62c0de699686887e3f920caeb4f3e3', maxLength: 512, display: 'BAAI/bge-small-en-v1.5' },
  'multilingual-e5-small': { repo: 'Xenova/multilingual-e5-small', revision: '761b726dd34fb83930e26aab4e9ac3899aa1fa78', maxLength: 512, display: 'intfloat/multilingual-e5-small' },
  'bge-base-en-v1.5': { repo: 'Xenova/bge-base-en-v1.5', revision: '4d6cd88e18e51a5e020c2c305726d76ada9c03cf', maxLength: 512, display: 'BAAI/bge-base-en-v1.5' },
  // v0.6: max_seq_length 128 (the sentence-transformers model card)
  'paraphrase-multilingual-MiniLM-L12-v2': { repo: 'Xenova/paraphrase-multilingual-MiniLM-L12-v2', revision: '2c4055b12046f11709e9df2c122e59ffbdc2f900', maxLength: 128, display: 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2' },
  // Supabase/gte-small: the transformers.js ONNX fork of thenlper/gte-small (MIT), BERT 12 × 384, mean pooling; max_seq_length 512
  'gte-small': { repo: 'Supabase/gte-small', revision: '93b36ff09519291b77d6000d2e86bd8565378086', maxLength: 512, display: 'thenlper/gte-small' },
};
// sentence-transformers' max_seq_length per model (MiniLM 256, the others 512); HF API shas read on 2026-11-18.

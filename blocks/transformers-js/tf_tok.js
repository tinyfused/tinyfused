// tf_tok.js — exact fast path for the mxbai-rerank-xsmall-v1 tokenizer call (E785).
// SPDX-License-Identifier: MIT
// The model's tokenizer.json (E785a): normalizer = Strip → Precompiled (spm charsmap) → Replace(" {2,}" → " ");
// pre-tokenizer = Metaspace("▁", prepend always) — pieces are the space-separated words, each prefixed with "▁";
// model = Unigram (no byte fallback); post-processor = [CLS] A [SEP] (B [SEP]) with type ids 0 / 1; padding right, id 0.
// Unigram runs per piece, so ids(text) = concat over its words of ids(word). Each unique word is encoded ONCE by the
// original tokenizer itself (tok.encode(word, { add_special_tokens: false })) and memoised — the Viterbi search is the
// original's, never re-implemented. Fast path only for: printable-ASCII texts (where the charsmap must be the identity:
// the bitwise gate checks it) without "[" (no added-token strings), call options exactly { text_pair?, padding: true |
// 'longest', truncation: true | false } where no truncation is needed (total ≤ max), arrays or single strings. Anything
// else → the original _call. Output: the original's Tensor class, int64, same keys / dims as the original.
const ASCII = /^[\x20-\x7e]*$/;
// maxLen 500 = tokenizer.json's truncation max_length (E785a; transformers.js may use model_max_length instead) → any
// row longer than the smaller of the two goes to the original, whatever the truncation option.
export function patchTokenizer(tok, T, { maxLen = 500, cacheMax = 200000 } = {}) {
  const orig = tok._call.bind(tok);
  const cache = new Map();
  const status = { fast: 0, original: 0, fallbacks: [], cache_size: 0 };
  const words = (t) => { const s = t.trim(); if (!s.length || !ASCII.test(s) || s.includes('[')) return null; return s.split(/ +/); };
  const encWords = (W) => { const out = []; for (const w of W) { let ids = cache.get(w); if (!ids) { ids = Array.from(tok.encode(w, { add_special_tokens: false }), Number); if (cache.size >= cacheMax) cache.clear(); cache.set(w, ids); } for (const x of ids) out.push(x); } return out; };
  // E785 r2: a text outside the word scope (non-ASCII, "[", empty) is encoded WHOLE by the original's own encode (the
  // sequence is normalised / split / encoded independently of its pair partner), memoised per text.
  const tcache = new Map();
  const encText = (t) => { const W = words(t); if (W) return encWords(W); let ids = tcache.get(t); if (!ids) { ids = Array.from(tok.encode(t, { add_special_tokens: false }), Number); if (tcache.size >= 20000) tcache.clear(); tcache.set(t, ids); status.whole_text++; } return ids; };
  status.whole_text = 0;
  const fb = (why, args) => { status.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); return orig(...args); };
  tok._call = function (text, opts = {}, ...more) {
    const args = [text, opts, ...more];
    try {
      if (more.length) return fb('extra arguments', args);
      const { text_pair = null, padding = false, truncation = null, ...rest } = opts || {};
      if (Object.keys(rest).length) return fb('options ' + Object.keys(rest).join(','), args);
      if (!(padding === true || padding === 'longest' || padding === false)) return fb('padding ' + padding, args);
      if (!(truncation === true || truncation === false || truncation === null)) return fb('truncation ' + truncation, args);
      const single = !Array.isArray(text);
      const A = single ? [text] : text, B = text_pair === null ? null : (Array.isArray(text_pair) ? text_pair : [text_pair]);
      if (!A.length || A.some((t) => typeof t !== 'string') || (B && (B.length !== A.length || B.some((t) => typeof t !== 'string')))) return fb('input shape', args);
      if (!single && B && !Array.isArray(text_pair)) return fb('pair shape', args);
      if (A.length > 1 && padding === false) return fb('batch without padding', args);
      const rows = [];
      for (let i = 0; i < A.length; i++) {
        if (!A[i].trim() || (B && !B[i].trim())) return fb('empty text', args); // E785 r3: the original's empty-sequence handling differs (edge gate)
        const ia = encText(A[i]); let row, tt;
        if (B) { const ib = encText(B[i]);
          row = [1, ...ia, 2, ...ib, 2]; tt = new Array(ia.length + 2).fill(0).concat(new Array(ib.length + 1).fill(1)); }
        else { row = [1, ...ia, 2]; tt = new Array(row.length).fill(0); }
        if (row.length > maxLen) return fb('needs truncation', args);
        rows.push([row, tt]);
      }
      const S = Math.max(...rows.map((r) => r[0].length)), n = rows.length;
      const ids = new BigInt64Array(n * S), am = new BigInt64Array(n * S), ty = new BigInt64Array(n * S);
      rows.forEach(([r, t], b) => { for (let j = 0; j < r.length; j++) { ids[b * S + j] = BigInt(r[j]); am[b * S + j] = 1n; ty[b * S + j] = BigInt(t[j]); } });
      status.fast++; status.cache_size = cache.size;
      return { input_ids: new T.Tensor('int64', ids, [n, S]), attention_mask: new T.Tensor('int64', am, [n, S]), token_type_ids: new T.Tensor('int64', ty, [n, S]) };
    } catch (e) { return fb('fast path failed: ' + String(e && e.message || e).slice(0, 160), args); }
  };
  tok.tinyfused = status;
  return status;
}

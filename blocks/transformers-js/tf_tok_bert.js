// tf_tok_bert.js — exact fast path for the BERT WordPiece tokenizer call of cross-encoder/ms-marco-MiniLM-L6-v2 (E806).
// SPDX-License-Identifier: MIT
// tokenizer.json (E804a): BertNormalizer (clean_text, lowercase, CJK spacing) → BertPreTokenizer (whitespace +
// punctuation) → WordPiece → TemplateProcessing [CLS] A [SEP] (B [SEP]), type ids 0 / 1. U+0020 is a pre-token boundary
// for every input and the normaliser acts per character, so ids(text) = concat over its space-separated chunks of
// ids(chunk); each unique chunk is encoded ONCE by the original's own encode() and memoised (WordPiece is never
// re-implemented). Texts containing "[" (added-token strings) are encoded whole by the original. Truncation as the
// original does it (E804a, 1247 / 1247 rows): the full row is cut to model_max_length from the end. Padding right.
// Scope: options exactly { text_pair?, padding: true | 'longest' | false, truncation: true | false | null }, ≤ 64 rows,
// non-empty texts; a row over the max with truncation not true → the original. Anything else → the original _call.
export function patchTokenizerBert(tok, T, { cacheMax = 400000 } = {}) {
  const orig = tok._call.bind(tok);
  const MAX = tok.model_max_length;
  const p = orig('a', { text_pair: 'b' }); const pid = Array.from(p.input_ids.data, Number), ptt = Array.from(p.token_type_ids.data, Number);
  const PAD = tok.pad_token_id;
  if (!(Number.isInteger(MAX) && MAX > 8 && MAX <= 4096) || pid.length !== 5 || pid[2] !== pid[4] || ptt.join() !== '0,0,0,1,1' || !Number.isInteger(PAD)) return null;
  const CLS = pid[0], SEP = pid[2];
  const cache = new Map(), tcache = new Map();
  const status = { fast: 0, original: 0, whole_text: 0, fallbacks: [], cache_size: 0 };
  const encChunk = (w) => { let ids = cache.get(w); if (!ids) { ids = Array.from(tok.encode(w, { add_special_tokens: false }), Number); if (cache.size >= cacheMax) cache.clear(); cache.set(w, ids); } return ids; };
  // E806a r2: only texts holding an added-token string (case-insensitive, e.g. "[SEP]", "[pad]") are encoded whole;
  // a bare "[" (citations "[1]", code) is ordinary punctuation for BertPreTokenizer.
  const ADDED = (tok.added_tokens || []).map((a) => String(a.content || a).toLowerCase()).filter((s) => s.length);
  const ADD = ADDED.length ? ADDED : ['[pad]', '[unk]', '[cls]', '[sep]', '[mask]'];
  const hasAdded = (t) => { if (!t.includes('[')) return false; const l = t.toLowerCase(); return ADD.some((s) => l.includes(s)); };
  status.added = ADD;
  const encText = (t) => {
    if (hasAdded(t)) { let ids = tcache.get(t); if (!ids) { ids = Array.from(tok.encode(t, { add_special_tokens: false }), Number); if (tcache.size >= 20000) tcache.clear(); tcache.set(t, ids); } status.whole_text++; return ids; }
    const out = []; for (const w of t.split(' ')) { if (!w.length) continue; for (const x of encChunk(w)) out.push(x); } return out; };
  const fb = (why, args) => { status.original++; if (status.fallbacks.length < 50) status.fallbacks.push(why); return orig(...args); };
  tok._call = function (text, opts = {}, ...more) {
    const args = [text, opts, ...more];
    try {
      if (more.length) return fb('extra arguments', args);
      const { text_pair = null, padding = false, truncation = null, ...rest } = opts || {};
      if (Object.keys(rest).length) return fb('options ' + Object.keys(rest).join(','), args);
      // E806a: the original pads 'longest' to model_max_length (not to the longest row) → only true / false here
      if (!(padding === true || padding === false)) return fb('padding ' + padding, args);
      if (!(truncation === true || truncation === false || truncation === null)) return fb('truncation ' + truncation, args);
      const single = !Array.isArray(text);
      const A = single ? [text] : text, B = text_pair === null ? null : (Array.isArray(text_pair) ? text_pair : [text_pair]);
      if (!A.length || A.length > 64 || A.some((t) => typeof t !== 'string') || (B && (B.length !== A.length || B.some((t) => typeof t !== 'string')))) return fb('input shape', args);
      if (!single && B && !Array.isArray(text_pair)) return fb('pair shape', args);
      if (A.length > 1 && padding === false) return fb('batch without padding', args);
      const rows = [];
      for (let i = 0; i < A.length; i++) {
        if (!A[i].trim() || (B && !B[i].trim())) return fb('empty text', args);
        const ia = encText(A[i]); let row, tt;
        if (B) { const ib = encText(B[i]); row = [CLS, ...ia, SEP, ...ib, SEP]; tt = new Array(ia.length + 2).fill(0).concat(new Array(ib.length + 1).fill(1)); }
        else { row = [CLS, ...ia, SEP]; tt = new Array(row.length).fill(0); }
        if (row.length > MAX) { if (truncation !== true) return fb('over max without truncation: true', args); row = row.slice(0, MAX); tt = tt.slice(0, MAX); }
        rows.push([row, tt]);
      }
      const S = Math.max(...rows.map((r) => r[0].length)), n = rows.length;
      const ids = new BigInt64Array(n * S), am = new BigInt64Array(n * S), ty = new BigInt64Array(n * S);
      if (PAD !== 0) ids.fill(BigInt(PAD));
      rows.forEach(([r, t], b) => { for (let j = 0; j < r.length; j++) { ids[b * S + j] = BigInt(r[j]); am[b * S + j] = 1n; ty[b * S + j] = BigInt(t[j]); } });
      status.fast++; status.cache_size = cache.size;
      return { input_ids: new T.Tensor('int64', ids, [n, S]), attention_mask: new T.Tensor('int64', am, [n, S]), token_type_ids: new T.Tensor('int64', ty, [n, S]) };
    } catch (e) { return fb('fast path failed: ' + String(e && e.message || e).slice(0, 160), args); }
  };
  tok.tinyfused = status;
  return status;
}

// kokoro_g2p.js — text → Kokoro-82M input ids, GPL-free (no eSpeak). Entry point of the tinyfused Misaki port.
// SPDX-License-Identifier: MIT AND Apache-2.0
// Pipeline = hexgrad/kokoro KPipeline English path (kokoro/pipeline.py @ main, sha256 499982bb…, Apache-2.0):
//   paragraphs = text.strip() split on /\n+/; G2P per paragraph (misaki 0.8.1 port, misaki_en.js); en_tokenize
//   chunking at ≤ 510 phoneme code points with waterfall_last (['!.?…', ':;', ',—'], bumps [')', '”']); a chunk still
//   > 510 is cut to 510 (as upstream, with a warning in the result); ids = [0, …vocab ids…, 0].
// Differences from upstream Kokoro: the OOV fallback is the rule-based port (fallback_en.js, piece mode) instead of
// eSpeak; mode 'exact' = fallback None (the gated mode: byte-exact vs pinned Python misaki 0.8.1 goldens).
import { SpacyTokenizer } from './spacy_tok.js';
import { SpacyTagger, BASE_NORMS } from './spacy_tagger_v3.js';   // E702 blocked maxout + E847 pad-row pruning (bitwise)
import { G2P, KOKORO_VOCAB } from './misaki_en.js';
import { RuleFallback } from './fallback_en.js';

export const DEFAULTS = Object.freeze({
  misaki: 'https://cdn.jsdelivr.net/gh/hexgrad/misaki@e409fa7/misaki/data/',
  // the two settings of Request 16:24 (humans' decision pending): weights revision + norm mode
  spacy: 'https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f8155286360bf5486fe399e2738d1df7ded2/', // 3.7.1
  normMode: 'lex',
  mode: 'fallback',        // 'fallback' (default) | 'exact'
  fallbackMode: 'piece',   // 'piece' (E222 default) | 'run' (Python / Swift semantics)
});
const MAX_PS = 510;
// SHA-256 of Misaki's lexicons at commit e409fa7 (GitHub raw bytes = jsDelivr's mirror). Every lexicon is checked
// against these, from the default host or from a self-hosted `misaki` base, before it is parsed: the files are data,
// not code, but a swapped file would silently change the phonemes.
export const LEXICON_SHA256 = Object.freeze({
  'us_gold.json': '3ed67b43ca9edfab383f8fc4d8dcc4e6ab8a3671c0f4403198afe56d5115e0bb',
  'us_silver.json': '43807d1b734a19c8543e38dda924c52a04356b13cbb5cb1c16661ba0337df08d',
  'gb_gold.json': '005c475170576f42251d4cdabcf48da6f7789669e4b35614f28bd33c2a594a81',
  'gb_silver.json': 'e35d8da0684658b39df549b10c70c715627eaee3cea2b556fc25d5346f739d81',
});
const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
// Returns the parsed lexicon and whether its digest was checked (crypto.subtle is missing outside secure contexts).
export async function fetchLexicon(base, file, fetchImpl = fetch) {
  const r = await fetchImpl(base + file);
  if (!r.ok) throw new Error(`kokoro_g2p: lexicon ${file} HTTP ${r.status}`);
  const bytes = await r.arrayBuffer();
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  let verified = false;
  if (subtle) {
    const got = hex(await subtle.digest('SHA-256', bytes));
    if (got !== LEXICON_SHA256[file]) throw new Error(`kokoro_g2p: lexicon ${file} sha256 ${got} differs from the pinned ${LEXICON_SHA256[file]}`);
    verified = true;
  }
  return { lexicon: JSON.parse(new TextDecoder().decode(bytes)), verified };
}
const plen = s => [...s].length;

export const dialectOfVoice = v => { const c = String(v || '')[0]; if (c === 'a') return 'us'; if (c === 'b') return 'gb'; throw new Error(`kokoro_g2p: voice "${v}" is not English (a* = US, b* = GB)`); };

export function toIds(ps) { const ids = [0]; for (const c of ps) { const i = KOKORO_VOCAB[c]; if (i !== undefined) ids.push(i); } ids.push(0); return ids; }
export function unmapped(ps) { const u = new Set(); for (const c of ps) if (KOKORO_VOCAB[c] === undefined && !/\s/u.test(c)) u.add(c); return [...u]; }

// --- hexgrad/kokoro pipeline.py, ported verbatim (code-point lengths = Python len) ---
const tokensToPs = toks => toks.map(t => (t.phonemes ?? '') + (t.whitespace ? ' ' : '')).join('').trim();
// whitespace after the chunk's last phoneme (tokens after it may carry empty phonemes, e.g. '*'): E227 rejoin flag
const trailingWs = toks => { for (let i = toks.length - 1; i >= 0; i--) { if (toks[i].whitespace) return true; if (toks[i].phonemes) return false; } return false; };
const tokensToText = toks => toks.map(t => t.text + t.whitespace).join('').trim();
function waterfallLast(tokens, nextCount, waterfall = ['!.?…', ':;', ',—'], bumps = [')', '”']) {
  for (const w of waterfall) {
    const set = new Set([...w]);
    let z = null; for (let i = tokens.length - 1; i >= 0; i--) if (set.has(tokens[i].phonemes)) { z = i; break; }
    if (z === null) continue;
    z += 1;
    if (z < tokens.length && bumps.includes(tokens[z].phonemes)) z += 1;
    if (nextCount - plen(tokensToPs(tokens.slice(0, z))) <= MAX_PS) return z;
  }
  return tokens.length;
}
export function* enTokenize(tokens) {
  let tks = [], pcount = 0;
  for (const t of tokens) {
    t.phonemes = t.phonemes ?? '';
    let nextPs = t.phonemes + (t.whitespace ? ' ' : '');
    const nextPcount = pcount + plen(nextPs.replace(/\s+$/u, ''));
    if (nextPcount > MAX_PS) {
      const z = waterfallLast(tks, nextPcount);
      yield [tokensToText(tks.slice(0, z)), tokensToPs(tks.slice(0, z)), tks.slice(0, z)];
      tks = tks.slice(z);
      pcount = plen(tokensToPs(tks));
      if (!tks.length) nextPs = nextPs.replace(/^\s+/u, '');
    }
    tks.push(t);
    pcount += plen(nextPs);
  }
  if (tks.length) yield [tokensToText(tks), tokensToPs(tks), tks];
}

export class KokoroG2P {
  static async load(opts = {}) {
    const o = { ...DEFAULTS, ...opts };
    const dialect = o.dialect || dialectOfVoice(o.voice || 'af');
    const t0 = performance.now();
    const pre = dialect === 'gb' ? 'gb' : 'us';
    const [lex, tok, tagger] = await Promise.all([
      Promise.all([`${pre}_gold.json`, `${pre}_silver.json`].map((f) => fetchLexicon(o.misaki, f))),
      SpacyTokenizer.load(o.spacy + 'tokenizer'),
      SpacyTagger.load(o.spacy, BASE_NORMS),
    ]);
    tagger.normMode = o.normMode;
    const g = new KokoroG2P({ ...o, dialect }, lex.map((x) => x.lexicon), tok, tagger, performance.now() - t0);
    g.lexiconVerified = lex.every((x) => x.verified);
    return g;
  }
  constructor(o, lex, tok, tagger, loadMs) {
    this.config = { dialect: o.dialect, mode: o.mode, fallbackMode: o.fallbackMode, spacy: o.spacy, normMode: o.normMode, misaki: o.misaki };
    this.loadMs = loadMs;
    const nlp = text => { const tk = tok.tokenize(text); const { tags } = tagger.tag(tk); return tk.map((x, i) => ({ text: x.text, ws: x.ws, tag: tags[i] })); };
    const british = o.dialect === 'gb';
    const fallback = o.mode === 'exact' ? null : new RuleFallback({ british, gbGoat: british });
    this.g2p = new G2P({ british, gold: lex[0], silver: lex[1], nlp, fallback, fallbackMode: o.fallbackMode });
  }
  // whole-text phonemes of one paragraph = the gated output (misaki G2P __call__)
  phonemizeParagraph(text) { return this.g2p.call(text); }
  // Kokoro's text path: [{text, phonemes, ids, truncated}] per chunk; warnings for unmapped characters / cuts
  // { stream: true } (tinyfused deviation, for time to first audio): the WHOLE-paragraph tokens (gated phonemes) are
  // also cut after every sentence-final token (phonemes in '!.?…', plus a following ')' / '”'), then each sentence
  // goes through upstream's ≤ 510 chunking; the chunks rejoin to the same phoneme string (asserted in E227).
  // A run of sentence-final tokens ("?!", "!!!", ". . .") and following ')' / '”' / whitespace-only tokens stays with
  // the sentence it ends (no punctuation-only chunk). { debug: true } adds .tokens (the chunk's token objects) and
  // .paraTokens (the paragraph's whole token list, on the first chunk of each paragraph) for E227's partition check.
  chunks(text, { stream = false, debug = false } = {}) {
    const out = [];
    const paras = String(text).trim().split(/\n+/u);
    const isEnd = t => { const p = t.phonemes ?? ''; return !!p && [...p].every(c => '!.?…'.includes(c)); };
    const isTail = t => isEnd(t) || [')', '”'].includes(t.phonemes) || !(t.phonemes ?? '').trim();
    const sentences = tokens => {
      if (!stream) return [tokens];
      const groups = []; let cur = [];
      // E228: no cut when the next token with phonemes starts with a lowercase letter or a digit (“Stop!” she said,
      // approx. 5, Yahoo! is) — a skipped cut only makes a chunk longer.
      const nextStartsLower = j => { for (; j < tokens.length; j++) { if (!(tokens[j].phonemes ?? '').trim()) continue; return /^[\p{Ll}\p{Nd}]/u.test(tokens[j].text); } return false; };
      for (let i = 0; i < tokens.length; i++) {
        cur.push(tokens[i]);
        if (isEnd(tokens[i])) {
          while (i + 1 < tokens.length && isTail(tokens[i + 1])) cur.push(tokens[++i]);
          if (nextStartsLower(i + 1)) continue;
          groups.push(cur); cur = [];
        }
      }
      if (cur.length) groups.push(cur);
      // E227 fix (run 4): a group with no spoken phonemes ("(??!!).", "..", ":") joins the PREVIOUS group (its
      // whitespace stays on that chunk's last token); at the start of a paragraph it joins the next group.
      // E228: "spoken" = at least one phoneme character that maps to a Kokoro id and is not punctuation.
      const spoken = gr => gr.some(t => [...(t.phonemes ?? '')].some(c => KOKORO_VOCAB[c] !== undefined && !/[\s;:,.!?—…"“”()\-]/u.test(c)));
      const merged = []; let carry = [];
      for (const gr of groups) {
        if (!spoken(gr)) { if (merged.length) merged[merged.length - 1].push(...gr); else carry.push(...gr); continue; }
        merged.push([...carry, ...gr]); carry = [];
      }
      if (carry.length) merged.push(carry);
      return merged;
    };
    paras.forEach((para, index) => {
      if (!para.trim()) return;
      const [, tokens0] = this.g2p.call(para);
      let first = true;
      for (const tokens of sentences(tokens0)) for (let [gs, ps, tks] of enTokenize(tokens)) {
        if (!ps) { if (debug) out.push({ empty: true, tokens: tks, paragraph: index, ...(first ? { paraTokens: tokens0 } : {}) }); first = false; continue; }
        let truncated = false;
        if (plen(ps) > MAX_PS) { ps = [...ps].slice(0, MAX_PS).join(''); truncated = true; }
        const c = { text: gs, phonemes: ps, ids: toIds(ps), truncated, paragraph: index, unmapped: unmapped(ps), lastWs: trailingWs(tks) };
        if (debug) { c.tokens = tks; if (first) c.paraTokens = tokens0; }
        first = false;
        out.push(c);
      }
    });
    return out;
  }
}

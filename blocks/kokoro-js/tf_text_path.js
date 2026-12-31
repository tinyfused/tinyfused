// SPDX-License-Identifier: MIT
// The GPL-free text path of @tinyfused/kokoro (moved out of tf_kokoro_032.js so node tests can drive it).
import { KokoroG2P } from './kokoro_g2p_v2.js';   // E702 + E847 (tagger v3, bitwise = v2)
import { BartG2P } from './bart_g2p.js';

// Text path: Misaki (fallback mode) + BART for unknown words (contraction / letterless pieces routed to the rule
// fallback, E655b). One G2P per dialect, loaded on first use; BART shared, with one word cache per dialect.
export class TextPath {
  constructor(opts = {}) {
    this.opts = opts; this.g2p = new Map(); this.bart = null; this.bartCaches = { us: new Map(), gb: new Map() };
    this.status = { bart: opts.bart === false ? 'off: tinyfused.bart is false' : 'not loaded' };   // live; exposed as .tinyfused.text
  }
  dialect(lang) { return lang === 'b' ? 'gb' : 'us'; }
  load(lang) {
    const d = this.dialect(lang);
    if (!this.g2p.has(d)) this.g2p.set(d, KokoroG2P.load({ dialect: d, mode: 'fallback', ...(this.opts.lexicon ? { misaki: String(this.opts.lexicon).replace(/\/?$/, '/') } : {}) }).catch((e) => { this.g2p.delete(d); throw e; }));
    // 0.3.4 (E939): BART is an optional refinement for unknown words. If it cannot load (e.g. a bundler that does not
    // emit ONNX Runtime's wasm glue, E924), the call does not throw: unknown words use Misaki's rule fallback (the
    // B = null path below), reported once by console.info and in .tinyfused.text.bart. Not retried in this instance.
    if (!this.bart && this.opts.bart !== false) {
      this.status.bart = 'loading';
      this.bart = BartG2P.load().then((b) => { this.status.bart = 'ok'; this.status.bart_ort = b.ort_entry; return b; }, (e) => {
        this.status.bart = 'unavailable: ' + String(e && e.message || e).slice(0, 200);
        console.info('tinyfused kokoro: BART G2P ' + this.status.bart + '; unknown words use the rule-based fallback');
        return null;
      });
    }
    return Promise.all([this.g2p.get(d), this.bart]);
  }
  // [{ text, phonemes, ids }] per chunk (Kokoro's own ≤ 510 chunking); stream = true cuts at sentence ends too.
  async chunks(text, lang, { stream = false } = {}) {
    const d = this.dialect(lang);
    const [g, B] = await this.load(lang);
    const rule = g.g2p.fallback;
    if (!B) return g.chunks(text, { stream });
    // E700: pass 1 and pass 2 tag the same paragraphs; spaCy tagging is 99 % of the text path (E698), so its result is
    // memoised for this call only. Exact: G2P.tokenize only reads nlp()'s {text, ws, tag} (copied into new MTokens).
    // The wrapper is installed only around each synchronous pass (like the fallback swap), never across an await.
    const nlp0 = g.g2p.nlp, memo = new Map();
    const memoNlp = (s) => { let r = memo.get(s); if (!r) { r = nlp0(s); memo.set(s, r); } return r; };
    const pass = (fb) => { g.g2p.fallback = fb; g.g2p.nlp = memoNlp; try { return g.chunks(text, { stream }); } finally { g.g2p.fallback = rule; g.g2p.nlp = nlp0; } };
    const seen = new Set();
    pass({ call: (tok) => { seen.add(tok.text); return rule.call(tok); } });
    const cache = this.bartCaches[d];
    try {
      await B.prepare([...seen], d === 'gb', cache);
    } catch (e) { // for example a runtime that lost its GPU device in the middle of a run
      this.status.bart = 'failed: ' + String(e && e.message || e).slice(0, 200);
      console.info('tinyfused kokoro: BART G2P ' + this.status.bart + '; the unknown words of this text use the rule-based fallback');
      return g.chunks(text, { stream });
    }
    this.status.bart = 'ok';
    return pass(B.fallback(rule, { route: true, cache }));
  }
}

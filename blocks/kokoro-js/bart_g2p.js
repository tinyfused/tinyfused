// bart_g2p.js (E655, dev, NOT on the publish list): GPL-free unknown-word fallback for Misaki.
// SPDX-License-Identifier: MIT
// Model: cisco-ai/mini-bart-g2p (Apache-2.0; BART 3+3 layers, d 256, vocab 103; char in -> ARPAbet + stress out;
// trained on CMUdict + Librispeech alignments per its card). Run with ONNX Runtime Web (WASM), greedy decode,
// no KV cache (decoder_model.onnx has none; <= 20 output tokens, the card's max length).
// ARPAbet -> Misaki US alphabet: stress mark (ˈ 1, ˌ 2) before the vowel, AH0 ə / AH1-2 ʌ, ER0 əɹ / ER1-2 ɜɹ,
// diphthongs as Misaki's capitals (EY A, AY I, AW W, OY Y, OW O). GB: the E233 post-map (l2s_en.js).
// 0.3.2-dev (run 158, E856 / E858): revision pinned (was 'main'; = main's commit on 2026-11-28, checked bytewise by
// e858.js); ONNX Runtime Web from the declared dependency (package.json "onnxruntime-web": "1.22.0", subpath ./wasm),
// not from jsDelivr at run time; its .wasm files are resolved by ORT itself (next to its module) unless the app sets
// ort.env.wasm.wasmPaths.
import { ortTurn } from './kokoro_front.js';
const REPO = 'cisco-ai/mini-bart-g2p', REV = '0fbbf8c590f9db920939a2bc4befbaac26eebc4c';
const URL_ = (f) => `https://huggingface.co/${REPO}/resolve/${REV}/${f}`;
export const BART_REPO = REPO, BART_REV = REV;
const VOWEL = { AA: 'ɑ', AE: 'æ', AO: 'ɔ', AW: 'W', AY: 'I', EH: 'ɛ', EY: 'A', IH: 'ɪ', IY: 'i', OW: 'O', OY: 'Y', UH: 'ʊ', UW: 'u' };
const CONS = { B: 'b', CH: 'ʧ', D: 'd', DH: 'ð', F: 'f', G: 'ɡ', HH: 'h', JH: 'ʤ', K: 'k', L: 'l', M: 'm', N: 'n', NG: 'ŋ',
  P: 'p', R: 'ɹ', S: 's', SH: 'ʃ', T: 't', TH: 'θ', V: 'v', W: 'w', Y: 'j', Z: 'z', ZH: 'ʒ' };
export function arpaToMisaki(tokens, unmapped = null) {
  let out = '';
  for (const t of tokens) {
    const m = /^([A-Z]+)([012])?$/.exec(t);
    if (!m) { if (unmapped) unmapped[t] = (unmapped[t] || 0) + 1; continue; }
    const [, p, s] = m, mark = s === '1' ? 'ˈ' : s === '2' ? 'ˌ' : '';
    if (s !== undefined) {
      if (p === 'AH') out += mark + (s === '0' ? 'ə' : 'ʌ');
      else if (p === 'ER') out += s === '0' ? 'əɹ' : mark + 'ɜɹ';
      else if (VOWEL[p]) out += mark + VOWEL[p];
      else if (unmapped) unmapped[t] = (unmapped[t] || 0) + 1;
    } else if (CONS[p]) out += CONS[p];
    else if (unmapped) unmapped[t] = (unmapped[t] || 0) + 1;
  }
  return out;
}
export const gbPost = (s) => s.replaceAll('ɜɹ', 'ɜː').replaceAll('ɑɹ', 'ɑː').replaceAll('ɔɹ', 'ɔː').replaceAll('əɹ', 'ə').replaceAll('O', 'Q').replaceAll('æ', 'a');

// The main entry is the runtime of the front part (kokoro_front.js) too, so both take turns there.
const turnOf = (entry) => (entry === 'onnxruntime-web' ? ortTurn : (task) => task());

export class BartG2P {
  // 0.3.4 (E939 / E941): ORT entry chain. First 'onnxruntime-web/wasm' (11.2 MB plain wasm; works unbundled and from a
  // CDN import map — unchanged from 0.3.3). Its 1.22.0 entry does not inline the wasm glue (.mjs), which bundlers such
  // as Vite do not emit (E924) → session creation fails → second try 'onnxruntime-web' (main entry: glue inlined, jsep
  // wasm 21.9 MB emitted by the bundler). Both give identical ARPAbet on the 62-word list (Vite test, E939).
  // Literal specifiers so bundlers see both. Model bytes are fetched once.
  static async load() {
    const t0 = performance.now();
    const [tok, enc, dec] = await Promise.all([
      fetch(URL_('tokenizer.json')).then(r => r.json()),
      fetch(URL_('onnx/encoder_model.onnx')).then(r => r.arrayBuffer()),
      fetch(URL_('onnx/decoder_model.onnx')).then(r => r.arrayBuffer())]);
    const o = { executionProviders: ['wasm'] };
    const entries = [['onnxruntime-web/wasm', () => import('onnxruntime-web/wasm')], ['onnxruntime-web', () => import('onnxruntime-web')]];
    const errs = [];
    let ort = null, es = null, ds = null, entry = null;
    for (const [name, imp] of entries) {
      try {
        const m = await imp();
        m.env.wasm.numThreads = 1;
        // ORT copies the model bytes into its own heap, so the same buffers can be offered to the next entry
        const create = (bytes) => turnOf(name)(() => m.InferenceSession.create(new Uint8Array(bytes), o));
        es = await create(enc); ds = await create(dec);
        ort = m; entry = name; break;
      } catch (e) { errs.push(name + ': ' + String(e && e.message || e).slice(0, 300)); es = ds = null; }
    }
    if (!ort) throw new Error('BART: no ONNX Runtime entry worked (' + errs.join(' | ') + ')');
    const b = new BartG2P();
    b.ort = ort; b.ort_entry = entry; b.ort_errors = errs; b.vocab = tok.model.vocab; b.inv = Object.fromEntries(Object.entries(b.vocab).map(([k, v]) => [v, k]));
    b.bytes = enc.byteLength + dec.byteLength;
    b.enc = es; b.dec = ds;
    b.load_ms = performance.now() - t0; b.unmapped = {}; b.calls = 0; b.ms = 0;
    b.io = { enc_in: b.enc.inputNames, enc_out: b.enc.outputNames, dec_in: b.dec.inputNames, dec_out: b.dec.outputNames };
    return b;
  }
  _i64(a, dims) { return new this.ort.Tensor('int64', BigInt64Array.from(a.map(BigInt)), dims); }
  // word -> ARPAbet token list (greedy); input = <s> chars </s> (RobertaProcessing, lowercase, one char per token)
  async arpa(word) {
    const chars = [...String(word).toLowerCase()].filter(c => c in this.vocab && /[a-z'\-.]/.test(c));
    if (!chars.length) return [];
    const t0 = performance.now();
    const ids = [0, ...chars.map(c => this.vocab[c]), 2], L = ids.length;
    const mask = this._i64(new Array(L).fill(1), [1, L]);
    const ef = {}; for (const n of this.enc.inputNames) ef[n] = /mask/.test(n) ? mask : this._i64(ids, [1, L]);
    const hs = (await turnOf(this.ort_entry)(() => this.enc.run(ef)))[this.enc.outputNames[0]];
    const out = [2];
    for (let step = 0; step < 20; step++) {
      const df = {};
      for (const n of this.dec.inputNames) df[n] = /hidden/.test(n) ? hs : /mask/.test(n) ? mask : this._i64(out, [1, out.length]);
      const lg = (await turnOf(this.ort_entry)(() => this.dec.run(df)))[this.dec.outputNames[0]];
      const V = lg.dims[2], base = (out.length - 1) * V, d = lg.data;
      let best = 0; for (let v = 1; v < V; v++) if (d[base + v] > d[base + best]) best = v;
      if (best === 2) break;
      out.push(best);
    }
    this.calls++; this.ms += performance.now() - t0;
    return out.slice(1).map(i => this.inv[i]).filter(t => t && !/^<.*>$/.test(t));
  }
  // `cache` (word -> phonemes) belongs to the caller: one per dialect, so concurrent dialects never share one.
  async prepare(words, british, cache) {
    for (const w of words) if (!cache.has(w)) {
      const parts = String(w).split(/[-]/).filter(Boolean); const ph = [];
      for (const p of parts) { const s = arpaToMisaki(await this.arpa(p), this.unmapped); if (s) ph.push(s); }
      const s = ph.join(' '); cache.set(w, s ? (british ? gbPost(s) : s) : '');
    }
  }
  // E655b: route = true sends contraction-suffix pieces ('ve, nt, n't, 'll, 're, 's, 'd, 'm, 't — what Misaki's
  // tokenizer leaves when it splits a contraction it does not know) and pieces without letters to the rule fallback
  // instead of BART (E655 saw 've' → vˈi). Default off = E655's A4 exactly.
  fallback(backup, { route = false, cache } = {}) {
    return { call: (token) => {
      if (route && isRuleRouted(token.text)) { this.routed = (this.routed || 0) + 1; return backup.call(token); }
      const s = cache.get(token.text); return s ? [s, 2] : backup.call(token); } };
  }
}
export function isRuleRouted(t) { return !/\p{L}/u.test(String(t)) || /^['’]?(ve|nt|n['’]t|ll|re|s|d|m|t)$/i.test(String(t)); }

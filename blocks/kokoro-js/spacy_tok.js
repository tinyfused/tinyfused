// spacy_tok.js — a JS port of spaCy's rule-based Tokenizer (spacy/tokenizer.pyx, v3.7.5, MIT licence,
// SPDX-License-Identifier: MIT
// (c) Explosion AI), driven by the serialized `tokenizer` file of en_core_web_sm (MIT) loaded at runtime.
// Port of: _tokenize_affixes, _split_affixes, _attach_tokens, _apply_special_cases (faster_heuristics matcher).
// The per-span cache of the original only saves time; it does not change results, so it is not ported.
// Python `re` patterns are converted to JS /u regexes by pyre2js() below.
import { unpack } from './msgpack_mini.js';

const SYNTAX = new Set('^$\\.*+?()[]{}|/'.split(''));
// Python re (str patterns) is Unicode-aware: \w = [\p{L}\p{N}_], \d = \p{Nd}; JS /u keeps them ASCII.
export function pyre2js(src) {
  let flags = 'u';
  let s = src;
  for (;;) {
    const m = /^\(\?([aiLmsux]+)\)/.exec(s);
    if (!m) break;
    if (m[1].includes('i')) flags += 'i';
    s = s.slice(m[0].length);
  }
  let out = '', inClass = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === '\\') {
      const n = s[i + 1];
      if (n === 'U') { out += '\\u{' + s.slice(i + 2, i + 10).replace(/^0+/, '') + '}'; i += 9; continue; }
      if (n === 'u') { out += '\\u' + s.slice(i + 2, i + 6); i += 5; continue; }
      if (n === 'x') { out += '\\x' + s.slice(i + 2, i + 4); i += 3; continue; }
      if (n === 'w') { out += inClass ? '\\p{L}\\p{N}_' : '[\\p{L}\\p{N}_]'; i++; continue; }
      if (n === 'W') { if (inClass) throw new Error('\\W in class unsupported'); out += '[^\\p{L}\\p{N}_]'; i++; continue; }
      if (n === 'd') { out += '\\p{Nd}'; i++; continue; }
      if (n === 'D') { if (inClass) throw new Error('\\D in class unsupported'); out += '\\P{Nd}'; i++; continue; }
      if (/[sSbBnrtfv0-9]/.test(n)) { out += '\\' + n; i++; continue; }
      if (SYNTAX.has(n) || (inClass && n === '-')) { out += '\\' + n; i++; continue; }
      out += n; i++; continue; // identity escape (\' \! \" \- outside a class, …) → literal
    }
    if (inClass) {
      if (c === ']') inClass = false;
      out += c;
      continue;
    }
    if (c === '[') {
      inClass = true; out += c;
      if (s[i + 1] === '^') { out += '^'; i++; }
      if (s[i + 1] === ']') { out += '\\]'; i++; } // leading ']' is literal in Python
      continue;
    }
    if (c === '{' && !/^\{\d*,?\d*\}/.test(s.slice(i))) { out += '\\{'; continue; }
    if (c === '}' && !/\{\d*,?\d*$/.test(out)) { out += '\\}'; continue; }
    out += c;
  }
  return new RegExp(out, flags);
}

const isSpacePy = ch => /^\s$/u.test(ch); // str.isspace ≈ JS \s (both Unicode White_Space-based)

export class SpacyTokenizer {
  static async load(url) {
    const buf = new Uint8Array(await (await fetch(url)).arrayBuffer());
    const td = new TextDecoder();
    const deep = v => v instanceof Uint8Array ? td.decode(v) : Array.isArray(v) ? v.map(deep)
      : v instanceof Map ? Object.fromEntries([...v].map(([k, x]) => [k instanceof Uint8Array ? td.decode(k) : String(k), deep(x)]))
      : (v && typeof v === 'object') ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, deep(x)])) : v;
    const d = deep(unpack(buf)); // msgpack_mini (local) replaces the @msgpack/msgpack CDN import (run 28)
    return new SpacyTokenizer(d);
  }
  constructor(d) {
    this.prefixRe = d.prefix_search ? pyre2js(d.prefix_search) : null;
    this.suffixRe = d.suffix_search ? pyre2js(d.suffix_search) : null;
    const inf = d.infix_finditer ? pyre2js(d.infix_finditer) : null;
    this.infixRe = inf ? new RegExp(inf.source, inf.flags + 'g') : null;
    this.tokenMatch = d.token_match ? pyre2js(d.token_match) : null;
    const um = d.url_match ? pyre2js(d.url_match) : null;
    this.urlRe = um ? new RegExp(um.source, um.flags + 'y') : null; // re.match = anchored at 0
    this.fasterHeuristics = d.faster_heuristics !== false;
    // exceptions: { chunk: [{65: ORTH, 67: NORM}, ...] }
    const exc = typeof d.exceptions === 'string' ? JSON.parse(d.exceptions) : d.exceptions;
    this.specials = new Map();
    for (const [k, subs] of Object.entries(exc)) this.specials.set(k, subs.map(s => ({ orth: s['65'] ?? s.ORTH, norm: s['67'] ?? s.NORM ?? null })));
    this.counts = { specials: this.specials.size };
    // _load_special_cases: sorted(special_cases.items()); matcher patterns for the faster-heuristics pass
    this.matcherPatterns = new Map(); // firstOrth -> [{chunk, orths}]
    const keys = [...this.specials.keys()].sort(pyStrCmp);
    let nm = 0;
    for (const k of keys) {
      if (!this.fasterHeuristics || this.findPrefix(k) || this.findInfix(k).length || this.findSuffix(k) || k.includes(' ')) {
        const orths = this._tokenizeAffixes(k, false).map(t => t.text);
        if (!orths.length) continue;
        if (!this.matcherPatterns.has(orths[0])) this.matcherPatterns.set(orths[0], []);
        this.matcherPatterns.get(orths[0]).push({ chunk: k, orths });
        nm++;
      }
    }
    this.counts.matcher = nm;
  }
  findPrefix(s) { if (!this.prefixRe) return 0; const m = this.prefixRe.exec(s); return m ? m[0].length : 0; }
  findSuffix(s) { if (!this.suffixRe) return 0; const m = this.suffixRe.exec(s); return m ? m[0].length : 0; }
  findInfix(s) { if (!this.infixRe) return []; this.infixRe.lastIndex = 0; return [...s.matchAll(this.infixRe)].map(m => [m.index, m.index + m[0].length]); }
  urlMatch(s) { if (!this.urlRe) return false; this.urlRe.lastIndex = 0; return this.urlRe.test(s); }
  tokMatch(s) { if (!this.tokenMatch) return false; const r = new RegExp(this.tokenMatch.source, this.tokenMatch.flags + 'y'); return r.test(s); }

  // returns [{text, ws, norm}] — ws = '' or ' '
  tokenize(text) {
    const doc = this._tokenizeAffixes(text, true);
    return this._applySpecialCases(doc);
  }
  _tokenizeAffixes(string, withSpecial) {
    const doc = [];
    const chars = [...string]; // Python indexes by code point
    if (!chars.length) return doc;
    let i = 0, start = 0;
    let inWs = isSpacePy(chars[0]);
    for (const uc of chars) {
      if (isSpacePy(uc) !== inWs) {
        if (start < i) this._span(doc, chars.slice(start, i).join(''), withSpecial);
        if (uc === ' ') { if (doc.length) doc[doc.length - 1].ws = ' '; start = i + 1; }
        else start = i;
        inWs = !inWs;
      }
      i++;
    }
    if (start < i) {
      this._span(doc, chars.slice(start).join(''), withSpecial);
      doc[doc.length - 1].ws = (chars[chars.length - 1] === ' ' && !inWs) ? ' ' : '';
    }
    return doc;
  }
  _push(doc, text, norm = null) { doc.push({ text, ws: '', norm }); }
  _span(doc, span, withSpecial) {
    if (withSpecial && this.specials.has(span)) { for (const t of this.specials.get(span)) this._push(doc, t.orth, t.norm); return; }
    const prefixes = [], suffixes = [];
    span = this._splitAffixes(span, prefixes, suffixes, withSpecial);
    this._attach(doc, span, prefixes, suffixes, withSpecial);
  }
  _splitAffixes(string, prefixes, suffixes, withSpecial) {
    let lastSize = -1;
    const len = s => [...s].length;
    while (string && len(string) !== lastSize) {
      if (this.tokenMatch && this.tokMatch(string)) break;
      if (withSpecial && this.specials.has(string)) break;
      lastSize = len(string);
      const preLen = this.findPrefix(string); // JS lengths are UTF-16; slices below use the same units
      let prefix, minusPre, suffix, minusSuf;
      if (preLen !== 0) {
        prefix = string.slice(0, preLen); minusPre = string.slice(preLen);
        if (minusPre && withSpecial && this.specials.has(minusPre)) { string = minusPre; prefixes.push(prefix); break; }
      }
      const sufLen = this.findSuffix(string.slice(preLen));
      if (sufLen !== 0) {
        suffix = string.slice(string.length - sufLen); minusSuf = string.slice(0, string.length - sufLen);
        if (minusSuf && withSpecial && this.specials.has(minusSuf)) { string = minusSuf; suffixes.push(suffix); break; }
      }
      if (preLen && sufLen && (preLen + sufLen) <= string.length) {
        string = string.slice(preLen, string.length - sufLen); prefixes.push(prefix); suffixes.push(suffix);
      } else if (preLen) { string = minusPre; prefixes.push(prefix); }
      else if (sufLen) { string = minusSuf; suffixes.push(suffix); }
    }
    return string;
  }
  _attach(doc, string, prefixes, suffixes, withSpecial) {
    for (const p of prefixes) this._push(doc, p);
    if (string) {
      if (withSpecial && this.specials.has(string)) { for (const t of this.specials.get(string)) this._push(doc, t.orth, t.norm); }
      else if ((this.tokenMatch && this.tokMatch(string)) || this.urlMatch(string)) this._push(doc, string);
      else {
        const matches = this.findInfix(string);
        if (!matches.length) this._push(doc, string);
        else {
          let start = 0; const startBefore = 0;
          for (const [is, ie] of matches) {
            if (is === startBefore) continue;
            if (is !== start) this._push(doc, string.slice(start, is));
            if (is !== ie) this._push(doc, string.slice(is, ie));
            start = ie;
          }
          const rest = string.slice(start);
          if (rest) this._push(doc, rest);
        }
      }
    }
    for (let k = suffixes.length - 1; k >= 0; k--) this._push(doc, suffixes[k]);
  }
  _applySpecialCases(doc) {
    const matches = [];
    for (let s = 0; s < doc.length; s++) {
      const cands = this.matcherPatterns.get(doc[s].text);
      if (!cands) continue;
      for (const { chunk, orths } of cands) {
        if (s + orths.length > doc.length) continue;
        let ok = true;
        for (let k = 0; k < orths.length; k++) if (doc[s + k].text !== orths[k]) { ok = false; break; }
        if (ok) matches.push({ start: s, end: s + orths.length, chunk });
      }
    }
    if (!matches.length) return doc;
    // len_start_cmp: ascending length; equal length → descending start. Walk from the end.
    matches.sort((a, b) => (a.end - a.start) - (b.end - b.start) || (b.start - a.start));
    const seen = new Set(), filtered = [];
    for (let k = matches.length - 1; k >= 0; k--) {
      const m = matches[k];
      if (!seen.has(m.start) && !seen.has(m.end - 1)) filtered.push(m);
      for (let q = m.start; q < m.end; q++) seen.add(q);
    }
    filtered.sort((a, b) => a.start - b.start);
    const byStart = new Map(filtered.map(m => [m.start, m]));
    const out = [];
    for (let i = 0; i < doc.length;) {
      const m = byStart.get(i);
      if (!m) { out.push(doc[i]); i++; continue; }
      const spanText = doc.slice(m.start, m.end).map((t, k, a) => t.text + (k < a.length - 1 ? t.ws : '')).join('');
      const rule = this.specials.get(spanText);
      if (!rule) { for (let k = m.start; k < m.end; k++) out.push(doc[k]); }
      else {
        const finalWs = doc[m.end - 1].ws;
        rule.forEach((t, k) => out.push({ text: t.orth, ws: k === rule.length - 1 ? finalWs : '', norm: t.norm }));
      }
      i = m.end;
    }
    return out;
  }
}

// Python str ordering = code point order
export function pyStrCmp(a, b) {
  const A = [...a], B = [...b];
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const x = A[i].codePointAt(0), y = B[i].codePointAt(0);
    if (x !== y) return x - y;
  }
  return A.length - B.length;
}

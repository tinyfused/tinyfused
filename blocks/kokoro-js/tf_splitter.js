// tf_splitter.js — TextSplitterStream for @tinyfused/kokoro 0.3 (no kokoro-js dependency).
// SPDX-License-Identifier: Apache-2.0
// A port of kokoro-js 1.2.1's TextSplitterStream (src/splitter.js, Apache-2.0, (c) hexgrad / Xenova), re-expressed
// from its published build (dist/kokoro.js) with readable names; behaviour must match it sentence for sentence
// (gate E690 G6). Licence: Apache-2.0 for this file (see THIRD_PARTY_LICENSES.md); the rest of the package is MIT.

const isSentenceEnd = (c, newlineEnds = true) => '.!?…。？！'.includes(c) || (newlineEnds && c === '\n');

function tokenAt(s, i) { let j = i; while (j < s.length && !/\s/.test(s[j])) ++j; return s.substring(i, j); }

const ABBREVIATIONS = new Set(['mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'sgt', 'col', 'gen', 'rep', 'sen', 'gov', 'lt', 'maj',
  'capt', 'st', 'mt', 'etc', 'co', 'inc', 'ltd', 'dept', 'vs', 'p', 'pg', 'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep',
  'sept', 'oct', 'nov', 'dec', 'sun', 'mon', 'tu', 'tue', 'tues', 'wed', 'th', 'thu', 'thur', 'thurs', 'fri', 'sat']);
const isAbbreviation = (w) => ABBREVIATIONS.has(w.replace(/['’]s$/i, '').replace(/\.+$/, '').toLowerCase());

const CLOSE_TO_OPEN = new Map([[')', '('], [']', '['], ['}', '{'], ['》', '《'], ['〉', '〈'], ['›', '‹'], ['»', '«'],
  ['〉', '〈'], ['」', '「'], ['』', '『'], ['〕', '〔'], ['】', '【']]);
const OPENERS = new Set(CLOSE_TO_OPEN.values());

// Tracks open quotes / brackets; a sentence can only end while the stack is empty.
function updateStack(c, stack, i, s) {
  if (c === '"' || c === "'") {
    if (c === "'" && i > 0 && i < s.length - 1 && /[A-Za-z]/.test(s[i - 1]) && /[A-Za-z]/.test(s[i + 1])) return;  // apostrophe
    if (stack.length && stack.at(-1) === c) stack.pop(); else stack.push(c);
    return;
  }
  if (OPENERS.has(c)) { stack.push(c); return; }
  const open = CLOSE_TO_OPEN.get(c);
  if (open && stack.length && stack.at(-1) === open) stack.pop();
}

export class TextSplitterStream {
  constructor() { this._buffer = ''; this._sentences = []; this._resolver = null; this._closed = false; }
  push(...texts) { for (const t of texts) { this._buffer += t; this._process(); } }
  close() { if (this._closed) throw new Error('Stream is already closed.'); this._closed = true; this.flush(); }
  flush() { const s = this._buffer.trim(); if (s.length > 0) this._sentences.push(s); this._buffer = ''; this._resolve(); }
  _resolve() { if (this._resolver) { this._resolver(); this._resolver = null; } }
  _process() {
    let start = 0;
    const s = this._buffer, n = s.length;
    let i = 0;
    const stack = [];
    const extendEnd = (k) => {
      let end = k;
      while (end + 1 < n && isSentenceEnd(s[end + 1], false)) ++end;
      while (end + 1 < n && '"\')]}」』'.includes(s[end + 1])) ++end;
      let next = end + 1;
      while (next < n && /\s/.test(s[next])) ++next;
      return { end, nextNonSpace: next };
    };
    while (i < n) {
      const c = s[i];
      updateStack(c, stack, i, s);
      if (stack.length === 0 && isSentenceEnd(c)) {
        if (/(^|\n)\d+$/.test(s.slice(start, i))) { ++i; continue; }          // "1." list numbers
        const { end, nextNonSpace } = extendEnd(i);
        if (i === nextNonSpace - 1 && c !== '\n') { ++i; continue; }          // no whitespace after the mark
        if (nextNonSpace === n) break;                                       // boundary at the buffer end: wait for more
        let w = i - 1;
        while (w >= 0 && /\S/.test(s[w])) w--;
        w = Math.max(start, w + 1);
        const word = tokenAt(s, w);
        if (!word) { ++i; continue; }
        if ((/https?[,:]\/\//.test(word) || word.includes('@')) && !isSentenceEnd(word.at(-1))) { i = w + word.length; continue; }
        if (isAbbreviation(word)) { ++i; continue; }
        if (/^([A-Za-z]\.)+$/.test(word) && nextNonSpace < n && /[A-Z]/.test(s[nextNonSpace])) { ++i; continue; }  // initials
        if (c === '.' && nextNonSpace < n && /[a-z]/.test(s[nextNonSpace])) { ++i; continue; }
        const sentence = s.substring(start, end + 1).trim();
        if (sentence === '...' || sentence === '…') { ++i; continue; }
        if (sentence) this._sentences.push(sentence);
        i = start = end + 1;
      } else ++i;
    }
    this._buffer = s.substring(start);
    if (this._sentences.length > 0) this._resolve();
  }
  async *[Symbol.asyncIterator]() {
    if (this._resolver) throw new Error('Another iterator is already active.');
    for (;;) {
      if (this._sentences.length > 0) yield this._sentences.shift();
      else { if (this._closed) break; await new Promise((r) => { this._resolver = r; }); }
    }
  }
  [Symbol.iterator]() { this.flush(); const it = this._sentences[Symbol.iterator](); this._sentences = []; return it; }
  get sentences() { return this._sentences; }
}

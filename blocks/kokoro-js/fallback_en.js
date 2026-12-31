// fallback_en.js — JS port of the rule-based OOV fallback in MisakiSwift as vendored by LoudReader
// SPDX-License-Identifier: Apache-2.0
// (Sources/MisakiSwift/English/FallbackNetwork/EnglishFallbackNetwork.swift; MisakiSwift is Apache-2.0, the rule
// patch is LoudReader's). Same signature as misaki's fallback hook: fb(token) -> [phonemes, rating].
// Option gbGoat (default false = Swift-exact): in British mode map 'O' → 'Q' and 'æ' → 'a' (the Swift rules emit
// US symbols; misaki's GB vocab has Q / a instead). A deliberate deviation from Swift, found by E221 I3.
const ALLOWED = new Set('AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻbdfhijklmnpstuvwzðŋɡɹɾʃʒʤʧθˈˌ ');
const LETTER = { a: 'A', b: 'bi', c: 'si', d: 'di', e: 'i', f: 'ɛf', g: 'ʤi', h: 'Aʧ', i: 'I', j: 'ʤA', k: 'kA', l: 'ɛl',
  m: 'ɛm', n: 'ɛn', o: 'O', p: 'pi', q: 'kju', r: 'ɑɹ', s: 'ɛs', t: 'ti', u: 'ju', v: 'vi', w: 'dʌbᵊlju', x: 'ɛks', y: 'wI', z: 'zi' };
const isVowel = c => c === 'a' || c === 'e' || c === 'i' || c === 'o' || c === 'u' || c === 'y';
const isLetter = c => /^\p{L}$/u.test(c);

export class RuleFallback {
  constructor({ british = false, gbGoat = false } = {}) { this.british = british; this.gbGoat = gbGoat && british; }
  normalize(text) {
    // Swift: NFKC, then fold diacritics / width / case (en_US_POSIX), lowercased; keep a–z, '-', "'"; ’ ‘ ` → '
    const f = text.normalize('NFKC').normalize('NFD').replace(/\p{M}/gu, '').normalize('NFC').toLowerCase();
    let r = '';
    for (const c of f) { if ((c >= 'a' && c <= 'z') || c === '-' || c === "'") r += c; else if (c === '’' || c === '‘' || c === '`') r += "'"; }
    return r;
  }
  component(comp) {
    const ch = [...comp];
    if (ch.length === 1 && LETTER[ch[0]]) return LETTER[ch[0]];
    const B = this.british; let out = '', i = 0;
    const sub = (s, n) => (s >= 0 && s + n <= ch.length) ? ch.slice(s, s + n).join('') : null;
    while (i < ch.length) {
      if (i === 0) { const two = sub(i, 2); if (two === 'kn' || two === 'gn' || two === 'pn') { out += 'n'; i += 2; continue; } if (two === 'wr') { out += 'ɹ'; i += 2; continue; } if (two === 'ps') { out += 's'; i += 2; continue; } }
      const four = sub(i, 4);
      if (four === 'tion') { out += 'ʃən'; i += 4; continue; }
      if (four === 'sion') { out += 'ʒən'; i += 4; continue; }
      if (four === 'ture') { out += B ? 'ʧə' : 'ʧəɹ'; i += 4; continue; }
      if (four === 'eigh') { out += 'A'; i += 4; continue; }
      if (four === 'ough' || four === 'augh') { out += 'ɔ'; i += 4; continue; }
      const three = sub(i, 3);
      if (three === 'igh') { out += 'I'; i += 3; continue; }
      if (three === 'dge') { out += 'ʤ'; i += 3; continue; }
      const two = sub(i, 2);
      const T = { ph: 'f', sh: 'ʃ', ch: 'ʧ', th: 'θ', ng: 'ŋ', qu: 'kw', ck: 'k', ee: 'i', ea: 'i', oo: 'u', ai: 'A', ay: 'A', ei: 'A', ey: 'A',
        oa: 'O', oe: 'O', ow: 'W', ou: 'W', oi: 'Y', oy: 'Y', au: 'ɔ', aw: 'ɔ', er: B ? 'ə' : 'əɹ', ir: B ? 'ə' : 'əɹ', ur: B ? 'ə' : 'əɹ', ar: B ? 'ɑ' : 'ɑɹ', or: B ? 'ɔ' : 'ɔɹ' };
      if (two !== null && two in T) { out += T[two]; i += 2; continue; }
      const c = ch[i], prev = i > 0 ? ch[i - 1] : null, next = i + 1 < ch.length ? ch[i + 1] : null;
      if (prev !== null && prev === c && !isVowel(c)) { i += 1; continue; }
      if (c === 'e' && i === ch.length - 1 && i > 0 && prev !== null && !isVowel(prev)) { i += 1; continue; }
      switch (c) {
        case 'a': out += 'æ'; break; case 'e': out += 'ɛ'; break; case 'i': out += 'ɪ'; break; case 'o': out += 'ɑ'; break; case 'u': out += 'ʌ'; break;
        case 'y': out += (i === ch.length - 1 || (prev !== null && !isVowel(prev) && next === null)) ? 'i' : 'j'; break;
        case 'c': out += (next === 'e' || next === 'i' || next === 'y') ? 's' : 'k'; break;
        case 'g': out += (next === 'e' || next === 'i' || next === 'y') ? 'ʤ' : 'ɡ'; break;
        case 'j': out += 'ʤ'; break; case 'q': out += 'k'; break; case 'r': out += 'ɹ'; break; case 'x': out += 'ks'; break;
        case 'b': case 'd': case 'f': case 'h': case 'k': case 'l': case 'm': case 'n': case 'p': case 's': case 't': case 'v': case 'w': case 'z': out += c; break;
        default: break;
      }
      i += 1;
    }
    return out;
  }
  spellOut(text) { return [...text].filter(isLetter).map(c => LETTER[c]).filter(Boolean).join(' '); }
  call(token) {
    const n = this.normalize(token.text);
    if (!n) return ['', 2];
    const comps = n.split(/[^\p{L}]+/u).filter(Boolean); // Swift: split(whereSeparator: !isLetter), empty pieces dropped
    if (!comps.length) return ['', 2];
    const ph = comps.map(c => this.component(c)).filter(Boolean).join(' ');
    let s = [...ph].filter(c => ALLOWED.has(c)).join('');
    if (!s) s = this.spellOut(n);
    if (this.gbGoat) s = s.replaceAll('O', 'Q').replaceAll('æ', 'a'); // E221 I3: misaki GB vocab has 'Q' / 'a', not 'O' / 'æ'
    return [s, 2];
  }
}

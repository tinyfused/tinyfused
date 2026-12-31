// misaki_en.js — JS port of misaki 0.8.1 (hexgrad/misaki, commit e409fa7, Apache-2.0) misaki/en.py + token.py,
// SPDX-License-Identifier: Apache-2.0
// English G2P, dictionary-only (fallback = None), bug-for-bug. The spaCy pipeline the original calls for
// tokens and tags is injected: nlp(text) -> [{text, tag, ws}].
import { num2words, floatWords } from './num2words_en.js';

const DIPHTHONGS = new Set('AIOQWYʤʧ');
const stressWeight = ps => ps ? [...ps].reduce((a, c) => a + (DIPHTHONGS.has(c) ? 2 : 1), 0) : 0;
const SUBTOKEN_RE = /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\p{Nd}?[,.]?\p{Nd})+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\p{Nd}]|['‘’]+$/gu;
export const subtokenize = w => [...w.matchAll(SUBTOKEN_RE)].map(m => m[0]);
const LINK_RE = /\[([^\]]+)\]\(([^\)]*)\)/g;
const SUBTOKEN_JUNKS = new Set("',-._‘’/");
const PUNCTS = new Set(';:,.!?—…"“”');
const NON_QUOTE_PUNCTS = new Set([...PUNCTS].filter(p => !'"“”'.includes(p)));
const PUNCT_TAGS = new Set(['.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'NFP']);
const dict = o => Object.assign(Object.create(null), o); // null prototype: `'constructor' in d` must be false
const PUNCT_TAG_PHONEMES = dict({ '-LRB-': '(', '-RRB-': ')', '``': '“', '""': '”', "''": '”' });
const LEXICON_ORDS = new Set([39, 45, ...Array.from({ length: 26 }, (_, i) => 65 + i), ...Array.from({ length: 26 }, (_, i) => 97 + i)]);
const CONSONANTS = new Set('bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ');
const US_TAUS = new Set('AIOWYiuæɑəɛɪɹʊʌ');
const CURRENCIES = dict({ '$': ['dollar', 'cent'], '£': ['pound', 'pence'], '€': ['euro', 'cent'] });
const ORDINALS = new Set(['st', 'nd', 'rd', 'th']);
const ADD_SYMBOLS = dict({ '.': 'dot', '/': 'slash' });
const SYMBOLS = dict({ '%': 'percent', '&': 'and', '+': 'plus', '@': 'at' });
const US_VOCAB = new Set('AIOWYbdfhijklmnpstuvwzæðŋɑɔəɛɜɡɪɹɾʃʊʌʒʤʧˈˌθᵊᵻ');
const GB_VOCAB = new Set('AIQWYabdfhijklmnpstuvwzðŋɑɒɔəɛɜɡɪɹʃʊʌʒʤʧˈˌːθᵊ');
const PRIMARY = 'ˈ', SECONDARY = 'ˌ', STRESSES = 'ˌˈ';
const VOWELS = new Set('AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ');

// --- Python str helpers (code-point based) ---
const cps = s => [...s];
const plen = s => cps(s).length;
const lower = s => s.toLowerCase();
const upper = s => s.toUpperCase();
const capitalize = s => { const c = cps(s); return c.length ? upper(c[0]) + lower(c.slice(1).join('')) : s; };
const isalpha = s => s.length > 0 && /^\p{L}+$/u.test(s);
const isdigitCh = c => /^\p{Nd}$/u.test(c);
const isdigit = s => s.length > 0 && /^\p{Nd}+$/u.test(s);
const isspaceCh = c => /^\s$/u.test(c);
const strip = (s, chars) => { const set = new Set(chars); const a = cps(s); let i = 0, j = a.length; while (i < j && set.has(a[i])) i++; while (j > i && set.has(a[j - 1])) j--; return a.slice(i, j).join(''); };
const hasAny = (s, set) => { for (const c of s) if (set.has(c)) return true; return false; };
const pyCmpStr = (a, b) => { const A = cps(a), B = cps(b); for (let i = 0; i < Math.min(A.length, B.length); i++) { const d = A[i].codePointAt(0) - B[i].codePointAt(0); if (d) return d; } return A.length - B.length; };

export function applyStress(ps, stress) {
  const restress = ps => {
    const ips = cps(ps).map((p, i) => [i, p]);
    const st = [];
    ips.forEach(([i, p]) => { if (STRESSES.includes(p)) { const j = ips.slice(i).find(([, v]) => VOWELS.has(v)); st.push([i, j ? j[0] : null]); } });
    for (const [i, j] of st) { if (j === null) throw new Error('StopIteration in restress'); ips[i] = [j - 0.5, ips[i][1]]; }
    ips.sort((a, b) => (a[0] - b[0]) || pyCmpStr(a[1], b[1]));
    return ips.map(([, p]) => p).join('');
  };
  if (stress === null || stress === undefined) return ps;
  if (ps === null) throw new Error('apply_stress(None, stress)');
  const noStress = () => !ps.includes(PRIMARY) && !ps.includes(SECONDARY);
  const noVowel = () => !hasAny(ps, VOWELS);
  if (stress < -1) return ps.replaceAll(PRIMARY, '').replaceAll(SECONDARY, '');
  if (stress === -1 || ((stress === 0 || stress === -0.5) && ps.includes(PRIMARY))) return ps.replaceAll(SECONDARY, '').replaceAll(PRIMARY, SECONDARY);
  if ((stress === 0 || stress === 0.5 || stress === 1) && noStress()) { if (noVowel()) return ps; return restress(SECONDARY + ps); }
  if (stress >= 1 && !ps.includes(PRIMARY) && ps.includes(SECONDARY)) return ps.replaceAll(SECONDARY, PRIMARY);
  if (stress > 1 && noStress()) { if (noVowel()) return ps; return restress(PRIMARY + ps); }
  return ps;
}

export class MToken {
  constructor(o) {
    this.text = o.text; this.tag = o.tag; this.whitespace = o.whitespace;
    this.is_head = o.is_head ?? true; this.alias = o.alias ?? null; this.phonemes = o.phonemes ?? null;
    this.stress = o.stress ?? null; this.currency = o.currency ?? null; this.num_flags = o.num_flags ?? '';
    this.prespace = o.prespace ?? false; this.rating = o.rating ?? null;
  }
  copy(over = {}) { return new MToken({ ...this, ...over }); }
  isTo() { return this.text === 'to' || this.text === 'To' || (this.text === 'TO' && (this.tag === 'TO' || this.tag === 'IN')); }
  static merge(tokens, unk = null) {
    const stress = [...new Set(tokens.filter(t => t.stress !== null).map(t => t.stress))];
    const currency = [...new Set(tokens.filter(t => t.currency !== null).map(t => t.currency))];
    const ratings = tokens.map(t => t.rating);
    let phonemes = null;
    if (unk !== null) {
      phonemes = '';
      for (const t of tokens) {
        if (t.prespace && phonemes && !isspaceCh(cps(phonemes).at(-1)) && t.phonemes) phonemes += ' ';
        phonemes += t.phonemes === null ? unk : t.phonemes;
      }
    }
    // max(tokens, key=...) returns the FIRST maximum
    let best = tokens[0], bestScore = -1;
    for (const t of tokens) { const sc = cps(t.text).reduce((a, c) => a + (c === lower(c) ? 1 : 2), 0); if (sc > bestScore) { best = t; bestScore = sc; } }
    const flags = [...new Set(tokens.flatMap(t => cps(t.num_flags)))].sort(pyCmpStr).join('');
    return new MToken({
      text: tokens.slice(0, -1).map(t => t.text + t.whitespace).join('') + tokens.at(-1).text,
      tag: best.tag, whitespace: tokens.at(-1).whitespace, is_head: tokens[0].is_head, alias: null, phonemes,
      stress: stress.length === 1 ? stress[0] : null,
      currency: currency.length ? currency.sort(pyCmpStr).at(-1) : null,
      num_flags: flags, prespace: tokens[0].prespace,
      rating: ratings.includes(null) ? null : Math.min(...ratings),
    });
  }
}

class TokenContext { constructor(future_vowel = null, future_to = false) { this.future_vowel = future_vowel; this.future_to = future_to; } }

function growDictionary(d) {
  const e = new Map();
  for (const [k, v] of Object.entries(d)) {
    if (plen(k) < 2) continue;
    if (k === lower(k)) { if (k !== capitalize(k)) e.set(capitalize(k), v); }
    else if (k === capitalize(lower(k))) e.set(lower(k), v);
  }
  const out = new Map(e);
  for (const [k, v] of Object.entries(d)) out.set(k, v); // {**e, **d}
  return out;
}

export class Lexicon {
  constructor(british, gold, silver) {
    this.british = british;
    this.cap_stresses = [0.5, 2];
    this.golds = growDictionary(gold);
    this.silvers = growDictionary(silver);
    const vocab = british ? GB_VOCAB : US_VOCAB;
    for (const vs of this.golds.values()) {
      if (typeof vs === 'string') { for (const c of vs) if (!vocab.has(c)) throw new Error('gold char ' + vs); }
      else if (!('DEFAULT' in vs)) throw new Error('gold DEFAULT');
    }
  }
  getNNP(word) {
    const ps = [];
    for (const c of word) if (isalpha(c)) ps.push(this.golds.get(upper(c)) ?? null);
    if (ps.includes(null) || ps.some(p => typeof p !== 'string')) return [null, null];
    let s = applyStress(ps.join(''), 0);
    const k = s.lastIndexOf(SECONDARY);
    if (k >= 0) s = s.slice(0, k) + PRIMARY + s.slice(k + 1);
    return [s, 3];
  }
  static parentTag(tag) {
    if (tag === null) return tag;
    if (tag.startsWith('VB')) return 'VERB';
    if (tag.startsWith('NN')) return 'NOUN';
    if (tag.startsWith('ADV') || tag.startsWith('RB')) return 'ADV';
    if (tag.startsWith('ADJ') || tag.startsWith('JJ')) return 'ADJ';
    return tag;
  }
  getSpecialCase(word, tag, stress, ctx) {
    if (tag === 'ADD' && word in ADD_SYMBOLS) return this.lookup(ADD_SYMBOLS[word], null, -0.5, ctx);
    if (word in SYMBOLS) return this.lookup(SYMBOLS[word], null, null, ctx);
    const ws = strip(word, '.');
    if (ws.includes('.') && isalpha(word.replaceAll('.', '')) && Math.max(...word.split('.').map(plen)) < 3) return this.getNNP(word);
    if (word === 'a' || (word === 'A' && tag === 'DT')) return ['ɐ', 4];
    if (word === 'am' || word === 'Am' || word === 'AM') {
      if (tag.startsWith('NN')) return this.getNNP(word);
      if (ctx.future_vowel === null || word !== 'am' || (stress && stress > 0)) return [this.golds.get('am'), 4];
      return ['ɐm', 4];
    }
    if (word === 'an' || word === 'An' || word === 'AN') {
      if (word === 'AN' && tag.startsWith('NN')) return this.getNNP(word);
      return ['ɐn', 4];
    }
    if (word === 'I' && tag === 'PRP') return [SECONDARY + 'I', 4];
    if ((word === 'by' || word === 'By' || word === 'BY') && Lexicon.parentTag(tag) === 'ADV') return ['bˈI', 4];
    if (word === 'to' || word === 'To' || (word === 'TO' && (tag === 'TO' || tag === 'IN'))) {
      const fv = ctx.future_vowel;
      return [fv === null ? this.golds.get('to') : fv === false ? 'tə' : 'tʊ', 4];
    }
    if (word === 'the' || word === 'The' || (word === 'THE' && tag === 'DT')) return [ctx.future_vowel === true ? 'ði' : 'ðə', 4];
    if (tag === 'IN' && /^vs\.?$/i.test(word)) return this.lookup('versus', null, null, ctx);
    if (word === 'used' || word === 'Used' || word === 'USED') {
      if ((tag === 'VBD' || tag === 'JJ') && ctx.future_to) return [this.golds.get('used').VBD, 4];
      return [this.golds.get('used').DEFAULT, 4];
    }
    return [null, null];
  }
  isKnown(word, tag) {
    if (this.golds.has(word) || word in SYMBOLS || this.silvers.has(word)) return true;
    if (!isalpha(word) || !cps(word).every(c => LEXICON_ORDS.has(c.codePointAt(0)))) return false;
    if (plen(word) === 1) return true;
    if (word === upper(word) && this.golds.has(lower(word))) return true;
    const rest = cps(word).slice(1).join('');
    return rest === upper(rest);
  }
  lookup(word, tag, stress, ctx) {
    let isNNP = null;
    if (word === upper(word) && !this.golds.has(word)) { word = lower(word); isNNP = tag === 'NNP'; }
    let ps = this.golds.has(word) ? this.golds.get(word) : null, rating = 4;
    if (ps === null && !isNNP) { ps = this.silvers.has(word) ? this.silvers.get(word) : null; rating = 3; }
    if (ps !== null && typeof ps === 'object') {
      if (ctx && ctx.future_vowel === null && Object.hasOwn(ps, 'None')) tag = 'None';
      else if (tag === null || !Object.hasOwn(ps, tag)) tag = Lexicon.parentTag(tag);
      ps = (tag !== null && Object.hasOwn(ps, tag)) ? ps[tag] : ps.DEFAULT;
    }
    if (ps === null || (isNNP && !ps.includes(PRIMARY))) {
      const [p2, r2] = this.getNNP(word);
      if (p2 !== null) return [p2, r2];
    }
    return [applyStress(ps, stress), rating];
  }
  _s(stem) {
    if (!stem) return null;
    const last = cps(stem).at(-1);
    if ('ptkfθ'.includes(last)) return stem + 's';
    if ('szʃʒʧʤ'.includes(last)) return stem + (this.british ? 'ɪ' : 'ᵻ') + 'z';
    return stem + 'z';
  }
  stemS(word, tag, stress, ctx) {
    let stem;
    const L = plen(word);
    if (L > 2 && word.endsWith('s') && !word.endsWith('ss') && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if ((word.endsWith("'s") || (L > 4 && word.endsWith('es') && !word.endsWith('ies'))) && this.isKnown(word.slice(0, -2), tag)) stem = word.slice(0, -2);
    else if (L > 4 && word.endsWith('ies') && this.isKnown(word.slice(0, -3) + 'y', tag)) stem = word.slice(0, -3) + 'y';
    else return [null, null];
    const [s, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._s(s), rating];
  }
  _ed(stem) {
    if (!stem) return null;
    const c = cps(stem), last = c.at(-1);
    if ('pkfθʃsʧ'.includes(last)) return stem + 't';
    if (last === 'd') return stem + (this.british ? 'ɪ' : 'ᵻ') + 'd';
    if (last !== 't') return stem + 'd';
    if (this.british || c.length < 2) return stem + 'ɪd';
    if (US_TAUS.has(c.at(-2))) return c.slice(0, -1).join('') + 'ɾᵻd';
    return stem + 'ᵻd';
  }
  stemEd(word, tag, stress, ctx) {
    let stem;
    if (word.endsWith('d') && !word.endsWith('dd') && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if (word.endsWith('ed') && !word.endsWith('eed') && this.isKnown(word.slice(0, -2), tag)) stem = word.slice(0, -2);
    else return [null, null];
    const [s, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ed(s), rating];
  }
  _ing(stem) {
    if (!stem) return null;
    const c = cps(stem);
    if (this.british) { if ('əː'.includes(c.at(-1))) return null; }
    else if (c.length > 1 && c.at(-1) === 't' && US_TAUS.has(c.at(-2))) return c.slice(0, -1).join('') + 'ɾɪŋ';
    return stem + 'ɪŋ';
  }
  stemIng(word, tag, stress, ctx) {
    let stem;
    if (word.endsWith('ing') && this.isKnown(word.slice(0, -3), tag)) stem = word.slice(0, -3);
    else if (word.endsWith('ing') && this.isKnown(word.slice(0, -3) + 'e', tag)) stem = word.slice(0, -3) + 'e';
    else if (/([bcdgklmnprstvxz])\1ing$|cking$/.test(word) && this.isKnown(word.slice(0, -4), tag)) stem = word.slice(0, -4);
    else return [null, null];
    const [s, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ing(s), rating];
  }
  getWord(word, tag, stress, ctx) {
    let [ps, rating] = this.getSpecialCase(word, tag, stress, ctx);
    if (ps !== null) return [ps, rating];
    if (this.isKnown(word, tag)) return this.lookup(word, tag, stress, ctx);
    if (word.endsWith("s'") && this.isKnown(word.slice(0, -2) + "'s", tag)) return this.lookup(word.slice(0, -2) + "'s", tag, stress, ctx);
    if (word.endsWith("'") && this.isKnown(word.slice(0, -1), tag)) return this.lookup(word.slice(0, -1), tag, stress, ctx);
    let r = this.stemS(word, tag, stress, ctx); if (r[0] !== null) return r;
    r = this.stemEd(word, tag, stress, ctx); if (r[0] !== null) return r;
    r = this.stemIng(word, tag, stress === null ? 0.5 : stress, ctx); if (r[0] !== null) return r;
    return [null, null];
  }
  static isCurrency(word) {
    if (!word.includes('.')) return true;
    if (word.split('.').length - 1 > 1) return false;
    const cents = word.split('.')[1];
    return plen(cents) < 3; // `or set(cents) == {0}` is always False in the original (str vs int) — kept
  }
  getNumber(word, currency, isHead, numFlags) {
    const sm = /[a-z']+$/.exec(word);
    const suffix = sm ? sm[0] : null;
    if (suffix) word = word.slice(0, -suffix.length);
    const result = [];
    if (word.startsWith('-')) { result.push(this.lookup('minus', null, null, null)); word = word.slice(1); }
    const extendNum = (num, first = true, escape = false) => {
      const splits = (escape ? num : num2words(BigInt(num))).split(/[^a-z]+/);
      splits.forEach((w, i) => {
        if (w !== 'and' || numFlags.includes('&')) {
          if (first && i === 0 && splits.length > 1 && w === 'one' && numFlags.includes('a')) result.push(['ə', 4]);
          else result.push(this.lookup(w, null, w === 'point' ? -2 : null, null));
        } else if (w === 'and' && numFlags.includes('n') && result.length) {
          result[result.length - 1] = [result.at(-1)[0] + 'ən', result.at(-1)[1]];
        }
      });
    };
    if (!isHead && !word.includes('.')) {
      const num = word.replaceAll(',', '');
      if (num[0] === '0' || plen(num) > 3) { for (const n of num) extendNum(n, false); }
      else if (plen(num) === 3 && !num.endsWith('00')) {
        extendNum(num[0]);
        if (num[1] === '0') { result.push(this.lookup('O', null, -2, null)); extendNum(num[2], false); }
        else extendNum(num.slice(1), false);
      } else extendNum(num);
    } else if (word.split('.').length - 1 > 1 || !isHead) {
      let first = true;
      for (const num of word.replaceAll(',', '').split('.')) {
        if (!num) { /* pass */ }
        else if (num[0] === '0' || (plen(num) !== 2 && cps(num).slice(1).some(n => n !== '0'))) { for (const n of num) extendNum(n, false); }
        else extendNum(num, first);
        first = false;
      }
    } else if (currency in CURRENCIES && Lexicon.isCurrency(word)) {
      const parts = word.replaceAll(',', '').split('.');
      let pairs = parts.slice(0, 2).map((num, k) => [num ? Number(num) : 0, CURRENCIES[currency][k]]);
      if (pairs.length > 1) { if (pairs[1][0] === 0) pairs = pairs.slice(0, 1); else if (pairs[0][0] === 0) pairs = pairs.slice(1); }
      pairs.forEach(([num, unit], i) => {
        if (i > 0) result.push(this.lookup('and', null, null, null));
        extendNum(String(num), i === 0);
        result.push(Math.abs(num) !== 1 && unit !== 'pence' ? this.stemS(unit + 's', null, null, null) : this.lookup(unit, null, null, null));
      });
    } else {
      if (isdigit(word)) word = num2words(BigInt(word), ORDINALS.has(suffix) ? 'ordinal' : (!result.length && plen(word) === 4 ? 'year' : 'cardinal'));
      else if (!word.includes('.')) word = num2words(BigInt(word.replaceAll(',', '')), ORDINALS.has(suffix) ? 'ordinal' : 'cardinal');
      else {
        word = word.replaceAll(',', '');
        if (word[0] === '.') word = 'point ' + cps(word.slice(1)).map(n => num2words(BigInt(n))).join(' ');
        else word = floatWords(word);
      }
      extendNum(word, true, true);
    }
    if (!result.length) return [null, null];
    const joined = result.map(([p]) => p).join(' ');
    const rating = Math.min(...result.map(([, r]) => r));
    if (suffix === 's' || suffix === "'s") return [this._s(joined), rating];
    if (suffix === 'ed' || suffix === "'d") return [this._ed(joined), rating];
    if (suffix === 'ing') return [this._ing(joined), rating];
    return [joined, rating];
  }
  appendCurrency(ps, currency) {
    if (!currency) return ps;
    const c = CURRENCIES[currency];
    const s = c ? this.stemS(c[0] + 's', null, null, null)[0] : null;
    return s ? `${ps} ${s}` : ps;
  }
  static isNumber(word, isHead) {
    if (cps(word).every(c => !isdigitCh(c))) return false;
    for (const s of ['ing', "'d", 'ed', "'s", ...ORDINALS, 's']) if (word.endsWith(s)) { word = word.slice(0, -s.length); break; }
    return cps(word).every((c, i) => isdigitCh(c) || c === ',' || c === '.' || (isHead && i === 0 && c === '-'));
  }
  call(t, ctx) {
    let word = (t.alias === null ? t.text : t.alias).replaceAll('‘', "'").replaceAll('’', "'");
    word = word.normalize('NFKC');
    const stress = word === lower(word) ? null : this.cap_stresses[word === upper(word) ? 1 : 0];
    let [ps, rating] = this.getWord(word, t.tag, stress, ctx);
    if (ps !== null) return [applyStress(this.appendCurrency(ps, t.currency), t.stress), rating];
    if (Lexicon.isNumber(word, t.is_head)) {
      [ps, rating] = this.getNumber(word, t.currency, t.is_head, t.num_flags);
      return [ps === null ? null : applyStress(ps, t.stress), rating];
    }
    if (!cps(word).every(c => LEXICON_ORDS.has(c.codePointAt(0)))) return [null, null];
    const rest = cps(word).slice(1).join('');
    if (word !== lower(word) && (word === upper(word) || rest === lower(rest))) {
      [ps, rating] = this.getWord(lower(word), t.tag, stress, ctx);
      if (ps !== null) return [applyStress(this.appendCurrency(ps, t.currency), t.stress), rating];
    }
    return [null, null];
  }
}

export class G2P {
  // nlp(text) -> [{text, tag, ws}] (spaCy Doc stand-in)
  // fallback: null (= Python fallback=None, the gated mode) or an object with call(token) -> [phonemes, rating]
  constructor({ british = false, gold, silver, nlp, unk = '❓', fallback = null, fallbackMode = 'run' }) {
    this.british = british; this.nlp = nlp; this.lexicon = new Lexicon(british, gold, silver); this.unk = unk; this.fallback = fallback || null; this.fallbackMode = fallbackMode;
  }
  static preprocess(text) {
    let result = ''; const tokens = []; const features = {};
    let lastEnd = 0;
    text = text.replace(/^\s+/u, '');
    for (const m of text.matchAll(LINK_RE)) {
      result += text.slice(lastEnd, m.index);
      tokens.push(...text.slice(lastEnd, m.index).split(/\s+/u).filter(Boolean));
      let f = m[2];
      if (/^[-+]?\p{Nd}+$/u.test(f) && /^\p{Nd}+$/u.test(f.replace(/^[-+]/, ''))) f = parseInt(f, 10);
      else if (f === '0.5' || f === '+0.5') f = 0.5;
      else if (f === '-0.5') f = -0.5;
      else if (plen(f) > 1 && f[0] === '/' && f.at(-1) === '/') f = f[0] + f.slice(1).replace(/\/+$/, '');
      else if (plen(f) > 1 && f[0] === '#' && f.at(-1) === '#') f = f[0] + f.slice(1).replace(/#+$/, '');
      else f = null;
      if (f !== null) features[tokens.length] = f;
      result += m[1]; tokens.push(m[1]);
      lastEnd = m.index + m[0].length;
    }
    if (lastEnd < text.length) { result += text.slice(lastEnd); tokens.push(...text.slice(lastEnd).split(/\s+/u).filter(Boolean)); }
    return [result, tokens, features];
  }
  tokenize(text, tokens, features) {
    const doc = this.nlp(text);
    const mt = doc.map(t => new MToken({ text: t.text, tag: t.tag, whitespace: t.ws }));
    if (!Object.keys(features).length) return mt;
    // spacy.training.Alignment.from_strings(tokens, [t.text for t in doc]) approximated by character overlap on the
    // lowercased, whitespace-free strings; then misaki's loop over np.where(align.y2x.data == k) — bug-for-bug: the
    // position in the FLATTENED y2x data is used as the token index (equal to the token index unless a spaCy
    // whitespace token maps to no x token). Not covered by the goldens (no link markup in them): E224 checks it.
    const charsOf = arr => { const m = []; arr.forEach((s, i) => { for (const c of lower(s)) if (!isspaceCh(c)) m.push(i); }); return m; };
    const ca = charsOf(tokens), cb = charsOf(mt.map(t => t.text));
    if (ca.length !== cb.length) { this.lastWarning = 'markdown features ignored: alignment strings differ'; return mt; } // Python raises here
    const y2x = mt.map(() => new Set());
    cb.forEach((j, p) => y2x[j].add(ca[p]));
    const data = y2x.flatMap(s => [...s].sort((a, b) => a - b));
    for (const [k0, v] of Object.entries(features)) {
      const k = Number(k0); let i = 0;
      data.forEach((x, j) => {
        if (x !== k) return;
        if (j < mt.length) {
          if (typeof v !== 'string') mt[j].stress = v;
          else if (v.startsWith('/')) { mt[j].is_head = i === 0; mt[j].phonemes = i === 0 ? v.replace(/^\/+/, '') : ''; mt[j].rating = 5; }
          else if (v.startsWith('#')) { mt[j].num_flags = v.replace(/^#+/, ''); }
        }
        i++;
      });
    }
    return mt;
  }
  foldLeft(tokens) {
    const result = [];
    for (let t of tokens) { if (result.length && !t.is_head) t = MToken.merge([result.pop(), t], this.unk); result.push(t); }
    return result;
  }
  static retokenize(tokens) {
    const words = [];
    let currency = null;
    tokens.forEach((token, i) => {
      const ts = (token.alias === null && token.phonemes === null) ? subtokenize(token.text).map(x => token.copy({ text: x, whitespace: '' })) : [token];
      if (!ts.length) throw new Error('IndexError: empty subtokenize for ' + JSON.stringify(token.text));
      ts.at(-1).whitespace = token.whitespace;
      ts.forEach((t, j) => {
        if (t.alias !== null || t.phonemes !== null) { /* pass */ }
        else if (t.tag === '$' && t.text in CURRENCIES) { currency = t.text; t.phonemes = ''; t.rating = 4; }
        else if (t.tag === ':' && (t.text === '-' || t.text === '–')) { t.phonemes = '—'; t.rating = 3; }
        else if (PUNCT_TAGS.has(t.tag)) { t.phonemes = PUNCT_TAG_PHONEMES[t.tag] ?? cps(t.text).filter(c => PUNCTS.has(c)).join(''); t.rating = 4; }
        else if (currency !== null) {
          if (t.tag !== 'CD') currency = null;
          else if (j + 1 === ts.length && (i + 1 === tokens.length || tokens[i + 1].tag !== 'CD')) t.currency = currency;
        } else if (j > 0 && j < ts.length - 1 && t.text === '2' && isalpha(cps(ts[j - 1].text).at(-1) + cps(ts[j + 1].text)[0])) t.alias = 'to';
        if (t.alias !== null || t.phonemes !== null) words.push(t);
        else if (words.length && Array.isArray(words.at(-1)) && !words.at(-1).at(-1).whitespace) { t.is_head = false; words.at(-1).push(t); }
        else words.push(t.whitespace ? t : [t]);
      });
    });
    return words.map(w => Array.isArray(w) && w.length === 1 ? w[0] : w);
  }
  static tokenContext(ctx, ps, token) {
    let vowel = ctx.future_vowel;
    if (ps) {
      for (const c of ps) {
        if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) { vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c); break; }
      }
    }
    return new TokenContext(vowel, token.isTo());
  }
  static resolveTokens(tokens) {
    const text = tokens.slice(0, -1).map(t => t.text + t.whitespace).join('') + tokens.at(-1).text;
    const classes = new Set();
    for (const c of text) if (!SUBTOKEN_JUNKS.has(c)) classes.add(isalpha(c) ? 0 : isdigitCh(c) ? 1 : 2);
    const prespace = text.includes(' ') || text.includes('/') || classes.size > 1;
    tokens.forEach((t, i) => {
      if (t.phonemes === null) {
        if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(t.text)) { t.phonemes = t.text; t.rating = 3; }
        else if (cps(t.text).every(c => SUBTOKEN_JUNKS.has(c))) { t.phonemes = ''; t.rating = 3; }
      } else if (i > 0) t.prespace = prespace;
    });
    if (prespace) return;
    let indices = [];
    tokens.forEach((t, i) => { if (t.phonemes) indices.push([t.phonemes.includes(PRIMARY) ? 1 : 0, stressWeight(t.phonemes), i]); });
    if (indices.length === 2 && plen(tokens[indices[0][2]].text) === 1) {
      const i = indices[1][2];
      tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
      return;
    }
    if (indices.length < 2 || indices.reduce((a, [b]) => a + b, 0) <= Math.floor((indices.length + 1) / 2)) return;
    indices.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    indices = indices.slice(0, Math.floor(indices.length / 2));
    for (const [, , i] of indices) tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
  }
  call(text, preprocess = true) {
    let tokens, features;
    if (preprocess) [text, tokens, features] = G2P.preprocess(text); else { tokens = []; features = {}; }
    let toks = this.tokenize(text, tokens, features);
    toks = this.foldLeft(toks);
    toks = G2P.retokenize(toks);
    let ctx = new TokenContext();
    for (let i = toks.length - 1; i >= 0; i--) {
      const w = toks[i];
      if (!Array.isArray(w)) {
        if (w.phonemes === null) [w.phonemes, w.rating] = this.lexicon.call(w.copy(), ctx);
        if (w.phonemes === null && this.fallback !== null) [w.phonemes, w.rating] = this.fallback.call(w.copy());
        ctx = G2P.tokenContext(ctx, w.phonemes, w);
        continue;
      }
      let left = 0, right = w.length, shouldFallback = false;
      while (left < right) {
        const t = w.slice(left, right).some(x => x.alias !== null || x.phonemes !== null) ? null : MToken.merge(w.slice(left, right));
        const [ps, rating] = t === null ? [null, null] : this.lexicon.call(t, ctx);
        if (ps !== null) {
          w[left].phonemes = ps; w[left].rating = rating;
          for (const x of w.slice(left + 1, right)) { x.phonemes = ''; x.rating = rating; }
          ctx = G2P.tokenContext(ctx, ps, t);
          right = left; left = 0;
        } else if (left + 1 < right) left += 1;
        else {
          right -= 1;
          const t2 = w[right];
          if (t2.phonemes === null) {
            if (cps(t2.text).every(c => SUBTOKEN_JUNKS.has(c))) { t2.phonemes = ''; t2.rating = 3; }
            else if (this.fallback !== null) {
              // 'run' = Python / Swift (whole merged run to the fallback); 'piece' (E222) = only the missed piece,
              // the lexicon's pieces ('s, known halves) keep their phonemes, then resolveTokens as in exact mode
              if (this.fallbackMode === 'piece') { [t2.phonemes, t2.rating] = this.fallback.call(t2); t2._fb = true; }
              else { shouldFallback = true; break; }
            }
          }
          left = 0;
        }
      }
      if (shouldFallback) {
        const t = MToken.merge(w);
        [w[0].phonemes, w[0].rating] = this.fallback.call(t);
        for (let j = 1; j < w.length; j++) { w[j].phonemes = ''; w[j].rating = w[0].rating; }
      } else {
        // piece mode (E224): a clitic 's after a fallback stem takes misaki's own suffix rule (_s: s / ᵻz / z by the
        // stem's last phoneme) instead of the lone "'s" lookup, as stemS does for lexicon stems
        // subtokenize splits "'s" into "'" + "s" (seen in probe_debug), so the run is [stem, ', s] (or [stem, 's])
        for (let j = 0; j < w.length - 1; j++) {
          if (!w[j]._fb || !w[j].phonemes) continue;
          const a = w[j + 1], b = w[j + 2];
          if (/^['‘’][sS]$/u.test(a.text) && j + 2 === w.length) { w[j].phonemes = this.lexicon._s(w[j].phonemes); a.phonemes = ''; }
          else if (b && /^['‘’]$/u.test(a.text) && /^[sS]$/u.test(b.text) && j + 3 === w.length) { w[j].phonemes = this.lexicon._s(w[j].phonemes); a.phonemes = ''; b.phonemes = ''; }
        }
        G2P.resolveTokens(w);
      }
    }
    const merged = toks.map(t => Array.isArray(t) ? MToken.merge(t, this.unk) : t);
    const result = merged.map(t => (t.phonemes === null ? this.unk : t.phonemes) + t.whitespace).join('');
    return [result, merged];
  }
}

export const KOKORO_VOCAB = Object.setPrototypeOf({";":1,":":2,",":3,".":4,"!":5,"?":6,"—":9,"…":10,"\"":11,"(":12,")":13,"“":14,"”":15," ":16,"̃":17,"ʣ":18,"ʥ":19,"ʦ":20,"ʨ":21,"ᵝ":22,"ꭧ":23,"A":24,"I":25,"O":31,"Q":33,"S":35,"T":36,"W":39,"Y":41,"ᵊ":42,"a":43,"b":44,"c":45,"d":46,"e":47,"f":48,"h":50,"i":51,"j":52,"k":53,"l":54,"m":55,"n":56,"o":57,"p":58,"q":59,"r":60,"s":61,"t":62,"u":63,"v":64,"w":65,"x":66,"y":67,"z":68,"ɑ":69,"ɐ":70,"ɒ":71,"æ":72,"β":75,"ɔ":76,"ɕ":77,"ç":78,"ɖ":80,"ð":81,"ʤ":82,"ə":83,"ɚ":85,"ɛ":86,"ɜ":87,"ɟ":90,"ɡ":92,"ɥ":99,"ɨ":101,"ɪ":102,"ʝ":103,"ɯ":110,"ɰ":111,"ŋ":112,"ɳ":113,"ɲ":114,"ɴ":115,"ø":116,"ɸ":118,"θ":119,"œ":120,"ɹ":123,"ɾ":125,"ɻ":126,"ʁ":128,"ɽ":129,"ʂ":130,"ʃ":131,"ʈ":132,"ʧ":133,"ʊ":135,"ʋ":136,"ʌ":138,"ɣ":139,"ɤ":140,"χ":142,"ʎ":143,"ʒ":147,"ʔ":148,"ˈ":156,"ˌ":157,"ː":158,"ʰ":162,"ʲ":164,"↓":169,"→":171,"↗":172,"↘":173,"ᵻ":177}, null);
export const toIds = ps => { const out = []; for (const c of ps) if (c in KOKORO_VOCAB) out.push(KOKORO_VOCAB[c]); return out; };

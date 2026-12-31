// num2words_en.js — English number words as misaki 0.8.1 consumes them (cardinal / ordinal / year / float).
// SPDX-License-Identifier: Apache-2.0
// Written for tinyfused from MisakiSwift's EnglishNum2Word.swift (Apache-2.0, mlalma) and checked against the
// pinned misaki goldens; not derived from the Python num2words source. misaki splits the result on [^a-z]+
// and drops 'and' (unless num_flags has '&'), so word ORDER and lowercase spelling are what must match.
const LOW = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
  'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = { 20: 'twenty', 30: 'thirty', 40: 'forty', 50: 'fifty', 60: 'sixty', 70: 'seventy', 80: 'eighty', 90: 'ninety' };
const HIGH = ['m', 'b', 'tr', 'quadr', 'quint', 'sext', 'sept', 'oct', 'non', 'dec'].map((w, i) => [10n ** BigInt(6 + 3 * i), w + 'illion']).reverse();
const ORDS = { one: 'first', two: 'second', three: 'third', four: 'fourth', five: 'fifth', six: 'sixth', seven: 'seventh',
  eight: 'eighth', nine: 'ninth', ten: 'tenth', eleven: 'eleventh', twelve: 'twelfth' };

export function cardinal(n) {
  n = BigInt(n);
  if (n < 0n) return 'minus ' + cardinal(-n);
  if (n < 20n) return LOW[Number(n)];
  if (n < 100n) { const t = (n / 10n) * 10n, o = n % 10n; return TENS[Number(t)] + (o ? '-' + LOW[Number(o)] : ''); }
  if (n < 1000n) { const h = n / 100n, r = n % 100n; return cardinal(h) + ' hundred' + (r ? ' and ' + cardinal(r) : ''); }
  for (const [v, w] of HIGH) if (n >= v) { const q = n / v, r = n % v; return cardinal(q) + ' ' + w + (r ? (r < 100n ? ' and ' : ', ') + cardinal(r) : ''); }
  const q = n / 1000n, r = n % 1000n;
  return cardinal(q) + ' thousand' + (r ? (r < 100n ? ' and ' : ', ') + cardinal(r) : '');
}
export function ordinal(n) {
  const words = cardinal(n).split(' ');
  const last = words[words.length - 1].split('-');
  let lw = last[last.length - 1];
  if (ORDS[lw]) lw = ORDS[lw];
  else { if (lw.endsWith('y')) lw = lw.slice(0, -1) + 'ie'; lw += 'th'; }
  last[last.length - 1] = lw;
  words[words.length - 1] = last.join('-');
  return words.join(' ');
}
export function year(n) {
  n = Number(n);
  let suffix = null;
  if (n < 0) { n = -n; suffix = 'BC'; }
  const high = Math.floor(n / 100), low = n % 100;
  let t;
  if (high === 0 || (high % 10 === 0 && low < 10) || high >= 100) t = cardinal(n);
  else t = cardinal(high) + ' ' + (low === 0 ? 'hundred' : low < 10 ? 'oh-' + cardinal(low) : cardinal(low));
  return suffix ? t + ' ' + suffix : t;
}
// num2words(float(word)): integer part + 'point' + each fractional digit of the shortest repr
export function floatWords(str) {
  const v = parseFloat(str);
  let r = String(v); // JS shortest round-trip repr = Python repr for ordinary magnitudes
  if (/e/i.test(r)) throw new Error('exponent float unsupported: ' + str);
  let neg = false;
  if (r.startsWith('-')) { neg = true; r = r.slice(1); }
  const [ip, fp] = r.split('.');
  let out = cardinal(BigInt(ip));
  out += ' point ' + (fp ? [...fp].map(d => LOW[+d]).join(' ') : 'zero');
  return (neg ? 'minus ' : '') + out;
}
export function num2words(x, to = 'cardinal') {
  if (to === 'ordinal') return ordinal(x);
  if (to === 'year') return year(x);
  return cardinal(x);
}

// spacy_tagger.js — JS port of spaCy en_core_web_sm's tok2vec + tagger forward pass (spaCy 3.7 / thinc 8.2, MIT,
// SPDX-License-Identifier: MIT
// (c) Explosion AI), ported from the fetched sources: spacy/strings.pyx (hash_string = MurmurHash64A seed 1),
// thinc numpy_ops.pyx (MurmurHash3_x86_128_uint64, maxout, seq2col), thinc layers hashembed / maxout / layernorm /
// expand_window / residual / with_array(pad) / softmax, spacy ml/models/tok2vec.py (MultiHashEmbed seeds 8.., Maxout
// nP 3 + LayerNorm; MaxoutWindowEncoder residual × depth, pad = window × depth), spacy/lang/lex_attrs.py (word_shape,
// prefix, suffix), vocab NORM = lexeme_norm ‖ BASE_NORMS ‖ lower, token norms from tokenizer exceptions.
const MASK = (1n << 64n) - 1n;
const M64 = 0xc6a4a7935bd1e995n, R64 = 47n;
const enc = new TextEncoder();

// MurmurHash64A (murmurhash.mrmr.hash64), as spaCy's StringStore uses it with seed 1
export function murmur64A(bytes, seed) {
  const len = bytes.length;
  let h = (BigInt(seed) ^ ((BigInt(len) * M64) & MASK)) & MASK;
  const nblocks = len >> 3;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < nblocks; i++) {
    let k = dv.getBigUint64(i * 8, true);
    k = (k * M64) & MASK; k ^= k >> R64; k = (k * M64) & MASK;
    h ^= k; h = (h * M64) & MASK;
  }
  const rem = len & 7;
  if (rem) {
    for (let i = rem - 1; i >= 0; i--) h ^= BigInt(bytes[nblocks * 8 + i]) << BigInt(8 * i);
    h = (h * M64) & MASK;
  }
  h ^= h >> R64; h = (h * M64) & MASK; h ^= h >> R64;
  return h;
}
const hashCache = new Map();
export function hashString(s) {
  if (s === '') return 0n;
  let h = hashCache.get(s);
  if (h === undefined) { h = murmur64A(enc.encode(s), 1); hashCache.set(s, h); }
  return h;
}

// thinc MurmurHash3_x86_128_uint64 (inline version in numpy_ops.pyx) -> 4 uint32
const C1 = 0x87c37b91114253d5n, C2 = 0x4cf5ad432745937fn;
const rotl64 = (x, r) => ((x << BigInt(r)) | (x >> BigInt(64 - r))) & MASK;
const fmix64 = k => { k ^= k >> 33n; k = (k * 0xff51afd7ed558ccdn) & MASK; k ^= k >> 33n; k = (k * 0xc4ceb9fe1a85ec53n) & MASK; k ^= k >> 33n; return k; };
export function murmur3x86_128_u64(val, seed) {
  const s = BigInt(seed >>> 0);
  let h1 = val & MASK;
  h1 = (h1 * C1) & MASK; h1 = rotl64(h1, 31); h1 = (h1 * C2) & MASK;
  h1 ^= s; h1 ^= 8n;
  let h2 = s; h2 ^= 8n;
  h1 = (h1 + h2) & MASK; h2 = (h2 + h1) & MASK;
  h1 = fmix64(h1); h2 = fmix64(h2);
  h1 = (h1 + h2) & MASK; h2 = (h2 + h1) & MASK;
  return [Number(h1 & 0xffffffffn), Number(h1 >> 32n), Number(h2 & 0xffffffffn), Number(h2 >> 32n)];
}

// spacy/lang/lex_attrs.py word_shape (Python str semantics, code points; char.isupper() = cased and upper)
const isUpperCh = ch => ch === ch.toUpperCase() && ch !== ch.toLowerCase();
export function wordShape(text) {
  const chars = [...text];
  if (chars.length >= 100) return 'LONG';
  const shape = [];
  let last = '', seq = 0;
  for (const ch of chars) {
    let sc;
    if (/^\p{L}$/u.test(ch)) sc = isUpperCh(ch) ? 'X' : 'x';
    else if (/^\p{Nd}$/u.test(ch)) sc = 'd';
    else sc = ch;
    if (sc === last) seq++; else { seq = 0; last = sc; }
    if (seq < 4) shape.push(sc);
  }
  return shape.join('');
}

import { unpack } from './msgpack_mini.js';
// spaCy v3.7.5 spacy/lang/norm_exceptions.py BASE_NORMS (35 entries; parsed from the source by probe_tagger.js 2026-11-21)
export const BASE_NORMS = {"'s":"'s","'S":"'s","’s":"'s","’S":"'s","’":"'","‘":"'","´":"'","`":"'","？":"?","！":"!","，":",","；":";","：":":","。":".","।":".","…":"...","—":"-","–":"-","--":"-","---":"-","——":"-","€":"$","£":"$","¥":"$","฿":"$","US$":"$","C$":"$","A$":"$","₺":"$","₹":"$","৳":"$","₩":"$","Mex$":"$","₣":"$","E£":"$"};
const attrOf = (m, k) => { const v = m.get(k); return v instanceof Uint8Array ? unpack(v) : v; };
const toBig = k => typeof k === 'bigint' ? k : BigInt(k);

export class SpacyTagger {
  // base = HF resolve URL prefix (pinned revision); baseNorms = spaCy BASE_NORMS {str: str}
  static async load(base, baseNorms) {
    const get = async p => new Uint8Array(await (await fetch(base + p)).arrayBuffer());
    const [t2v, tg, lk, cfg] = await Promise.all([get('tok2vec/model'), get('tagger/model'), get('vocab/lookups.bin'), fetch(base + 'tagger/cfg').then(r => r.json())]);
    return new SpacyTagger(unpack(t2v), unpack(tg), unpack(lk), cfg.labels, baseNorms);
  }
  constructor(t2v, tg, lk, labels, baseNorms) {
    this.labels = labels;
    const nodes = t2v.get('nodes'), params = t2v.get('params'), attrs = t2v.get('attrs');
    const byName = name => nodes.map((n, i) => [n.get('name'), i]).filter(([n]) => n === name).map(([, i]) => i);
    this.embed = byName('hashembed').map(i => ({ E: params[i].get('E'), nV: params[i].get('E').shape[0], seed: attrOf(attrs[i], 'seed'), column: attrOf(attrs[i], 'column') }));
    const mx = byName('maxout'), ln = byName('layernorm');
    if (mx.length !== 5 || ln.length !== 5) throw new Error(`expected 5 maxout / layernorm, got ${mx.length} / ${ln.length}`);
    this.mix = { W: params[mx[0]].get('W'), b: params[mx[0]].get('b'), G: params[ln[0]].get('G'), g: params[ln[0]].get('b') };
    this.enc = mx.slice(1).map((m, k) => ({ W: params[m].get('W'), b: params[m].get('b'), G: params[ln[k + 1]].get('G'), g: params[ln[k + 1]].get('b') }));
    const fe = byName('extract_features')[0];
    this.columns = attrOf(attrs[fe], 'columns');
    const ew = byName('expand_window').map(i => attrOf(attrs[i], 'window_size'));
    this.window = ew[0];
    const wa = nodes.findIndex(n => String(n.get('name')).startsWith('with_array(residual'));
    this.pad = attrOf(attrs[wa], 'pad');
    const tp = tg.get('params'); const si = tg.get('nodes').findIndex(n => n.get('name') === 'softmax');
    this.out = { W: tp[si].get('W'), b: tp[si].get('b') };
    this.norms = new Map();
    for (const [k, v] of lk.get('lexeme_norm')) this.norms.set(toBig(k), v);
    this.baseNorms = baseNorms || {};
    this.info = { seeds: this.embed.map(e => e.seed), cols: this.embed.map(e => e.column), nV: this.embed.map(e => e.nV), columns: this.columns, window: this.window, pad: this.pad, n_norms: this.norms.size };
  }
  normOf(orth) {
    const h = hashString(orth);
    if (this.norms.has(h)) return this.norms.get(h);
    if (Object.hasOwn(this.baseNorms, orth)) return this.baseNorms[orth];
    return orth.toLowerCase();
  }
  // toks: [{text, ws, norm}] from SpacyTokenizer -> {tags, margins, logits?}
  tag(toks) {
    const N = toks.length, D = 96;
    if (!N) return { tags: [], margins: [] };
    // features: NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE (order checked against this.columns by the probe)
    const feats = toks.map(t => {
      const cp = [...t.text];
      const norm = (t.norm != null && this.normMode !== 'lex') ? t.norm : this.normOf(t.text);
      return [hashString(norm), hashString(cp[0] ?? ''), hashString(cp.slice(-3).join('')), hashString(wordShape(t.text)), t.ws ? 1n : 0n, /^\s+$/u.test(t.text) ? 1n : 0n];
    });
    // embedding + mix layer is per token (no context) -> cached by its feature tuple
    const nE = this.embed.length;
    this.embCache ??= new Map();
    const X = new Float64Array(N * D);
    for (let i = 0; i < N; i++) {
      const ck = feats[i].join(',');
      let row = this.embCache.get(ck);
      if (!row) {
        const X0 = new Float64Array(D * nE);
        for (let e = 0; e < nE; e++) {
          const { E, nV, seed, column } = this.embed[e];
          const keys = murmur3x86_128_u64(feats[i][column], seed);
          for (const k of keys) { const r = (k % nV) * D; for (let d = 0; d < D; d++) X0[e * D + d] += E.data[r + d]; }
        }
        row = this.maxoutLN(X0, 1, D * nE, this.mix);
        this.embCache.set(ck, row);
      }
      X.set(row, i * D);
    }
    // encoder: with_array(pad) -> pad zero rows each side, residual(seq2col -> maxout -> LN) x depth
    const P = this.pad, M = N + 2 * P;
    let H = new Float64Array(M * D);
    H.set(X, P * D);
    const w = this.window;
    for (const L of this.enc) {
      const C = new Float64Array(M * D * (2 * w + 1));
      for (let i = 0; i < M; i++) for (let k = -w; k <= w; k++) {
        const j = i + k; if (j < 0 || j >= M) continue;
        C.set(H.subarray(j * D, j * D + D), (i * (2 * w + 1) + (k + w)) * D);
      }
      const Y = this.maxoutLN(C, M, D * (2 * w + 1), L);
      for (let q = 0; q < H.length; q++) H[q] += Y[q];
    }
    const Wt = this.out.W.data, bt = this.out.b.data, nT = this.labels.length;
    const tags = [], margins = [];
    for (let i = 0; i < N; i++) {
      let best = -Infinity, second = -Infinity, bi = 0;
      for (let t = 0; t < nT; t++) {
        let s = bt[t];
        for (let d = 0; d < D; d++) s += Wt[t * D + d] * H[(P + i) * D + d];
        if (s > best) { second = best; best = s; bi = t; } else if (s > second) second = s;
      }
      tags.push(this.labels[bi]); margins.push(best - second);
    }
    return { tags, margins };
  }
  // E702: register-blocked for nP = 3 (2 rows × 3 pieces share loads; every accumulator sums bias + Σ_q W·X in the
  // same order q = 0..nI-1 in f64 as the scalar loop below → bitwise identical, checked on 5999 sentences; 2.46x).
  maxoutLN(X, B, nI, P) {
    const { W, b, G, g } = P;
    const nO = W.shape[0], nP = W.shape[1];
    if (nP !== 3) return this.maxoutLN0(X, B, nI, P);
    const Wd = W.data, bd = b.data;
    const Y = new Float64Array(B * nO);
    let i = 0;
    for (; i + 1 < B; i += 2) {
      const x0 = i * nI, x1 = x0 + nI;
      for (let o = 0; o < nO; o++) {
        const w0 = o * 3 * nI, w1 = w0 + nI, w2 = w1 + nI;
        let a0 = bd[o * 3], a1 = bd[o * 3 + 1], a2 = bd[o * 3 + 2], c0 = a0, c1 = a1, c2 = a2;
        for (let q = 0; q < nI; q++) {
          const u = X[x0 + q], v = X[x1 + q], k0 = Wd[w0 + q], k1 = Wd[w1 + q], k2 = Wd[w2 + q];
          a0 += k0 * u; a1 += k1 * u; a2 += k2 * u; c0 += k0 * v; c1 += k1 * v; c2 += k2 * v;
        }
        let best = -Infinity; if (a0 > best) best = a0; if (a1 > best) best = a1; if (a2 > best) best = a2; Y[i * nO + o] = best;
        best = -Infinity; if (c0 > best) best = c0; if (c1 > best) best = c1; if (c2 > best) best = c2; Y[(i + 1) * nO + o] = best;
      }
    }
    for (; i < B; i++) {
      const x0 = i * nI;
      for (let o = 0; o < nO; o++) {
        const w0 = o * 3 * nI, w1 = w0 + nI, w2 = w1 + nI;
        let a0 = bd[o * 3], a1 = bd[o * 3 + 1], a2 = bd[o * 3 + 2];
        for (let q = 0; q < nI; q++) { const u = X[x0 + q]; a0 += Wd[w0 + q] * u; a1 += Wd[w1 + q] * u; a2 += Wd[w2 + q] * u; }
        let best = -Infinity; if (a0 > best) best = a0; if (a1 > best) best = a1; if (a2 > best) best = a2; Y[i * nO + o] = best;
      }
    }
    for (let r = 0; r < B; r++) {
      let mu = 0; for (let o = 0; o < nO; o++) mu += Y[r * nO + o]; mu /= nO;
      let v = 0; for (let o = 0; o < nO; o++) { const d = Y[r * nO + o] - mu; v += d * d; } v = v / nO + 1e-8;
      const inv = 1 / Math.sqrt(v);
      for (let o = 0; o < nO; o++) Y[r * nO + o] = (Y[r * nO + o] - mu) * inv * G.data[o] + g.data[o];
    }
    return Y;
  }
  // the original scalar form (any nP)
  maxoutLN0(X, B, nI, { W, b, G, g }) {
    const nO = W.shape[0], nP = W.shape[1];
    const Wd = W.data, bd = b.data;
    const Y = new Float64Array(B * nO);
    for (let i = 0; i < B; i++) {
      const xo = i * nI;
      for (let o = 0; o < nO; o++) {
        let best = -Infinity;
        for (let p = 0; p < nP; p++) {
          const wo = (o * nP + p) * nI;
          let s = bd[o * nP + p];
          for (let q = 0; q < nI; q++) s += Wd[wo + q] * X[xo + q];
          if (s > best) best = s;
        }
        Y[i * nO + o] = best;
      }
      let mu = 0; for (let o = 0; o < nO; o++) mu += Y[i * nO + o]; mu /= nO;
      let v = 0; for (let o = 0; o < nO; o++) { const d = Y[i * nO + o] - mu; v += d * d; } v = v / nO + 1e-8;
      const inv = 1 / Math.sqrt(v);
      for (let o = 0; o < nO; o++) Y[i * nO + o] = (Y[i * nO + o] - mu) * inv * G.data[o] + g.data[o];
    }
    return Y;
  }
}

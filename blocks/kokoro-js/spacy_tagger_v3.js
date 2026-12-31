// spacy_tagger_v3.js — spacy_tagger_v2.js + E847 pad-row pruning (exact).
// thinc's with_array(pad P) runs every residual layer on all N + 2P rows (P = window × depth). Layer l (0-based) of
// `depth` is read only by rows within (depth − 1 − l) × window of the real span, so only rows
// [P − r·w, P + N + r·w), r = depth − 1 − l, are computed; every computed row does exactly the same f64 operations in
// the same order as v2 (maxoutLN is per row; pairing in the blocked kernel does not change any accumulator's order),
// so tags and margins are bitwise identical (E847 checks all 6000 pinned sentences).
// SPDX-License-Identifier: MIT
import { SpacyTagger as SpacyTaggerV2, BASE_NORMS, murmur64A, hashString, murmur3x86_128_u64, wordShape } from './spacy_tagger_v2.js';
import { unpack } from './msgpack_mini.js';
export { BASE_NORMS, murmur64A, hashString, murmur3x86_128_u64, wordShape };

export class SpacyTagger extends SpacyTaggerV2 {
  static async load(base, baseNorms) {
    const get = async p => new Uint8Array(await (await fetch(base + p)).arrayBuffer());
    const [t2v, tg, lk, cfg] = await Promise.all([get('tok2vec/model'), get('tagger/model'), get('vocab/lookups.bin'), fetch(base + 'tagger/cfg').then(r => r.json())]);
    return new SpacyTagger(unpack(t2v), unpack(tg), unpack(lk), cfg.labels, baseNorms);
  }
  tag(toks) {
    const N = toks.length, D = 96;
    if (!N) return { tags: [], margins: [] };
    const w = this.window, depth = this.enc.length, P = this.pad;
    if (P < w * depth) return super.tag(toks);   // pruning bound not provable → original loop
    const feats = toks.map(t => {
      const cp = [...t.text];
      const norm = (t.norm != null && this.normMode !== 'lex') ? t.norm : this.normOf(t.text);
      return [hashString(norm), hashString(cp[0] ?? ''), hashString(cp.slice(-3).join('')), hashString(wordShape(t.text)), t.ws ? 1n : 0n, /^\s+$/u.test(t.text) ? 1n : 0n];
    });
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
    const M = N + 2 * P;
    const H = new Float64Array(M * D);
    H.set(X, P * D);
    const W2 = 2 * w + 1;
    for (let l = 0; l < depth; l++) {
      const L = this.enc[l], r = depth - 1 - l;
      const lo = P - r * w, hi = P + N + r * w, B = hi - lo;
      const C = new Float64Array(B * D * W2);
      for (let i = lo; i < hi; i++) for (let k = -w; k <= w; k++) {
        const j = i + k; if (j < 0 || j >= M) continue;
        C.set(H.subarray(j * D, j * D + D), ((i - lo) * W2 + (k + w)) * D);
      }
      const Y = this.maxoutLN(C, B, D * W2, L);
      const o = lo * D;
      for (let q = 0; q < B * D; q++) H[o + q] += Y[q];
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
}

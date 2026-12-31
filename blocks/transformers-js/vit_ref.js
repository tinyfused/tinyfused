// vit_ref.js — CPU references for the ViT engines (tinyfused, MIT): the position-table resize exactly as ONNX Runtime's
// Resize computes it (linear and cubic a = −0.75, half_pixel and align_corners, explicit scales or output sizes), and a
// plain f32 forward of an extractVit() encoder. The resize runs on the load path (once per grid, its output uploaded);
// the forward is the numerical reference of the node gates and of the real-model checks.
// SPDX-License-Identifier: MIT

/** Per-output-index source taps for one axis: { idx: Int32Array(out · k), w: Float64Array(out · k), k }. */
export function resizeAxis(inLen, outLen, { mode, ctm, scale }) {
  const k = mode === 'cubic' ? 4 : 2, idx = new Int32Array(outLen * k), w = new Float64Array(outLen * k);
  const s = scale ?? outLen / inLen;
  const clampI = (i) => Math.min(Math.max(i, 0), inLen - 1);
  for (let o = 0; o < outLen; o++) {
    let x = ctm === 'align_corners' ? (outLen === 1 ? 0 : (o * (inLen - 1)) / (outLen - 1)) : (o + 0.5) / s - 0.5;
    if (mode === 'linear') {
      x = Math.min(Math.max(x, 0), inLen - 1);   // ORT clamps the source coordinate for linear
      const x0 = Math.min(Math.floor(x), inLen - 1), x1 = Math.min(x0 + 1, inLen - 1), d = x - x0;
      idx[o * 2] = x0; idx[o * 2 + 1] = x1; w[o * 2] = 1 - d; w[o * 2 + 1] = d;
    } else {
      const A = -0.75, x0 = Math.floor(x), t = x - x0;
      const c = (d) => { d = Math.abs(d); return d <= 1 ? ((A + 2) * d - (A + 3)) * d * d + 1 : d < 2 ? ((A * d - 5 * A) * d + 8 * A) * d - 4 * A : 0; };
      for (let j = 0; j < 4; j++) { idx[o * 4 + j] = clampI(x0 - 1 + j); w[o * 4 + j] = c(t + 1 - j); }   // edge-clamped taps
    }
  }
  return { idx, w, k };
}

/** Resize planes [C, H, W] → [C, Ho, Wo] (separable; f64 accumulation, f32 output). */
export function resizePlanes(x, C, H, W, Ho, Wo, { mode, ctm, scaleY, scaleX }) {
  const ay = resizeAxis(H, Ho, { mode, ctm, scale: scaleY }), ax = resizeAxis(W, Wo, { mode, ctm, scale: scaleX });
  const tmp = new Float64Array(C * H * Wo), out = new Float32Array(C * Ho * Wo);
  for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) for (let o = 0; o < Wo; o++) {
    let s = 0; for (let j = 0; j < ax.k; j++) s += ax.w[o * ax.k + j] * x[(c * H + y) * W + ax.idx[o * ax.k + j]];
    tmp[(c * H + y) * Wo + o] = s;
  }
  for (let c = 0; c < C; c++) for (let o = 0; o < Ho; o++) for (let xx = 0; xx < Wo; xx++) {
    let s = 0; for (let j = 0; j < ay.k; j++) s += ay.w[o * ay.k + j] * tmp[(c * H + ay.idx[o * ay.k + j]) * Wo + xx];
    out[(c * Ho + o) * Wo + xx] = s;
  }
  return out;
}

/** The patch grid an encoder gives an H × W image, or a reason it cannot run it. */
export function gridFor(W, H, Wd) {
  const P = W.patch.P;
  if (H % P || Wd % P) return { reason: `image ${H}×${Wd} is not a multiple of patch ${P}` };
  const gh = H / P, gw = Wd / P, r = W.pos.resize;
  if (r.fixed && (gh !== W.pos.n0 || gw !== W.pos.n0)) return { reason: `grid ${gh}×${gw} (this export's position table is ${W.pos.n0}×${W.pos.n0}, input ${W.pos.n0 * P}×${W.pos.n0 * P} only)` };
  if (r.scales) {   // a constant-scale Resize (traced at one size): only the grid it produces is valid
    const oh = Math.floor(W.pos.n0 * r.scales[2]), ow = Math.floor(W.pos.n0 * r.scales[3]);
    if (oh !== gh || ow !== gw) return { reason: `grid ${gh}×${gw} (this export's position table resizes to ${oh}×${ow} only)` };
  }
  return { gh, gw };
}

/** Token position embedding for a grid: Float32Array [(1 + gh · gw), E] (row 0 = the class position), or [gh · gw, E]
 *  for an encoder without a class token (SigLIP: W.cls null). */
export function positionTable(W, gh, gw) {
  const { E } = W, { table, n0, resize: r, cls } = W.pos;
  const scaleY = r.scales ? r.scales[2] : undefined, scaleX = r.scales ? r.scales[3] : undefined;
  const planes = gh === n0 && gw === n0 && !r.scales ? table : resizePlanes(table, E, n0, n0, gh, gw, { mode: r.mode, ctm: r.ctm, scaleY, scaleX });
  const c0 = W.cls ? 1 : 0, out = new Float32Array((c0 + gh * gw) * E);
  if (c0) out.set(cls, 0);
  for (let p = 0; p < gh * gw; p++) for (let e = 0; e < E; e++) out[(c0 + p) * E + e] = planes[e * gh * gw + p];
  return out;
}

// ---------------------------------------------------------------- f32 forward

const erf = (x) => {   // Abramowitz–Stegun 7.1.26 refined by one Newton step on erf' (|err| < 1e-9 here)
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  let y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
};
export const geluRef = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
export const ACTS = {
  gelu: geluRef,
  quick_gelu: (x) => x / (1 + Math.exp(-1.702 * x)),
  gelu_tanh: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))),
};
export function layerNormRows(x, rows, D, g, b, eps) {
  const y = new Float32Array(rows * D);
  for (let r = 0; r < rows; r++) {
    let m = 0; for (let i = 0; i < D; i++) m += x[r * D + i]; m /= D;
    let v = 0; for (let i = 0; i < D; i++) { const d = x[r * D + i] - m; v += d * d; } v /= D;
    const inv = 1 / Math.sqrt(v + eps);
    for (let i = 0; i < D; i++) y[r * D + i] = (x[r * D + i] - m) * inv * g[i] + b[i];
  }
  return y;
}
export function matmulBias(x, M, K, w, N, b) {
  const y = new Float32Array(M * N), acc = new Float64Array(N);
  for (let m = 0; m < M; m++) {
    acc.fill(0);
    for (let k = 0; k < K; k++) { const xv = x[m * K + k]; if (xv === 0) continue; const row = k * N; for (let n = 0; n < N; n++) acc[n] += xv * w[row + n]; }
    for (let n = 0; n < N; n++) y[m * N + n] = acc[n] + (b ? b[n] : 0);
  }
  return y;
}
function attention(qkv, S, E, H, scale) {
  const D = E / H, out = new Float32Array(S * E), s = new Float64Array(S);
  for (let h = 0; h < H; h++) for (let i = 0; i < S; i++) {
    let mx = -Infinity;
    for (let j = 0; j < S; j++) {
      let d = 0; for (let c = 0; c < D; c++) d += qkv[i * 3 * E + h * D + c] * qkv[j * 3 * E + E + h * D + c];
      s[j] = d * scale; if (s[j] > mx) mx = s[j];
    }
    let sum = 0; for (let j = 0; j < S; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }
    for (let c = 0; c < D; c++) { let a = 0; for (let j = 0; j < S; j++) a += s[j] * qkv[j * 3 * E + 2 * E + h * D + c]; out[i * E + h * D + c] = a / sum; }
  }
  return out;
}
/** Patch embedding of one image [C, H, W] → [gh · gw, E]. */
export function patchEmbedRef(W, img, H, Wd) {
  const { P, C, w, b } = W.patch, E = W.E, gh = H / P, gw = Wd / P, out = new Float32Array(gh * gw * E);
  for (let ty = 0; ty < gh; ty++) for (let tx = 0; tx < gw; tx++) for (let e = 0; e < E; e++) {
    let a = b[e];
    for (let c = 0; c < C; c++) for (let ky = 0; ky < P; ky++) for (let kx = 0; kx < P; kx++) a += img[(c * H + ty * P + ky) * Wd + tx * P + kx] * w[((e * C + c) * P + ky) * P + kx];
    out[(ty * gw + tx) * E + e] = a;
  }
  return out;
}

/**
 * f32 forward of one image (pixel planes [C, H, W]). Returns { last } = final-norm tokens [S, E] and, when the encoder
 * has taps, `taps` = the final norm of each tapped block output (Depth Anything's four features), each [S, E].
 */
export function vitForwardRef(W, img, H, Wd, { layers = W.depth, project = matmulBias, attend = attention, patch = patchEmbedRef } = {}) {
  const g = gridFor(W, H, Wd); if (g.reason) throw new Error(g.reason);
  const { E, heads } = W, c0 = W.cls ? 1 : 0, S = c0 + g.gh * g.gw, pos = positionTable(W, g.gh, g.gw);
  const act = ACTS[W.act ?? 'gelu'];
  let x = new Float32Array(S * E);
  if (c0) x.set(W.cls, 0);
  x.set(patch(W, img, H, Wd), c0 * E);
  for (let i = 0; i < S * E; i++) x[i] += pos[i];
  if (W.preNorm) x = layerNormRows(x, S, E, W.preNorm.g, W.preNorm.b, W.preNorm.eps);
  const taps = [];
  for (let l = 0; l < layers; l++) {
    const B = W.blocks[l];
    const t = layerNormRows(x, S, E, B.ln1.g, B.ln1.b, B.ln1.eps);
    const a = attend(project(t, S, E, B.qkv.w, 3 * E, B.qkv.b), S, E, heads, W.scale);
    const o = project(a, S, E, B.o.w, E, B.o.b);
    for (let i = 0; i < S * E; i++) x[i] += o[i];
    const t2 = layerNormRows(x, S, E, B.ln2.g, B.ln2.b, B.ln2.eps);
    const h = project(t2, S, E, B.fc1.w, B.ffn, B.fc1.b);
    for (let i = 0; i < h.length; i++) h[i] = act(h[i]);
    const f = project(h, S, B.ffn, B.fc2.w, E, B.fc2.b);
    for (let i = 0; i < S * E; i++) x[i] += f[i];
    if (W.taps && W.taps.includes(l)) taps.push(layerNormRows(x, S, E, W.norm.g, W.norm.b, W.norm.eps));
  }
  if (W.head) return { ...clipHeadRef(W, x, S), taps, S, grid: g, raw: x };
  return { last: layerNormRows(x, S, E, W.norm.g, W.norm.b, W.norm.eps), taps, S, grid: g, raw: x };
}

/** The CLIP / SigLIP outputs of one image from the last block's tokens x [S, E]: { image_embeds, pooler_output,
 *  last_hidden_state, last_hidden_state_raw } (whichever the tower defines). */
export function clipHeadRef(W, x, S) {
  const { E } = W, r = { last_hidden_state_raw: x };
  if (W.head.kind === 'clip') {
    const pooled = layerNormRows(x.subarray(0, E), 1, E, W.norm.g, W.norm.b, W.norm.eps);
    r.pooler_output = pooled;
    if (W.head.proj) r.image_embeds = matmulBias(pooled, 1, E, W.head.proj.w, W.head.proj.N, null);
    return r;
  }
  const hd = W.head, last = layerNormRows(x, S, E, W.norm.g, W.norm.b, W.norm.eps);
  r.last_hidden_state = last;
  const kv = matmulBias(last, S, E, hd.wkv, 2 * E, hd.bkv), D = W.headDim, att = new Float32Array(E), sc = new Float64Array(S);
  for (let h = 0; h < W.heads; h++) {
    let mx = -Infinity;
    for (let j = 0; j < S; j++) { let d = 0; for (let c = 0; c < D; c++) d += hd.q[h * D + c] * kv[j * 2 * E + h * D + c]; sc[j] = d * hd.scale; if (sc[j] > mx) mx = sc[j]; }
    let sum = 0; for (let j = 0; j < S; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
    for (let c = 0; c < D; c++) { let a = 0; for (let j = 0; j < S; j++) a += sc[j] * kv[j * 2 * E + E + h * D + c]; att[h * D + c] = a / sum; }
  }
  const res = matmulBias(att, 1, E, hd.wo, E, hd.bo);
  const t = layerNormRows(res, 1, E, hd.ln.g, hd.ln.b, hd.ln.eps);
  const hh = matmulBias(t, 1, E, hd.fc1.w, hd.ffn, hd.fc1.b), f = ACTS[hd.act];
  for (let i = 0; i < hh.length; i++) hh[i] = f(hh[i]);
  const m = matmulBias(hh, 1, hd.ffn, hd.fc2.w, E, hd.fc2.b);
  for (let i = 0; i < E; i++) m[i] += res[i];
  r.pooler_output = m;
  return r;
}

/** A CLIP / SigLIP tower's graph output kinds (clip_weights.js) → their dims; headSteps computes each. */
export const TOWER_DIMS = {
  image_embeds: (W, r, B) => [B, W.head.proj.N],
  pooler_output: (W, r, B) => [B, W.E],
  last_hidden_state: (W, r, B) => [B, r.S, W.E],       // SigLIP: post_layernorm on every token
  last_hidden_state_raw: (W, r, B) => [B, r.S, W.E],   // CLIP: the encoder's last block, before post_layernorm
};
export function towerDims(kind, W, r, B) {
  const f = TOWER_DIMS[kind];
  if (!f) throw new Error(`output kind ${kind} (known: ${Object.keys(TOWER_DIMS).join(', ')})`);
  return f(W, r, B);
}

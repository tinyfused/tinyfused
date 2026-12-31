// SPDX-License-Identifier: MIT
// CPU references for every kernel (f64 math, Float32Array results): the parity harness and the node tests compare
// the WGSL / WASM kernels against these. Written from the definitions, independent of the shader code paths
// (direct convolution for Winograd, naive softmax for FlashAttention, exact erf for GELU).
import { WINOGRAD_AT, WINOGRAD_BT, WINOGRAD_G, WINOGRAD_G_SCALE } from './wgsl/vision_conv.mjs';

/** erf to ~1e-15: Maclaurin series below 3, continued fraction for erfc above. */
export function erf(x) {
  const a = Math.abs(x);
  if (a < 3) {
    let term = a, sum = a;
    for (let n = 1; n < 80; n++) { term *= (-a * a) / n; sum += term / (2 * n + 1); if (Math.abs(term) < 1e-17) break; }
    return Math.sign(x) * (2 / Math.sqrt(Math.PI)) * sum;
  }
  let k = a;
  for (let n = 60; n >= 1; n--) k = a + n / 2 / k;
  return Math.sign(x) * (1 - Math.exp(-a * a) / (Math.sqrt(Math.PI) * k));
}
export const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
export const silu = (x) => x / (1 + Math.exp(-x));
export const geluTanh = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
export const quickGelu = (x) => x / (1 + Math.exp(-1.702 * x));

export function gemmRef(A, B, { M, N, K, epilogue = 'NONE', bias, resid }) {
  const C = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += A[m * K + k] * B[k * N + n];
      if (epilogue !== 'NONE') s += bias[n];
      if (epilogue === 'BIAS_GELU') s = gelu(s);
      else if (epilogue === 'BIAS_SILU') s = silu(s);
      else if (epilogue === 'BIAS_GELU_TANH') s = geluTanh(s);
      else if (epilogue === 'BIAS_QUICK_GELU') s = quickGelu(s);
      else if (epilogue === 'BIAS_RELU') s = Math.max(s, 0);
      else if (epilogue === 'BIAS_RESIDUAL_ADD') s += resid[m * N + n];
      C[m * N + n] = s;
    }
  }
  return C;
}

export function gemvRef(W, x, { N, K, bias }) {
  const y = new Float32Array(N);
  for (let n = 0; n < N; n++) { let s = bias ? bias[n] : 0; for (let k = 0; k < K; k++) s += W[n * K + k] * x[k]; y[n] = s; }
  return y;
}

/** Naive attention: full score row, masked keys excluded, a fully masked row is 0. `bias` [Hq, S, Skv] is added to
 *  the scaled scores (shared by every batch). */
export function attentionRef(q, k, v, { B = 1, Hq, Hkv = Hq, S, Skv = S, D, causal = false, keyMask = null, scale = 1 / Math.sqrt(D), bias = null }) {
  const o = new Float32Array(B * Hq * S * D), g = Hq / Hkv;
  for (let b = 0; b < B; b++) for (let h = 0; h < Hq; h++) {
    const hk = Math.floor(h / g);
    for (let i = 0; i < S; i++) {
      const qb = ((b * Hq + h) * S + i) * D, sc = [], idx = [];
      for (let j = 0; j < Skv; j++) {
        if (causal && j > i + (Skv - S)) continue;
        if (keyMask && !keyMask[b * Skv + j]) continue;
        const kb = ((b * Hkv + hk) * Skv + j) * D;
        let s = 0; for (let d = 0; d < D; d++) s += q[qb + d] * k[kb + d];
        sc.push(s * scale + (bias ? bias[(h * S + i) * Skv + j] : 0)); idx.push(j);
      }
      if (!sc.length) continue;
      const mx = Math.max(...sc), p = sc.map((s) => Math.exp(s - mx)), l = p.reduce((a, c) => a + c, 0);
      for (let d = 0; d < D; d++) {
        let acc = 0;
        for (let t = 0; t < idx.length; t++) acc += p[t] * v[((b * Hkv + hk) * Skv + idx[t]) * D + d];
        o[qb + d] = acc / l;
      }
    }
  }
  return o;
}

export function layerNormRef(x, { rows, D, gamma, beta, eps = 1e-5, resid }) {
  const y = new Float32Array(rows * D), h = new Float32Array(rows * D);
  for (let r = 0; r < rows; r++) {
    let mean = 0;
    for (let c = 0; c < D; c++) { h[r * D + c] = x[r * D + c] + (resid ? resid[r * D + c] : 0); mean += x[r * D + c] + (resid ? resid[r * D + c] : 0); }
    mean /= D;
    let vr = 0;
    for (let c = 0; c < D; c++) { const d = x[r * D + c] + (resid ? resid[r * D + c] : 0) - mean; vr += d * d; }
    const rstd = 1 / Math.sqrt(vr / D + eps);
    for (let c = 0; c < D; c++) y[r * D + c] = (x[r * D + c] + (resid ? resid[r * D + c] : 0) - mean) * rstd * gamma[c] + beta[c];
  }
  return { y, h };
}

export function rmsNormRef(x, { rows, D, gamma, eps = 1e-5, resid }) {
  const y = new Float32Array(rows * D), h = new Float32Array(rows * D);
  for (let r = 0; r < rows; r++) {
    let ss = 0;
    for (let c = 0; c < D; c++) { const v = x[r * D + c] + (resid ? resid[r * D + c] : 0); h[r * D + c] = v; ss += v * v; }
    const rstd = 1 / Math.sqrt(ss / D + eps);
    for (let c = 0; c < D; c++) y[r * D + c] = (x[r * D + c] + (resid ? resid[r * D + c] : 0)) * rstd * gamma[c];
  }
  return { y, h };
}

export function ropeRef(x, pos, { tokens, heads, headDim, rotDim, theta = 10000, style = 'half', dims = 1 }) {
  const out = Float32Array.from(x), r = rotDim ?? (dims === 2 ? headDim / 2 : headDim), hr = r / 2;
  for (let t = 0; t < tokens; t++) for (let h = 0; h < heads; h++) for (let sec = 0; sec < dims; sec++) {
    const off = (t * heads + h) * headDim + sec * r, p = pos[t * dims + sec];
    for (let i = 0; i < hr; i++) {
      const [i0, i1] = style === 'half' ? [off + i, off + i + hr] : [off + 2 * i, off + 2 * i + 1];
      const ang = p * theta ** ((-2 * i) / r), a = x[i0], b = x[i1];
      out[i0] = a * Math.cos(ang) - b * Math.sin(ang);
      out[i1] = b * Math.cos(ang) + a * Math.sin(ang);
    }
  }
  return out;
}

export function swigluRef(gate, up, { M, F, layout = 'split', act = 'silu' }) {
  const f = act === 'gelu' ? gelu : silu;
  const out = new Float32Array(M * F);
  for (let r = 0; r < M; r++) for (let c = 0; c < F; c++) {
    const g = layout === 'split' ? gate[r * F + c] : gate[r * 2 * F + c];
    const u = layout === 'split' ? up[r * F + c] : gate[r * 2 * F + F + c];
    out[r * F + c] = f(g) * u;
  }
  return out;
}

/** Direct NCHW cross-correlation (PyTorch conv2d), weight [Cout, Cin, K, K], groups 1. */
export function conv2dRef(x, w, bias, { B = 1, C, H, W, Cout, K = 3, stride = 1, pad = 1 }) {
  const Ho = Math.floor((H + 2 * pad - K) / stride) + 1, Wo = Math.floor((W + 2 * pad - K) / stride) + 1;
  const y = new Float32Array(B * Cout * Ho * Wo);
  for (let b = 0; b < B; b++) for (let o = 0; o < Cout; o++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
    let s = bias ? bias[o] : 0;
    for (let c = 0; c < C; c++) for (let ky = 0; ky < K; ky++) {
      const iy = oy * stride + ky - pad; if (iy < 0 || iy >= H) continue;
      for (let kx = 0; kx < K; kx++) {
        const ix = ox * stride + kx - pad; if (ix < 0 || ix >= W) continue;
        s += x[((b * C + c) * H + iy) * W + ix] * w[((o * C + c) * K + ky) * K + kx];
      }
    }
    y[((b * Cout + o) * Ho + oy) * Wo + ox] = s;
  }
  return y;
}

/** Winograd F(4×4, 3×3) on the CPU with the same balanced matrices as the shaders (f64), for the algebra test. */
export function winogradRef(x, w, bias, { B = 1, C, H, W, Cout }) {
  const g = WINOGRAD_G.map((row, i) => row.map((v) => v * WINOGRAD_G_SCALE[i]));
  const mul = (A, X) => A.map((row) => X[0].map((_, j) => row.reduce((s, a, k) => s + a * X[k][j], 0)));
  const T = (X) => X[0].map((_, j) => X.map((row) => row[j]));
  const y = new Float32Array(B * Cout * H * W), ty = Math.ceil(H / 4), tx = Math.ceil(W / 4);
  const U = [];
  for (let o = 0; o < Cout; o++) for (let c = 0; c < C; c++) {
    const k = [0, 1, 2].map((r) => [0, 1, 2].map((s) => w[((o * C + c) * 3 + r) * 3 + s]));
    U[o * C + c] = mul(mul(g, k), T(g));
  }
  for (let b = 0; b < B; b++) for (let a = 0; a < ty; a++) for (let e = 0; e < tx; e++) {
    const V = [];
    for (let c = 0; c < C; c++) {
      const d = [...Array(6)].map((_, j) => [...Array(6)].map((__, i) => {
        const sy = 4 * a - 1 + j, sx = 4 * e - 1 + i;
        return sy >= 0 && sy < H && sx >= 0 && sx < W ? x[((b * C + c) * H + sy) * W + sx] : 0;
      }));
      V[c] = mul(mul(WINOGRAD_BT, d), T(WINOGRAD_BT));
    }
    for (let o = 0; o < Cout; o++) {
      const Mt = [...Array(6)].map((_, p) => [...Array(6)].map((__, q) => { let s = 0; for (let c = 0; c < C; c++) s += U[o * C + c][p][q] * V[c][p][q]; return s; }));
      const Y = mul(mul(WINOGRAD_AT, Mt), T(WINOGRAD_AT));
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        const oy = 4 * a + i, ox = 4 * e + j;
        if (oy < H && ox < W) y[((b * Cout + o) * H + oy) * W + ox] = Y[i][j] + (bias ? bias[o] : 0);
      }
    }
  }
  return y;
}

export function depthwiseRef(x, w, bias, { B = 1, C, H, W, K = 3, stride = 1, pad = (K - 1) >> 1 }) {
  const Ho = Math.floor((H + 2 * pad - K) / stride) + 1, Wo = Math.floor((W + 2 * pad - K) / stride) + 1;
  const y = new Float32Array(B * C * Ho * Wo);
  for (let b = 0; b < B; b++) for (let c = 0; c < C; c++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
    let s = bias[c];
    for (let ky = 0; ky < K; ky++) for (let kx = 0; kx < K; kx++) {
      const iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
      if (iy >= 0 && iy < H && ix >= 0 && ix < W) s += x[((b * C + c) * H + iy) * W + ix] * w[(c * K + ky) * K + kx];
    }
    y[((b * C + c) * Ho + oy) * Wo + ox] = s;
  }
  return y;
}

export function patchEmbedRef(x, w, bias, posEmbed, { B = 1, C, H, W, E, patch }) {
  const gw = W / patch, np = (H / patch) * gw, out = new Float32Array(B * np * E);
  for (let b = 0; b < B; b++) for (let t = 0; t < np; t++) for (let e = 0; e < E; e++) {
    const py = Math.floor(t / gw) * patch, px = (t % gw) * patch;
    let s = bias[e];
    for (let c = 0; c < C; c++) for (let ky = 0; ky < patch; ky++) for (let kx = 0; kx < patch; kx++) {
      s += x[((b * C + c) * H + py + ky) * W + px + kx] * w[((e * C + c) * patch + ky) * patch + kx];
    }
    if (posEmbed) s += posEmbed[t * E + e];
    out[(b * np + t) * E + e] = s;
  }
  return out;
}

export function resizeRef(x, { planes, H, W, Ho, Wo, mode = 'bilinear' }) {
  const out = new Float32Array(planes * Ho * Wo);
  for (let p = 0; p < planes; p++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
    let v;
    if (mode === 'nearest') {
      v = x[(p * H + Math.min(Math.floor((oy * H) / Ho), H - 1)) * W + Math.min(Math.floor((ox * W) / Wo), W - 1)];
    } else {
      const fy = mode === 'bilinear' ? Math.max((oy + 0.5) * (H / Ho) - 0.5, 0) : (Ho > 1 ? (oy * (H - 1)) / (Ho - 1) : 0);
      const fx = mode === 'bilinear' ? Math.max((ox + 0.5) * (W / Wo) - 0.5, 0) : (Wo > 1 ? (ox * (W - 1)) / (Wo - 1) : 0);
      const y0 = Math.min(Math.floor(fy), H - 1), x0 = Math.min(Math.floor(fx), W - 1), y1 = Math.min(y0 + 1, H - 1), x1 = Math.min(x0 + 1, W - 1);
      const ly = fy - y0, lx = fx - x0, at = (yy, xx) => x[(p * H + yy) * W + xx];
      v = (at(y0, x0) * (1 - lx) + at(y0, x1) * lx) * (1 - ly) + (at(y1, x0) * (1 - lx) + at(y1, x1) * lx) * ly;
    }
    out[(p * Ho + oy) * Wo + ox] = v;
  }
  return out;
}

/**
 * imagePreprocessKernel reference: rgba [srcH, srcW, 4] in texel units (rgba8unorm: byte / 255) -> NCHW [3, outH, outW]
 * via half-pixel bilinear resize (resizeRef 'bilinear'), (rgb · valueScale − mean) / std, optional BGR order.
 */
export function imagePreprocessRef(rgba, { srcW, srcH, outW, outH, mean = [0, 0, 0], std = [1, 1, 1], valueScale = 1, bgr = false }) {
  const planes = new Float32Array(3 * srcH * srcW);
  for (let i = 0; i < srcH * srcW; i++) for (let ch = 0; ch < 3; ch++) planes[ch * srcH * srcW + i] = rgba[4 * i + ch];
  const rs = resizeRef(planes, { planes: 3, H: srcH, W: srcW, Ho: outH, Wo: outW, mode: 'bilinear' });
  const out = new Float32Array(3 * outH * outW), n = outH * outW;
  for (let ch = 0; ch < 3; ch++) {
    const from = bgr ? 2 - ch : ch;
    for (let i = 0; i < n; i++) out[ch * n + i] = (rs[from * n + i] * valueScale - mean[ch]) / std[ch];
  }
  return out;
}

/**
 * fusedResidualNormKernel reference. h = (x + bias) + resid with each add rounded to f32 (the kernel's order), then
 * the norm in f64 with exact centring: y = norm(h) · gamma (+ beta).
 */
export function fusedResidualNormRef(x, { rows, D, gamma, beta, bias, resid, eps = 1e-5, norm = 'layernorm' }) {
  const h = new Float32Array(rows * D);
  for (let r = 0; r < rows; r++) for (let c = 0; c < D; c++) {
    let v = Math.fround(x[r * D + c]);
    if (bias) v = Math.fround(v + bias[c]);
    if (resid) v = Math.fround(v + resid[r * D + c]);
    h[r * D + c] = v;
  }
  const zero = new Float32Array(D);
  const ref = norm === 'layernorm' ? layerNormRef(h, { rows, D, gamma, beta: beta ?? zero, eps }) : rmsNormRef(h, { rows, D, gamma, eps });
  if (norm === 'rmsnorm' && beta) for (let r = 0; r < rows; r++) for (let c = 0; c < D; c++) ref.y[r * D + c] += beta[c];
  return { y: ref.y, h };
}

/**
 * fusedQkvRopeKernel reference. qkv [B·S, (Hq + 2·Hkv)·headDim]; returns q [B, Hq, S, headDim] and the caches
 * [B, Hkv, maxSeq, headDim] (`kCache` / `vCache` inputs are copied first, so untouched slots keep their values).
 */
export function fusedQkvRopeRef(qkv, pos, { B = 1, S, Hq, Hkv = Hq, headDim, rotDim, maxSeq, posOffset = 0, theta = 10000, style = 'half', dims = 1, kCache, vCache }) {
  const H = Hq + 2 * Hkv, tokens = B * S, r = rotDim ?? 2 * Math.floor(headDim / dims / 2);
  const rot = ropeRef(qkv, pos, { tokens, heads: H, headDim, rotDim: r, theta, style, dims });
  const q = new Float32Array(B * Hq * S * headDim);
  const k = kCache ? Float32Array.from(kCache) : new Float32Array(B * Hkv * maxSeq * headDim);
  const v = vCache ? Float32Array.from(vCache) : new Float32Array(B * Hkv * maxSeq * headDim);
  for (let t = 0; t < tokens; t++) {
    const b = Math.floor(t / S), s = t % S;
    for (let h = 0; h < H; h++) {
      const src = (t * H + h) * headDim;
      let dst, from = rot;
      if (h < Hq) dst = [q, ((b * Hq + h) * S + s) * headDim];
      else if (h < Hq + Hkv) dst = [k, ((b * Hkv + h - Hq) * maxSeq + posOffset + s) * headDim];
      else { dst = [v, ((b * Hkv + h - Hq - Hkv) * maxSeq + posOffset + s) * headDim]; from = qkv; }
      for (let d = 0; d < headDim; d++) dst[0][dst[1] + d] = from[src + d];
    }
  }
  return { q, kCache: k, vCache: v };
}

// ---------------------------------------------------------------- WASM kernel references (FP32, sequential)

const fr = Math.fround;
export function dotF32(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s = fr(s + fr(a[i] * b[i])); return s; }
export function gemvF32(w, x, rows, cols) { const y = new Float32Array(rows); for (let r = 0; r < rows; r++) y[r] = dotF32(w.subarray(r * cols, (r + 1) * cols), x); return y; }
export function conv1dF32(x, w) {
  const m = Math.max(0, x.length - w.length + 1), y = new Float32Array(m);
  for (let i = 0; i < m; i++) { let s = 0; for (let j = 0; j < w.length; j++) s = fr(s + fr(x[i + j] * w[j])); y[i] = s; }
  return y;
}
export function layerNormF32(x, g, b, eps = 1e-5) {
  const n = x.length; let s = 0;
  for (let i = 0; i < n; i++) s = fr(s + x[i]);
  const mean = fr(s / n); let v = 0;
  for (let i = 0; i < n; i++) { const d = fr(x[i] - mean); v = fr(v + fr(d * d)); }
  const rstd = fr(1 / fr(Math.sqrt(fr(fr(v / n) + fr(eps)))));
  return Float32Array.from(x, (xi, i) => fr(fr(fr(fr(xi - mean) * rstd) * g[i]) + b[i]));
}
/** Direct DFT in f64 (the FFT's ground truth). */
export function dftRef(re, im) {
  const n = re.length, oRe = new Float64Array(n), oIm = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let sr = 0, si = 0;
    for (let t = 0; t < n; t++) { const a = (-2 * Math.PI * ((k * t) % n)) / n; sr += re[t] * Math.cos(a) - im[t] * Math.sin(a); si += re[t] * Math.sin(a) + im[t] * Math.cos(a); }
    oRe[k] = sr; oIm[k] = si;
  }
  return { re: oRe, im: oIm };
}
/** Radix-2 FFT in FP32 with the same twiddles and butterfly order as the WASM kernel. */
export function fftF32(reIn, imIn, tw) {
  const n = reIn.length, re = Float32Array.from(reIn), im = Float32Array.from(imIn);
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let half = 1; half < n; half <<= 1) {
    for (let start = 0; start < n; start += 2 * half) {
      for (let k = 0; k < half; k++) {
        const wr = tw[half - 1 + k], wi = tw[n - 1 + half - 1 + k], a = start + k, b = a + half;
        const tr = fr(fr(wr * re[b]) - fr(wi * im[b])), ti = fr(fr(wr * im[b]) + fr(wi * re[b]));
        const ar = re[a], ai = im[a];
        re[b] = fr(ar - tr); im[b] = fr(ai - ti); re[a] = fr(ar + tr); im[a] = fr(ai + ti);
      }
    }
  }
  return { re, im };
}

/** max |a − b| over two arrays (NaN anywhere → Infinity). */
export function maxAbsErr(a, b) {
  if (a.length !== b.length) throw new Error(`length ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d; }
  return m;
}

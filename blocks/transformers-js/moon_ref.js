// ref.js — plain-JS f32 reference forward of Moonshine base (UsefulSensors/moonshine-base via onnx-community ONNX
// @ b1e9b6aa, MIT), built from the fp32 initializers. The spec every WGSL kernel is checked against (E358b).
// Weights are located by GRAPH STRUCTURE (MatMul node name → its initializer; the Add after it → bias), not by
// the anonymous onnx::MatMul_ numbering. f64 accumulation; tensors stored as Float32Array.
// SPDX-License-Identifier: MIT
import { listGraph, readInitializers } from './moon_onnx_tap.js';
export const CFG = { H: 416, NH: 8, HD: 52, ROT: 32, FF: 1664, L: 8, V: 32768, theta: 10000, eps: 1e-5, gnEps: 1e-5 };

// --- weight map -------------------------------------------------------------------------------------------------
export function weightMap(buf, prefix = '') {
  const g = listGraph(buf), initNames = new Set(g.inits.map((i) => i.name)), byOut = {}, mm = {};
  for (const n of g.nodes) for (const o of n.out) byOut[o] = n;
  const consumers = {}; for (const n of g.nodes) for (const i of n.in) (consumers[i] = consumers[i] || []).push(n);
  for (const n of g.nodes) {
    if (n.op !== 'MatMul' || !initNames.has(n.in[1])) continue;
    const key = n.name.replace(/^\//, '').replace(/^model\/decoder\//, '').replace(/\/MatMul$/, '');
    let bias = null; for (const c of consumers[n.out[0]] || []) if (c.op === 'Add') { const b = c.in.find((x) => x !== n.out[0] && initNames.has(x)); if (b) bias = b; }
    mm[key] = { w: n.in[1], b: bias };
  }
  const I = readInitializers(buf);
  const get = (name) => { const t = I[name]; if (!t) throw new Error('missing init ' + name); return t.data; };
  return { mm, I, get, inits: g.inits, inputs: g.inputs, outputs: g.outputs, nodes: g.nodes };
}

// --- primitives ---------------------------------------------------------------------------------------------------
export function matmul(x, M, K, W, N, b) {           // x [M, K] · W [K, N] (+ b)
  const y = new Float32Array(M * N), acc = new Float64Array(N);
  for (let m = 0; m < M; m++) { if (b) for (let n = 0; n < N; n++) acc[n] = b[n]; else acc.fill(0);
    for (let k = 0; k < K; k++) { const a = x[m * K + k]; if (a === 0) continue; const o = k * N; for (let n = 0; n < N; n++) acc[n] += a * W[o + n]; }
    for (let n = 0; n < N; n++) y[m * N + n] = acc[n]; }
  return y;
}
export function layerNorm(x, M, D, g, eps) {
  const y = new Float32Array(M * D);
  for (let m = 0; m < M; m++) { let s = 0, s2 = 0; for (let d = 0; d < D; d++) s += x[m * D + d]; const mu = s / D;
    for (let d = 0; d < D; d++) { const t = x[m * D + d] - mu; s2 += t * t; } const r = 1 / Math.sqrt(s2 / D + eps);
    for (let d = 0; d < D; d++) y[m * D + d] = (x[m * D + d] - mu) * r * g[d]; }
  return y;
}
function erf(x) { // W. J. Cody-grade not needed; Abramowitz–Stegun 7.1.26 refined by one Newton step on erfc ≈ 1e-9
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  let y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  // Newton refinement: erf'(x) = 2/sqrt(pi) exp(-x²); solve via series check is costly — one Taylor step on the residual of the
  // A–S formula is not available without a true erf, so keep A–S (|err| ≤ 1.5e-7, well under f32 GELU tolerance).
  return s * y;
}
export const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));
export const silu = (v) => v / (1 + Math.exp(-v));
export function conv1d(x, Cin, L, W, Cout, k, s, b) { // x [Cin, L], W [Cout, Cin, k] → [Cout, Lout], no padding
  const Lo = Math.floor((L - k) / s) + 1, y = new Float32Array(Cout * Lo);
  for (let co = 0; co < Cout; co++) for (let t = 0; t < Lo; t++) { let a = b ? b[co] : 0;
    for (let ci = 0; ci < Cin; ci++) { const xo = ci * L + t * s, wo = (co * Cin + ci) * k; for (let j = 0; j < k; j++) a += x[xo + j] * W[wo + j]; }
    y[co * Lo + t] = a; }
  return { y, Lo };
}
// RoPE on [T, NH*HD] in place, first ROT dims of each head. style 'il' = interleaved pairs (2i, 2i+1) with freq i;
// 'half' = (i, i + ROT/2).
export function rope(x, T, pos0, style, c = CFG) {
  for (let t = 0; t < T; t++) for (let h = 0; h < c.NH; h++) for (let i = 0; i < c.ROT / 2; i++) {
    const f = (pos0 + t) / Math.pow(c.theta, (2 * i) / c.ROT), co = Math.cos(f), si = Math.sin(f), o = t * c.H + h * c.HD;
    const ia = style === 'il' ? o + 2 * i : o + i, ib = style === 'il' ? o + 2 * i + 1 : o + i + c.ROT / 2;
    const a = x[ia], bb = x[ib]; x[ia] = a * co - bb * si; x[ib] = bb * co + a * si; }
}
// attention: q [Tq, H], k / v [Tk, H]; causal offset: query t may see keys ≤ t + off (off = Tk − Tq), or all if !causal
export function attention(q, Tq, k, v, Tk, causal, c = CFG) {
  const o = new Float32Array(Tq * c.H), sc = new Float64Array(Tk), sc0 = 1 / Math.sqrt(c.HD), off = Tk - Tq;
  for (let h = 0; h < c.NH; h++) for (let t = 0; t < Tq; t++) { const lim = causal ? t + off + 1 : Tk; let mx = -Infinity;
    for (let j = 0; j < lim; j++) { let s = 0; for (let d = 0; d < c.HD; d++) s += q[t * c.H + h * c.HD + d] * k[j * c.H + h * c.HD + d]; sc[j] = s * sc0; if (sc[j] > mx) mx = sc[j]; }
    let z = 0; for (let j = 0; j < lim; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
    for (let d = 0; d < c.HD; d++) { let a = 0; for (let j = 0; j < lim; j++) a += sc[j] * v[j * c.H + h * c.HD + d]; o[t * c.H + h * c.HD + d] = a / z; } }
  return o;
}
const add = (a, b) => { for (let i = 0; i < a.length; i++) a[i] += b[i]; return a; };

// --- encoder -------------------------------------------------------------------------------------------------------
export function encoder(W, pcm, opt = {}, c = CFG) {
  const style = opt.rope || 'il', mmw = (key) => W.mm[key] || (() => { throw new Error('no matmul ' + key); })();
  const lin = (x, M, K, key, N) => { const e = mmw(key); return matmul(x, M, K, W.get(e.w), N, e.b ? W.get(e.b) : null); };
  const st = {};
  let { y: a, Lo: L1 } = conv1d(pcm, 1, pcm.length, W.get('conv1.weight'), c.H, 127, 64, null);
  if (opt.stages) st.conv1 = a.slice();
  for (let i = 0; i < a.length; i++) a[i] = Math.tanh(a[i]);
  { let s = 0, s2 = 0; for (const v of a) s += v; let mu = s / a.length; for (const v of a) s2 += (v - mu) ** 2;
    if (opt.gnF32) { const f = Math.fround; let fs = 0, fq = 0; for (const v of a) { fs = f(fs + v); fq = f(fq + f(v * v)); } mu = f(fs / a.length); s2 = f(f(fq / a.length) - f(mu * mu)) * a.length; } // one-pass f32 E[x²]−μ² (hypothesis: ORT)
    const r = 1 / Math.sqrt(s2 / a.length + (opt.gnEps ?? c.gnEps)); if (opt.stages) st.gnVar = s2 / a.length;
    const g = W.gnMul, b = W.gnAdd; for (let ch = 0; ch < c.H; ch++) for (let t = 0; t < L1; t++) a[ch * L1 + t] = (a[ch * L1 + t] - mu) * r * g[ch] + b[ch]; }
  if (opt.stages) st.gn = a.slice();
  let { y: b2, Lo: L2 } = conv1d(a, c.H, L1, W.get('conv2.weight'), 2 * c.H, 7, 3, W.get('conv2.bias'));
  if (opt.stages) st.conv2 = b2.slice();
  for (let i = 0; i < b2.length; i++) b2[i] = gelu(b2[i]);
  if (opt.stages) st.gelu2 = b2.slice();
  let { y: b3, Lo: T } = conv1d(b2, 2 * c.H, L2, W.get('conv3.weight'), c.H, 3, 2, W.get('conv3.bias')); for (let i = 0; i < b3.length; i++) b3[i] = gelu(b3[i]);
  let x = new Float32Array(T * c.H); for (let ch = 0; ch < c.H; ch++) for (let t = 0; t < T; t++) x[t * c.H + ch] = b3[ch * T + t];
  const taps = Object.assign(st, { stem: x.slice() });
  for (let l = 0; l < c.L; l++) {
    const P = `layers.${l}/self_attn/`;
    let h = layerNorm(x, T, c.H, W.get(`layers.${l}.input_layernorm.weight`), c.eps);
    const q = lin(h, T, c.H, P + 'q_proj', c.H), k = lin(h, T, c.H, P + 'k_proj', c.H), v = lin(h, T, c.H, P + 'v_proj', c.H);
    rope(q, T, 0, style); rope(k, T, 0, style);
    add(x, lin(attention(q, T, k, v, T, false), T, c.H, P + 'dense', c.H));
    h = layerNorm(x, T, c.H, W.get(`layers.${l}.post_attention_layernorm.weight`), c.eps);
    const f = lin(h, T, c.H, `layers.${l}/mlp/fc1`, c.FF); for (let i = 0; i < f.length; i++) f[i] = gelu(f[i]);
    add(x, lin(f, T, c.FF, `layers.${l}/mlp/fc2`, c.H));
    if (l === 0) taps.l0 = x.slice();
  }
  return { out: layerNorm(x, T, c.H, W.get(W.encNorm), c.eps), T, taps };
}

// --- decoder (KV cache; one token per call) ------------------------------------------------------------------------
export function decoderState(W, enc, T, c = CFG) {
  const lin = (x, M, K, key, N) => { const e = W.mm[key]; if (!e) throw new Error('no matmul ' + key); return matmul(x, M, K, W.get(e.w), N, e.b ? W.get(e.b) : null); };
  const cross = []; for (let l = 0; l < c.L; l++) cross.push({ k: lin(enc, T, c.H, `layers.${l}/encoder_attn/k_proj`, c.H), v: lin(enc, T, c.H, `layers.${l}/encoder_attn/v_proj`, c.H) });
  return { lin, cross, T, self: Array.from({ length: c.L }, () => ({ k: [], v: [] })), pos: 0 };
}
export function decoderStep(W, S, tok, opt = {}, c = CFG) {
  const style = opt.rope || 'il', glu = opt.glu || 'xg', E = W.get('model.decoder.embed_tokens.weight'), lin = S.lin;
  let x = E.slice(tok * c.H, tok * c.H + c.H);
  for (let l = 0; l < c.L; l++) {
    const P = `layers.${l}/`, N = (n) => W.get(`model.decoder.layers.${l}.${n}.weight`);
    let h = layerNorm(x, 1, c.H, N('input_layernorm'), c.eps);
    const q = lin(h, 1, c.H, P + 'self_attn/q_proj', c.H), k = lin(h, 1, c.H, P + 'self_attn/k_proj', c.H), v = lin(h, 1, c.H, P + 'self_attn/v_proj', c.H);
    rope(q, 1, S.pos, style); rope(k, 1, S.pos, style);
    S.self[l].k.push(k); S.self[l].v.push(v);
    const n = S.self[l].k.length, K = new Float32Array(n * c.H), Vv = new Float32Array(n * c.H);
    for (let j = 0; j < n; j++) { K.set(S.self[l].k[j], j * c.H); Vv.set(S.self[l].v[j], j * c.H); }
    add(x, lin(attention(q, 1, K, Vv, n, true), 1, c.H, P + 'self_attn/dense', c.H));
    h = layerNorm(x, 1, c.H, N('post_attention_layernorm'), c.eps);
    const qc = lin(h, 1, c.H, P + 'encoder_attn/q_proj', c.H);
    add(x, lin(attention(qc, 1, S.cross[l].k, S.cross[l].v, S.T, false), 1, c.H, P + 'encoder_attn/dense', c.H));
    h = layerNorm(x, 1, c.H, N('final_layernorm'), c.eps);
    const u = lin(h, 1, c.H, P + 'mlp/up_proj', 2 * c.FF), g = new Float32Array(c.FF);
    for (let i = 0; i < c.FF; i++) { const a = u[i], b = u[c.FF + i]; g[i] = glu === 'xg' ? a * silu(b) : b * silu(a); }
    add(x, lin(g, 1, c.FF, P + 'mlp/down_proj', c.H));
  }
  S.pos++;
  const hN = layerNorm(x, 1, c.H, W.get('model.decoder.norm.weight'), c.eps), logits = new Float32Array(c.V);
  for (let t = 0; t < c.V; t++) { let a = 0; for (let d = 0; d < c.H; d++) a += hN[d] * E[t * c.H + d]; logits[t] = a; }
  return logits;
}

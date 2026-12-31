// dec_ref.js — E676 step 2 (dev): plain-JS reference of the SlimSAM prompt encoder + mask decoder (HF SamPromptEncoder /
// SamMaskDecoder semantics, read off the Xenova ONNX graph: see results of inv.js), f32 storage, f64 accumulation.
// The WASM path supplies SIMD projections. Without them this remains the JS reference.
// SPDX-License-Identifier: MIT
function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) { let p = 0; while (p < u8.length) { let key; [key, p] = varintAt(u8, p); const f = Math.floor(key / 8), w = key & 7;
  if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; } else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
  else if (w === 1) { p += 8; } else if (w === 5) { p += 4; } else throw new Error('wire ' + w); } }
const td = new TextDecoder();
// initializers (float32 raw_data only) → { name: Float32Array }
export function decoderInits(u8) {
  const I = {};
  for (const [f, , g] of fields(u8)) { if (f !== 7) continue;
    for (const [gf, , gv] of fields(g)) { if (gf !== 5) continue;
      let name = '', dt = 0, raw = null, dims = []; for (const [tf, tw, tv] of fields(gv)) { if (tf === 1) { if (tw === 0) dims.push(tv); else { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); dims.push(d); } } } else if (tf === 2) dt = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) raw = tv; }
      if (dt === 1 && raw) { const c = raw.slice(); I[name] = new Float32Array(c.buffer, 0, c.byteLength / 4); I[name].dims = dims; } } }
  return I;
}
const MM = (n) => 'onnx::MatMul_' + n, P = 'mask_decoder.';
// weight map (ONNX MatMul weights are [in][out]); order = module order (checked by shape + parity)
export function decoderWeights(I) {
  const g = (k) => { const t = I[k]; if (!t) throw new Error('missing ' + k); return t; };
  const att = (pre, q, k, v, o) => ({ q: g(MM(q)), k: g(MM(k)), v: g(MM(v)), o: g(MM(o)), bq: g(pre + '.q_proj.bias'), bk: g(pre + '.k_proj.bias'), bv: g(pre + '.v_proj.bias'), bo: g(pre + '.out_proj.bias') });
  const ln = (pre) => ({ g: g(pre + '.weight'), b: g(pre + '.bias') });
  const layer = (l, b) => { const T = `${P}transformer.layers.${l}`;
    return { sa: att(T + '.self_attn', b, b + 1, b + 2, b + 6), ln1: ln(T + '.layer_norm1'), t2i: att(T + '.cross_attn_token_to_image', b + 7, b + 8, b + 9, b + 13), ln2: ln(T + '.layer_norm2'),
      l1: g(MM(b + 14)), b1: g(T + '.mlp.lin1.bias'), l2: g(MM(b + 15)), b2: g(T + '.mlp.lin2.bias'), ln3: ln(T + '.layer_norm3'),
      i2t: att(T + '.cross_attn_image_to_token', b + 16, b + 17, b + 18, b + 22), ln4: ln(T + '.layer_norm4') }; };
  const mlp3 = (pre, a) => ({ w0: g(MM(a)), b0: g(pre + '.proj_in.bias'), w1: g(MM(a + 1)), b1: g(pre + '.layers.0.bias'), w2: g(MM(a + 2)), b2: g(pre + '.proj_out.bias') });
  return {
    pe: g('shared_image_embedding.positional_embedding'), nap: g('prompt_encoder.not_a_point_embed.weight'), pt0: g('onnx::Add_1927'), pt1: g('onnx::Add_1929'),
    noMask: g('onnx::Expand_1930'), outTok: g('onnx::Expand_1934'),
    layers: [layer(0, 1941), layer(1, 1964)], fin: att(P + 'transformer.final_attn_token_to_image', 1987, 1988, 1989, 1993), lnF: ln(P + 'transformer.layer_norm_final_attn'),
    up1: g(P + 'upscale_conv1.weight'), ub1: g(P + 'upscale_conv1.bias'), ulnG: g('onnx::Mul_1999'), ulnB: g('onnx::Add_2001'), up2: g(P + 'upscale_conv2.weight'), ub2: g(P + 'upscale_conv2.bias'),
    hyper: [0, 1, 2, 3].map((i) => mlp3(`${P}output_hypernetworks_mlps.${i}`, 2002 + 3 * i)), iou: mlp3(P + 'iou_prediction_head', 2015),
  };
}
// X [n][din] · W [din][dout] + b → Float32Array [n][dout]
function lin(X, n, din, W, dout, b, act = null) {
  const Y = new Float32Array(n * dout);
  for (let r = 0; r < n; r++) for (let c = 0; c < dout; c++) { let s = b ? b[c] : 0; for (let k = 0; k < din; k++) s += X[r * din + k] * W[k * dout + c]; Y[r * dout + c] = act ? act(s) : s; }
  return Y;
}
const relu = (x) => (x > 0 ? x : 0);
function layerNorm(X, n, d, L, eps = 1e-6) {
  const Y = new Float32Array(n * d);
  for (let r = 0; r < n; r++) { let m = 0; for (let k = 0; k < d; k++) m += X[r * d + k]; m /= d; let v = 0; for (let k = 0; k < d; k++) { const t = X[r * d + k] - m; v += t * t; } v /= d;
    const inv = 1 / Math.sqrt(v + eps); for (let k = 0; k < d; k++) Y[r * d + k] = (X[r * d + k] - m) * inv * L.g[k] + L.b[k]; }
  return Y;
}
const add = (A, B) => { const Y = new Float32Array(A.length); for (let i = 0; i < A.length; i++) Y[i] = A[i] + B[i]; return Y; };
// SamAttention: q from Q [nq][256], k from K [nk][256], v from V [nk][256]; internal dim di, H heads
function attention(linear, Q, nq, K, nk, V, A, di, H = 8) {
  const q = linear(Q, nq, 256, A.q, di, A.bq), k = linear(K, nk, 256, A.k, di, A.bk), v = linear(V, nk, 256, A.v, di, A.bv), dh = di / H, sc = 1 / Math.sqrt(dh);
  const O = new Float32Array(nq * di), s = new Float64Array(nk);
  for (let h = 0; h < H; h++) for (let i = 0; i < nq; i++) {
    let mx = -Infinity; for (let j = 0; j < nk; j++) { let d = 0; for (let c = 0; c < dh; c++) d += q[i * di + h * dh + c] * k[j * di + h * dh + c]; s[j] = d * sc; if (s[j] > mx) mx = s[j]; }
    let z = 0; for (let j = 0; j < nk; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
    for (let c = 0; c < dh; c++) { let a = 0; for (let j = 0; j < nk; j++) a += s[j] * v[j * di + h * dh + c]; O[i * di + h * dh + c] = a / z; }
  }
  return linear(O, nq, di, A.o, 256, A.bo);
}
const erf = (x) => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
// emb, pos: Float32Array [256][64][64]; points [[x, y], ...] in the 1024 frame; labels (default 1) → { iou_scores[3], pred_masks[3·256·256] }
export function decodeRef(Wt, emb, pos, points, labels, project = lin) {
  const attn = (...args) => attention(project, ...args);
  const n = points.length, np = n + 1;
  // prompt encoder: shift, pad (label −1), Fourier features, label embeddings
  const sp = new Float32Array(np * 256);
  for (let i = 0; i < np; i++) {
    const lab = i < n ? (labels ? labels[i] : 1) : -1;
    if (lab === -1) { sp.set(Wt.nap, i * 256); continue; }
    if (lab === -10) continue;
    const x = (points[i][0] + 0.5) / 1024 * 2 - 1, y = (points[i][1] + 0.5) / 1024 * 2 - 1;
    for (let c = 0; c < 128; c++) { const t = 2 * Math.PI * (x * Wt.pe[c] + y * Wt.pe[128 + c]); sp[i * 256 + c] = Math.sin(t); sp[i * 256 + 128 + c] = Math.cos(t); }
    const e = lab === 0 ? Wt.pt0 : lab === 1 ? Wt.pt1 : null; if (e) for (let c = 0; c < 256; c++) sp[i * 256 + c] += e[c];
  }
  const T = 5 + np, tok = new Float32Array(T * 256); tok.set(Wt.outTok, 0); tok.set(sp, 5 * 256);
  // image tokens [4096][256] = (emb + no_mask)^T, pos^T
  const keys0 = new Float32Array(4096 * 256), kpe = new Float32Array(4096 * 256);
  for (let c = 0; c < 256; c++) for (let p = 0; p < 4096; p++) { keys0[p * 256 + c] = emb[c * 4096 + p] + Wt.noMask[c]; kpe[p * 256 + c] = pos[c * 4096 + p]; }
  let q = tok, keys = keys0;
  for (let l = 0; l < 2; l++) {
    const L = Wt.layers[l];
    if (l === 0) q = attn(q, T, q, T, q, L.sa, 256); else { const qp = add(q, tok); q = add(q, attn(qp, T, qp, T, q, L.sa, 256)); }
    q = layerNorm(q, T, 256, L.ln1);
    { const qp = add(q, tok), kp = add(keys, kpe); q = add(q, attn(qp, T, kp, 4096, keys, L.t2i, 128)); q = layerNorm(q, T, 256, L.ln2); }
    q = add(q, lin(lin(q, T, 256, L.l1, 2048, L.b1, relu), T, 2048, L.l2, 256, L.b2)); q = layerNorm(q, T, 256, L.ln3);
    { const qp = add(q, tok), kp = add(keys, kpe); keys = add(keys, attn(kp, 4096, qp, T, q, L.i2t, 128)); keys = layerNorm(keys, 4096, 256, L.ln4); }
  }
  { const qp = add(q, tok), kp = add(keys, kpe); q = add(q, attn(qp, T, kp, 4096, keys, Wt.fin, 128)); q = layerNorm(q, T, 256, Wt.lnF); }
  // upscaling: keys [4096][256] → img [256][64][64] → convT 2×2 s2 → [64][128][128] → LN over channels → GELU → convT → [32][256][256] → GELU
  const u1 = new Float32Array(64 * 128 * 128);
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) { const kr = (y * 64 + x) * 256;
    for (let co = 0; co < 64; co++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) { let s = Wt.ub1[co]; for (let ci = 0; ci < 256; ci++) s += keys[kr + ci] * Wt.up1[((ci * 64 + co) * 2 + dy) * 2 + dx]; u1[co * 16384 + (2 * y + dy) * 128 + 2 * x + dx] = s; } }
  for (let p = 0; p < 16384; p++) { let m = 0; for (let c = 0; c < 64; c++) m += u1[c * 16384 + p]; m /= 64; let v = 0; for (let c = 0; c < 64; c++) { const t = u1[c * 16384 + p] - m; v += t * t; } v /= 64;
    const inv = 1 / Math.sqrt(v + 1e-6); for (let c = 0; c < 64; c++) u1[c * 16384 + p] = gelu((u1[c * 16384 + p] - m) * inv * Wt.ulnG[c] + Wt.ulnB[c]); }
  const u2 = new Float32Array(32 * 65536);
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) for (let co = 0; co < 32; co++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
    let s = Wt.ub2[co]; for (let ci = 0; ci < 64; ci++) s += u1[ci * 16384 + y * 128 + x] * Wt.up2[((ci * 32 + co) * 2 + dy) * 2 + dx]; u2[co * 65536 + (2 * y + dy) * 256 + 2 * x + dx] = gelu(s); }
  // hypernetworks on mask tokens 1..4, masks, IoU head on token 0
  const masks = new Float32Array(3 * 65536), iouAll = (() => { const M = Wt.iou; return lin(lin(lin(q.subarray(0, 256), 1, 256, M.w0, 256, M.b0, relu), 1, 256, M.w1, 256, M.b1, relu), 1, 256, M.w2, 4, M.b2); })();
  for (let i = 1; i < 4; i++) { const M = Wt.hyper[i], h = lin(lin(lin(q.subarray((1 + i) * 256, (2 + i) * 256), 1, 256, M.w0, 256, M.b0, relu), 1, 256, M.w1, 256, M.b1, relu), 1, 256, M.w2, 32, M.b2);
    for (let p = 0; p < 65536; p++) { let s = 0; for (let c = 0; c < 32; c++) s += h[c] * u2[c * 65536 + p]; masks[(i - 1) * 65536 + p] = s; } }
  return { iou_scores: iouAll.subarray(1, 4), pred_masks: masks };
}

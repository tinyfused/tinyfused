// Florence-2-base DaViT vision encoder + image projection in WGSL (MIT, tinyfused lab, run 273, E1005 = build M1).
// SPDX-License-Identifier: MIT
// Shapes baked for 768² input: grids 192 / 96 / 48 / 24, dims 128 / 256 / 512 / 1024, depths 1 / 1 / 9 / 1,
// heads = groups = C / 32 (head dim 32), window 12 (no padding at these grids). Layout: tokens [N][C] row-major, f32.
// Reference: modeling_florence2.py (DaViT, ChannelAttention q·N^-0.5, WindowAttention head_dim^-0.5, PreNorm residuals).
import { bindGroup, gpuWork } from './webgpu_core/gpu_work.mjs';
const DIMS = [128, 256, 512, 1024], DEPTHS = [1, 1, 9, 1], GRID = [192, 96, 48, 24], WS = 12, EPS = 1e-5;
const P = 'vision_tower.';

const LN = (C, M) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> Bt: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
var<workgroup> red: array<f32, 64>;
fn rsum(v: f32, li: u32) -> f32 { red[li] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r; }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let m = wg.x + wg.y * 32768u; if (m >= ${M}u) { return; } let b = m * ${C}u;
  var s0 = 0.0; for (var c = li; c < ${C}u; c += 64u) { s0 += X[b + c]; }
  let mean = rsum(s0, li) / ${C}.0;
  var s1 = 0.0; for (var c = li; c < ${C}u; c += 64u) { let d = X[b + c] - mean; s1 += d * d; }
  let rs = inverseSqrt(rsum(s1, li) / ${C}.0 + ${EPS});
  for (var c = li; c < ${C}u; c += 64u) { Out[b + c] = (X[b + c] - mean) * rs * G[c] + Bt[c]; }
}`;
// depthwise 3×3, pad 1, + bias + residual: Out = X + dw(X)
const DW = (H, C) => `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wd: array<f32>;
@group(0) @binding(2) var<storage, read> Bd: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 256u; if (i >= ${H * H * C}u) { return; }
  let c = i % ${C}u; let m = i / ${C}u; let y = i32(m / ${H}u); let x = i32(m % ${H}u);
  var s = Bd[c];
  for (var ky = 0; ky < 3; ky++) { let yy = y + ky - 1; if (yy < 0 || yy >= ${H}) { continue; }
    for (var kx = 0; kx < 3; kx++) { let xx = x + kx - 1; if (xx < 0 || xx >= ${H}) { continue; }
      s += Wd[c * 9u + u32(ky * 3 + kx)] * X[u32(yy * ${H} + xx) * ${C}u + c]; } }
  Out[i] = X[i] + s;
}`;
// window attention: one workgroup per (window, head), 144 threads = queries; QKV [N][3C]; online softmax in f32
const WATT = (H, C) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(144)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let nwx = ${H / WS}u; let wy = wg.x / nwx; let wx = wg.x % nwx; let h = wg.y;
  let t = (wy * ${WS}u + li / ${WS}u) * ${H}u + wx * ${WS}u + li % ${WS}u;
  var q: array<f32, 32>; var acc: array<f32, 32>;
  for (var d = 0u; d < 32u; d++) { q[d] = Q[t * ${3 * C}u + h * 32u + d] * 0.17677669529663687; acc[d] = 0.0; }
  var mx = -3.0e38; var l = 0.0;
  for (var j = 0u; j < ${WS * WS}u; j++) {
    let tk = (wy * ${WS}u + j / ${WS}u) * ${H}u + wx * ${WS}u + j % ${WS}u;
    let kb = tk * ${3 * C}u + ${C}u + h * 32u;
    var s = 0.0; for (var d = 0u; d < 32u; d++) { s += q[d] * Q[kb + d]; }
    let nm = max(mx, s); let a = exp(mx - nm); let p = exp(s - nm); l = l * a + p;
    for (var d = 0u; d < 32u; d++) { acc[d] = acc[d] * a + p * Q[kb + ${C}u + d]; }
    mx = nm;
  }
  for (var d = 0u; d < 32u; d++) { Out[t * ${C}u + h * 32u + d] = acc[d] / l; }
}`;
// channel attention, pass 1: partial qᵀk over 64-token chunks; Part[g][chunk][i*32+j]
const CA1 = (N, C) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> Part: array<f32>;
var<workgroup> qs: array<f32, 2048>; var<workgroup> ks: array<f32, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ch = wg.x; let g = wg.y; let n0 = ch * 64u;
  for (var e = li; e < 2048u; e += 256u) { let n = n0 + e / 32u; let d = e % 32u;
    qs[e] = Q[n * ${3 * C}u + g * 32u + d]; ks[e] = Q[n * ${3 * C}u + ${C}u + g * 32u + d]; }
  workgroupBarrier();
  for (var r = 0u; r < 4u; r++) { let p = li * 4u + r; let i = p / 32u; let j = p % 32u; var s = 0.0;
    for (var n = 0u; n < 64u; n++) { s += qs[n * 32u + i] * ks[n * 32u + j]; }
    Part[(g * ${N / 64}u + ch) * 1024u + p] = s; }
}`;
// pass 2: per (g, i) row: sum chunks, × N^-0.5, softmax over j → Attn[g][i][j]
const CA2 = (N, C, scale = 1 / Math.sqrt(N)) => `
@group(0) @binding(0) var<storage, read> Part: array<f32>;
@group(0) @binding(1) var<storage, read_write> Attn: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let r = gid.x; if (r >= ${(C / 32) * 32}u) { return; } let g = r / 32u; let i = r % 32u;
  var v: array<f32, 32>; var mx = -3.0e38;
  for (var j = 0u; j < 32u; j++) { var s = 0.0; for (var c = 0u; c < ${N / 64}u; c++) { s += Part[(g * ${N / 64}u + c) * 1024u + i * 32u + j]; }
    v[j] = s * ${scale.toPrecision(12)}; mx = max(mx, v[j]); }
  var l = 0.0; for (var j = 0u; j < 32u; j++) { v[j] = exp(v[j] - mx); l += v[j]; }
  for (var j = 0u; j < 32u; j++) { Attn[(g * 32u + i) * 32u + j] = v[j] / l; }
}`;
// pass 3: Out[n][g*32+i] = sum_j Attn[g][i][j] · v[n][g*32+j]
const CA3 = (N, C) => `
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> Attn: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let e = gid.x + gid.y * 65535u * 256u; if (e >= ${N * C}u) { return; } let n = e / ${C}u; let c = e % ${C}u; let g = c / 32u; let i = c % 32u;
  var s = 0.0; for (var j = 0u; j < 32u; j++) { s += Attn[(g * 32u + i) * 32u + j] * Q[n * ${3 * C}u + ${2 * C}u + g * 32u + j]; }
  Out[e] = s;
}`;
// post: + learned 2D pos (cat[col[x], row[y]]) + temporal[0]; then pooled features F[577][1024]
const POST = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Ce: array<f32>;
@group(0) @binding(2) var<storage, read> Re: array<f32>;
@group(0) @binding(3) var<storage, read> Te: array<f32>;
@group(0) @binding(4) var<storage, read_write> F: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let e = gid.x; if (e >= ${576 * 1024}u) { return; } let t = e / 1024u; let c = e % 1024u; let y = t / 24u; let x = t % 24u;
  let pe = select(Re[y * 512u + c - 512u], Ce[x * 512u + c], c < 512u);
  F[(t + 1u) * 1024u + c] = X[e] + pe + Te[c];
}`;
const POOL = `
@group(0) @binding(0) var<storage, read_write> F: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x; if (c >= 1024u) { return; } var s = 0.0;
  for (var t = 1u; t <= 576u; t++) { s += F[t * 1024u + c]; } F[c] = s / 576.0;
}`;

export function buildVision(dev, Wt, opts) {
  const { gemm3, packKN, st = 'f32' } = opts;
  const named = Wt.named, get = (k) => { const r = named[k]; if (!r) throw new Error('missing weight ' + k); return r; };
  const mapReport = { mapped: Wt.map.length, unmapped: Wt.unmapped, conv_norm_dims: [0, 1, 2, 3].map((s) => (named[`${P}convs.${s}.norm.weight`] || {}).dims) };
  const U = GPUBufferUsage;
  const buf = (n, data) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(n * 4 / 16) * 16), usage: U.STORAGE | U.COPY_DST | U.COPY_SRC }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
  const h16buf = (f32) => { const h = new Float16Array(f32.length); h.set(f32); const b = dev.createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST }); dev.queue.writeBuffer(b, 0, h); return b; };
  const wbuf = (f32) => (st === 'f32' ? buf(f32.length, f32) : h16buf(f32));
  const layouts = {}; const pipes = {};
  const pipe = (code, types) => {
    if (pipes[code]) return pipes[code];
    const key = types.join('');
    const bgl = layouts[key] || (layouts[key] = dev.createBindGroupLayout({ entries: types.map((t, i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: t === 'w' ? 'storage' : 'read-only-storage' } })) }));
    const p = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    return (pipes[code] = { p, bgl });
  };
  const steps = []; const stageMark = []; const caScales = [];
  const dbg = {}; const capture = (key, src, n) => { dbg[key] = { b: buf(n), n }; steps.push({ copy: [src, dbg[key].b, n * 4], tag: 'copy' }); };
  const add = (code, types, bufs, x, y = 1, tag = '') => { const pp = pipe(code, types); steps.push({ p: pp.p, bg: bindGroup(dev, 'Florence-2', { layout: pp.bgl, entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) }), x, y, tag }); };
  const dummy = buf(4);
  const GT = ['r', 'r', 'r', 'r', 'w'];
  const gemm = (A, Wb, Bb, Out, M, N, K, loadA, epi, tag) => add(gemm3({ N, K, loadA, epi, mode: 'f32', st }), GT, [A, Wb, Bb || dummy, dummy, Out], Math.ceil(N / 64), Math.ceil(M / 64), tag);
  const lnStep = (X, g, b, Out, M, C) => add(LN(C, M), ['r', 'r', 'r', 'w'], [X, buf(C, get(g).data), buf(C, get(b).data), Out], Math.min(M, 32768), Math.ceil(M / 32768), 'ln');
  const dwStep = (X, w, b, Out, H, C) => { const n = H * H * C, wg = Math.ceil(n / 256); add(DW(H, C), ['r', 'r', 'r', 'w'], [X, buf(9 * C, get(w).data), buf(C, get(b).data), Out], Math.min(wg, 65535), Math.ceil(wg / 65535), 'dw'); };
  // E1117 (run 346): opts.raw — a weight parsed by parseOnnxRaw (raw16 + fix) is uploaded as its file f16 bits, the
  // patched elements replaced by Float16Array(patched f32) — the bytes h16buf(widen(raw16, fix)) produces, without the
  // f16 → f32 → f16 round trip on the CPU.
  const f16of = (b) => { const h = new Float16Array(1); h[0] = new Float32Array(new Uint32Array([b >>> 0]).buffer)[0]; return new Uint16Array(h.buffer)[0]; };
  const rawbuf = (w) => { let h = w.raw16; if (w.fix) { h = h.slice(); for (const [i, b] of w.fix) h[i] = f16of(b); }
    const bb = dev.createBuffer({ size: Math.ceil(h.byteLength / 16) * 16, usage: U.STORAGE | U.COPY_DST }); dev.queue.writeBuffer(bb, 0, h.buffer, h.byteOffset, h.byteLength); return bb; };
  const wsrc = (w) => (opts.raw && w.raw16 && st !== 'f32' ? rawbuf(w) : wbuf(w.data));
  const lin = (name) => { const w = get(name + '.weight_kn'); return { W: wsrc(w), B: buf(w.dims[1], get(name + '.bias').data), K: w.dims[0], N: w.dims[1] }; };
  const ROW = (K) => `return A[m * ${K}u + k];`;
  const EPI_B = `Out[m * N + n] = v + B[n];`, EPI_RES = `Out[m * N + n] = Out[m * N + n] + v + B[n];`;
  const EPI_GELU = `let x = v + B[n]; Out[m * N + n] = 0.5 * x * (1.0 + erf_(x * 0.70710678118654752));`;
  // buffers sized for the largest stage
  const MAXNC = 192 * 192 * 128;
  const pix = buf(3 * 768 * 768), Pb = buf(MAXNC), Qb = buf(MAXNC), Tb = buf(MAXNC), Ab = buf(MAXNC), QKV = buf(3 * MAXNC), Hd = buf(4 * MAXNC);
  const Part = buf(32 * 576 * 1024), Attn = buf(32 * 1024);
  // ---- stage 0 stem: conv 7×7 s4 p3, 3 → 128, then LN (post)
  {
    const w = get(P + 'convs.0.proj.weight'); const Kp = 152; const wp = new Float32Array(128 * Kp);
    for (let o = 0; o < 128; o++) for (let k = 0; k < 147; k++) wp[o * Kp + k] = w.data[o * 147 + k];
    const LOAD0 = `if (k >= 147u) { return 0.0; } let c = k / 49u; let r = k % 49u; let ky = i32(r / 7u); let kx = i32(r % 7u);
  let y = i32(m / 192u) * 4 + ky - 3; let x = i32(m % 192u) * 4 + kx - 3; if (y < 0 || y >= 768 || x < 0 || x >= 768) { return 0.0; }
  return A[c * 589824u + u32(y * 768 + x)];`;
    stageMark.push(steps.length);
    gemm(pix, wbuf(packKN(wp, 128, Kp)), buf(128, get(P + 'convs.0.proj.bias').data), Tb, 36864, 128, Kp, LOAD0, EPI_B, 'stem0');
    lnStep(Tb, P + 'convs.0.norm.weight', P + 'convs.0.norm.bias', Pb, 36864, 128);
  }
  for (let s = 0; s < 4; s++) {
    const H = GRID[s], C = DIMS[s], N = H * H;
    if (s > 0) {
      stageMark.push(steps.length);
      const Hi = GRID[s - 1], Ci = DIMS[s - 1];
      lnStep(Pb, `${P}convs.${s}.norm.weight`, `${P}convs.${s}.norm.bias`, Tb, Hi * Hi, Ci);
      if (opts.debug) capture('conv' + s + 'in', Tb, Hi * Hi * Ci);
      const w = get(`${P}convs.${s}.proj.weight`); const K = Ci * 9;
      const LOADS = `let c = k / 9u; let r = k % 9u; let y = i32(m / ${H}u) * 2 + i32(r / 3u) - 1; let x = i32(m % ${H}u) * 2 + i32(r % 3u) - 1;
  if (y < 0 || y >= ${Hi} || x < 0 || x >= ${Hi}) { return 0.0; } return A[u32(y * ${Hi} + x) * ${Ci}u + c];`;
      gemm(Tb, wbuf(packKN(w.data, C, K)), buf(C, get(`${P}convs.${s}.proj.bias`).data), Pb, N, C, K, LOADS, EPI_B, 'stem' + s);
    }
    for (let j = 0; j < DEPTHS[s]; j++) {
      for (const kind of ['spatial_block', 'channel_block']) {
        const b = `${P}blocks.${s}.${j}.${kind}.`, an = kind === 'spatial_block' ? 'window_attn' : 'channel_attn';
        const fine = opts.debug && s === 0 && j === 0, sk = kind[0];
        if (fine && sk === 's') capture('a_stemln', Pb, N * C);
        dwStep(Pb, b + 'conv1.fn.dw.weight', b + 'conv1.fn.dw.bias', Qb, H, C);
        if (fine) capture(sk + 'b_dw1', Qb, N * C);
        lnStep(Qb, b + an + '.norm.weight', b + an + '.norm.bias', Tb, N, C);
        if (fine) capture(sk + 'c_ln1', Tb, N * C);
        const qkv = lin(b + an + '.fn.qkv'), pr = lin(b + an + '.fn.proj');
        gemm(Tb, qkv.W, qkv.B, QKV, N, 3 * C, C, ROW(C), EPI_B, 'qkv');
        if (kind === 'spatial_block') add(WATT(H, C), ['r', 'w'], [QKV, Ab], (H / WS) * (H / WS), C / 32, 'watt');
        else {
          add(CA1(N, C), ['r', 'w'], [QKV, Part], N / 64, C / 32, 'ca1');
          // E1005 r6: the fp32 ONNX export froze ChannelAttention's float(N) ** -0.5 at its 224² trace (1/56, 1/28, 1/14, 1/7);
          // PyTorch computes it at run time (1/192 … 1/24 at 768²). caScale 'onnx' = the graph constant (baseline parity),
          // 'torch' = N^-0.5 (the PyTorch code). Which one the original model runs is to be confirmed on PyTorch.
          const cname = `/blocks.${s}/blocks.${s}.${j}/channel_block/channel_attn/fn/Constant_6_output_0`;
          const scale = (opts.caScale || 'onnx') === 'onnx' ? (named[cname] || named[`/blocks.${s}/blocks.${s}.0/channel_block/channel_attn/fn/Constant_6_output_0`]).data[0] : 1 / Math.sqrt(N);
          caScales.push(+scale.toPrecision(6));
          add(CA2(N, C, scale), ['r', 'w'], [Part, Attn], Math.ceil(C / 64), 1, 'ca2');
          const wg = Math.ceil(N * C / 256); add(CA3(N, C), ['r', 'r', 'w'], [QKV, Attn, Ab], Math.min(wg, 65535), Math.ceil(wg / 65535), 'ca3');
        }
        gemm(Ab, pr.W, pr.B, Qb, N, C, C, ROW(C), EPI_RES, 'proj');
        if (fine) capture(sk + 'e_attnres', Qb, N * C);
        dwStep(Qb, b + 'conv2.fn.dw.weight', b + 'conv2.fn.dw.bias', Pb, H, C);
        if (fine) capture(sk + 'f_dw2', Pb, N * C);
        lnStep(Pb, b + 'ffn.norm.weight', b + 'ffn.norm.bias', Tb, N, C);
        const f1 = lin(b + 'ffn.fn.net.fc1'), f2 = lin(b + 'ffn.fn.net.fc2');
        gemm(Tb, f1.W, f1.B, Hd, N, 4 * C, C, ROW(C), EPI_GELU, 'fc1');
        gemm(Hd, f2.W, f2.B, Pb, N, C, 4 * C, ROW(4 * C), EPI_RES, 'fc2');
        if (fine) capture(sk + 'g_ffnres', Pb, N * C);
      }
    }
  }
  // ---- post: pos / temporal embed, pooling (577 tokens), projection 1024 → 768, LN
  if (opts.debug) capture('backbone', Pb, 576 * 1024);
  stageMark.push(steps.length);
  const F = buf(577 * 1024), Pj = buf(640 * 768), Out = buf(577 * 768);
  add(POST, ['r', 'r', 'r', 'r', 'w'], [Pb, buf(50 * 512, get('image_pos_embed.column_embeddings.weight').data), buf(50 * 512, get('image_pos_embed.row_embeddings.weight').data), buf(1024, get('visual_temporal_embed.pos_idx_to_embed').data.subarray(0, 1024)), F], Math.ceil(576 * 1024 / 256), 1, 'post');
  add(POOL, ['w'], [F], 4, 1, 'pool');
  const ipw = get('image_projection');
  gemm(F, wbuf(ipw.data), null, Pj, 577, 768, 1024, `if (m >= 577u) { return 0.0; } return A[m * 1024u + k];`, `if (m < 577u) { Out[m * N + n] = v; }`, 'iproj');
  lnStep(Pj, 'image_proj_norm.weight', 'image_proj_norm.bias', Out, 577, 768);
  stageMark.push(steps.length);
  const rb = dev.createBuffer({ size: 577 * 768 * 4, usage: U.MAP_READ | U.COPY_DST });
  const encode = (k0 = 0, k1 = steps.length, read = true, only = null) => {
    const e = dev.createCommandEncoder(); let p = e.beginComputePass();
    for (let k = k0; k < k1; k++) { const s = steps[k]; if (only && !only.has(k)) continue;
      if (s.copy) { p.end(); e.copyBufferToBuffer(s.copy[0], 0, s.copy[1], 0, s.copy[2]); p = e.beginComputePass(); continue; }
      p.setPipeline(s.p); p.setBindGroup(0, s.bg); p.dispatchWorkgroups(s.x, s.y); }
    p.end(); if (read) e.copyBufferToBuffer(Out, 0, rb, 0, 577 * 768 * 4); return e.finish();
  };
  return {
    mapReport, dispatches: steps.length, caScales,
    async debugRead() { const work = gpuWork(dev); const out = {}; for (const [k, v] of Object.entries(dbg)) { const r = dev.createBuffer({ size: v.n * 4, usage: U.MAP_READ | U.COPY_DST }); const e = dev.createCommandEncoder(); e.copyBufferToBuffer(v.b, 0, r, 0, v.n * 4); work.submit(() => [e.finish()]); await work.read(r); out[k] = new Float32Array(r.getMappedRange().slice(0)); r.unmap(); } return out; },
    async run(pixels) { const work = gpuWork(dev); dev.queue.writeBuffer(pix, 0, pixels); work.submit(() => [encode()]); await work.read(rb); const d = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return d; },
    // E1020: wall time per (tag, part) group encoded alone, median of 3; part = stem0 + stage 0, stage 1, 2, 3, post
    async profileTags(pixels) {
      const work = gpuWork(dev);
      dev.queue.writeBuffer(pix, 0, pixels); const groups = {};
      steps.forEach((s, k) => { if (s.copy) return; let part = 0; while (part + 1 < stageMark.length && stageMark[part + 1] <= k) part++;
        const key = s.tag + '/p' + part; (groups[key] = groups[key] || new Set()).add(k); });
      const out = {}; await dev.queue.onSubmittedWorkDone();
      const t0e = []; for (let i = 0; i < 5; i++) { const t = performance.now(); work.submit(() => [encode(0, 0, false)]); await dev.queue.onSubmittedWorkDone(); t0e.push(performance.now() - t); }
      out.empty = +t0e.sort((a, b) => a - b)[2].toFixed(2);
      for (const [key, set] of Object.entries(groups)) { const a = [];
        for (let i = 0; i < 3; i++) { await dev.queue.onSubmittedWorkDone(); const t = performance.now(); work.submit(() => [encode(0, steps.length, false, set)]); await dev.queue.onSubmittedWorkDone(); a.push(performance.now() - t); }
        a.sort((x, y) => x - y); out[key] = { ms: +a[1].toFixed(2), n: set.size }; }
      return out;
    },
    async profile(pixels) {
      const work = gpuWork(dev);
      dev.queue.writeBuffer(pix, 0, pixels); const out = {};
      for (let i = 0; i + 1 < stageMark.length; i++) { await dev.queue.onSubmittedWorkDone(); const t = performance.now(); work.submit(() => [encode(stageMark[i], stageMark[i + 1], false)]); await dev.queue.onSubmittedWorkDone(); out['part' + i] = +(performance.now() - t).toFixed(1); }
      const byTag = {}; for (const s of steps) byTag[s.tag] = (byTag[s.tag] || 0) + 1; out.dispatch_tags = byTag; return out;
    },
  };
}

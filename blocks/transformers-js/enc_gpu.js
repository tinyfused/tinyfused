// tinyfused Whisper tiny.en encoder on WebGPU.
// SPDX-License-Identifier: MIT
// input: the log-mel buffer [80][3000] (mel.js); output: last_hidden_state [1536 rows (1500 used)][384] f32.
// Graph (onnx-community/whisper-tiny.en encoder_model.onnx, mapped by node name — E104): conv1 (k3 p1) + GELU →
// conv2 (k3 s2 p1) + GELU → + embed_positions → 4 × pre-LN [x += out(attn(LN1 x)); x += fc2(GELU(fc1(LN2 x)))] → LN.
// Rewrites (exact up to f32 rounding order): convs as im2col GEMMs; q / k / v as ONE GEMM (W [384][1152], k bias 0);
// q's scale (graph constant) folded into the softmax exponent; pos add fused as the conv2 GEMM's residual (the pos
// table is copied into the stream first).
// arm 'F32X': f32 weights, f32 math everywhere (correctness reference). arm 'H16': f16 weights, h16 GEMMs, f16 attention
// operands (gated on tokens).
import { bindGroup } from './webgpu_core/gpu_work.mjs';
import { gemmFallback, layerNorm, im2col1, im2col2, copy, attention } from './whisper_kernels.js';
import { listGraph, readInitializers, readConstants } from './onnx_tap.js';

const D = 384, F = 1536, T = 1500, MP = 1536, T1 = 3000, M1 = 3008, NL = 4;

export function loadEncoderWeights(buf) {
  const g = listGraph(buf), mm = {};
  for (const n of g.nodes) if (n.op === 'MatMul' && n.in[1] && !n.in[1].startsWith('/')) mm[n.name] = n.in[1];
  const names = ['conv1.weight', 'conv1.bias', 'conv2.weight', 'conv2.bias', 'embed_positions.weight', 'layer_norm.weight', 'layer_norm.bias'];
  const L = [];
  for (let l = 0; l < NL; l++) {
    const p = `/layers.${l}/`, w = {
      q: mm[p + 'self_attn/q_proj/MatMul'], k: mm[p + 'self_attn/k_proj/MatMul'], v: mm[p + 'self_attn/v_proj/MatMul'], o: mm[p + 'self_attn/out_proj/MatMul'],
      f1: mm[p + 'fc1/MatMul'], f2: mm[p + 'fc2/MatMul'] };
    for (const [k, v] of Object.entries(w)) if (!v) throw new Error(`no weight for layer ${l} ${k}`);
    const b = `layers.${l}.`;
    Object.assign(w, { bq: b + 'self_attn.q_proj.bias', bv: b + 'self_attn.v_proj.bias', bo: b + 'self_attn.out_proj.bias', b1: b + 'fc1.bias', b2: b + 'fc2.bias',
      g1: b + 'self_attn_layer_norm.weight', be1: b + 'self_attn_layer_norm.bias', g2: b + 'final_layer_norm.weight', be2: b + 'final_layer_norm.bias' });
    L.push(w); names.push(...Object.values(w));
  }
  const I = readInitializers(buf, names);
  for (const n of names) if (!I[n]) throw new Error('missing initializer ' + n);
  const C = readConstants(buf, ['/layers.0/self_attn/Constant_2_output_0', '/layers.0/self_attn_layer_norm/Constant_1_output_0']);
  // confirm the constants feed what we think (q scale Mul and LN eps Add)
  const mul = g.nodes.find((n) => n.name === '/layers.0/self_attn/Mul'), add = g.nodes.find((n) => n.name === '/layers.0/self_attn_layer_norm/Add');
  if (!mul || mul.in[1] !== '/layers.0/self_attn/Constant_2_output_0' || mul.in[0] !== '/layers.0/self_attn/q_proj/Add_output_0') throw new Error('q scale node mismatch');
  if (!add || !add.in.includes('/layers.0/self_attn_layer_norm/Constant_1_output_0')) throw new Error('LN eps node mismatch');
  const qscale = C['/layers.0/self_attn/Constant_2_output_0'][0], eps = C['/layers.0/self_attn_layer_norm/Constant_1_output_0'][0];
  return { I, L, qscale, eps, nodes: g.nodes.length };
}

// Arms (E106, three separate changes): F32X = f32 everything; W16 = f16 weight storage (f32 math);
// H16G = W16 + h16 GEMM math; H16A = W16 + f16 attention operands; H16 = both. opts.f32Gemms = Set of GEMM keys
// ('l3.f2', …) that keep f32 math under H16G / H16 (layer-3 fc2 sits on the ≈ 650 outlier channel).
const ARMS = { F32X: [false, false, false], W16: [true, false, false], H16G: [true, true, false], H16A: [true, false, true], H16: [true, true, true] };
// attOpts (E130): extra options for the attention kernel ({ refill, dot16 }).
export function createEncoder(device, W, { arm = 'F32X', f32Gemms = new Set(), attOpts = {} } = {}) {
  if (!ARMS[arm]) throw new Error('arm ' + arm);
  const [wf16, gh16, att16] = ARMS[arm], wf32 = !wf16, h16 = att16;
  const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
  const buf = (n) => device.createBuffer({ size: n * 4, usage: S | CD | CS });
  const up = (a) => { const b = device.createBuffer({ size: Math.max(16, a.byteLength), usage: S | CD }); device.queue.writeBuffer(b, 0, a); return b; };
  const wbuf = (f32) => (wf32 ? up(f32) : up(Float16Array.from(f32)));
  const { I, L, qscale, eps } = W;
  // conv weights → [K][N] for the im2col GEMMs
  const w1 = new Float32Array(256 * D), c1 = I['conv1.weight'].data;
  for (let o = 0; o < D; o++) for (let q = 0; q < 240; q++) w1[q * D + o] = c1[o * 240 + q];
  const w2 = new Float32Array(1152 * D), c2 = I['conv2.weight'].data;
  for (let o = 0; o < D; o++) for (let q = 0; q < 1152; q++) w2[q * D + o] = c2[o * 1152 + q];
  const B = { w1: wbuf(w1), b1: up(I['conv1.bias'].data), w2: wbuf(w2), b2: up(I['conv2.bias'].data), pos: up(I['embed_positions.weight'].data),
    gF: up(I['layer_norm.weight'].data), bF: up(I['layer_norm.bias'].data), layers: [] };
  for (const w of L) {
    const qkv = new Float32Array(D * 3 * D), bqkv = new Float32Array(3 * D);
    const q = I[w.q].data, k = I[w.k].data, v = I[w.v].data;
    for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) { qkv[r * 3 * D + c] = q[r * D + c]; qkv[r * 3 * D + D + c] = k[r * D + c]; qkv[r * 3 * D + 2 * D + c] = v[r * D + c]; }
    bqkv.set(I[w.bq].data, 0); bqkv.set(I[w.bv].data, 2 * D);
    B.layers.push({ qkv: wbuf(qkv), bqkv: up(bqkv), o: wbuf(I[w.o].data), bo: up(I[w.bo].data), f1: wbuf(I[w.f1].data), b1: up(I[w.b1].data), f2: wbuf(I[w.f2].data), b2: up(I[w.b2].data),
      g1: up(I[w.g1].data), be1: up(I[w.be1].data), g2: up(I[w.g2].data), be2: up(I[w.be2].data) });
  }
  // activations
  const A = { X1: buf(M1 * 256), Y1: buf(M1 * D), X2: buf(MP * 1152), XS: buf(MP * D), H: buf(MP * D), QKV: buf(MP * 3 * D), O: buf(MP * D), FF: buf(MP * F), OUT: buf(MP * D), Pt: buf(16) };
  const uni = (a) => { const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD }); device.queue.writeBuffer(b, 0, new Uint32Array(a)); return b; };
  const dims1 = uni([M1, 1, 0, T1]), dims2 = uni([MP, 1, 0, T]), ncopy = uni([T * D, 0, 0, 0]);
  const pipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const cache = {};
  const gk = (o, key) => { const hh = gh16 && !f32Gemms.has(key), ck = JSON.stringify(o) + hh; return cache[ck] || (cache[ck] = pipe(gemmFallback({ ...o, wf32, h16: hh }))); };
  const S0 = { K: D, N: 3 * D, bias: true }, SO = { K: D, N: D, bias: true, resid: true }, S1 = { K: D, N: F, bias: true, act: 'gelu' }, S2 = { K: F, N: D, bias: true, resid: true };
  const P = {
    g1: gk({ K: 256, N: D, bias: true, act: 'gelu' }, 'conv1'), g2: gk({ K: 1152, N: D, bias: true, act: 'gelu', resid: true }, 'conv2'),
    L: Array.from({ length: NL }, (_, l) => ({ qkv: gk(S0, `l${l}.qkv`), o: gk(SO, `l${l}.o`), f1: gk(S1, `l${l}.f1`), f2: gk(S2, `l${l}.f2`) })),
    ln: pipe(layerNorm(D, eps)), i1: pipe(im2col1), i2: pipe(im2col2), cp: pipe(copy), at: pipe(attention({ T, BR: 128, BC: 32, qscale, h16, ...attOpts })) };
  const bg = (p, ent) => bindGroup(device, 'Whisper', { layout: p.getBindGroupLayout(0), entries: Object.entries(ent).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const gemmBG = (p, X, Wb, Y, Bb, dims) => bg(p, { 0: X, 1: Wb, 2: Y, 3: Bb, 4: A.Pt, 9: dims });
  let G = null, melBuf = null;
  function bindAll(mel) {
    G = { i1: bg(P.i1, { 0: mel, 1: A.X1 }), g1: gemmBG(P.g1, A.X1, B.w1, A.Y1, B.b1, dims1), i2: bg(P.i2, { 0: A.Y1, 1: A.X2 }), cp: bg(P.cp, { 0: B.pos, 1: A.XS, 2: ncopy }),
      g2: gemmBG(P.g2, A.X2, B.w2, A.XS, B.b2, dims2), lnF: bg(P.ln, { 0: A.XS, 1: B.gF, 2: B.bF, 3: A.OUT }), at: bg(P.at, { 0: A.QKV, 1: A.O }), layers: [] };
    B.layers.forEach((l, i) => { const pl = P.L[i]; G.layers.push({ ln1: bg(P.ln, { 0: A.XS, 1: l.g1, 2: l.be1, 3: A.H }), qkv: gemmBG(pl.qkv, A.H, l.qkv, A.QKV, l.bqkv, dims2), o: gemmBG(pl.o, A.O, l.o, A.XS, l.bo, dims2),
      ln2: bg(P.ln, { 0: A.XS, 1: l.g2, 2: l.be2, 3: A.H }), f1: gemmBG(pl.f1, A.H, l.f1, A.FF, l.b1, dims2), f2: gemmBG(pl.f2, A.FF, l.f2, A.XS, l.b2, dims2) }); });
    melBuf = mel;
  }
  // encode(mel, enc, { tap, stage }) records the whole encoder.
  //   tap(name, buffer, n): called between stages (gate pages copy buffers out — each tap ends the compute pass);
  //   stage(name) → GPUComputePassDescriptor | null: when given, every stage gets its own pass (timestamp profiling).
  // Stage names: conv | l<L>.qkv (LN1 + QKV GEMM) | l<L>.attn | l<L>.o | l<L>.f1 (LN2 + fc1) | l<L>.f2 | lnF.
  function encode(mel, enc, { tap = null, stage = null } = {}) {
    if (mel !== melBuf) bindAll(mel);
    let ps = enc.beginComputePass(stage ? stage('conv') : { label: 'Whisper encoder ' + arm });
    const run = (p, g, x, y = 1) => { ps.setPipeline(p); ps.setBindGroup(0, g); ps.dispatchWorkgroups(x, y); };
    const T_ = (name, b, n) => { if (!tap) return; ps.end(); tap(name, b, n); ps = enc.beginComputePass(); };
    const S_ = (name) => { if (!stage) return; ps.end(); ps = enc.beginComputePass(stage(name)); };
    run(P.i1, G.i1, Math.ceil((T1 * 256) / 256)); run(P.g1, G.g1, D / 64, M1 / 64); T_('gelu1', A.Y1, T1 * D);
    run(P.i2, G.i2, Math.ceil((T * 1152) / 256)); run(P.cp, G.cp, Math.ceil((T * D) / 256)); run(P.g2, G.g2, D / 64, MP / 64); T_('x0', A.XS, T * D);
    for (let l = 0; l < NL; l++) {
      const g = G.layers[l], pl = P.L[l];
      S_(`l${l}.qkv`); run(P.ln, g.ln1, T); run(pl.qkv, g.qkv, (3 * D) / 64, MP / 64); T_(`qkv${l}`, A.QKV, T * 3 * D);
      S_(`l${l}.attn`); run(P.at, G.at, Math.ceil(T / 128), 6);
      S_(`l${l}.o`); run(pl.o, g.o, D / 64, MP / 64); T_(`attnres${l}`, A.XS, T * D);
      S_(`l${l}.f1`); run(P.ln, g.ln2, T); run(pl.f1, g.f1, F / 64, MP / 64); T_(`ff${l}`, A.FF, T * F);
      S_(`l${l}.f2`); run(pl.f2, g.f2, D / 64, MP / 64); T_(`layer${l}`, A.XS, T * D);
    }
    S_('lnF'); run(P.ln, G.lnF, T); ps.end();
    return A.OUT;
  }
  return { encode, out: A.OUT, qscale, eps, arm };
}

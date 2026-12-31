// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: GPU mel + FastConformer encoder.
// SPDX-License-Identifier: MIT
//
// Reads the initializers of ysdede/parakeet-tdt-0.6b-v3-onnx encoder-model.fp16.onnx (the file the baseline,
// parakeet.js, runs) straight from the ONNX protobuf, re-lays a few of them, and runs audio → mel → 24 conformer
// layers on the GPU. Initializer names were mapped to NeMo modules by value on the reference machine (MatMul ids
// below; depthwise convs with BatchNorm folded are onnx::Conv_{6310+3L}/{6311+3L}).
// v0.2: split-K target per GEMM path (mma 32, fma 64 workgroups; measured sweep) and GEMM row limit rounded to 8.
// v0.3: (1) linear_pos(pos_emb) is input-independent and the row of a relative position does not depend on the
// utterance length, so it is computed once per layer at load time for the longest supported utterance and the
// per-call pos GEMM is gone (exact up to float summation order); (2) on the FMA path the 6 GEMMs inside each layer
// multiply in f16 (h16, see enc_kernels.js); (3) faster mel kernel schedule (same values).
// v0.4: encodePacked(pcms) — mel + subsampling per utterance (each with its own normalisation and conv edges), the
// resulting frames copied back to back, then the 24 layers once over all packed rows (attentionP / convMidP keep each
// utterance to its own frames; GEMM split-K pinned to 1 so a row's arithmetic does not depend on its pack-mates).
// Fuller 64-row tiles and fewer dispatches: −17.5% wall on librispeech_asr_dummy (M1). parakeet_webgpu.js uses it for
// both transcribe() (one utterance per pack) and transcribeMany(); encode() (the v0.3 path) is kept for comparison.
// v0.5: the packed layer GEMMs use encode()'s split-K rule on the pack's row count (S > 1 only while the 64×64 grid has
// fewer than targetWG workgroups, i.e. for short packs). With S pinned to 1, a single short utterance launched too few
// workgroups for a larger GPU (an Apple M3 Pro measured transcribe() 7–8% slower than v0.3); on the M1 the rule is
// −2.6% for single utterances of librispeech_asr_dummy and neutral for long packs. A row's bits now depend on its pack's
// row count (transcribe(x) = transcribeMany([x]) still holds bit for bit). encodePacked(pcms, { pinS1: true }) restores
// v0.4's arithmetic (benchmark A/B).
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { gemm, gemmFallback, gemmReduce, layerNorm, conv0, dwConv2d, convMid, attention, melSpec, melNorm, attentionP, convMidP, toNoSG } from './enc_kernels.js';

const NL = 24;
const PRE_OUT_W = 'onnx::MatMul_6382';
// per layer: ff1.linear1, ff1.linear2, q, k, v, linear_pos, linear_out, ff2.linear1, ff2.linear2 (K-major [in][out])
const LAYER_MM = [
  [6398, 6399, 6400, 6410, 6411, 6412, 6500, 6506, 6507], [6508, 6509, 6510, 6520, 6521, 6522, 6538, 6544, 6545],
  [6546, 6547, 6548, 6558, 6559, 6560, 6576, 6582, 6583], [6584, 6585, 6586, 6596, 6597, 6598, 6614, 6620, 6621],
  [6622, 6623, 6624, 6634, 6635, 6636, 6652, 6658, 6659], [6660, 6661, 6662, 6672, 6673, 6674, 6690, 6696, 6697],
  [6698, 6699, 6700, 6710, 6711, 6712, 6728, 6734, 6735], [6736, 6737, 6738, 6748, 6749, 6750, 6766, 6772, 6773],
  [6774, 6775, 6776, 6786, 6787, 6788, 6804, 6810, 6811], [6812, 6813, 6814, 6824, 6825, 6826, 6842, 6848, 6849],
  [6850, 6851, 6852, 6862, 6863, 6864, 6880, 6886, 6887], [6888, 6889, 6890, 6900, 6901, 6902, 6918, 6924, 6925],
  [6926, 6927, 6928, 6938, 6939, 6940, 6956, 6962, 6963], [6964, 6965, 6966, 6976, 6977, 6978, 6994, 7000, 7001],
  [7002, 7003, 7004, 7014, 7015, 7016, 7032, 7038, 7039], [7040, 7041, 7042, 7052, 7053, 7054, 7070, 7076, 7077],
  [7078, 7079, 7080, 7090, 7091, 7092, 7108, 7114, 7115], [7116, 7117, 7118, 7128, 7129, 7130, 7146, 7152, 7153],
  [7154, 7155, 7156, 7166, 7167, 7168, 7184, 7190, 7191], [7192, 7193, 7194, 7204, 7205, 7206, 7222, 7228, 7229],
  [7230, 7231, 7232, 7242, 7243, 7244, 7260, 7266, 7267], [7268, 7269, 7270, 7280, 7281, 7282, 7298, 7304, 7305],
  [7306, 7307, 7308, 7318, 7319, 7320, 7336, 7342, 7343], [7344, 7345, 7346, 7356, 7357, 7358, 7374, 7380, 7381],
];
// GEMM kinds inside the conformer layers (multiplied in f16 on the FMA path when h16 is on)
const LAYER_KINDS = ['gFFa', 'gFFb', 'gQKV', 'gOut', 'gPw1', 'gPw2'];

// ---- minimal ONNX protobuf reader → { name: { dims, dtype, raw } } (raw = view into the file bytes)
import { fields, varintAt } from './onnx.js';
const td = new TextDecoder();
export function onnxInits(u8) {
  const out = {};
  for (const [f, , v] of fields(u8)) {
    if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) {
      if (gf !== 5) continue;
      let name = '', dims = [], dtype = 0, raw = null;
      for (const [tf, tw, tv] of fields(gv)) {
        if (tf === 1) { if (tw === 0) dims.push(tv); else { let p = 0; while (p < tv.length) { let d; [d, p] = varintAt(tv, p); dims.push(d); } } }
        else if (tf === 2) dtype = tv;
        else if (tf === 8) name = td.decode(tv);
        else if (tf === 9) raw = tv;
      }
      out[name] = { dims, dtype, raw };
    }
  }
  return out;
}
const u16 = (raw) => { const c = raw.slice(); return new Uint16Array(c.buffer, 0, c.byteLength / 2); };
const f16to32 = (raw) => Float32Array.from(new Float16Array(u16(raw).buffer));
function transposeU16(src, rows, cols) { const d = new Uint16Array(rows * cols); for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) d[c * rows + r] = src[r * cols + c]; return d; }

// NeMo RelPositionalEncoding table: rows n = 0..2T-2 ↔ relative position T-1-n; even columns sin, odd cos.
export function relPosEmb(T) {
  const D = 1024, P = new Float32Array((2 * T - 1) * D);
  for (let n = 0; n < 2 * T - 1; n++) {
    const pos = T - 1 - n;
    for (let i = 0; i < D / 2; i++) { const a = pos * Math.exp((2 * i) * -(Math.log(10000) / D)); P[n * D + 2 * i] = Math.sin(a); P[n * D + 2 * i + 1] = Math.cos(a); }
  }
  return P;
}

const pad64 = (n) => Math.ceil(n / 64) * 64;
export const subLens = (Tm) => { const s = (n) => Math.floor((n - 1) / 2) + 1; const T1 = s(Tm), T2 = s(T1), T = s(T2); return { T1, T2, T }; };

export class GpuEncoder {
  // inits: onnxInits(encoder-model.fp16.onnx). melFb / melWin: parakeet.js createMelFilterbank(128) /
  // createPaddedHannWindow(). maxTm: max mel frames (8000 = 80 s). targetWG / maxSplit: split-K policy of encode() and
  // (v0.5) of encodePacked's layer GEMMs (targetWG default per path: mma 32, fma 64 — split-K sweep on the M1, ls_dummy).
  // mma: true → subgroup-matrix GEMMs (needs chromium-experimental-subgroup-matrix); false → FMA fallback GEMMs.
  // h16 (FMA path only; default on): f16 multiplies in the 6 GEMMs inside each layer.
  // E685 lazyPos: the linear_pos tables are built for a bucket Tb of frames (128, 256, 512, then maxT) and grown on the
  // first call that needs more; the W_pos weights stay on the GPU until the maxT bucket is built. false = v0.6 (maxT once).
  // E840 lazyAct: the large activation buffers (subsampling c0 / d1 / p1 / d2 / p2 for the longest utterance; layer x /
  // ln / h / qkv / att / px / seq for the packed rows) start at a 10 s capacity and double on the first call that needs
  // more (up to maxTm / maxT, so the 80 s limit is unchanged); mel, pin and split-K buffers stay at full size.
  // E1043 noSG: attention kernels without subgroups (toNoSG); mma must be false then.
  // E842 u16x: GEMM weights read as u32 pairs (no shader-f16 needed; forces h16 off; FMA path only).
  static async create(device, inits, { melFb, melWin, maxTm = 8000, targetWG = null, maxSplit = 8, mma = true, h16 = true, lazyPos = false, lazyAct = false, noSG = false, noSGV = 1, u16x = false }) {
    if (noSG && mma) throw new Error('noSG needs the FMA path (mma false)');
    const sgx = (code) => noSG ? toNoSG(code, noSGV) : code;
    const g = new GpuEncoder(); g.device = device; g.targetWG = targetWG ?? (mma ? 32 : 64); g.maxSplit = maxSplit; g.noSG = noSG;
    g.u16x = !mma && u16x; g.h16 = !mma && h16 && !g.u16x;
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const up = (arr) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: S | CD, mappedAtCreation: true }); new arr.constructor(b.getMappedRange(0, arr.byteLength)).set(arr); b.unmap(); return b; };
    const I = (n) => { const t = inits[n]; if (!t) throw new Error('missing init ' + n); if (t.dtype !== 10) throw new Error(`init ${n} dtype ${t.dtype}`); return t; };
    const W16 = (n) => up(u16(I(n).raw));
    const F32 = (n) => up(f16to32(I(n).raw));
    const pre = {
      w0: F32('pre_encode.conv.0.weight'), b0: F32('pre_encode.conv.0.bias'),
      w2: F32('pre_encode.conv.2.weight'), b2: F32('pre_encode.conv.2.bias'),
      w3: up(transposeU16(u16(I('pre_encode.conv.3.weight').raw), 256, 256)), b3: F32('pre_encode.conv.3.bias'),
      w5: F32('pre_encode.conv.5.weight'), b5: F32('pre_encode.conv.5.bias'),
      w6: up(transposeU16(u16(I('pre_encode.conv.6.weight').raw), 256, 256)), b6: F32('pre_encode.conv.6.bias'),
      bo: F32('pre_encode.out.bias'),
    };
    { // NeMo flattens the subsampling output as (channel, freq) → c·16 + f; our layout is (freq, channel) → permute rows
      const w = u16(I(PRE_OUT_W).raw), p = new Uint16Array(4096 * 1024);
      for (let c = 0; c < 256; c++) for (let f = 0; f < 16; f++) p.set(w.subarray((c * 16 + f) * 1024, (c * 16 + f + 1) * 1024), (f * 256 + c) * 1024);
      pre.wo = up(p);
    }
    const layers = [];
    for (let L = 0; L < NL; L++) {
      const mm = LAYER_MM[L].map((n) => 'onnx::MatMul_' + n), P = `layers.${L}.`;
      const q = u16(I(mm[2]).raw), k = u16(I(mm[3]).raw), v = u16(I(mm[4]).raw), qkv = new Uint16Array(1024 * 3072);
      for (let r = 0; r < 1024; r++) { qkv.set(q.subarray(r * 1024, r * 1024 + 1024), r * 3072); qkv.set(k.subarray(r * 1024, r * 1024 + 1024), r * 3072 + 1024); qkv.set(v.subarray(r * 1024, r * 1024 + 1024), r * 3072 + 2048); }
      const ln = (nm) => [F32(P + nm + '.weight'), F32(P + nm + '.bias')];
      layers.push({
        ff1a: W16(mm[0]), ff1b: W16(mm[1]), qkv: up(qkv), pos: W16(mm[5]), out: W16(mm[6]), ff2a: W16(mm[7]), ff2b: W16(mm[8]),
        pw1: up(transposeU16(u16(I(P + 'conv.pointwise_conv1.weight').raw), 2048, 1024)),
        pw2: up(transposeU16(u16(I(P + 'conv.pointwise_conv2.weight').raw), 1024, 1024)),
        dww: F32(`onnx::Conv_${6310 + 3 * L}`), dwb: F32(`onnx::Conv_${6311 + 3 * L}`),
        bu: F32(P + 'self_attn.pos_bias_u'), bv: F32(P + 'self_attn.pos_bias_v'),
        lnff1: ln('norm_feed_forward1'), lnatt: ln('norm_self_att'), lnconv: ln('norm_conv'), lnff2: ln('norm_feed_forward2'), lnout: ln('norm_out'),
      });
    }
    const { T } = subLens(maxTm);
    const buf = (n) => device.createBuffer({ size: Math.ceil(n * 4 / 16) * 16, usage: S | CD | CS });
    g.maxTm = maxTm; g.maxT = T;
    const a = g.a = {
      mel: buf(maxTm * 128), pin: buf((pad64(2 * T) + 64) * 1024),
      Pt: buf(4 * 1024 * 1024), // split-K partials: S·Mrows·N < 2·targetWG·4096 floats
    };
    // E840: (re)allocate the size-dependent buffers in place on g.a (every bind-group closure reads g.a's fields);
    // capTm = mel frames of the longest single utterance, capT = packed encoder rows. Full sizes = v0.6's.
    g.allocAct = (capTm, capT) => {
      for (const k of ['c0', 'd1', 'p1', 'd2', 'p2', 'x', 'ln', 'h', 'qkv', 'att', 'px']) if (a[k]) a[k].destroy();
      if (g.seq) g.seq.destroy();
      const s = subLens(capTm), MTs = pad64(s.T) + 64, MTp = pad64(capT) + 64;
      a.c0 = buf(s.T1 * 64 * 256); a.d1 = buf((pad64(s.T2 * 32) + 64) * 256); a.p1 = buf((pad64(s.T2 * 32) + 64) * 256);
      a.d2 = buf(MTs * 4096); a.p2 = buf(MTs * 4096);
      a.x = buf(MTp * 1024); a.ln = buf(MTp * 1024); a.h = buf(MTp * 4096); a.qkv = buf(MTp * 3072); a.att = buf(MTp * 1024);
      a.px = buf(MTp * 1024); // v0.4: packed subsampling outputs
      g.seq = buf(MTp * 2); // v0.4: per packed row (first row of its utterance, its frames)
      g.capTm = capTm; g.capT = capT;
    };
    { const c0 = lazyAct ? Math.min(maxTm, 1000) : maxTm; g.allocAct(c0, lazyAct ? subLens(c0).T : T); }
    g.lazyAct = lazyAct; g.actGrowths = [];
    // per-layer linear_pos tables for T = Tb (row n ↔ relative position Tb−1−n), f32; Tb = maxT unless lazyPos (E685)
    g.Tb = 0; g.ptab = []; g.buf = buf; g.layersW = layers;   // buildPosTables() fills both
    g.ptU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    const tw = new Float32Array(1024); for (let i = 0; i < 512; i++) { tw[2 * i] = Math.cos((2 * Math.PI * i) / 512); tw[2 * i + 1] = Math.sin((2 * Math.PI * i) / 512); }
    g.mel = { pcm: buf(maxTm * 160 + 160), win: up(Float32Array.from(melWin)), fb: up(Float32Array.from(melFb)), tw: up(tw), raw: buf(128 * maxTm),
      mdims: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD }) };
    g.dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    g.gdims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    g.lim = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD }); // GEMM row limits (see encode)
    const pipe = async (code, label) => {
      const module = device.createShaderModule({ code, label });
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) throw new Error(`${label}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ').slice(0, 600));
      return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
    };
    const defs = {
      melSpec: melSpec(maxTm), melNorm: melNorm(maxTm),
      conv0: conv0, dw1: dwConv2d(64, 0), dw2: dwConv2d(32, 1), convMid: convMid, att: sgx(attention(Math.max(1024, T), T)),
      ln: layerNorm({}), lnIn: layerNorm({ inplace: true }),
      attP: sgx(attentionP(Math.max(1024, T), T)), convMidP: convMidP,
    };
    // GEMM kinds: K, N, epilogue, rows field of gdims for the split-K reduce (x: Mpad, y: pos rows, z/w: subsampling rows)
    const GK = {
      gPw1pre: { K: 256, N: 256, bias: true, act: 'relu', rows: 'z' }, gPw2pre: { K: 256, N: 256, bias: true, act: 'relu', rows: 'w' },
      gPreOut: { K: 4096, N: 1024, bias: true, rows: 'x' },
      gFFa: { K: 1024, N: 4096, act: 'swish', rows: 'x' }, gFFb: { K: 4096, N: 1024, resid: true, alpha: 0.5, rows: 'x' },
      gQKV: { K: 1024, N: 3072, rows: 'x' }, gPos: { K: 1024, N: 1024, rows: 'y' }, gOut: { K: 1024, N: 1024, resid: true, alpha: 1, rows: 'x' },
      gPw1: { K: 1024, N: 2048, rows: 'x' }, gPw2: { K: 1024, N: 1024, resid: true, alpha: 1, rows: 'x' },
    };
    for (const [k, s] of Object.entries(GK)) { defs[k] = mma ? gemm(s) : gemmFallback({ ...s, h16: g.h16 && LAYER_KINDS.includes(k), u16x: g.u16x }); defs['r_' + k] = gemmReduce(s); }
    g.GK = GK;
    const Pp = {};
    await Promise.all(Object.entries(defs).map(async ([k, code]) => { Pp[k] = await pipe(code, k); }));
    g.P = Pp;
    const bg = (p, entries) => bindGroup(device, 'Parakeet', { layout: p.getBindGroupLayout(0), entries: Object.entries(entries).map(([b, r]) => ({ binding: Number(b), resource: { buffer: r } })) });
    const D = g.dims;
    const gm = (kind, X, W, Y, B) => ({ kind, main: bg(Pp[kind], { 0: X, 1: W, 2: Y, ...(B ? { 3: B } : {}), 4: a.Pt, 5: g.lim }), red: bg(Pp['r_' + kind], { 0: a.Pt, 2: Y, ...(B ? { 3: B } : {}), 5: g.lim, 9: g.gdims }) });
    g.bindAll = () => { g.B = {   // E840: rebuilt after every activation growth
      melSpec: bg(Pp.melSpec, { 0: g.mel.pcm, 1: g.mel.win, 2: g.mel.fb, 3: g.mel.tw, 4: g.mel.raw, 8: g.mel.mdims }),
      melNorm: bg(Pp.melNorm, { 4: g.mel.raw, 5: a.mel, 8: g.mel.mdims }),
      conv0: bg(Pp.conv0, { 0: a.mel, 1: pre.w0, 2: pre.b0, 3: a.c0, 9: D }),
      dw1: bg(Pp.dw1, { 0: a.c0, 1: pre.w2, 2: pre.b2, 3: a.d1, 9: D }),
      pw1: gm('gPw1pre', a.d1, pre.w3, a.p1, pre.b3),
      dw2: bg(Pp.dw2, { 0: a.p1, 1: pre.w5, 2: pre.b5, 3: a.d2, 9: D }),
      pw2: gm('gPw2pre', a.d2, pre.w6, a.p2, pre.b6),
      preOut: gm('gPreOut', a.p2, pre.wo, a.x, pre.bo),
      layers: layers.map((l, L) => ({
        lnff1: bg(Pp.ln, { 0: a.x, 1: l.lnff1[0], 2: l.lnff1[1], 3: a.ln }),
        ff1a: gm('gFFa', a.ln, l.ff1a, a.h), ff1b: gm('gFFb', a.h, l.ff1b, a.x),
        lnatt: bg(Pp.ln, { 0: a.x, 1: l.lnatt[0], 2: l.lnatt[1], 3: a.ln }),
        qkv: gm('gQKV', a.ln, l.qkv, a.qkv),
        att: null, out: gm('gOut', a.att, l.out, a.x),
        lnconv: bg(Pp.ln, { 0: a.x, 1: l.lnconv[0], 2: l.lnconv[1], 3: a.ln }),
        pw1: gm('gPw1', a.ln, l.pw1, a.h), mid: bg(Pp.convMid, { 0: a.h, 1: l.dww, 2: l.dwb, 3: a.att, 9: D }),
        pw2: gm('gPw2', a.att, l.pw2, a.x),
        lnff2: bg(Pp.ln, { 0: a.x, 1: l.lnff2[0], 2: l.lnff2[1], 3: a.ln }),
        ff2a: gm('gFFa', a.ln, l.ff2a, a.h), ff2b: gm('gFFb', a.h, l.ff2b, a.x),
        lnout: bg(Pp.lnIn, { 0: a.x, 1: l.lnout[0], 2: l.lnout[1] }),
        attP: null,
        midP: bg(Pp.convMidP, { 0: a.h, 1: l.dww, 2: l.dwb, 3: a.att, 5: g.seq }),
      })),
    }; };
    g.bindAll();
    g.gm = gm;
    g.bindPos = () => {   // E685: every bind group that reads ptab
      g.B.layers.forEach((b, L) => { const l = layers[L];
        b.att = bg(Pp.att, { 0: a.qkv, 1: g.ptab[L], 2: l.bu, 3: l.bv, 4: a.att, 9: D, 10: g.ptU });
        b.attP = bg(Pp.attP, { 0: a.qkv, 1: g.ptab[L], 2: l.bu, 3: l.bv, 4: a.att, 5: g.seq, 10: g.ptU }); });
    };
    const tPT = performance.now(); await g.buildPosTables(lazyPos ? Math.min(128, T) : T); g.posTabMs = performance.now() - tPT;   // E684 step 0
    g.posGrowths = [];
    return g;
  }

  // E685: make the tables cover utterances of up to Tneed frames (next bucket 128 → 256 → 512 → maxT)
  async ensurePos(Tneed) {
    if (Tneed <= this.Tb) return;
    const T = this.maxT; let nb = this.Tb; while (nb < Tneed) nb = Math.min(T, nb * 2);
    const t0 = performance.now();
    await this.buildPosTables(nb);
    this.posGrowths.push({ Tneed, Tb: nb, ms: +(performance.now() - t0).toFixed(1) });
  }

  // E840: grow the activation buffers to cover a longest utterance of needTm mel frames and needT packed rows
  // (capacities double, capped at maxTm / maxT); rebinds every bind group that reads them. No-op when they fit.
  async ensureAct(needTm, needT) {
    if (needTm <= this.capTm && needT <= this.capT) return;
    let tm = this.capTm; while (tm < needTm) tm = Math.min(this.maxTm, tm * 2);
    let tt = this.capT; while (tt < needT) tt = Math.min(this.maxT, tt * 2);
    const t0 = performance.now();
    await this.device.queue.onSubmittedWorkDone();
    this.allocAct(tm, tt); this.bindAll(); this.bindPos();
    this.actGrowths.push({ needTm, needT, capTm: tm, capT: tt, ms: +(performance.now() - t0).toFixed(1) });
  }

  rowsOf(T1, T2, T) { return { x: pad64(T), y: pad64(2 * T - 1), z: pad64(T2 * 32), w: pad64(T * 16) }; }

  // split K until the GEMM launches ≥ targetWG workgroups (short utterances have few rows)
  gemmOps(ops, inst, R) {
    const P = this.P, s = this.GK[inst.kind], rows = R[s.rows], base = (s.N / 64) * (rows / 64);
    let S = 1; while (S < this.maxSplit && base * S < this.targetWG && s.K / (2 * S) >= 256) S *= 2;
    ops.push([P[inst.kind], inst.main, s.N / 64, rows / 64, S]);
    if (S > 1) ops.push([P['r_' + inst.kind], inst.red, Math.ceil((rows * s.N) / 256), 1, S]);
  }

  // at load (and on growth, E685): ptab[L] = relPosEmb(T) · W_pos[L] (all rows, no row limit); ptU.x = T.
  // WebGPU says only afterwards that it refused the work, and then the new tables hold zeros. So the encoder takes them
  // once they proved valid, and until then keeps the earlier ones: during a growth both are in GPU memory.
  async buildPosTables(T) {
    const d = this.device, q = d.queue, R = this.rowsOf(0, 0, T), tables = this.layersW.map(() => this.buf(R.y * 1024));
    try {
      q.writeBuffer(this.gdims, 0, new Uint32Array([R.x, R.y, R.z, R.w]));
      q.writeBuffer(this.lim, 0, new Uint32Array([R.x, R.y, R.z, R.w]));
      q.writeBuffer(this.a.pin, 0, relPosEmb(T));
      const ops = [];
      this.layersW.forEach((l, L) => this.gemmOps(ops, this.gm('gPos', this.a.pin, l.pos, tables[L]), R));
      const ce = d.createCommandEncoder(), pass = ce.beginComputePass();
      for (const [p, b, x, y, z] of ops) { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); }
      pass.end(); const work = gpuWork(d); work.submit(() => [ce.finish()]); await q.onSubmittedWorkDone(); await work.valid();
    } catch (e) { for (const b of tables) b.destroy(); throw e; }
    for (const b of this.ptab) b.destroy();
    this.Tb = T; this.ptab = tables; this.posTabBytes = tables.length * R.y * 1024 * 4;
    q.writeBuffer(this.ptU, 0, new Uint32Array([T, 0, 0, 0]));
    this.bindPos();
    if (T === this.maxT) for (const l of this.layersW) l.pos.destroy(); // linear_pos weights are not needed after the full tables are built
  }

  ops(Tm, T1, T2, T) {
    const P = this.P, B = this.B, R = this.rowsOf(T1, T2, T), M = R.x, ops = [];
    const op = (p, b, x, y = 1, z = 1) => ops.push([p, b, x, y, z]);
    const gop = (inst) => this.gemmOps(ops, inst, R);
    op(P.melSpec, B.melSpec, Tm); op(P.melNorm, B.melNorm, 128);
    op(P.conv0, B.conv0, 64, T1); op(P.dw1, B.dw1, 32, T2); gop(B.pw1); op(P.dw2, B.dw2, 16, T); gop(B.pw2); gop(B.preOut);
    for (const b of B.layers) {
      op(P.ln, b.lnff1, M); gop(b.ff1a); gop(b.ff1b);
      op(P.ln, b.lnatt, M); gop(b.qkv); op(P.att, b.att, M, 8); gop(b.out);
      op(P.ln, b.lnconv, M); gop(b.pw1); op(P.convMid, b.mid, 4, M); gop(b.pw2);
      op(P.ln, b.lnff2, M); gop(b.ff2a); gop(b.ff2b);
      op(P.lnIn, b.lnout, M);
    }
    return ops;
  }

  // ---- v0.4: row-packed encoding of several utterances ----
  preOps(Tm, T1, T2, T) {
    const P = this.P, B = this.B, R = this.rowsOf(T1, T2, T), ops = [];
    const op = (p, b, x, y = 1, z = 1) => ops.push([p, b, x, y, z]);
    const gop = (inst) => this.gemmOps(ops, inst, R);
    op(P.melSpec, B.melSpec, Tm); op(P.melNorm, B.melNorm, 128);
    op(P.conv0, B.conv0, 64, T1); op(P.dw1, B.dw1, 32, T2); gop(B.pw1); op(P.dw2, B.dw2, 16, T); gop(B.pw2); gop(B.preOut);
    return ops;
  }
  // v0.5: layer GEMMs split by the same rule as encode(), on the pack's rows M (gdims.x = M); pinS1 → v0.4 (S = 1).
  layerOpsPacked(M, pinS1 = false) {
    const P = this.P, B = this.B, ops = [];
    const op = (p, b, x, y = 1, z = 1) => ops.push([p, b, x, y, z]);
    const g1 = pinS1 ? (inst) => ops.push([P[inst.kind], inst.main, this.GK[inst.kind].N / 64, M / 64, 1]) : (inst) => this.gemmOps(ops, inst, { x: M });
    for (const b of B.layers) {
      op(P.ln, b.lnff1, M); g1(b.ff1a); g1(b.ff1b);
      op(P.ln, b.lnatt, M); g1(b.qkv); op(P.attP, b.attP, M, 8); g1(b.out);
      op(P.ln, b.lnconv, M); g1(b.pw1); op(P.convMidP, b.midP, 4, M); g1(b.pw2);
      op(P.ln, b.lnff2, M); g1(b.ff2a); g1(b.ff2b);
      op(P.lnIn, b.lnout, M);
    }
    return ops;
  }
  // pcms: Float32Array[] (mono 16 kHz; Σ encoder frames ≤ maxT). Mel + subsampling per utterance (own normalisation
  // and conv edges), rows copied back to back; then the 24 layers once over the packed rows. Leaves utterance i's
  // encoder output in this.a.x rows starts[i] .. starts[i] + Ts[i]. Returns { Ts, starts, rows, splitGemms } (splitGemms:
  // layer GEMMs that ran with S > 1 in this call). opts.pinS1: v0.4's split-K pinned to 1 (benchmark A/B).
  async encodePacked(pcms, { pinS1 = false, work = gpuWork(this.device) } = {}) {
    const d = this.device, q = d.queue, a = this.a, Ts = [], starts = [];
    const p8 = (n) => Math.ceil(n / 8) * 8, p32 = (n) => Math.ceil(n / 32) * 32;
    let R = 0;
    { let mx = 0, mxTm = 0, sumT = 0; for (const pcm of pcms) { const Tm = Math.floor(pcm.length / 160); if (Tm >= 1 && Tm <= this.maxTm) { const t = subLens(Tm).T; mx = Math.max(mx, t); mxTm = Math.max(mxTm, Tm); sumT += t; } }
      await this.ensurePos(mx);   // E685
      if (this.lazyAct) await this.ensureAct(mxTm, Math.min(sumT, this.maxT)); }   // E840
    for (const pcm of pcms) {
      const Tm = Math.floor(pcm.length / 160);
      if (Tm < 1) throw new Error('audio shorter than 10 ms');
      if (Tm > this.maxTm) throw new Error(`audio longer than ${this.maxTm / 100} s is not supported by this build`);
      const { T1, T2, T } = subLens(Tm), Rr = this.rowsOf(T1, T2, T);
      if (R + T > this.maxT) throw new Error('pack longer than the encoder buffers');
      q.writeBuffer(this.mel.pcm, 0, pcm);
      q.writeBuffer(this.mel.mdims, 0, new Uint32Array([pcm.length, Tm, 0, 0]));
      q.writeBuffer(this.dims, 0, new Uint32Array([Tm, T1, T2, T]));
      q.writeBuffer(this.gdims, 0, new Uint32Array([Rr.x, Rr.y, Rr.z, Rr.w]));
      q.writeBuffer(this.lim, 0, new Uint32Array([p8(T), p8(2 * T - 1), p32(T2 * 32), p32(T * 16)]));
      const ce = d.createCommandEncoder(); const pass = ce.beginComputePass();
      for (const [p, b, x, y, z] of this.preOps(Tm, T1, T2, T)) { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); }
      pass.end();
      ce.copyBufferToBuffer(a.x, 0, a.px, R * 4096, T * 4096);
      work.submit(() => [ce.finish()]);
      Ts.push(T); starts.push(R); R += T;
    }
    const M = pad64(R), seq = new Uint32Array(2 * M);
    for (let i = 0; i < Ts.length; i++) for (let t = 0; t < Ts[i]; t++) { seq[2 * (starts[i] + t)] = starts[i]; seq[2 * (starts[i] + t) + 1] = Ts[i]; }
    q.writeBuffer(this.seq, 0, seq);
    q.writeBuffer(this.gdims, 0, new Uint32Array([M, 0, 0, 0]));
    q.writeBuffer(this.lim, 0, new Uint32Array([p8(R), 0, 0, 0]));
    const ce = d.createCommandEncoder();
    ce.copyBufferToBuffer(a.px, 0, a.x, 0, R * 4096);
    const pass = ce.beginComputePass();
    const lops = this.layerOpsPacked(M, pinS1), red = new Set(Object.keys(this.GK).map((k) => this.P['r_' + k]));
    let splitGemms = 0;
    for (const [p, b, x, y, z] of lops) { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); if (z > 1 && !red.has(p)) splitGemms++; }
    pass.end();
    work.submit(() => [ce.finish()]);
    return { Ts, starts, rows: R, splitGemms };
  }

  // v0.3 path, kept for comparison: one utterance, split-K per GEMM. Leaves the encoder output in this.a.x as
  // [T][1024] f32. Returns { T, Tm }.
  async encode(pcm, work = gpuWork(this.device)) {
    const d = this.device, q = d.queue;
    const Tm = Math.floor(pcm.length / 160);
    if (Tm < 1) throw new Error('audio shorter than 10 ms');
    if (Tm > this.maxTm) throw new Error(`audio longer than ${this.maxTm / 100} s is not supported by this build`);
    const { T1, T2, T } = subLens(Tm), R = this.rowsOf(T1, T2, T);
    await this.ensurePos(T);   // E685
    if (this.lazyAct) await this.ensureAct(Tm, T);   // E840
    q.writeBuffer(this.mel.pcm, 0, pcm);
    q.writeBuffer(this.mel.mdims, 0, new Uint32Array([pcm.length, Tm, 0, 0]));
    q.writeBuffer(this.dims, 0, new Uint32Array([Tm, T1, T2, T]));
    q.writeBuffer(this.gdims, 0, new Uint32Array([R.x, R.y, R.z, R.w]));
    // GEMM row limits: frame rows rounded up to 8 (the fma GEMM skips work past them; the mma GEMM skips a 32-row
    // half-tile that is all padding); no GEMM writes rows ≥ limit, and no other kernel reads them.
    const p8 = (n) => Math.ceil(n / 8) * 8, p32 = (n) => Math.ceil(n / 32) * 32;
    q.writeBuffer(this.lim, 0, new Uint32Array([p8(T), p8(2 * T - 1), p32(T2 * 32), p32(T * 16)]));
    const ce = d.createCommandEncoder(); const pass = ce.beginComputePass();
    for (const [p, b, x, y, z] of this.ops(Tm, T1, T2, T)) { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y, z); }
    pass.end();
    work.submit(() => [ce.finish()]);
    return { T, Tm };
  }
}

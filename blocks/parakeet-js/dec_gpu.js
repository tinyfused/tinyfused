// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: greedy TDT decoder host side (one utterance at a time).
// SPDX-License-Identifier: MIT
//
// Loads decoder_joint-model.onnx (fp32, the file the baseline runs), re-lays its initializers for dec_kernels.js,
// builds the layer-0 gate table on the GPU, and runs the greedy loop in chunks of K predicated steps (5 dispatches per
// step) with one 64-byte readback per chunk. WT 'i8' (v0.4 default): the per-step weights (R0, W1, R1, Wp, Wo) as
// symmetric int8 per output column with f32 scales; the G0 table, biases and the encoder projection are unchanged.
// 'f16' (the v0.3 path) rounds them to fp16; 'f32' keeps the file's weights. Always f32 accumulate.
// The joint's encoder projection (T × 1024 → 640) runs on the encoder's FMA GEMM (enc_kernels.js gemmFallback, weights
// f16, f32 accumulate) straight from the encoder's output buffer.
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { C2, setVocab, g0table, lstm, predProj, joint, reduce } from './dec_kernels.js';
import { gemmFallback } from './enc_kernels.js';

function varintAt(u8, p) { let r = 0, s = 0, b; do { b = u8[p++]; r += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return [r, p]; }
function* fields(u8) {
  let p = 0;
  while (p < u8.length) {
    let key; [key, p] = varintAt(u8, p);
    const f = Math.floor(key / 8), w = key & 7;
    if (w === 0) { let v; [v, p] = varintAt(u8, p); yield [f, w, v]; }
    else if (w === 2) { let n; [n, p] = varintAt(u8, p); yield [f, w, u8.subarray(p, p + n)]; p += n; }
    else if (w === 1) { yield [f, w, null]; p += 8; }
    else if (w === 5) { yield [f, w, null]; p += 4; }
    else throw new Error('wire ' + w);
  }
}
const td = new TextDecoder();
export function floatInits(u8) {
  const out = {};
  for (const [f, , v] of fields(u8)) {
    if (f !== 7) continue;
    for (const [gf, , gv] of fields(v)) {
      if (gf !== 5) continue;
      let name = '', dtype = 0, raw = null, fl = null;
      for (const [tf, tw, tv] of fields(gv)) { if (tf === 2) dtype = tv; else if (tf === 8) name = td.decode(tv); else if (tf === 9) raw = tv; else if (tf === 4 && tw === 2) fl = tv; }
      if (dtype !== 1) continue;
      const b = (raw || fl).slice(); out[name] = new Float32Array(b.buffer, 0, b.byteLength / 4);
    }
  }
  return out;
}

const H = C2.H;
// ONNX LSTM W/R [4H][640] (gate blocks i, o, f, c) → unit-major [640 k][640 j][4 g]; B = Wb ++ Rb summed per gate.
export function unitMajor(W) { const o = new Float32Array(640 * H * 4); for (let g = 0; g < 4; g++) for (let j = 0; j < H; j++) { const r = (g * H + j) * 640; for (let k = 0; k < 640; k++) o[(k * H + j) * 4 + g] = W[r + k]; } return o; }
export function biasUnit(B) { const o = new Float32Array(H * 4); for (let g = 0; g < 4; g++) for (let j = 0; j < H; j++) o[j * 4 + g] = B[g * H + j] + B[4 * H + g * H + j]; return o; }
// int8 per column: W [rows][cols] f32 (cols % 4 = 0) → { q: Uint32Array [rows][cols/4] (4 int8 lanes, lane 0 = low
// byte), s: Float32Array [cols] }, q = round(W / s), s = max_r |W[r][c]| / 127.
export function quant8(W, cols) {
  const rows = W.length / cols, s = new Float32Array(cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const a = Math.abs(W[r * cols + c]); if (a > s[c]) s[c] = a; }
  for (let c = 0; c < cols; c++) s[c] = s[c] > 0 ? s[c] / 127 : 1;
  const q = new Uint32Array(rows * cols / 4);
  for (let r = 0; r < rows; r++) for (let c4 = 0; c4 < cols / 4; c4++) {
    let u = 0;
    for (let e = 0; e < 4; e++) { const c = 4 * c4 + e; const v = Math.max(-127, Math.min(127, Math.round(W[r * cols + c] / s[c]))); u |= (v & 255) << (8 * e); }
    q[r * (cols / 4) + c4] = u >>> 0;
  }
  return { q, s };
}

export class GpuDecoder {
  static async create(device, onnxBytes, { WT = 'i8', u16x = false } = {}) {   // u16x: E842, encProj without shader-f16
    const g = new GpuDecoder(); g.device = device; g.WT = WT;
    const I = floatInits(onnxBytes);
    const need = (n) => { if (!I[n]) throw new Error('missing initializer ' + n); return I[n]; };
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const up = (arr) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: S | CD, mappedAtCreation: true }); new arr.constructor(b.getMappedRange(0, arr.byteLength)).set(arr); b.unmap(); return b; };
    const sc = {}; // i8 scale buffers by weight name
    const upW = (f32, cols, name) => {
      if (WT === 'i8') { const { q, s } = quant8(f32, cols); sc[name] = up(s); return up(q); }
      return up(WT === 'f16' ? Float16Array.from(f32) : f32);
    };
    const empty = (bytes, usage = S | CD | CS) => device.createBuffer({ size: Math.ceil(bytes / 16) * 16, usage });
    setVocab(need('joint.joint_net.2.bias').length - C2.NDUR);   // E879: v3 8193 / v2 1025 (incl. blank), from the file
    if (need('decoder.prediction.embed.weight').length !== C2.VOCAB * H) throw new Error(`embed table ${need('decoder.prediction.embed.weight').length / H} rows ≠ vocab ${C2.VOCAB}`);
    const Wo = need('onnx::MatMul_230'), WoP = new Float32Array(640 * C2.NOUTP);
    for (let k = 0; k < 640; k++) WoP.set(Wo.subarray(k * C2.NOUT, (k + 1) * C2.NOUT), k * C2.NOUTP);
    const boP = new Float32Array(C2.NOUTP); boP.set(need('joint.joint_net.2.bias'));
    const w = {
      Wenc: up(Float16Array.from(need('onnx::MatMul_228'))), benc: up(need('joint.enc.bias')),
      R0u: upW(unitMajor(need('onnx::LSTM_206')), 4 * H, 'R0'),
      W1u: upW(unitMajor(need('onnx::LSTM_225')), 4 * H, 'W1'), R1u: upW(unitMajor(need('onnx::LSTM_226')), 4 * H, 'R1'), B1u: up(biasUnit(need('onnx::LSTM_227'))),
      Wp: upW(need('onnx::MatMul_229'), H, 'Wp'), bp: up(need('joint.pred.bias')), Wo: upW(WoP, C2.NOUTP, 'Wo'), bo: up(boP),
      G0: empty(C2.VOCAB * H * 16, S | CD),
    };
    const s = {
      encp: empty(C2.MAX_T * H * 4), hc: empty(2 * 4 * H * 4), predp: empty(H * 4),
      logits: empty(C2.NOUTP * 4), pmax: empty(2 * C2.JWG * 4), st: empty(64), toks: empty(3 * C2.MAX_TOK * 4),
      lim: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD }), Pt: empty(16),
      stRead: device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | CD }),
      toksRead: device.createBuffer({ size: 3 * C2.MAX_TOK * 4, usage: GPUBufferUsage.MAP_READ | CD }),
    };
    g.w = w; g.s = s; g.sc = sc; // weights + scales are shared with GpuDecoderB (dec_gpu_b.js)
    const pipe = async (code, label) => {
      const module = device.createShaderModule({ code, label });
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) throw new Error(`${label}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ').slice(0, 500));
      return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
    };
    const bg = (p, bufs) => bindGroup(device, 'Parakeet', { layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const [pT, pL0, pL1, pP, pJ, pR, pE] = await Promise.all([pipe(g0table, 'g0table'), pipe(lstm(0, WT), 'lstm0'), pipe(lstm(1, WT), 'lstm1'),
      pipe(predProj(WT), 'pred'), pipe(joint(WT), 'joint'), pipe(reduce(), 'reduce'), pipe(gemmFallback({ K: C2.D_ENC, N: H, bias: true, u16x }), 'encProj')]);
    {
      const emb = up(need('decoder.prediction.embed.weight')), W0u = up(unitMajor(need('onnx::LSTM_205'))), B0u = up(biasUnit(need('onnx::LSTM_207')));
      const ce = device.createCommandEncoder(); const p = ce.beginComputePass();
      p.setPipeline(pT); p.setBindGroup(0, bg(pT, [emb, W0u, B0u, w.G0])); p.dispatchWorkgroups(10, C2.VOCAB); p.end();
      const work = gpuWork(device); work.submit(() => [ce.finish()]); await device.queue.onSubmittedWorkDone(); await work.valid();
      emb.destroy(); W0u.destroy(); B0u.destroy();
    }
    g.pE = pE; g.encBg = new Map(); // bind group per encoder output buffer
    const i8 = WT === 'i8';
    g.k = {
      l0: [pL0, bg(pL0, [w.R0u, w.R0u, w.G0, s.hc, s.st, ...(i8 ? [sc.R0] : [])]), 40],
      l1: [pL1, bg(pL1, [w.W1u, w.R1u, w.B1u, s.hc, s.st, ...(i8 ? [sc.R1, sc.W1] : [])]), 40],
      pred: [pP, bg(pP, [w.Wp, w.bp, s.hc, s.st, s.predp, ...(i8 ? [sc.Wp] : [])]), 5],
      joint: [pJ, bg(pJ, [s.encp, s.predp, w.Wo, w.bo, s.st, s.logits, s.pmax, ...(i8 ? [sc.Wo] : [])]), C2.JWG],
      reduce: [pR, bg(pR, [s.pmax, s.logits, s.st, s.toks]), 1],
    };
    return g;
  }

  _pred(pass) { for (const n of ['l0', 'l1', 'pred']) { const [p, b, x] = this.k[n]; pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x); } }
  _step(pass) { for (const n of ['joint', 'reduce']) { const [p, b, x] = this.k[n]; pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x); } this._pred(pass); }

  // enc: GPUBuffer holding [T][1024] f32 on the same device, with ≥ ceil(T/64)·64 rows allocated (the encoder's
  // output buffer). Returns { tokens: [{id, t, dur}], steps }.
  // `work`: the GPU work that filled `enc`, so that a refused encoder rejects here.
  async decode(enc, T, { K = 32, work = gpuWork(this.device) } = {}) {
    const d = this.device, s = this.s, q = d.queue;
    if (T > C2.MAX_T) throw new Error('T > MAX_T');
    if (!this.encBg.has(enc)) this.encBg.set(enc, bindGroup(d, 'Parakeet', { layout: this.pE.getBindGroupLayout(0),
      entries: [[0, enc], [1, this.w.Wenc], [2, s.encp], [3, this.w.benc], [4, s.Pt], [5, s.lim]].map(([b, r]) => ({ binding: b, resource: { buffer: r } })) }));
    q.writeBuffer(s.lim, 0, new Uint32Array([T, T, T, T]));
    q.writeBuffer(s.hc, 0, new Float32Array(2 * 4 * H));
    q.writeBuffer(s.st, 0, new Int32Array([0, 0, 0, T <= 0 ? 1 : 0, 1, T, C2.BLANK, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    let first = true, st;
    for (;;) {
      const ce = d.createCommandEncoder(); const pass = ce.beginComputePass();
      if (first) {
        pass.setPipeline(this.pE); pass.setBindGroup(0, this.encBg.get(enc)); pass.dispatchWorkgroups(H / 64, Math.ceil(T / 64), 1);
        this._pred(pass); first = false;
      }
      for (let i = 0; i < K; i++) this._step(pass);
      pass.end();
      ce.copyBufferToBuffer(s.st, 0, s.stRead, 0, 64);
      work.submit(() => [ce.finish()]);
      await work.read(s.stRead); st = new Int32Array(s.stRead.getMappedRange().slice(0)); s.stRead.unmap();
      if (st[3]) break;
    }
    const n = Math.min(st[2], C2.MAX_TOK);
    const ce = d.createCommandEncoder(); ce.copyBufferToBuffer(s.toks, 0, s.toksRead, 0, Math.max(16, Math.ceil(n * 12 / 16) * 16)); work.submit(() => [ce.finish()]);
    await work.read(s.toksRead); const tk = new Uint32Array(s.toksRead.getMappedRange().slice(0, n * 12)); s.toksRead.unmap();
    const tokens = []; for (let i = 0; i < n; i++) tokens.push({ id: tk[3 * i], t: tk[3 * i + 1], dur: tk[3 * i + 2] });
    return { tokens, steps: st[7] };
  }
}

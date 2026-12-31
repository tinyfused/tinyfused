// tinyfused — parakeet-tdt-0.6b-v3 on WebGPU: BATCHED greedy TDT decoder host side (v0.4, used by transcribeMany).
// SPDX-License-Identifier: MIT
// B slots; each slot holds one utterance's projected encoder output (encp slot b) and its own greedy state; all slots
// advance together with one weight read per step (dec_kernels_b.js). Weights, scales and the G0 table are shared with
// a GpuDecoder created with WT 'i8' (no second copy). Usage:
//   dec.project(encoderOutput, T_u, b, row0)   // queue the joint's encoder projection of rows row0 .. row0+T into slot b
//   const r = await dec.decodeSlots([T_0, …])  // → [{ tokens, steps }] per slot
// The projection is the only reader of the encoder output, so the encoder may be reused once project() is queued.
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { C2 } from './dec_kernels.js';
import { lstmB, predProjB, jointB, reduceB } from './dec_kernels_b.js';

const H = C2.H;
export class GpuDecoderB {
  static async create(device, base, { B = 4 } = {}) {
    if (base.WT !== 'i8') throw new Error('GpuDecoderB needs an i8 GpuDecoder to share weights with');
    const g = new GpuDecoderB(); g.device = device; g.B = B; g.base = base;
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const empty = (bytes, usage = S | CD | CS) => device.createBuffer({ size: Math.ceil(bytes / 16) * 16, usage });
    const w = base.w, sc = base.sc;
    const SLOT = C2.MAX_T * H * 4; // bytes per encp slot (multiple of 256, so usable as a binding offset)
    const s = {
      encp: empty(B * SLOT), hc: empty(B * 5120 * 4), predp: empty(B * H * 4),
      logits: empty(B * C2.NOUTP * 4), pmax: empty(B * 2 * C2.JWG * 4), st: empty(B * 64), toks: empty(B * 3 * C2.MAX_TOK * 4),
      lims: Array.from({ length: B }, () => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD })), Pt: empty(16),
      stRead: device.createBuffer({ size: B * 64, usage: GPUBufferUsage.MAP_READ | CD }),
      toksRead: device.createBuffer({ size: B * 3 * C2.MAX_TOK * 4, usage: GPUBufferUsage.MAP_READ | CD }),
    };
    g.s = s; g.SLOT = SLOT;
    const pipe = async (code, label) => {
      const module = device.createShaderModule({ code, label });
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) throw new Error(`${label}: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; ').slice(0, 500));
      return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
    };
    const bg = (p, bufs) => bindGroup(device, 'Parakeet', { layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const [pL0, pL1, pP, pJ, pR] = await Promise.all([pipe(lstmB(0, B), 'lstm0B'), pipe(lstmB(1, B), 'lstm1B'),
      pipe(predProjB(B), 'predB'), pipe(jointB(B), 'jointB'), pipe(reduceB(B), 'reduceB')]);
    g.pE = base.pE; // the encoder-projection GEMM pipeline (same kernel as the B = 1 decoder)
    g.k = {
      l0: [pL0, bg(pL0, [w.R0u, w.R0u, w.G0, s.hc, s.st, sc.R0]), 40],
      l1: [pL1, bg(pL1, [w.W1u, w.R1u, w.B1u, s.hc, s.st, sc.R1, sc.W1]), 40],
      pred: [pP, bg(pP, [w.Wp, w.bp, s.hc, s.st, s.predp, sc.Wp]), 5],
      joint: [pJ, bg(pJ, [s.encp, s.predp, w.Wo, w.bo, s.st, s.logits, s.pmax, sc.Wo]), C2.JWG],
      reduce: [pR, bg(pR, [s.pmax, s.logits, s.st, s.toks]), 1],
    };
    return g;
  }

  _pred(pass) { for (const n of ['l0', 'l1', 'pred']) { const [p, b, x] = this.k[n]; pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x); } }
  _step(pass) { for (const n of ['joint', 'reduce']) { const [p, b, x] = this.k[n]; pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x); } this._pred(pass); }

  // queue the joint's encoder projection of rows row0 .. row0+T of `enc` ([rows][1024] f32) into slot b. The GEMM
  // reads up to ceil(T/64)·64 rows from row0 (rows ≥ T are not written), so enc needs that many rows allocated.
  project(enc, T, b, row0 = 0, work = gpuWork(this.device)) {
    const d = this.device, s = this.s, w = this.base.w;
    if (T > C2.MAX_T) throw new Error('T > MAX_T');
    const bgE = bindGroup(d, 'Parakeet', { layout: this.pE.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: enc, offset: row0 * 4096, size: enc.size - row0 * 4096 } }, { binding: 1, resource: { buffer: w.Wenc } },
      { binding: 2, resource: { buffer: s.encp, offset: b * this.SLOT, size: this.SLOT } }, { binding: 3, resource: { buffer: w.benc } },
      { binding: 4, resource: { buffer: s.Pt } }, { binding: 5, resource: { buffer: s.lims[b] } }] });
    d.queue.writeBuffer(s.lims[b], 0, new Uint32Array([T, T, T, T]));
    const ce = d.createCommandEncoder(), pass = ce.beginComputePass();
    pass.setPipeline(this.pE); pass.setBindGroup(0, bgE); pass.dispatchWorkgroups(H / 64, Math.ceil(T / 64), 1); pass.end();
    work.submit(() => [ce.finish()]);
  }

  // Ts: frames per slot (≤ B entries; slots must have been projected). Returns [{ tokens, steps }] per slot.
  async decodeSlots(Ts, { K = 32, work = gpuWork(this.device) } = {}) {
    const d = this.device, s = this.s, q = d.queue, B = this.B, n = Ts.length;
    if (n < 1 || n > B) throw new Error('slots');
    q.writeBuffer(s.hc, 0, new Float32Array(B * 5120));
    const st0 = new Int32Array(16 * B);
    for (let b = 0; b < B; b++) { const T = b < n ? Ts[b] : 0; st0.set([0, 0, 0, T <= 0 ? 1 : 0, T <= 0 ? 0 : 1, T, C2.BLANK], 16 * b); }
    q.writeBuffer(s.st, 0, st0);
    let first = true, st;
    for (;;) {
      const ce = d.createCommandEncoder(); const pass = ce.beginComputePass();
      if (first) this._pred(pass);
      first = false;
      for (let i = 0; i < K; i++) this._step(pass);
      pass.end();
      ce.copyBufferToBuffer(s.st, 0, s.stRead, 0, B * 64);
      work.submit(() => [ce.finish()]);
      await work.read(s.stRead); st = new Int32Array(s.stRead.getMappedRange().slice(0)); s.stRead.unmap();
      let all = true; for (let b = 0; b < n; b++) if (!st[16 * b + 3]) all = false;
      if (all) break;
    }
    const ce = d.createCommandEncoder(); ce.copyBufferToBuffer(s.toks, 0, s.toksRead, 0, B * 3 * C2.MAX_TOK * 4); work.submit(() => [ce.finish()]);
    await work.read(s.toksRead); const tk = new Uint32Array(s.toksRead.getMappedRange().slice(0)); s.toksRead.unmap();
    const out = [];
    for (let b = 0; b < n; b++) {
      const m = Math.min(st[16 * b + 2], C2.MAX_TOK), o = b * 3 * C2.MAX_TOK, tokens = [];
      for (let i = 0; i < m; i++) tokens.push({ id: tk[o + 3 * i], t: tk[o + 3 * i + 1], dur: tk[o + 3 * i + 2] });
      out.push({ tokens, steps: st[16 * b + 7] });
    }
    return out;
  }
}

// The decoder and the generator of Kokoro as a list of GPU steps in FP32: Winograd convolutions, one matrix product for
// the gain and shift of all 58 AdaIN layers, inverse STFT.
// SPDX-License-Identifier: MIT
// build({ asr: { dims: [1, 512, T] }, src: { dims: [1, 22, T2] }, style, arena }) reads only the dims of the tensors: the
// caller fills bufs.bE0 and bufs.bFN (handoff.js) and bufs.bSrc (rows from OFF, 32 columns) before the steps run.
// Stage sizes: T0 = 2T, T1 = 10 T0, C1 = 256, T2 = 6 T1 + 1, C2 = 128, samples L = 5 (T2 - 1).
import { OFF, rowsFor, statsPartial, statsFinal, normSnake, conv, winoPlan, packWinoU, winoFused, packConvWPad, packConvWP, sumLeaky, istft, upsConv, packUpsW } from './gen_kernels_v4.js';
import { DEC_INIT, DEC_ADAINS, buildDecoder, prewarmDecoder } from './dec_build.js';
const G = '/decoder/decoder/generator/', GP = 'decoder.decoder.generator.';
const B1 = ['resblocks.0', 'resblocks.1', 'resblocks.2', 'noise_res.0'], B2 = ['resblocks.3', 'resblocks.4', 'resblocks.5', 'noise_res.1'];
export const GEN_INIT = { ...DEC_INIT, postW: G + 'Mul_2_output_0', postB: GP + 'conv_post.bias', basis: GP + 'stft.istft.stft.inverse_basis', ws: GP + 'stft.istft.stft.window_sum',
  ups0W: G + 'Mul_output_0', ups0B: GP + 'ups.0.bias', ups1W: G + 'Mul_1_output_0', ups1B: GP + 'ups.1.bias',
  nc0W: GP + 'noise_convs.0.weight', nc0B: GP + 'noise_convs.0.bias', nc1W: GP + 'noise_convs.1.weight', nc1B: GP + 'noise_convs.1.bias' };
export const GEN_ADAINS = [];
for (const b of [...B1, ...B2]) for (let j = 0; j < 3; j++) {
  GEN_INIT[`al1:${b}:${j}`] = GP + `${b}.alpha1.${j}`; GEN_INIT[`al2:${b}:${j}`] = GP + `${b}.alpha2.${j}`;
  GEN_INIT[`w1:${b}:${j}`] = G + `${b}/Mul_${2 + 6 * j}_output_0`; GEN_INIT[`w2:${b}:${j}`] = G + `${b}/Mul_${5 + 6 * j}_output_0`;
  GEN_INIT[`c1b:${b}:${j}`] = GP + `${b}.convs1.${j}.bias`; GEN_INIT[`c2b:${b}:${j}`] = GP + `${b}.convs2.${j}.bias`;
  for (const a of [1, 2]) { const C = B1.includes(b) ? 256 : 128, key = `${a}:${b}:${j}`;
    GEN_INIT[`fcW:${key}`] = GP + `${b}.adain${a}.${j}.fc.weight`; GEN_INIT[`fcB:${key}`] = GP + `${b}.adain${a}.${j}.fc.bias`;
    GEN_ADAINS.push({ key, C, CP: C, wKey: `fcW:${key}`, bKey: `fcB:${key}` }); }
}
GEN_ADAINS.push(...DEC_ADAINS);
const gbCode = (N) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> W: array<vec4f>;
@group(0) @binding(1) var<storage, read> BI: array<f32>;
@group(0) @binding(2) var<storage, read> ADD: array<f32>;
@group(0) @binding(3) var<storage, read> STY: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= ${N}u) { return; }
  var acc = 0.0;
  for (var k = 0u; k < 32u; k++) { let s = vec4f(STY[4u * k], STY[4u * k + 1u], STY[4u * k + 2u], STY[4u * k + 3u]); acc += dot(W[i * 32u + k], s); }
  OUT[i] = (acc + BI[i]) + ADD[i];
}`;
const DIL = [1, 3, 5];
const A = { st: 'f32', wt: 'f32', math: 'f32' }; // storage, weights and arithmetic of the kernels
const PN = 32;                                     // columns of conv_post: 22 values and padding
// ctx: { ini (incl. GEN_INIT), P, bg, mkP, SU }
export function makeGen(ctx) {
  const { ini, P, mkP, SU } = ctx, INIT = GEN_INIT, ADAINS = GEN_ADAINS;
  const miss = Object.entries(INIT).filter(([, v]) => !ini[v]).map(([k]) => k); if (miss.length) throw new Error('gen: missing initializers ' + miss.join(', '));
  const wc = new Map(); const Wc = (key, f) => { if (!wc.has(key)) wc.set(key, mkP(f())); return wc.get(key); };
  const pad64 = (a) => { const p = new Float32Array(64); p.set(a); return p; };
  const WSd = ini[INIT.ws].data;
  const cst = { postB: mkP(pad64(ini[INIT.postB].data)), basis: mkP(ini[INIT.basis].data), ws: mkP(WSd), u0B: mkP(ini[INIT.ups0B].data), u1B: mkP(ini[INIT.ups1B].data), n0B: mkP(ini[INIT.nc0B].data), n1B: mkP(ini[INIT.nc1B].data) };
  for (const k of Object.keys(INIT)) if (/^(al|c1b|c2b)/.test(k)) cst[k] = mkP(ini[INIT[k]].data);
  let NGB = 0; for (const d of ADAINS) { d.seg = Math.ceil(d.CP / 64) * 64; d.off = NGB; NGB += 2 * d.seg; }
  { const Wall = new Float32Array(NGB * 128), BI = new Float32Array(NGB), ADD = new Float32Array(NGB);
    for (const d of ADAINS) { const w = ini[INIT[d.wKey]], bb = ini[INIT[d.bKey]].data;
      if (w.dims[0] !== 2 * d.C || w.dims[1] !== 128) throw new Error(`fc dims ${d.key} ${w.dims}`);
      for (let i = 0; i < d.C; i++) { Wall.set(w.data.subarray(i * 128, i * 128 + 128), (d.off + i) * 128); BI[d.off + i] = bb[i]; ADD[d.off + i] = 1;
        Wall.set(w.data.subarray((d.C + i) * 128, (d.C + i) * 128 + 128), (d.off + d.seg + i) * 128); BI[d.off + d.seg + i] = bb[d.C + i]; } }
    cst.gbW = mkP(Wall); cst.gbB = mkP(BI); cst.gbA = mkP(ADD); }
  const pGB = P(gbCode(NGB));
  // Compile the pipelines that no text length changes while the model loads, not in the first call.
  {
    prewarmDecoder(P, A);
    for (const [C, bs] of [[256, B1], [128, B2]]) {
      P(statsPartial(C, A.st)); P(statsFinal(C, A.st)); P(normSnake(C, A.st));
      for (const k of new Set(bs.map((b) => ini[INIT[`w1:${b}:0`]].dims[2]))) {
        const plan = winoPlan(k);
        for (const d of DIL) P(winoFused({ CIN: C, COUT: C, KS: k, plan, residual: false, ...A, D: d }).code);
        P(winoFused({ CIN: C, COUT: C, KS: k, plan, residual: true, ...A, D: 1 }).code);
      }
    }
    P(conv({ CIN: 32, COUT: 256, KS: 12, D: 1, SX: 6, PX: 3, residual: false, st: 'f32', wt: 'f32', math: 'f32', ost: A.st }).code);
    P(conv({ CIN: 32, COUT: 128, KS: 1, D: 1, residual: false, st: 'f32', wt: 'f32', math: 'f32', ost: A.st }).code);
    P(upsConv({ CIN: 512, COUT: 256, S: 10, PT: 5, residual: true, reflect: false, ...A }).code);
    P(upsConv({ CIN: 256, COUT: 128, S: 6, PT: 3, residual: true, ...A }).code);
    P(sumLeaky(256, A.st, 0.1, 3)); P(sumLeaky(128, A.st, 0.01, 3));
    const kp = ini[INIT.postW].dims[2];
    P(conv({ CIN: 128, COUT: PN, KS: kp, D: 1, residual: false, st: A.st, wt: 'f32', math: 'f32', ost: 'f32', TNW: 32 }).code);
    P(istft(PN));
  }
  const build = (tp) => {
    const { arena } = tp, bg = arena.bg;
    const mk = (arr) => arena.mk(arr, SU), buf_ = (size, usage = SU) => arena.buffer(size, usage);
    const uni = (a) => { const b = buf_(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); arena.write(b, a); return b; };
    const bParams = buf_(NGB * 4), bSty = mk(new Float32Array(tp.style)), gbr = {};
    for (const d of ADAINS) gbr[d.key] = { g: { buffer: bParams, offset: d.off * 4, size: d.seg * 4 }, b: { buffer: bParams, offset: (d.off + d.seg) * 4, size: d.seg * 4 } };
    const steps = [['gamma_beta', pGB, bg(pGB, [cst.gbW, cst.gbB, cst.gbA, bSty, bParams]), [Math.ceil(NGB / 64)]]];
    const dec = buildDecoder({ P, bg, buf_, uni, Wc, ini, A }, tp, gbr); steps.push(...dec.steps);
    const small = {}; for (const d of ADAINS) if (!d.key.includes('code')) { const [a, b, j] = d.key.split(':'); small[`g${a}:${b}:${j}`] = gbr[d.key].g; small[`b${a}:${b}:${j}`] = gbr[d.key].b; }
    const C0 = 512, T0 = dec.T2, C1 = 256, T1 = 10 * T0, C2 = 128, T2 = 6 * T1 + 1, CS = tp.src.dims[1], L = 5 * (T2 - 1);
    if (tp.src.dims[2] !== T2 || CS !== 22) throw new Error(`gen: src dims ${tp.src.dims} vs T2 ${T2}`);
    const ROWS0 = rowsFor(T0), ROWS2 = rowsFor(T2), Mp1 = Math.ceil(T1 / 64) * 64, ROWSS = Math.max(ROWS2, OFF + 6 * Mp1 + 64);
    const ist = new ArrayBuffer(32); new Uint32Array(ist, 0, 4).set([T2, L, 10, WSd.length]); new Float32Array(ist, 16, 4).set([4, 1e-11, 0, 0]); const uI = uni(new Uint8Array(ist));
    const bSrc = buf_(ROWSS * 32 * 4);
    const stage = (C, T) => {
      const ROWS = rowsFor(T), Mp = Math.ceil(T / 64) * 64, nChunks = Math.ceil(T / 256), act = () => buf_(ROWS * C * 4);
      const S = { C, T, ROWS, Mp, act, uS: uni(new Uint32Array([T, nChunks, 0, 0])), uN: uni(new Uint32Array([T, ROWS - OFF, 0, 0])),
        bPart: buf_(nChunks * 2 * C * 4), bAB: buf_(2 * C * 4), bSn: act(), bC: act(), bU: [act(), act()],
        pSP: P(statsPartial(C, A.st)), pSF: P(statsFinal(C, A.st)), pNS: P(normSnake(C, A.st)), nsD: [Math.ceil(((ROWS - OFF) * C) / 4 / 256)], spD: [nChunks, Math.max(1, C / 128)] };
      S.convStep = (name, key, k, d, Wsrc, src, bias, dst, resid) => {
        const plan = winoPlan(k), g = winoFused({ CIN: C, COUT: C, KS: k, plan, residual: !!resid, ...A, D: d }), p = P(g.code);
        const Mpair = Math.ceil((Math.ceil(T / (2 * d)) * d) / g.TMH) * g.TMH;
        const tl = 2 * d * Math.floor((Mpair - 1) / d) + ((Mpair - 1) % d), Pd = ((k - 1) / 2) * d;
        if (OFF + tl + d >= ROWS || OFF - Pd + k * d + tl >= ROWS) throw new Error(`WK rows d ${d} C ${C}`);
        return [name, p, bg(p, [src, Wc(key, () => packWinoU(Wsrc, C, C, k, plan.flat(), A.wt)), bias, dst, ...(resid ? [resid] : [])]), [C / g.TNW, Mpair / g.TMH], 2 * T * C * C * k];
      };
      S.resblock = (b, xin0, xout) => {
        const st = [], k = ini[INIT[`w1:${b}:0`]].dims[2];
        for (let j = 0; j < 3; j++) {
          const xin = j === 0 ? xin0 : S.bU[(j - 1) % 2], xo = j === 2 ? xout : S.bU[j % 2], tag = `${b}.${j}`;
          st.push([`${tag} statsP C${C}`, S.pSP, bg(S.pSP, [xin, S.bPart, S.uS]), S.spD], [`${tag} statsF C${C}`, S.pSF, bg(S.pSF, [xin, S.bPart, small[`g1:${b}:${j}`], small[`b1:${b}:${j}`], S.bAB, S.uS]), [Math.ceil(C / 64)]],
            [`${tag} norm C${C}`, S.pNS, bg(S.pNS, [xin, S.bAB, cst[`al1:${b}:${j}`], S.bSn, S.uN]), S.nsD],
            S.convStep(`${tag} conv C${C} k${k}d${DIL[j]}`, `w1:${b}:${j}`, k, DIL[j], ini[INIT[`w1:${b}:${j}`]].data, S.bSn, cst[`c1b:${b}:${j}`], S.bC, null),
            [`${tag} statsP C${C}`, S.pSP, bg(S.pSP, [S.bC, S.bPart, S.uS]), S.spD], [`${tag} statsF C${C}`, S.pSF, bg(S.pSF, [S.bC, S.bPart, small[`g2:${b}:${j}`], small[`b2:${b}:${j}`], S.bAB, S.uS]), [Math.ceil(C / 64)]],
            [`${tag} norm C${C}`, S.pNS, bg(S.pNS, [S.bC, S.bAB, cst[`al2:${b}:${j}`], S.bSn, S.uN]), S.nsD],
            S.convStep(`${tag} conv C${C} k${k}d1`, `w2:${b}:${j}`, k, 1, ini[INIT[`w2:${b}:${j}`]].data, S.bSn, cst[`c2b:${b}:${j}`], xo, xin));
        }
        return st;
      };
      return S;
    };
    const S1 = stage(C1, T1), S2 = stage(C2, T2);
    const bLr0 = dec.LR0;
    const bNc0 = S1.act(), bO1 = B1.map(() => S1.act()), bX1 = S1.act(), bLr1 = S1.act();
    const bNc1 = S2.act(), bO2 = B2.map(() => S2.act()), bX2 = S2.act(), bZ = S2.act();
    const bPost = buf_(ROWS2 * 64 * 4), bWave = buf_(Math.ceil(L / 4) * 16);
    const gn0 = conv({ CIN: 32, COUT: C1, KS: 12, D: 1, SX: 6, PX: 3, residual: false, st: 'f32', wt: 'f32', math: 'f32', ost: A.st }), pn0 = P(gn0.code);
    steps.push(['noise_convs.0', pn0, bg(pn0, [bSrc, Wc('nc0', () => packConvWP(ini[INIT.nc0W].data, C1, CS, 12, 32, C1, 'f32')), cst.n0B, bNc0]), [C1 / gn0.TNW, S1.Mp / gn0.TMH], 2 * T1 * CS * C1 * 12]);
    steps.push(...S1.resblock('noise_res.0', bNc0, bO1[3]));
    const gu0 = upsConv({ CIN: C0, COUT: C1, S: 10, PT: 5, residual: true, reflect: false, ...A }), pu0 = P(gu0.code), Mq0 = Math.ceil((T0 + 1) / 64) * 64;
    if (OFF + Mq0 + 1 > ROWS0) throw new Error('ups.0 rows');
    steps.push(['ups.0+add', pu0, bg(pu0, [bLr0, Wc('u0', () => packUpsW(ini[INIT.ups0W].data, C0, C1, 10, A.wt)), cst.u0B, bX1, uni(new Uint32Array([T0, 0, 0, 0])), bO1[3]]), [C1 / gu0.TNW, Mq0 / gu0.TMH, 10], 2 * T1 * C0 * C1 * 2]);
    for (let bi = 0; bi < 3; bi++) steps.push(...S1.resblock(B1[bi], bX1, bO1[bi]));
    const pS1 = P(sumLeaky(C1, A.st, 0.1, 3)); steps.push(['sum+lrelu C256', pS1, bg(pS1, [bO1[0], bO1[1], bO1[2], bLr1, S1.uN]), S1.nsD]);
    const gn1 = conv({ CIN: 32, COUT: C2, KS: 1, D: 1, residual: false, st: 'f32', wt: 'f32', math: 'f32', ost: A.st }), pn1 = P(gn1.code);
    steps.push(['noise_convs.1', pn1, bg(pn1, [bSrc, Wc('nc1', () => packConvWP(ini[INIT.nc1W].data, C2, CS, 1, 32, C2, 'f32')), cst.n1B, bNc1]), [C2 / gn1.TNW, S2.Mp / gn1.TMH], 2 * T2 * CS * C2]);
    steps.push(...S2.resblock('noise_res.1', bNc1, bO2[3]));
    const gu1 = upsConv({ CIN: C1, COUT: C2, S: 6, PT: 3, residual: true, ...A }), pu1 = P(gu1.code), Mq1 = Math.ceil((T1 + 1) / 64) * 64;
    if (OFF + Mq1 + 1 > S1.ROWS) throw new Error('ups.1 rows');
    steps.push(['ups.1+pad+add', pu1, bg(pu1, [bLr1, Wc('u1', () => packUpsW(ini[INIT.ups1W].data, C1, C2, 6, A.wt)), cst.u1B, bX2, uni(new Uint32Array([T1, 0, 0, 0])), bO2[3]]), [C2 / gu1.TNW, Mq1 / gu1.TMH, 6], 2 * T2 * C1 * C2 * 2]);
    for (let bi = 0; bi < 3; bi++) steps.push(...S2.resblock(B2[bi], bX2, bO2[bi]));
    const pS2 = P(sumLeaky(C2, A.st, 0.01, 3)); steps.push(['sum+lrelu C128', pS2, bg(pS2, [bO2[0], bO2[1], bO2[2], bZ, S2.uN]), S2.nsD]);
    const kp = ini[INIT.postW].dims[2], gp = conv({ CIN: C2, COUT: PN, KS: kp, D: 1, residual: false, st: A.st, wt: 'f32', math: 'f32', ost: 'f32', TNW: 32 }), pp = P(gp.code);
    steps.push(['conv_post', pp, bg(pp, [bZ, Wc('post', () => packConvWPad(ini[INIT.postW].data, 22, C2, kp, PN, 'f32')), cst.postB, bPost]), [PN / gp.TNW, S2.Mp / gp.TMH], 2 * T2 * C2 * 22 * kp]);
    const pI = P(istft(PN)); steps.push(['istft', pI, bg(pI, [bPost, cst.basis, cst.ws, bWave, uI]), [Math.ceil(L / 256)]]);
    return { steps, L, bufs: { bWave, bE0: dec.bE0, bFN: dec.bFN, bSrc } };
  };
  return { build };
}

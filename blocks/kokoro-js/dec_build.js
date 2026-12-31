// The decoder of Kokoro (asr_res, encode, decode.0 to decode.3 and a leaky ReLU) as a list of GPU steps for gen_build_v4.js.
// SPDX-License-Identifier: MIT
import { OFF, rowsFor, statsPartial, statsFinal, packConvWP } from './gen_kernels.js';
import { normLeaky, leakyPass, dwUp, putF0N, convX } from './dec_kernels.js';
const D = '/decoder/decoder/', DP = 'decoder.decoder.';
export const DBLK = ['encode', 'decode.0', 'decode.1', 'decode.2', 'decode.3'];
export const DEC_INIT = { f0W: D + 'Mul_output_0', f0B: DP + 'F0_conv.bias', nW: D + 'Mul_1_output_0', nB: DP + 'N_conv.bias', arW: D + 'asr_res/Mul_output_0', arB: DP + 'asr_res.0.bias' };
// AdaIN list for the γ / β GEMM: C = real channels, CP = padded channels (γ = β = 0 there)
export const DEC_ADAINS = [];
for (const b of DBLK) {
  const up = b === 'decode.3';
  DEC_INIT[`c1W:${b}`] = D + `${b}/${up ? 'Mul_1' : 'Mul'}_output_0`; DEC_INIT[`c2W:${b}`] = D + `${b}/Mul_${up ? 2 : 1}_output_0`; DEC_INIT[`scW:${b}`] = D + `${b}/Mul_${up ? 3 : 2}_output_0`;
  DEC_INIT[`c1B:${b}`] = DP + `${b}.conv1.bias`; DEC_INIT[`c2B:${b}`] = DP + `${b}.conv2.bias`;
  if (up) { DEC_INIT[`poolW:${b}`] = D + `${b}/Mul_output_0`; DEC_INIT[`poolB:${b}`] = DP + `${b}.pool.bias`; }
  const Cin = b === 'encode' ? 514 : 1090, CinP = b === 'encode' ? 544 : 1120, Cout = up ? 512 : 1024;
  for (const [nn, C, CP] of [['norm1', Cin, CinP], ['norm2', Cout, Cout]]) {
    DEC_INIT[`fcW:${b}:${nn}`] = DP + `${b}.${nn}.fc.weight`; DEC_INIT[`fcB:${b}:${nn}`] = DP + `${b}.${nn}.fc.bias`;
    DEC_ADAINS.push({ key: `${b}:${nn}`, C, CP, wKey: `fcW:${b}:${nn}`, bKey: `fcB:${b}:${nn}` });
  }
}
const SQ2 = '1.4142135381698608';
// ctx: { P, bg, buf_, uni, Wc, ini, A } ; tp: { asr: { dims } } ; gb: { [adainKey]: { g, b } } binding resources
export function buildDecoder(ctx, tp, gb) {
  const { P, bg, buf_, uni, Wc, ini, A } = ctx, I = (k) => ini[DEC_INIT[k]];
  const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const T = tp.asr.dims[2], T2 = 2 * T;
  const geo = (Tn) => { const nCh = Math.ceil(Tn / 256), R = rowsFor(Tn); return { Tn, nCh, R, Mp: Math.ceil(Tn / 64) * 64, uS: uni(new Uint32Array([Tn, nCh, 0, 0])), uN: uni(new Uint32Array([Tn, R - OFF, 0, 0])) }; };
  const G1 = geo(T), G2 = geo(T2), act = (C, R) => buf_(R * C * 4, SU);
  const zeroB = Wc('dec:zero', () => new Float32Array(1024));
  const block = (b, xin, CinP, Cout, y, YC) => {
    const up = b === 'decode.3', Gi = G1, Go = up ? G2 : G1, st = [], Cin = I(`c1W:${b}`).dims[1];
    const part = buf_(Math.max(Gi.nCh, Go.nCh) * 2 * Math.max(CinP, Cout) * 4, SU), ab1 = buf_(2 * CinP * 4, SU), ab2 = buf_(2 * Cout * 4, SU);
    const n1 = act(CinP, Gi.R), h1 = act(Cout, Go.R), n2 = act(Cout, Go.R), sc = act(Cout, Gi.R);
    const pSP1 = P(statsPartial(CinP, A.st)), pSF1 = P(statsFinal(CinP, A.st)), pNL1 = P(normLeaky(CinP, A.st)), g1 = gb[`${b}:norm1`], g2 = gb[`${b}:norm2`];
    st.push([`dec ${b} stats1`, pSP1, bg(pSP1, [xin, part, Gi.uS]), [Gi.nCh, Math.ceil(CinP / 128)]], [`dec ${b} statsF1`, pSF1, bg(pSF1, [xin, part, g1.g, g1.b, ab1, Gi.uS]), [Math.ceil(CinP / 64)]],
      [`dec ${b} norm1`, pNL1, bg(pNL1, [xin, ab1, n1, Gi.uN]), [Math.ceil(((Gi.R - OFF) * CinP) / 4 / 256)]]);
    let c1in = n1;
    if (up) {
      const u = act(CinP, Go.R), pD = P(dwUp(CinP, A.st));
      const Wd = Wc('dec:poolW', () => { const a = new Float32Array(CinP * 4), wd = I(`poolW:${b}`).data; for (let c = 0; c < Cin; c++) for (let k = 0; k < 3; k++) a[c * 4 + k] = wd[c * 3 + k]; return a; });
      const Bd = Wc('dec:poolB', () => { const a = new Float32Array(CinP); a.set(I(`poolB:${b}`).data); return a; });
      st.push([`dec ${b} pool`, pD, bg(pD, [n1, Wd, Bd, u, uni(new Uint32Array([T, Go.R - OFF, 0, 0]))]), [Math.ceil(((Go.R - OFF) * CinP) / 4 / 256)]]); c1in = u;
    }
    const g1c = convX({ CIN: CinP, COUT: Cout, KS: 3, ...A }), p1c = P(g1c.code);
    st.push([`dec ${b} conv1 ${CinP}→${Cout}`, p1c, bg(p1c, [c1in, Wc(`dec:c1:${b}`, () => packConvWP(I(`c1W:${b}`).data, Cout, Cin, 3, CinP, Cout, A.wt)), Wc(`dec:c1B:${b}`, () => I(`c1B:${b}`).data), h1]), [Cout / 64, Go.Mp / 64], 2 * Go.Tn * Cin * Cout * 3]);
    const pSP2 = P(statsPartial(Cout, A.st)), pSF2 = P(statsFinal(Cout, A.st)), pNL2 = P(normLeaky(Cout, A.st));
    st.push([`dec ${b} stats2`, pSP2, bg(pSP2, [h1, part, Go.uS]), [Go.nCh, Math.ceil(Cout / 128)]], [`dec ${b} statsF2`, pSF2, bg(pSF2, [h1, part, g2.g, g2.b, ab2, Go.uS]), [Math.ceil(Cout / 64)]],
      [`dec ${b} norm2`, pNL2, bg(pNL2, [h1, ab2, n2, Go.uN]), [Math.ceil(((Go.R - OFF) * Cout) / 4 / 256)]]);
    const gsc = convX({ CIN: CinP, COUT: Cout, KS: 1, ...A }), psc = P(gsc.code);
    st.push([`dec ${b} conv1x1 ${CinP}→${Cout}`, psc, bg(psc, [xin, Wc(`dec:sc:${b}`, () => packConvWP(I(`scW:${b}`).data, Cout, Cin, 1, CinP, Cout, A.wt)), zeroB, sc]), [Cout / 64, Gi.Mp / 64], 2 * Gi.Tn * Cin * Cout]);
    const g2c = convX({ CIN: Cout, COUT: Cout, KS: 3, residual: true, YC, RC: Cout, RUP: up ? 2 : 1, DIV: SQ2, ...A }), p2c = P(g2c.code);
    st.push([`dec ${b} conv2+sc ${Cout}→${Cout}`, p2c, bg(p2c, [n2, Wc(`dec:c2:${b}`, () => packConvWP(I(`c2W:${b}`).data, Cout, Cout, 3, Cout, Cout, A.wt)), Wc(`dec:c2B:${b}`, () => I(`c2B:${b}`).data), y, sc]), [Cout / 64, Go.Mp / 64], 2 * Go.Tn * Cout * Cout * 3]);
    return st;
  };
  const steps = [];
  const bE0 = act(544, G1.R), bFN = buf_(Math.max(T, 1) * 16, SU);   // filled by handoff.js
  const CA = act(1120, G1.R), CB = act(1120, G1.R), D3 = act(512, G2.R), LR0 = act(512, G2.R);
  const gar = convX({ CIN: 544, COUT: 64, KS: 1, YC: 1120, YO: 1024, ...A }), par = P(gar.code), arW = Wc('dec:ar', () => packConvWP(I('arW').data, 64, 512, 1, 544, 64, A.wt)), arB = Wc('dec:arB', () => I('arB').data);
  const pF = P(putF0N(1120, 1088, A.st));
  for (const C_ of [CA, CB]) steps.push(['dec asr_res', par, bg(par, [bE0, arW, arB, C_]), [1, G1.Mp / 64], 2 * T * 512 * 64], ['dec putF0N', pF, bg(pF, [bFN, C_, G1.uN]), [Math.ceil(T / 64)]]);
  steps.push(...block('encode', bE0, 544, 1024, CA, 1120), ...block('decode.0', CA, 1120, 1024, CB, 1120), ...block('decode.1', CB, 1120, 1024, CA, 1120),
    ...block('decode.2', CA, 1120, 1024, CB, 1120), ...block('decode.3', CB, 1120, 512, D3, 512));
  const pL = P(leakyPass(512, A.st, 0.1)); steps.push(['dec lrelu0.1', pL, bg(pL, [D3, LR0, G2.uN]), [Math.ceil(((G2.R - OFF) * 512) / 4 / 256)]]);
  return { steps, LR0, T2, bE0, bFN };
}
export function prewarmDecoder(P, A) {
  P(convX({ CIN: 544, COUT: 64, KS: 1, YC: 1120, YO: 1024, ...A }).code);
  P(putF0N(1120, 1088, A.st)); P(dwUp(1120, A.st)); P(leakyPass(512, A.st, 0.1));
  for (const [CinP, Cout, YC, up] of [[544, 1024, 1120, false], [1120, 1024, 1120, false], [1120, 512, 512, true]]) {
    P(statsPartial(CinP, A.st)); P(statsFinal(CinP, A.st)); P(normLeaky(CinP, A.st));
    P(statsPartial(Cout, A.st)); P(statsFinal(Cout, A.st)); P(normLeaky(Cout, A.st));
    P(convX({ CIN: CinP, COUT: Cout, KS: 3, ...A }).code);
    P(convX({ CIN: CinP, COUT: Cout, KS: 1, ...A }).code);
    P(convX({ CIN: Cout, COUT: Cout, KS: 3, residual: true, YC, RC: Cout, RUP: up ? 2 : 1, DIV: SQ2, ...A }).code);
  }
}

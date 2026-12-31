// handoff.js: aligned text, pitch and energy become the decoder's input (F0_conv and N_conv included).
// SPDX-License-Identifier: MIT
import { OFF } from './gen_kernels.js';
export const HO_INIT = { f0W: '/decoder/decoder/Mul_output_0', f0B: 'decoder.decoder.F0_conv.bias', nW: '/decoder/decoder/Mul_1_output_0', nB: 'decoder.decoder.N_conv.bias' };
const CODE = /* wgsl */ `
struct P { T: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(0) var<storage, read> ASR: array<vec4f>;
@group(0) @binding(1) var<storage, read> PR0: array<f32>;
@group(0) @binding(2) var<storage, read> PRN: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read_write> E0: array<f32>;
@group(0) @binding(5) var<storage, read_write> FN: array<f32>;
@group(0) @binding(6) var<uniform> prm: P;
fn sconv(t: u32, which: u32) -> f32 {
  var s = 0.0; let n = i32(2u * prm.T);
  for (var k = 0; k < 3; k++) {
    let i = i32(2u * t) + k - 1;
    if (i >= 0 && i < n) { var x = 0.0; if (which == 0u) { x = PR0[i]; } else { x = PRN[i]; }
      let p = x * W[which * 4u + u32(k)]; s = s + p; }
  }
  return s + W[which * 4u + 3u];
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wg.x; if (t >= prm.T) { return; }
  let v = ASR[t * 128u + li]; let o = (${OFF}u + t) * 544u + li * 4u;
  E0[o] = v.x; E0[o + 1u] = v.y; E0[o + 2u] = v.z; E0[o + 3u] = v.w;
  if (li == 0u) { let f = sconv(t, 0u); let nn = sconv(t, 1u);
    E0[(${OFF}u + t) * 544u + 512u] = f; E0[(${OFF}u + t) * 544u + 513u] = nn; FN[t * 4u] = f; FN[t * 4u + 1u] = nn; }
}`;
// ctx: { ini (incl. HO_INIT), mkP, P, bg }
export function makeHandoff(ctx) {
  const { ini, mkP, P, bg } = ctx, I = (k) => ini[HO_INIT[k]].data;
  for (const k of ['f0W', 'nW']) if (ini[HO_INIT[k]].data.length !== 3) throw new Error('handoff: F0_conv / N_conv weight shape');
  const Wv = new Float32Array(8); Wv.set(I('f0W'), 0); Wv[3] = I('f0B')[0]; Wv.set(I('nW'), 4); Wv[7] = I('nB')[0]; const bW = mkP(Wv);
  const p = P(CODE);
  const build = ({ frames, count, text, pitch, energy, e0, fn }) => [['handoff', p, bg(p, [text, pitch, energy, bW, e0, fn, count]), [frames]]];
  return { build };
}

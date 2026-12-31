// tinyfused — short-input GEMV for the embedders' four GEMMs (E712 / E713), MIT licence.
// Y = epi(X · W) for at most R = 8 rows (rows = min(dims.w, 8)): X f32 [rows][K], W f16 [K][N] (K-major). Thread =
// 4 output columns (one vec4<f16> weight load per k, coalesced across the workgroup) × one 64-k half of a 128-k chunk;
// the two halves are summed in workgroup memory; partials go to Pt in gemmReduce's layout (row stride dims.x · N per
// chunk), and the shipped gemmReduce (dispatch z = K / 128) applies bias / activation / residual. f32 FMAs.
// Used only when the packed call has ≤ 8 rows (submit() sets dims.w to the real packed rows then: skipping the tail
// rows is exact, E712a). Dispatch (ceil(N / 256), 1, K / 128). Requires K % 128 == 0, N % 4 == 0.
// SPDX-License-Identifier: MIT
export const GEMV_R = 8, GEMV_KC = 128;
export function gemvB1({ K, N, wf32 = false }) {   // wf32: W f32 (dtype 'fp32')
  const R = GEMV_R, KC = GEMV_KC;
  if (K % KC || N % 4) throw new Error(`gemvB1: K ${K} / N ${N}`);
  let decl = '', body = '', st = '', wr = '';
  for (let i = 0; i < R; i++) { decl += `  var a${i} = vec4f(0.0);\n`; st += `    red[${i}u * 64u + tx] = a${i};\n`; wr += `    if (${i}u < rows) { Pt[((wg.z * dims.x + ${i}u) * N) / 4u + c4] = a${i} + red[${i}u * 64u + tx]; }\n`; }
  for (let u = 0; u < 4; u++) {
    body += `      { let k = kk + ${u}u; let w = vec4f(W[k * (N / 4u) + cw]);\n`;
    for (let i = 0; i < R; i++) body += `        a${i} = fma(vec4f(X[${i}u * K + k]), w, a${i});\n`;
    body += '      }\n';
  }
  return /* wgsl */ `
enable f16;
const K: u32 = ${K}u; const N: u32 = ${N}u; const KC: u32 = ${KC}u;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<${wf32 ? 'vec4f' : 'vec4<f16>'}>;
@group(0) @binding(4) var<storage, read_write> Pt: array<vec4f>;
@group(0) @binding(9) var<uniform> dims: vec4u;
var<workgroup> red: array<vec4f, ${R * 64}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let tx = li % 64u; let tk = li / 64u;
  let c4 = wg.x * 64u + tx; let ok = c4 < N / 4u; let cw = select(0u, c4, ok);
  let rows = min(dims.w, ${R}u);
  let k0 = wg.z * KC + tk * (KC / 2u);
${decl}  for (var kk = k0; kk < k0 + KC / 2u; kk += 4u) {
${body}  }
  if (tk == 1u) {
${st}  }
  workgroupBarrier();
  if (tk == 0u && ok) {
${wr}  }
}`;
}

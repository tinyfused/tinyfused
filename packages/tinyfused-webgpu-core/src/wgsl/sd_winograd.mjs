// SPDX-License-Identifier: MIT
// Optional F(4,3) for the 22 full-resolution and half-resolution SD 1.5
// convolutions. Keep X and Y in NHWC. Cache U per immutable W and reuse V
// and M scratch only after the output transform has consumed both.
import { WINOGRAD_AT, WINOGRAD_BT, WINOGRAD_G, WINOGRAD_G_SCALE } from './vision_conv.mjs';
import { GEMM_TILES, tiledMatmulWGSL } from './matmul_core.mjs';

const TILE = GEMM_TILES.large;
const LANES = 64;
const OP = ['sdWinoWeights', 'sdWinoInput', 'sdWinoGemm', 'sdWinoOutput'];
const G = WINOGRAD_G.map((row, i) => row.map(x => x * WINOGRAD_G_SCALE[i]));

function supported(h, ci, co, flags) {
  if (flags === 48) return ci === co && co === (h === 64 ? 320 : 640);
  if (flags !== 16) return false;
  if (h === 64) return (co === 320 && [320,640,960].includes(ci)) || (co === 640 && ci === 640);
  return (co === 640 && [320,640,960,1280,1920].includes(ci)) || (co === 1280 && ci === 1280);
}

// Same 16 input words as sdConvPlan. V [36,T,Ci] times Uᵀ [36,Ci,Co]
// gives M [36,T,Co]. Every accepted T, Ci and Co fills complete tiles.
export function sdWinogradPlan(words) {
  if (words.length !== 16) return null;
  const [b,h,w,ci,ho,wo,co,kh,kw,sh,sw,ph,pw,dh,dw,flags] = words;
  if (!Number.isInteger(b) || b < 1 || b > 32 || (h !== 32 && h !== 64) ||
      w !== h || ho !== h || wo !== h || kh !== 3 || kw !== 3 ||
      sh !== 1 || sw !== 1 || ph !== 1 || pw !== 1 || dh !== 1 || dw !== 1 ||
      !supported(h,ci,co,flags)) return null;
  const t = b * h * h / 16;
  const step = (i, grid) => ({ op: OP[i], words: [h,ci,co,t,flags,0,0,0], grid });
  return {
    elements: { U:36*co*ci, V:36*t*ci, M:36*t*co },
    weights: step(0, [ci/LANES,co,1]),
    input: step(1, [ci/LANES,t,1]),
    gemm: step(2, [co/TILE.BN,t/TILE.BM,36]),
    output: step(3, [co/LANES,t,1]),
  };
}

const params = `
struct Params {
  H: u32, Ci: u32, Co: u32, T: u32,
  flags: u32, pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> P: Params;
`;

const square = (n, fn) => Array.from({length:n*n}, (_, k) =>
  fn(Math.floor(k/n), k%n, k)).join('\n');

// Emit F d Fᵀ using the balanced matrices from vision_conv. Keep constant
// indices so each lane transforms one channel with no workgroup scratch.
function separable(F, read, write) {
  const size = F[0].length;
  const dot = (coeff, reg) => coeff.flatMap((x,k) => x === 0 ? [] :
    [`${Number.isInteger(x) ? x.toFixed(1) : x} * ${reg(k)}`]).join(' + ');
  const load = square(size, (y,x,k) => `  let d${y}_${x} = ${read(y,x,k)};`);
  const mid = F.map((row,y) => Array.from({length:size}, (_,x) =>
    `  let h${y}_${x} = ${dot(row, r => `d${r}_${x}`)};`).join('\n')).join('\n');
  const store = square(F.length, (y,x,k) => {
    const name = `z${y}_${x}`;
    return `  let ${name} = ${dot(F[x], c => `h${y}_${c}`)};\n${write(name,y,x,k)}`;
  });
  return [load,mid,store].join('\n');
}

const entry = `
@compute @workgroup_size(${LANES}, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {`;
const coords = `
  let t = id.y;
  let side = P.H / 4u;
  let b = t / (side * side);
  let y0 = (t / side % side) * 4u;
  let x0 = (t % side) * 4u;`;

function weightsCode() {
  return `
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> U: array<f32>;
${entry}
  let c = id.x;
  let o = id.y;
${separable(G,
    (_,__,k) => `W[(o * 9u + ${k}u) * P.Ci + c]`,
    (v,_,__,k) => `  U[(${k}u * P.Co + o) * P.Ci + c] = ${v};`)}
}
`;
}

function inputCode() {
  return `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;

// Top and left -1 wrap as unsigned integers and are rejected here.
fn load_x(b: u32, y: u32, x: u32, c: u32) -> f32 {
  if (x >= P.H || y >= P.H) { return 0.0; }
  return X[((b * P.H + y) * P.H + x) * P.Ci + c];
}
${entry}
  let c = id.x;
${coords}
${separable(WINOGRAD_BT,
    (y,x) => `load_x(b, y0 + ${y}u - 1u, x0 + ${x}u - 1u, c)`,
    (v,_,__,k) => `  V[(${k}u * P.T + t) * P.Ci + c] = ${v};`)}
}
`;
}

function outputCode() {
  return `
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read> Res: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${entry}
  let o = id.x;
  let bias = Bias[o];
${coords}
${separable(WINOGRAD_AT,
    (_,__,k) => `M[(${k}u * P.T + t) * P.Co + o]`,
    (v,y,x) => `  {
    let idx = (((b * P.H + y0 + ${y}u) * P.H + x0 + ${x}u) * P.Co + o);
    var value = ${v} + bias;
    if ((P.flags & 32u) != 0u) { value += Res[idx]; }
    Y[idx] = value;
  }`)}
}
`;
}

function spec(i, code, size = [LANES,1], workgroupBytes = 0) {
  const op = OP[i];
  const name = `p90_sd_wino_${op.slice(6).toLowerCase()}_f32`;
  return { op, name, key:name, entryPoint:'main', threadsX:size[0], threadsY:size[1],
    workgroupBytes, code:params + code };
}

function gemmSpec() {
  const { shared, body, workgroupSize, BM, BN, workgroupBytes } = tiledMatmulWGSL({
    T:'f32', tile:TILE, K:'P.Ci',
    rowA: (row,k) => `read_v(${row}, ${k})`,
    b: { layout:'nk', row: (col,k) => `read_u(wg.z * P.Co + (${col}), ${k})` },
  });
  return spec(2, `
@group(0) @binding(1) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> U: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> M: array<vec4<f32>>;
${shared}
// The speculative prefetch of the next K block must stop at the row end.
fn read_v(row: u32, k: u32) -> vec4<f32> {
  if (k >= P.Ci) { return vec4<f32>(0.0); }
  return V[(row * P.Ci + k) / 4u];
}
fn read_u(col: u32, k: u32) -> vec4<f32> {
  if (k >= P.Ci) { return vec4<f32>(0.0); }
  return U[(col * P.Ci + k) / 4u];
}
fn st4(row: u32, col: u32, v: vec4<f32>) {
  M[(row * P.Co + col) / 4u] = v;
}
@compute @workgroup_size(${workgroupSize.join(', ')})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let row0 = wg.z * P.T + wg.y * ${BM}u;
  let col0 = wg.x * ${BN}u;
${body}}
`, workgroupSize, workgroupBytes);
}

export function sdWinogradSpecs() {
  return [spec(0,weightsCode()), spec(1,inputCode()), gemmSpec(), spec(3,outputCode())];
}

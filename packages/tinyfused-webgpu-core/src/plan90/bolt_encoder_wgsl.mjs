// SPDX-License-Identifier: MIT
// Fixed Chronos Bolt encoder. A batch of 32 series produces exactly 224
// rows. Every projection covers whole 32x64 tiles, with no tail loads.
// The caller must enforce that geometry and the packed layouts below.

export const HELPERS = `
fn p90_sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(clamp(-x, -80.0, 80.0)));
}
fn p90_silu(x: f32) -> f32 {
  return x * p90_sigmoid(x);
}
fn p90_erf(x: f32) -> f32 {
  let s = select(1.0, -1.0, x < 0.0);
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t) - 0.284496736) * t + 0.254829592) * t;
  return s * (1.0 - poly * exp(clamp(-ax * ax, -80.0, 0.0)));
}
fn p90_gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + p90_erf(x * 0.7071067811865475));
}
fn p90_gelu_tanh(x: f32) -> f32 {
  let u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + tanh(clamp(u, -15.0, 15.0)));
}
fn p90_quick_gelu(x: f32) -> f32 {
  return x * p90_sigmoid(1.702 * x);
}
fn p90_act(x: f32, act: u32) -> f32 {
  switch (act) {
    case 1u: { return max(x, 0.0); }
    case 2u: { return p90_silu(x); }
    case 3u: { return p90_gelu(x); }
    case 4u: { return clamp(x, 0.0, 6.0); }
    case 5u: { return x * clamp(x + 3.0, 0.0, 6.0) / 6.0; }
    case 6u: { return clamp(x + 3.0, 0.0, 6.0) / 6.0; }
    case 7u: { return p90_sigmoid(x); }
    case 8u: { return select(0.1 * x, x, x > 0.0); }
    case 9u: { return p90_gelu_tanh(x); }
    case 10u: { return p90_quick_gelu(x); }
    case 11u: { return tanh(clamp(x, -15.0, 15.0)); }
    case 12u: { return select(exp(min(x, 0.0)) - 1.0, x, x >= 0.0); } // ELU, alpha=1
    default: { return x; }
  }
}
`;

export const LINEAR_PARAMS = `struct Params {
  M: u32, K: u32, N: u32, outCols: u32,
  wCols: u32, hasBias: u32, act: u32, pad0: u32,
};`;

export function linearVecBindings(indexed, residual = false) {
  return `${indexed ? '' : HELPERS}
${LINEAR_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ${indexed ? 'indices: array<u32>' : 'B: array<vec4<f32>>'};
@group(0) @binding(4) var<storage, read_write> Y: array<vec4<f32>>;${residual ? '\n@group(0) @binding(5) var<storage, read> R: array<vec4<f32>>;' : ''}`;
}

export const linearVecStore = residual => `if (P.act == 0u) {
    Y[dst] = ${residual ? 'R[dst] + ' : ''}v;
  } else {
    Y[dst] = vec4<f32>(p90_act(v.x, P.act), p90_act(v.y, P.act),
                       p90_act(v.z, P.act), p90_act(v.w, P.act));
  }`;

export const ATTENTION_BINDINGS = `
struct Params {
  B: u32, Sq: u32, Sk: u32, H: u32,
  Hkv: u32, Dh: u32, causal: u32, hasBias: u32,
  biasBatchStride: u32, pad0: u32, pad1: u32, scale: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
`;

export const SD_BROADCAST = `
fn broadcastStat(lane: u32, value: f32) -> f32 {
  var first = 0.0;
  if (lane == 0u) {
    first = scores[0];
    scores[0] = value;
  }
  workgroupBarrier();
  let stat = scores[0];
  workgroupBarrier();
  if (lane == 0u) { scores[0] = first; }
  workgroupBarrier();
  return stat;
}`;

export const CONV1D_PARAMS = `struct Params {
  B: u32, Ci: u32, T: u32, Co: u32,
  To: u32, K: u32, stride: u32, pad: u32,
  dil: u32, groups: u32, hasBias: u32, act: u32,
};`;

export const TILED_CONV_BINDINGS = `${HELPERS}
${CONV1D_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`;

export const TILED_CONV_WRITE = `fn write_y(base: u32, t: u32, v: vec4<f32>) {
  if (t < P.To) { Y[base + t] = p90_act(v.x, P.act); }
  if (t + 1u < P.To) { Y[base + t + 1u] = p90_act(v.y, P.act); }
  if (t + 2u < P.To) { Y[base + t + 2u] = p90_act(v.z, P.act); }
  if (t + 3u < P.To) { Y[base + t + 3u] = p90_act(v.w, P.act); }
}`;

export function smemReduce256(arr = 'smem') {
  return `for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { ${arr}[tid] += ${arr}[tid + st]; }
    workgroupBarrier();
  }`;
}

export function p90BoltEncoderSpecs() {
  return {
    boltEncRms: spec('rms', rms, 1024),
    boltEncQkv: projection('qkv', 512, 1536),
    // Workgroup allocations are rounded to 16 bytes, including 49 scores.
    boltEncSeven: spec('seven', seven, 208),
    boltEncO: projection('o', 512, 512),
    boltEncWi: projection('wi', 512, 2048),
    boltEncWo: projection('wo', 2048, 512),
  };
}

function spec(role, code, workgroupBytes) {
  const name = `p90_bolt_enc_${role}_f32`;
  return { name, key: name, entryPoint: 'main', code, workgroupBytes };
}

// RMS and seven-query attention both produce [7,16,8,32] vec4. Each
// component is one row. The following projection consumes that panel
// directly, without a transpose or an intermediate dispatch.
const packedIndex = `
fn packedIndex(row:u32,d:u32)->u32 {
  let slab = row / 32u * 16u + d / 32u;
  return (slab * 256u + row % 32u / 4u * 32u + d % 32u) * 4u + row % 4u;
}
`;

// Preserve the 256-lane RMS reduction and apply the gain before packing.
const rms = `
struct Params {
  M: u32, D: u32, isRms: u32, hasWB: u32,
  eps: f32, pad0: f32, pad1: f32, pad2: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

${packedIndex}
var<workgroup> smem2: array<f32,256>;
@compute @workgroup_size(256,1,1)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) tid:u32) {
  let row=wg.x;
  let base=row*P.D;
  var s2: f32 = 0.0;
  for (var d = tid; d < P.D; d += 256u) {
    let v = X[base + d];
    s2 += v * v;
  }
  smem2[tid] = s2;
  workgroupBarrier();
  ${smemReduce256('smem2')}
  let inv = inverseSqrt(smem2[0] / f32(P.D) + P.eps);
  for (var d = tid; d < P.D; d += 256u) {
    var v = (X[base + d] - 0.0) * inv;
    if ((P.hasWB & 1u) != 0u) { v = v * W[d]; }
    if ((P.hasWB & 2u) != 0u) { v = v + B[d]; }
    Y[packedIndex(row,d)] = v;
  }
}
`;

// Q, K and V are read-only views of the same [224,1536] projection.
// One workgroup handles a full 7x7 score matrix for one series and head.
const seven = `${ATTENTION_BINDINGS}
${packedIndex}
// One head of one series. Each active lane performs one complete 64-term dot.
// One lane per query performs its own ascending max, exp and mass loops.
var<workgroup> scores:array<f32,49>;
@compute @workgroup_size(64,1,1)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let b=wg.y/8u;
  let h=wg.y%8u;
  let first=b*7u*1536u+h*64u;
  if (lane < 49u) {
    let qi=lane/7u;
    let ki=lane%7u;
    let qOff=first+qi*1536u;
    let kOff=first+ki*1536u+512u;
    var s=0.0;
    for (var d=0u;d<64u;d++) {
      s = fma(Q[qOff + d], K[kOff + d], s);
    }
    s = s * P.scale;
    if (P.hasBias != 0u) { s += Bias[h*49u+lane]; }
    scores[lane]=s;
  }
  workgroupBarrier();
  if (lane < 7u) {
    let start=lane*7u;
    var mVal = -3.402823e38;
    for (var k=0u;k<7u;k++) { mVal=max(mVal,scores[start+k]); }
    var sumP=0.0;
    for (var k=0u;k<7u;k++) {
      let v=exp(clamp(scores[start+k]-mVal,-80.0,0.0));
      scores[start+k]=v;
      sumP+=v;
    }
    let inv=1.0/max(sumP,1e-20);
    for (var k=0u;k<7u;k++) { scores[start+k] *= inv; }
  }
  workgroupBarrier();
  // Read each V once per lane for seven independent, ordered accumulators.
  var acc:array<f32,7>;
  for (var ki=0u;ki<7u;ki++) {
    let v=V[first + ki*1536u + 1024u + lane];
    for (var qi=0u;qi<7u;qi++) {
      acc[qi] = fma(scores[qi*7u+ki],v,acc[qi]);
    }
  }
  for (var qi=0u;qi<7u;qi++) {
    O[packedIndex(b*7u+qi,h*64u+lane)]=acc[qi];
  }
}
`;

// WI folds ReLU and packing into a single write of [7,64,8,32] vec4.
// Transposing the four accumulators puts four rows in each vector.
const reluStore = `
  let dst = (wg.y * 64u + col4 / 8u) * 256u + loc.y * 32u + (col4 % 8u) * 4u;
  Y[dst] = max(vec4<f32>(acc0.x,acc1.x,acc2.x,acc3.x),vec4<f32>(0.0));
  Y[dst+1u] = max(vec4<f32>(acc0.y,acc1.y,acc2.y,acc3.y),vec4<f32>(0.0));
  Y[dst+2u] = max(vec4<f32>(acc0.z,acc1.z,acc2.z,acc3.z),vec4<f32>(0.0));
  Y[dst+3u] = max(vec4<f32>(acc0.w,acc1.w,acc2.w,acc3.w),vec4<f32>(0.0));`;

function rowStore(n, residual) {
  const stride = n / 4;
  const rows = [0, 1, 2, 3].map(i => {
    const dst = `dst + ${i * stride}u`;
    const skip = residual ? `R[${dst}] + ` : '';
    return `Y[${dst}] = ${skip}acc${i};`;
  });
  return `
  let dst = (wg.y * 32u + loc.y * 4u) * ${stride}u + col4;
  ${rows.join('\n  ')}`;
}

// X is packed as [M/32,K/32,8,32] vec4. A lane loads two vectors
// separated by four groups of rows, then stages both at the same K.
function loadPanel(k) {
  return `
    {
      let src = (wg.y * ${k / 32}u + kb / 32u) * 256u + lane;
      let dst = (lane % 32u) * 8u + lane / 32u;
      tileX[dst] = X[src];
      tileX[dst + 4u] = X[src + 128u];
    }`;
}

// Reuse the original row-major weights for every batch. Each workgroup
// transposes its own 32x64 tile without changing the order of the FMAs.
function projection(role, k, n) {
  const residual = role === 'o' || role === 'wo';
  const store = role === 'wi' ? reluStore : rowStore(n, residual);
  const code = `${linearVecBindings(false, residual)}


var<workgroup> tileX: array<vec4<f32>, 256>;
var<workgroup> tileW: array<vec4<f32>, 512>;

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) loc: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let col4 = wg.x * 16u + loc.x;
  var bias = vec4<f32>(0.0);
  if (P.hasBias != 0u) { bias = B[col4]; }
  var acc0 = bias;
  var acc1 = bias;
  var acc2 = bias;
  var acc3 = bias;
  for (var kb = 0u; kb < ${k}u; kb += 32u) {
    ${loadPanel(k)}
    // Read four ascending output rows at a common K coordinate.
    // 16 groups of 8 lanes rebuild a 32 by 64 local vec4 slab.
    let r = lane / 8u;
    let q = lane % 8u;
    let stride = ${k / 4}u;
    let src = (wg.x * 64u + 4u*r) * stride + kb/4u + q;
    let a = W[src];
    let b = W[src + stride];
    let c = W[src + 2u*stride];
    let d = W[src + 3u*stride];
    let dst = q * 64u + r;
    tileW[dst]       = vec4<f32>(a.x,b.x,c.x,d.x);
    tileW[dst + 16u] = vec4<f32>(a.y,b.y,c.y,d.y);
    tileW[dst + 32u] = vec4<f32>(a.z,b.z,c.z,d.z);
    tileW[dst + 48u] = vec4<f32>(a.w,b.w,c.w,d.w);
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let x = tileX[k * 8u + loc.y];
      let w = tileW[k * 16u + loc.x];
      acc0 = fma(vec4<f32>(x.x), w, acc0);
      acc1 = fma(vec4<f32>(x.y), w, acc1);
      acc2 = fma(vec4<f32>(x.z), w, acc2);
      acc3 = fma(vec4<f32>(x.w), w, acc3);
    }
    workgroupBarrier();
  }
  ${store}
}
`;
  return { ...spec(role, code, 12288), tileM: 32, tileN: 64, tileK: 32 };
}

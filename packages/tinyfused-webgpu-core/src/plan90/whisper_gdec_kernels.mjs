// SPDX-License-Identifier: MIT
// Whisper Tiny, one active query, 6 x 64 lanes of attention. All tensors
// have FP32 storage except for the token and its absolute position.
import { ACTIVATIONS } from '../common.mjs';
import { tiledMatmulWGSL } from '../wgsl/matmul_core.mjs';

export const VOCAB = 51865, CHUNK = 16384, STEPS = 67;
const split = `
@group(0) @binding(0) var<storage,read> e0:array<vec4f>;
@group(0) @binding(1) var<storage,read> e1:array<vec4f>;
@group(0) @binding(2) var<storage,read> e2:array<vec4f>;
@group(0) @binding(3) var<storage,read> e3:array<vec4f>;
fn embedding(row:u32, col:u32) -> vec4f {
  let index = row % ${CHUNK}u * 96u + col;
  switch (row / ${CHUNK}u) {
    case 0u: { return e0[index]; }
    case 1u: { return e1[index]; }
    case 2u: { return e2[index]; }
    default: { return e3[index]; }
  }
}`;

const embed = `${split}
@group(0) @binding(4) var<storage,read> positions:array<vec4f>;
@group(0) @binding(5) var<storage,read> token:array<u32>;
@group(0) @binding(6) var<storage,read_write> x:array<vec4f>;
@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) i:u32) {
  x[i] = embedding(token[0],i) + positions[token[1]*96u+i];
}`;

// Fused cross K|V projection, one launch per layer per utterance. K bias
// is zero. Guard the tile tail and the final lookahead load of the core.
function crossKV() {
  const tile = tiledMatmulWGSL({
    T:'f32',tile:'large',K:'384u',rowA:(r,k)=>`loadX(${r},${k})`,
    b:{layout:'nk',row:(n,k)=>`loadW(${n},${k})`},
  });
  return `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> bias:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
fn loadX(row:u32,k:u32) -> vec4f {
  if (row >= 1500u || k >= 384u) { return vec4f(); }
  return x[row*96u+k/4u];
}
fn loadW(row:u32,k:u32) -> vec4f {
  if (k >= 384u) { return vec4f(); }
  return w[row*96u+k/4u];
}
fn st4(row:u32,col:u32,v:vec4f) {
  if (row < 1500u) { y[row*192u+col/4u] = v + bias[col/4u]; }
}
${tile.shared}
@compute @workgroup_size(${tile.workgroupSize.join(',')})
fn main(@builtin(workgroup_id) wg:vec3u, @builtin(local_invocation_id) loc:vec3u,
        @builtin(local_invocation_index) lid:u32) {
  let row0 = wg.y * ${tile.BM}u;
  let col0 = wg.x * ${tile.BN}u;
${tile.body}}`;
}

// Repeated LayerNorm in the QKV, Q and FFN1 workgroups avoids allocating
// and launching three separate normalizations per layer and token.
const norm = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> gain:array<vec4f>;
@group(0) @binding(2) var<storage,read> shift:array<vec4f>;
var<workgroup> sums:array<f32,96>;
fn reduce96(i:u32) {
  workgroupBarrier();
  if (i < 32u) { sums[i] += sums[i+32u] + sums[i+64u]; }
  workgroupBarrier();
  for (var s=16u; s>0u; s/=2u) {
    if (i < s) { sums[i] += sums[i+s]; }
    workgroupBarrier();
  }
}
fn layerNorm(i:u32) -> vec4f {
  var v = vec4f();
  if (i < 96u) {
    v = x[i];
    sums[i] = (v.x+v.y) + (v.z+v.w);
  }
  reduce96(i);
  let d = v - vec4f(sums[0]/384.0);
  workgroupBarrier();
  if (i < 96u) { sums[i] = dot(d,d); }
  reduce96(i);
  if (i >= 96u) { return vec4f(); }
  return d * inverseSqrt(sums[0]/384.0 + 1e-5) * gain[i] + shift[i];
}`;

const finalNorm = `${norm}
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
@compute @workgroup_size(96)
fn main(@builtin(local_invocation_index) i:u32) { y[i] = layerNorm(i); }`;

// 16 output rows, 16 lanes per dot. Retain the HF [N,K] order throughout.
// Each residual output row is owned by a single writer.
function projection(k,kind) {
  const head = kind === 'head', pre = kind === 'pre' || kind === 'gelu';
  const base = pre ? 3 : 1;
  const args = head ? `${split}
@group(0) @binding(4) var<storage,read> x:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> y:array<f32>;` : `
${pre ? norm+'\nvar<workgroup> normalized:array<vec4f,96>;' : '@group(0) @binding(0) var<storage,read> x:array<vec4f>;'}
@group(0) @binding(${base}) var<storage,read> w:array<vec4f>;
@group(0) @binding(${base+1}) var<storage,read> bias:array<f32>;
@group(0) @binding(${base+2}) var<storage,read_write> y:array<f32>;`;
  const write = head ? 'y[row] = partial[i];' :
    'let v = partial[i] + bias[row];\n    y[row] = ' +
    (kind === 'gelu' ? 'tf_gelu(v)' : pre ? 'v' : 'y[row] + v')+';';
  return `${args}
${kind === 'gelu' ? ACTIVATIONS : ''}
var<workgroup> partial:array<f32,256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg:vec3u, @builtin(local_invocation_index) i:u32) {
  ${pre ? 'let ln = layerNorm(i); if (i<96u) { normalized[i] = ln; } workgroupBarrier();' : ''}
  let row = wg.x*16u + i/16u;
  let lane = i%16u;
  ${head ? `let valid = row < ${VOCAB}u;` : 'let valid = true;'}
  var acc = 0.0;
  if (valid) {
    for (var j=lane; j<${k/4}u; j+=16u) {
      acc += dot(${pre ? 'normalized' : 'x'}[j],${head ? 'embedding(row,j)' : `w[row*${k/4}u+j]`});
    }
  }
  partial[i] = acc;
  workgroupBarrier();
  for (var s=8u; s>0u; s/=2u) {
    if (lane<s) { partial[i] += partial[i+s]; }
    workgroupBarrier();
  }
  if (lane == 0u && valid) { ${write} }
}`;
}

// One group per head and key range. Cache rows are [K(384),V(384)].
// Each self group owns a disjoint head and appends exactly one position.
// In cross attention 16 groups cover 1500 keys, with a final 60-key tail.
function attention(self) {
  return `
@group(0) @binding(0) var<storage,read> q:array<vec4f>;
@group(0) @binding(1) var<storage,${self?'read_write':'read'}> kv:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> outp:array<vec4f>;
${self ? '@group(0) @binding(3) var<storage,read> token:array<u32>;' : ''}
var<workgroup> scores:array<f32,128>;
var<workgroup> sum:array<f32,128>;
var<workgroup> values:array<vec4f,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg:vec3u, @builtin(local_invocation_index) i:u32) {
  let base = wg.x*16u;
  ${self ? `let start = 0u;
  let count = token[1]+1u;
  if (i<16u) {
    let dst = token[1]*192u + base + i;
    kv[dst] = q[96u+base+i];
    kv[dst+96u] = q[192u+base+i];
  }
  storageBarrier();` : `let start = wg.y * 96u;
  let count = min(96u,1500u-start);`}
  var score = -3.4e38;
  if (i < count) {
    var acc = 0.0;
    for (var c=0u;c<16u;c++) {
      acc += dot(q[base+c],kv[(start+i)*192u+base+c]);
    }
    score = acc * 0.125;
  }
  scores[i] = score;
  workgroupBarrier();
  for (var s=64u; s>0u; s/=2u) {
    if (i<s) { scores[i] = max(scores[i],scores[i+s]); }
    workgroupBarrier();
  }
  let top = scores[0];
  workgroupBarrier();
  scores[i] = exp(score-top);
  workgroupBarrier();
  let col = i%16u;
  var z = 0.0;
  var value = vec4f();
  for (var j=i/16u; j<count; j+=8u) {
    z += scores[j];
    value += scores[j] * kv[(start+j)*192u+96u+base+col];
  }
  sum[i] = z;
  values[i] = value;
  workgroupBarrier();
  for (var s=64u; s>=16u; s/=2u) {
    if (i<s) {
      sum[i] += sum[i+s];
      values[i] += values[i+s];
    }
    workgroupBarrier();
  }
  if (i<16u) {
    ${self ? 'outp[base+i] = values[i]/sum[i];' : `let dst = (wg.x*16u+wg.y)*17u;
    outp[dst+i] = values[i];
    if (i==0u) { outp[dst+16u] = vec4f(top,sum[0],0.0,0.0); }`}
  }
}`;
}

// Reweight unnormalized partials using one common softmax maximum.
const combine = `
@group(0) @binding(0) var<storage,read> parts:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> y:array<vec4f>;
@compute @workgroup_size(16)
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) i:u32) {
  let base = wg.x*16u;
  var hi = -3.4e38;
  for (var j=0u;j<16u;j++) { hi = max(hi,parts[(base+j)*17u+16u].x); }
  var acc = vec4f();
  var z = 0.0;
  for (var j=0u;j<16u;j++) {
    let offset = (base+j)*17u;
    let stats = parts[offset+16u];
    let alpha = exp(stats.x-hi);
    z += stats.y * alpha;
    acc += parts[offset+i] * alpha;
  }
  y[base+i] = acc/z;
}`;

export const kernels = {
  embed, kv:crossKV(), pre:projection(384,'pre'), out:projection(384,'residual'),
  self:attention(true), cross:attention(false), combine, ff1:projection(384,'gelu'),
  ff2:projection(1536,'residual'), norm:finalNorm, logits:projection(384,'head'),
};

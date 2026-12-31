// SPDX-License-Identifier: MIT
// FP32 workgroup version of the Cohere decoder.
import { point } from './gpu_matrix.js';

export const width = 1024, vocab = 16384, positions = 64, frames = 126;
export const plane = 4 * positions * 128, audioPlane = 8 * frames * 128;
export const cache = 8 * plane, cm = cache + 8 * audioPlane;
export const token = cm + frames, position = token + 1;
const epsilon = '2.44140625e-10';

export const embed = point(['state', 'table'], 256, `
  let word=u32(state[${position >> 2}u].z);
  y[i]=table[word*256u+i];`, true);

export const swiglu = point(['x'], 768, 'y[i]=x[i]/(vec4f(1.0)+exp(-x[i]))*x[768u+i];', true);

export function reduce(size) {
  return `
var<workgroup> partial:array<f32,${size}>;
fn reduce(lane:u32,value:f32,peak:bool)->f32{
  partial[lane]=value;
  workgroupBarrier();
  for(var s=${size / 2}u;s>0u;s>>=1u){
    if(lane<s){
      let a=partial[lane];
      let b=partial[lane+s];
      partial[lane]=select(a+b,max(a,b),peak);
    }
    workgroupBarrier();
  }
  let total=partial[0];
  workgroupBarrier();
  return total;
}`;
}

export const rms = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
${reduce(64)}
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane:u32){
  var sq=0.0;
  for(var i=lane;i<256u;i+=64u){sq+=dot(x[i],x[i]);}
  let scale=inverseSqrt(reduce(lane,sq,false)/1024.+${epsilon});
  for(var i=lane;i<256u;i+=64u){y[i]=x[i]*scale*w[i];}
}`;

// Normalize each 128-channel head independently. For self attention, the
// eight queries precede four keys. Rotate after applying each half's gain.
export function heads(self) {
  return `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
${self ? `
@group(0) @binding(2) var<storage,read> cosine:array<vec4f>;
@group(0) @binding(3) var<storage,read> sine:array<vec4f>;
@group(0) @binding(4) var<storage,read> state:array<f32>;` : ''}
@group(0) @binding(${self ? 5 : 2}) var<storage,read_write> y:array<vec4f>;
${reduce(32)}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=g.x*32u+lane;
  let scale=inverseSqrt(reduce(lane,dot(x[i],x[i]),false)/128.+${epsilon});
  ${self ? `
  let j=select(0u,32u,g.x>=8u)+lane;
  let angle=u32(state[${position}u])*32u+lane;
  let a=x[i]*scale*w[j];
  let b=x[i^16u]*scale*w[j^16u];
  y[i]=a*cosine[angle]+select(-b,b,lane>=16u)*sine[angle];`
    : 'y[i]=x[i]*scale*w[lane];'}
}`;
}

// Write every plane into the current readback, after the logits. Preserve
// all positions except the single slot replaced by the current K and V.
export const replace = point(['state', 'rotated', 'qkv', 'offset'], plane / 4, `
  let k=u32(offset[0].x)+i;
  let v=k+${plane / 4}u;
  let d=i/2048u*32u+i%32u;
  let current=i/32u%64u==u32(state[${position >> 2}u].w);
  y[${vocab / 4}u+k]=select(state[k],rotated[256u+d],current);
  y[${vocab / 4}u+v]=select(state[v],qkv[384u+d],current);`, true);

// Pairs of query heads share self K/V. Each cross head has its own K/V.
// The two padding lanes in the 128-lane cross reduction contribute zero.
export function attention(self) {
  const size = self ? positions : frames, lanes = self ? 64 : 128;
  const base = self ? `${vocab / 4}u+u32(offset[0].x)+g.x/2u*2048u` : 'u32(offset[0].y)+g.x*4032u';
  const bias = self ? `select(0.,-10000.,lane>u32(state[${position}u]))`
    : `kv[${cm / 4}u+lane/4u][lane%4u]`;
  return `
@group(0) @binding(0) var<storage,read> q:array<vec4f>;
@group(0) @binding(1) var<storage,read> kv:array<vec4f>;
@group(0) @binding(2) var<storage,read> offset:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
${self ? '@group(0) @binding(4) var<storage,read> state:array<f32>;' : ''}
${reduce(lanes)}
var<workgroup> scores:array<f32,${lanes}>;
@compute @workgroup_size(${lanes})
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let base=${base};
  var logit=-3.4028234e38;
  if(lane<${size}u){
    var score=0.;
    for(var d=0u;d<32u;d++){score+=dot(q[g.x*32u+d],kv[base+lane*32u+d]);}
    logit=score*0.08838834764831845+${bias};
  }
  let peak=reduce(lane,logit,true);
  let p=select(0.,exp(logit-peak),lane<${size}u);
  scores[lane]=p;
  let denom=reduce(lane,p,false);
  if(lane<32u){
    var acc=vec4f();
    let v=base+${(self ? plane : audioPlane) / 4}u+lane;
    for(var t=0u;t<${size}u;t++){acc+=scores[t]*kv[v+t*32u];}
    y[g.x*32u+lane]=acc/denom;
  }
}`;
}

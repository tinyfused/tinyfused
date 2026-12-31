// SPDX-License-Identifier: MIT
// One-token Granite Docling graph. All offsets are in floats unless noted.
import { point } from './gpu_matrix.js';

export const vocab = 100352;
export const positions = 352;
export const plane = 3 * positions * 64;
export const cache = 60 * plane;
export const cos = cache, sin = cos + 64, mask = sin + 64, slot = mask + positions;
export const token = slot + positions;
const half = vocab / 2;

export const embed = point(['state', 'left', 'right'], 144, `
  let word=u32(state[${token / 4}u].x);
  let row=(word%${half}u)*144u+i;
  if(word<${half}u){y[i]=left[row];}else{y[i]=right[row];}`, true);

export const swiglu = point(['x'], 384,
  'y[i]=x[i]/(vec4f(1.0)+exp(-x[i]))*x[i+384u];', true);

// Independent 32-lane reductions for the four rows in a workgroup.
const sum = `
var<workgroup> partial:array<f32,128>;
fn sumRow(lane:u32,i:u32,value:f32)->f32{
  partial[i]=value;
  workgroupBarrier();
  for(var s=16u;s>0u;s>>=1u){
    if(lane<s){partial[i]+=partial[i+s];}
    workgroupBarrier();
  }
  return partial[i-lane];
}`;

export const rms = `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
${sum}
@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) lane:u32){
  var a=0.0;
  for(var i=lane;i<144u;i+=32u){a+=dot(x[i],x[i]);}
  let scale=inverseSqrt(sumRow(lane,lane,a)/576.0+1e-5);
  for(var i=lane;i<144u;i+=32u){y[i]=x[i]*scale*w[i];}
}`;

// The two halves of the tied vocabulary table fit the default 128 MiB
// binding limit. All four rows of a workgroup use the same half.
export function matrix(depth, residual = false, logits = false) {
  const width = depth / 4;
  return `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
${residual ? '@group(0) @binding(3) var<storage,read> skip:array<f32>;' : ''}
${logits ? '@group(0) @binding(3) var<storage,read> upper:array<vec4f>;' : ''}
${sum}
@compute @workgroup_size(32,4)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) id:vec3u){
  let row=g.x*4u+id.y;
  let base=${logits ? '(row%' + half + 'u)' : 'row'}*${width}u;
  var a=0.0;
  for(var i=id.x;i<${width}u;i+=32u){
    ${logits ? `if(row>=${half}u){a+=dot(x[i],upper[base+i]);}else` : ''}
    {a+=dot(x[i],w[base+i]);}
  }
  let v=sumRow(id.x,id.y*32u+id.x,a);
  if(id.x==0u){y[${logits ? cache + 'u+' : ''}row]=v${residual ? '+skip[row]' : ''};}
}`;
}

// All planes are reconstructed from the supplied cache for every call.
// The sine input already includes the sign of the first half rotation.
export const rotate = `
@group(0) @binding(0) var<storage,read> state:array<vec4f>;
@group(0) @binding(1) var<storage,read> x:array<vec4f>;
@group(0) @binding(2) var<storage,read> offset:array<f32>;
@group(0) @binding(3) var<storage,read_write> present:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> q:array<vec4f>;
fn rope(i:u32)->vec4f{
  let d=i%16u;
  return x[i]*state[${cos / 4}u+d]+x[i^8u]*state[${sin / 4}u+d];
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i<144u){q[i]=rope(i);}
  let t=(i/16u)%${positions}u;
  let j=(i/${positions * 16}u)*16u+i%16u;
  let scale=state[${slot / 4}u+t/4u][t%4u];
  let k=u32(offset[0])+i;
  let v=k+${plane / 4}u;
  present[k]=state[k]+scale*rope(144u+j);
  present[v]=state[v]+scale*x[192u+j];
}`;

// One workgroup handles a query head. Three consecutive heads share one
// key/value head. Keep all masked probabilities local to the workgroup.
export const attend = `
@group(0) @binding(0) var<storage,read> state:array<f32>;
@group(0) @binding(1) var<storage,read> q:array<vec4f>;
@group(0) @binding(2) var<storage,read> offset:array<f32>;
@group(0) @binding(3) var<storage,read> kv:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
var<workgroup> scores:array<f32,${positions}>;
var<workgroup> peaks:array<f32,64>;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let base=u32(offset[0])+g.x/3u*${positions * 16}u;
  var top=-3.4028234e38;
  for(var t=lane;t<${positions}u;t+=64u){
    var a=0.0;
    for(var k=0u;k<16u;k++){a+=dot(q[g.x*16u+k],kv[base+t*16u+k]);}
    let score=a*0.125+state[${mask}u+t];
    top=max(top,score);
    scores[t]=score;
  }
  peaks[lane]=top;
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){
    if(lane<s){peaks[lane]=max(peaks[lane],peaks[lane+s]);}
    workgroupBarrier();
  }
  var denom=0.0;
  for(var t=lane;t<${positions}u;t+=64u){
    let p=exp(scores[t]-peaks[0]);
    scores[t]=p;
    denom+=p;
  }
  sums[lane]=denom;
  workgroupBarrier();
  for(var s=32u;s>0u;s>>=1u){
    if(lane<s){sums[lane]+=sums[lane+s];}
    workgroupBarrier();
  }
  var result=0.0;
  let value=base+${plane / 4}u+lane/4u;
  for(var t=0u;t<${positions}u;t++){
    result+=scores[t]*kv[value+t*16u][lane%4u];
  }
  y[g.x*64u+lane]=result/sums[0];
}`;

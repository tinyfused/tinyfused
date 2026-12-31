// SPDX-License-Identifier: MIT
// FP32 one-token Canary operations.
import { point } from './gpu_matrix.js';

export const width = 1024, vocab = 16384, plane = width * 64;
export const cache = 16 * plane;
export const pos = cache * 3, mask = pos + width, slot = mask + 64, token = slot + 64;

export const embed = point(['state', 'table'], 256, `
  let word=u32(state[${token / 4}u].x);
  y[i]=table[word*256u+i]+state[${pos / 4}u+i];`, true);

// Four independent groups of 32 lanes reduce four matrix rows. Only the
// expansion projection has an activation. The tied logits follow present.
export function matrix(mode) {
  const skip = mode === 'residual';
  return `
@group(0) @binding(0) var<storage,read> x:array<vec4f>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
${skip ? '@group(0) @binding(4) var<storage,read> skip:array<f32>;' : ''}
var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(32,4)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) id:vec3u){
  let row=g.x*4u+id.y;
  var acc=0.0;
  for(var d=id.x;d<256u;d+=32u){acc+=dot(x[d],w[row*256u+d]);}
  let i=id.y*32u+id.x;
  partial[i]=acc;
  workgroupBarrier();
  for(var s=16u;s>0u;s>>=1u){
    if(id.x<s){partial[i]+=partial[i+s];}
    workgroupBarrier();
  }
  if(id.x==0u){
    let v=partial[i]+b[row]${skip ? '+skip[row]' : ''};
    y[${mode === 'logits' ? cache + 'u+' : ''}row]=${mode === 'relu' ? 'max(v,0.0)' : 'v'};
  }
}`;
}

// Reconstruct both complete planes from the caller's cache and slot.
// One work item per four channels, in [head, position, channel] order.
export const update = point(['state', 'qkv', 'offset'], plane / 4, `
  let t=i/32u%64u;
  let d=i/2048u*32u+i%32u;
  let k=u32(offset[0].x)+i;
  let v=k+${plane / 4}u;
  let scale=state[${slot / 4}u+t/4u][t%4u];
  y[k]=state[k]+scale*qkv[256u+d];
  y[v]=state[v]+scale*qkv[512u+d];`, true);

// One workgroup handles a head, with one lane per key. Self attention
// reads the updated planes and additive mask. Cross attention reads the
// supplied encoder planes, which have twice as many positions.
export function attention(self) {
  const n = self ? 64 : 128;
  return `
@group(0) @binding(0) var<storage,read> q:array<vec4f>;
@group(0) @binding(1) var<storage,read> kv:array<vec4f>;
@group(0) @binding(2) var<storage,read> offset:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
${self ? '@group(0) @binding(4) var<storage,read> state:array<f32>;' : ''}
var<workgroup> scores:array<f32,${n}>;
var<workgroup> partial:array<f32,${n}>;
fn reduce(lane:u32,value:f32,peak:bool)->f32{
  partial[lane]=value;
  workgroupBarrier();
  for(var s=${n / 2}u;s>0u;s>>=1u){
    if(lane<s){
      let a=partial[lane];
      let b=partial[lane+s];
      partial[lane]=select(a+b,max(a,b),peak);
    }
    workgroupBarrier();
  }
  let result=partial[0];
  workgroupBarrier();
  return result;
}
@compute @workgroup_size(${n})
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let base=u32(offset[0].${self ? 'x' : 'y'})+g.x*${n * 32}u;
  var score=0.0;
  for(var d=0u;d<32u;d++){score+=dot(q[g.x*32u+d],kv[base+lane*32u+d]);}
  let logit=score*0.08838834764831845${self ? '+state[' + mask + 'u+lane]' : ''};
  let p=exp(logit-reduce(lane,logit,true));
  scores[lane]=p;
  let denom=reduce(lane,p,false);
  if(lane<32u){
    var acc=vec4f();
    let v=base+${n * 256}u+lane;
    for(var t=0u;t<${n}u;t++){acc+=scores[t]*kv[v+t*32u];}
    y[g.x*32u+lane]=acc/denom;
  }
}`;
}

// The second projection skips only exact ReLU zeros. Split the 4096
// input channels into 64 independent partial sums for each output.
export const sparse = `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> tmp:array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  var acc=vec4f();
  let start=id.y*64u;
  for(var j=start;j<start+64u;j++){
    let t=x[j];
    if(t!=0.0){acc+=t*w[j*256u+id.x];}
  }
  tmp[id.y*256u+id.x]=acc;
}`;

export const combine = point(['tmp', 'bias', 'skip'], 256, `
  var acc=vec4f();
  for(var j=0u;j<64u;j++){acc+=tmp[j*256u+i];}
  y[i]=acc+bias[i]+skip[i];`, true);

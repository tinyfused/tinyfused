// SPDX-License-Identifier: MIT
// Standard WebGPU version of the Nemotron decoder. Most
// tokens of a page are blank, so sums over all of them have thousands of
// nearly equal terms. Every such sum below runs in short parts, because one
// long FP32 sum would drift.
import { reduce } from './co_step_shaders.js';
import { gelu } from './gpu_matrix.js';

export const width = 1024, heads = 16, depth = width / heads;
const channels = depth / 4, scale = 1 / Math.sqrt(depth);
// Tokens of the page per partial sum of the cross attention.
const span = 64;
export const spans = (page) => Math.ceil(page / span);
// The self attention keeps one probability per earlier token in the workgroup.
export const longest = 2055;

const storage = (types) => Object.entries(types).map(([name, type], i) =>
  `@group(0) @binding(${i}) var<storage,${name === 'y' ? 'read_write' : 'read'}> ${name}:array<${type}>;`).join('\n');

// One row of features times weights [outputs, inputs]. A workgroup computes
// four outputs with 32 lanes each. `offset` places them in a longer result.
export function rows(inputs, { skip = false, act = false, offset = 0 } = {}) {
  const vectors = inputs / 4;
  const sum = `sum+b[row]${skip ? '+skip[row]' : ''}`;
  return `
${storage({ x: 'vec4f', w: 'vec4f', b: 'f32', ...(skip && { skip: 'f32' }), y: 'f32' })}
${act ? gelu : ''}
var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(32,4)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) id:vec3u){
  let row=g.x*4u+id.y;
  let lane=id.y*32u+id.x;
  var part=0.;
  for(var i=id.x;i<${vectors}u;i+=32u){part+=dot(x[i],w[row*${vectors}u+i]);}
  partial[lane]=part;
  workgroupBarrier();
  for(var s=16u;s>0u;s>>=1u){
    if(id.x<s){partial[lane]+=partial[lane+s];}
    workgroupBarrier();
  }
  if(id.x==0u){
    let sum=partial[lane];
    y[${offset}u+row]=${act ? `gelu(${sum})` : sum};
  }
}`;
}

// One head per workgroup. `past` holds the keys and values of all layers for
// each earlier token, and `fresh` holds those of the current token.
export function selfAttention(layer, layers) {
  const row = 2 * layers * width / 4;
  return `
${storage({ q: 'vec4f', past: 'vec4f', fresh: 'vec4f', mask: 'f32', y: 'vec4f' })}
${reduce(64)}
var<workgroup> weight:array<f32,${longest + 1}>;
var<workgroup> parts:array<vec4f,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let now=arrayLength(&mask)-1u;
  let head=g.x*${channels}u;
  let key=${2 * layer * width / 4}u+head;
  let value=key+${width / 4}u;
  var top=-3.4028234e38;
  for(var t=lane;t<=now;t+=64u){
    var a=0.;
    for(var d=0u;d<${channels}u;d++){
      if(t<now){a+=dot(q[head+d],past[t*${row}u+key+d]);}
      else{a+=dot(q[head+d],fresh[key+d]);}
    }
    weight[t]=a*${scale}+mask[t];
    top=max(top,weight[t]);
  }
  let peak=reduce(lane,top,true);
  var part=0.;
  for(var t=lane;t<=now;t+=64u){
    weight[t]=exp(weight[t]-peak);
    part+=weight[t];
  }
  let total=reduce(lane,part,false);
  let d=lane%${channels}u;
  var sum=vec4f();
  for(var t=lane/${channels}u;t<now;t+=${64 / channels}u){sum+=weight[t]*past[t*${row}u+value+d];}
  parts[lane]=sum;
  workgroupBarrier();
  if(lane<${channels}u){
    var all=weight[now]*fresh[value+d];
    for(var i=lane;i<64u;i+=${channels}u){all+=parts[i];}
    y[head+d]=all/total;
  }
}`;
}

// Cross attention over the page takes four passes, because its scores do not
// fit in a workgroup. First the score of every head and token. The keys are
// transposed for ORT's matrix product, so one key has a stride of the page.
export const scores = (page) => `
${storage({ q: 'vec4f', k: 'f32', y: 'f32' })}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i>=${heads * page}u){return;}
  let head=i/${page}u;
  let first=head*${depth * page}u+i%${page}u;
  var a=0.;
  for(var d=0u;d<${channels}u;d++){
    let at=first+d*${4 * page}u;
    a+=dot(q[head*${channels}u+d],vec4f(k[at],k[at+${page}u],k[at+${2 * page}u],k[at+${3 * page}u]));
  }
  y[i]=a*${scale};
}`;

// Then the exponentials of one head, with the 16 sums after all of them.
export const exponentials = (page) => `
${storage({ x: 'f32', y: 'f32' })}
${reduce(64)}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let head=g.x*${page}u;
  var top=-3.4028234e38;
  for(var t=lane;t<${page}u;t+=64u){top=max(top,x[head+t]);}
  let peak=reduce(lane,top,true);
  var part=0.;
  for(var t=lane;t<${page}u;t+=64u){
    let p=exp(x[head+t]-peak);
    y[head+t]=p;
    part+=p;
  }
  let total=reduce(lane,part,false);
  if(lane==0u){y[${heads * page}u+g.x]=total;}
}`;

// Then the weighted values of 64 tokens of one head.
export const partial = (page) => `
${storage({ p: 'f32', v: 'vec4f', y: 'vec4f' })}
@compute @workgroup_size(${channels})
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) d:u32){
  let head=g.y*${page}u;
  var sum=vec4f();
  for(var t=g.x*${span}u;t<min((g.x+1u)*${span}u,${page}u);t++){
    sum+=p[head+t]*v[(head+t)*${channels}u+d];
  }
  y[(g.y*${spans(page)}u+g.x)*${channels}u+d]=sum;
}`;

export const joined = (page) => `
${storage({ x: 'vec4f', p: 'f32', y: 'vec4f' })}
@compute @workgroup_size(${channels})
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) d:u32){
  var sum=vec4f();
  for(var i=0u;i<${spans(page)}u;i++){sum+=x[(g.x*${spans(page)}u+i)*${channels}u+d];}
  y[g.x*${channels}u+d]=sum/p[${heads * page}u+g.x];
}`;

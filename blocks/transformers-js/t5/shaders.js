// SPDX-License-Identifier: MIT
import { gemmKernel } from '../webgpu_core/wgsl/gemm.mjs';
import { gemvKernel } from '../webgpu_core/wgsl/gemv.mjs';

import { shader, attentionShader } from '../seq2seq/shaders.js';
const point =
  '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>){let i=id.x;';
const add = shader(['x', 'y', 'out'], point + 'out[i]=x[i]+y[i];}');
const relu = shader(['x', 'out'], point + 'out[i]=max(x[i],0.0);}');
const scale = shader(['x', 'out'], point + 'out[i]=x[i]*0.04419417382415922;}');
const norm = shader(
  ['x', 'w', 'out'],
  `
var<workgroup> sums: array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) g:vec3<u32>){
 let start=g.x*512u;
 var sum=0.0;
 for(var j=l;j<512u;j+=64u){
  let a=x[start+j];
  sum+=a*a;
 }
 sums[l]=sum;
 workgroupBarrier();
 for(var k=32u;k>0u;k>>=1u){
  if(l<k){sums[l]+=sums[l+k];}
  workgroupBarrier();
 }
 let factor=inverseSqrt(sums[0]/512.0+1e-6);
 for(var j=l;j<512u;j+=64u){out[start+j]=x[start+j]*factor*w[j];}
}`,
);

export const kernels = {
  norm,
  attention: attentionShader(8),
  add,
  relu,
  scale,
  matrix: gemmKernel({ aligned: true }),
  head: gemvKernel(),
};

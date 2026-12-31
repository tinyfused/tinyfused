// SPDX-License-Identifier: MIT
import { createGpu } from '../seq2seq/gpu.js';
import { shader, attentionShader } from '../seq2seq/shaders.js';
import { gemmKernel, gemmParams } from '../webgpu_core/wgsl/gemm.mjs';
import { layerNormKernel, normParams } from '../webgpu_core/wgsl/norms_rope.mjs';
import { windowLayout } from './windows.js';

// One group handles a query and a 24-channel head. The layout maps both
// the read and write offsets, so shifted windows need no separate roll.
const windows = shader(
  ['q', 'k', 'v', 'bias', 'indices', 'regions', 'out'],
  `
var<workgroup> scores:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) g:vec3<u32>){
 let width=arrayLength(&q)/arrayLength(&indices);
 let start=(g.y/64u)*64u;
 let query=u32(indices[g.y])*width+24u*g.x;
 let key=u32(indices[start+lane])*width+24u*g.x;
 var dot=0.0;
 for(var j=0u;j<24u;j++){ dot+=q[query+j]*k[key+j]; }
 let mask=select(-100.0,0.0,u32(regions[g.y])==u32(regions[start+lane]));
 scores[lane]=dot*inverseSqrt(24.0)+bias[g.x*4096u+(g.y%64u)*64u+lane]+mask;
 workgroupBarrier();
 if(lane<24u){
  var peak=scores[0];
  for(var j=1u;j<64u;j++){peak=max(peak,scores[j]);}
  var sum=0.0;
  var z=0.0;
  for(var j=0u;j<64u;j++){
   let prob=exp(scores[j]-peak);
   sum+=prob;
   z+=prob*v[u32(indices[start+j])*width+24u*g.x+lane];
  }
  out[query+lane]=z/sum;
 }
}`,
);
const merge = shader(
  ['x', 'out'],
  `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>){
 let size=groups.y*2u;
 let d=arrayLength(&x)/(size*size);
 let lane=g.x/d;
 let row=g.y*2u+lane%2u;
 let col=g.z*2u+lane/2u;
 out[(g.y*groups.z+g.z)*4u*d+g.x]=x[(row*size+col)*d+g.x%d];
}`,
);
const mean = shader(
  ['x', 'out'],
  `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3<u32>){
 var sum=0.0;
 for(var i=0u;i<64u;i++){sum+=x[i*768u+g.x];}
 out[g.x]=sum/64.0;
}`,
);
const matrix = (epilogue) => gemmKernel({ aligned: true, epilogue });
const kernels = {
  windows,
  merge,
  mean,
  norm: layerNormKernel(),
  attention: attentionShader(12, 0.125),
  tanh: shader(
    ['x', 'out'],
    `@compute @workgroup_size(64)
 fn main(@builtin(global_invocation_id) g:vec3<u32>){ out[g.x]=tanh(x[g.x]); }`,
  ),
  bias: matrix('BIAS'),
  residual: matrix('BIAS_RESIDUAL_ADD'),
  gelu: matrix('BIAS_GELU'),
  relu: matrix('BIAS_RELU'),
};

function operations({ alloc, input, weight, dense, dispatch, encoder }) {
  return {
    input,
    norm(x, [w, b], eps = 1e-5) {
      const out = alloc(x.size);
      dense('norm', normParams({ rows: x.size / (4 * w.length), D: w.length, eps }), [
        x,
        out,
        weight(w),
        weight(b),
      ]);
      return out;
    },
    linear(x, [w, b], residual, activation = 'bias') {
      const N = b.length,
        K = w.length / N,
        M = x.size / (4 * K);
      const out = alloc(4 * M * N);
      const buffers = [x, weight(w), out, weight(b)];
      if (residual) buffers.push(residual);
      dense(residual ? 'residual' : activation, gemmParams({ M, N, K, aligned: true }), buffers);
      return out;
    },
    textAttention(q, k, v) {
      const out = alloc(q.size),
        n = q.size / 3072;
      dispatch('attention', [q, k, v, input(new Float32Array(12 * n * n)), out], [12, n]);
      return out;
    },
    windows(q, k, v, bias, size, shift) {
      const { indices, regions } = windowLayout(size, shift);
      const out = alloc(q.size);
      dispatch(
        'windows',
        [
          q,
          k,
          v,
          weight(bias),
          input(Float32Array.from(indices)),
          input(Float32Array.from(regions)),
          out,
        ],
        [q.size / (96 * size * size), size * size],
      );
      return out;
    },
    merge(x, size, d) {
      const out = alloc(x.size);
      dispatch('merge', [x, out], [(4 * d) / 64, size / 2, size / 2]);
      return out;
    },
    tanh(x) {
      const out = alloc(x.size);
      dispatch('tanh', [x, out], [12]);
      return out;
    },
    first(x) {
      const out = alloc(3072);
      encoder.copyBufferToBuffer(x, 0, out, 0, 3072);
      return out;
    },
    mean(x) {
      const out = alloc(3072);
      dispatch('mean', [x, out], [12]);
      return out;
    },
  };
}
export function gpu() {
  return createGpu('CLAP', kernels, operations);
}

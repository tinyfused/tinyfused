// SPDX-License-Identifier: MIT
import { createGpu } from '../seq2seq/gpu.js';
import { shader } from '../seq2seq/shaders.js';
import { gemmKernel, gemmParams } from '../webgpu_core/wgsl/gemm.mjs';

// Each lane visits four adjacent vectors, then the group combines the
// 64 partial moments before reducing vector components.
const norm = {
  code: `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<vec4f>;
@group(0) @binding(2) var<storage,read> bias: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> out: array<vec4f>;
var<workgroup> sums: array<vec4f,64>;
var<workgroup> squares: array<vec4f,64>;
fn average(v:vec4f)->f32 {return (v.x+v.y+v.z+v.w)/1024.0;}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) g:vec3u){
 let first=lane*4u;
 let base=g.x*256u;
 for(var j=first;j<first+4u;j++){
   let v=x[base+j];
   sums[lane]+=v;
   squares[lane]+=v*v;
 }
 workgroupBarrier();
 for(var k=32u;k>0u;k>>=1u){
   if(lane<k){
     sums[lane]+=sums[lane+k];
     squares[lane]+=squares[lane+k];
   }
   workgroupBarrier();
 }
 let mean=average(sums[0]);
 let inv=inverseSqrt(average(squares[0])-mean*mean+1e-5);
 for(var j=first;j<first+4u;j++){out[base+j]=(x[base+j]-mean)*inv*w[j]+bias[j];}
}`,
};

// Match ORT Web's packed online softmax, including the normalization
// before the value product. The SDK issues one unpadded sentence pair.
const attention = shader(
  ['q', 'k', 'v', 'bias', 'out'],
  `
var<workgroup> scores: array<f32,160>;
var<workgroup> peaks: array<f32,64>;
var<workgroup> masses: array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) g:vec3u){
 let n=arrayLength(&k)/1024u;
 let width=select(select(1u,2u,n%2u==0u),4u,n%4u==0u);
 let head=g.x*64u;
 let row=g.y*1024u+head;
 var peak=-3.402823466e38f;
 var mass=0.0;
 for(var i=lane*width;i<n;i+=64u*width){
   var next=peak;
   for(var t=i;t<i+width;t++){
     let start=t*1024u+head;
     var dot=0.0;
     for(var j=0u;j<64u;j++){dot+=q[row+j]*k[start+j];}
     let score=dot*0.125+bias[(g.y*n+t)*16u+g.x];
     scores[t]=score;
     next=max(next,score);
   }
   var subtotal=0.0;
   for(var t=i;t<i+width;t++){subtotal+=exp(scores[t]-next);}
   mass=mass*exp(peak-next)+subtotal;
   peak=next;
 }
 peaks[lane]=peak;
 masses[lane]=mass;
 workgroupBarrier();
 for(var d=32u;d>0u;d>>=1u){
   if(lane<d){
     let a=peaks[lane];
     let b=peaks[lane+d];
     let m=max(a,b);
     masses[lane]=masses[lane]*exp(a-m)+masses[lane+d]*exp(b-m);
     peaks[lane]=m;
   }
   workgroupBarrier();
 }
 for(var t=lane;t<n;t+=64u){scores[t]=exp(scores[t]-peaks[0])/masses[0];}
 workgroupBarrier();
 var value=0.0;
 for(var t=0u;t<n;t++){value+=scores[t]*v[t*1024u+head+lane];}
 out[row+lane]=value;
}`,
);
const matrix = (epilogue) => gemmKernel({ aligned: true, epilogue });
// Only the EOS row reaches the classifier. Its two Gemm nodes store
// transposed [out, in] weights and only the 1024-output layer uses tanh.
const classifier = {
  code: `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<vec4f>;
@group(0) @binding(2) var<storage,read> bias: array<f32>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&bias)){return;}
 let start=arrayLength(&x)-256u;
 var sum=0.0;
 for(var j=0u;j<256u;j++){sum+=dot(x[start+j],w[i*256u+j]);}
 let a=sum+bias[i];
 if(arrayLength(&bias)==3u){out[i]=a;return;}
 let e=exp(-2.0*abs(a));
 out[i]=sign(a)*(1.0-e)/(1.0+e);
}
`,
};
const kernels = {
  classifier,
  norm,
  attention,
  bias: matrix('BIAS'),
  gelu: matrix('BIAS_GELU'),
  residual: matrix('BIAS_RESIDUAL_ADD'),
};
function operations({ alloc, input, weight, dense, dispatch }) {
  return {
    input,
    norm(x, [w, b]) {
      const out = alloc(x.size);
      dispatch('norm', [x, weight(w), weight(b), out], [x.size / 4096]);
      return out;
    },
    attention(q, k, v, mask) {
      const out = alloc(q.size);
      dispatch('attention', [q, k, v, mask, out], [16, q.size / 4096]);
      return out;
    },
    linear(x, [w, b], kind = 'bias', residual) {
      const N = b.length,
        K = w.length / N,
        M = x.size / (4 * K);
      const out = alloc(4 * M * N);
      const buffers = [x, weight(w), out, weight(b)];
      if (residual) buffers.push(residual);
      dense(kind, gemmParams({ M, N, K, aligned: true }), buffers);
      return out;
    },
    head(x, [w, b]) {
      const out = alloc(b.byteLength);
      dispatch('classifier', [x, weight(w), weight(b), out], [Math.ceil(b.length / 64)]);
      return out;
    },
  };
}
export function gpu() {
  return createGpu('BART', kernels, operations);
}

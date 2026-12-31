// SPDX-License-Identifier: MIT
import {flashAttnKernel, flashAttnParams} from '../wgsl/flash_attn.mjs';

// Ordinary WebGPU uses the core's online FP32 kernel for every window.
// K and V are halves of a single token-major projection. Both bindings
// are read-only and use the same GPUBuffer with independent column offsets.
export function tokenAttention(g,q,kv,out,groups,heads,M,N){
 const width=heads*96;
 const kernel=flashAttnKernel({
   headDim:96, layout:'tokens', precision:'f32', mask:false, br:M<=16?16:64,
 });
 const params=flashAttnParams({
   headDim:96, S:M, Skv:N, Hq:heads, batch:groups,
   tokens:{qRow:width, kvRow:2*width, oRow:width, qOff:0, kOff:0, vOff:width},
 });
 const words=new Uint32Array(kernel.pack(params));
 const uniform=g.alloc(words.length,words,GPUBufferUsage.UNIFORM);
 g.shader(kernel.code,[uniform,q,kv,kv,out],kernel.dispatch(params));
}

// Fused global attention on 16 queries x 64 keys, head width 96.
// Two lanes own each query and update the partial numerator and denominator.
export function globalAttention(g,q,kv,out){
 const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('\n');
 const L='subgroup_matrix_left<f32,8,8>',R='subgroup_matrix_right<f32,8,8>';
 function product(values){
   const C=values?12:8,S=8*C,K=values?64:96;
   return `{
    var t:array<subgroup_matrix_result<f32,8,8>,${2*C}>;
    for(var d=0u;d<${K}u;d+=8u){
       ${seq(2,i=>'let x'+i+'=subgroupMatrixLoad<'+L+',row_major>('+(values?'&s,'+i*512+'u+d,64u':'&x,src+'+i*8*384+'u+d,384u')+');')}
       ${seq(C,i=>'let w'+i+'=subgroupMatrixLoad<'+R+','+(values?'row_major>(&w,kv+d*768u+'+(384+i*8)+'u':'col_major>(&w,kv+d+'+(i*8*768)+'u')+',768u);')}
       ${seq(2*C,i=>'t['+i+']=subgroupMatrixMultiplyAccumulate(x'+Math.floor(i/C)+',w'+(i%C)+',t['+i+']);')}
    }
    ${values?'workgroupBarrier();':''}
    ${seq(2*C,i=>'subgroupMatrixStore<row_major>(&s,'+(Math.floor(i/C)*8*S+i%C*8)+'u,t['+i+'],'+S+'u);')}
    workgroupBarrier();
   }`;
 }
 g.shader(`enable subgroups;
 enable chromium_experimental_subgroup_matrix;
 @group(0) @binding(0) var<storage,read> x:array<f32>;
 @group(0) @binding(1) var<storage,read> w:array<f32>;
 @group(0) @binding(2) var<storage,read_write> y:array<f32>;
 var<workgroup> s:array<f32,1536>;
 @compute @workgroup_size(32) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(subgroup_invocation_id) l:u32){
   let head=g.y*96u;
   let src=g.x*16u*384u+head;
   let row=l/2u;let col=l%2u;
   let base=row*64u+col;
   var peak=-1e30;var den=0.0;var acc:array<f32,48>;
   for(var k=0u;k<4096u;k+=64u){
     let kv=k*768u+head;
     ${product(false)}
     var a:array<f32,32>;var hi=peak;
     for(var i=0u;i<32u;i++){
       a[i]=s[base+i*2u]*${Math.LOG2E/Math.sqrt(96)};
       hi=max(hi,a[i]);
     }
     hi=max(hi,subgroupShuffleXor(hi,1u));
     let scale=exp2(peak-hi);peak=hi;
     var z=0.0;
     for(var i=0u;i<32u;i++){
        let v=exp2(a[i]-hi);
        s[base+i*2u]=v;
        z+=v;
     }
     den=den*scale+z+subgroupShuffleXor(z,1u);
     workgroupBarrier();
     ${product(true)}
     for(var i=0u;i<48u;i++){acc[i]=acc[i]*scale+s[row*96u+col+i*2u];}
     workgroupBarrier();
   }
   for(var i=0u;i<48u;i++){y[src+row*384u+col+i*2u]=acc[i]/den;}
 }`,[q,kv,out],[256,4,1]);
}

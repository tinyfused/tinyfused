// SPDX-License-Identifier: MIT
// Hiera attention: 96 channels per head. Windows include real tokens for
// spatial padding, whereas GEMM alignment columns are masked before softmax.
export function attention(g,q,kv,out,groups,heads,M,N,live,tmp){
 const D=heads*96;
 const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('\n');
 const {raw,prob}=tmp;
 // Global attention uses a separate streaming kernel. Every local window
 // fits in a single stripe. Do not mask the real spatial padding tokens.
 const H=groups*heads;
 if(H*M*N>tmp.capacity)throw Error('SAM local attention scratch too small');
 for(const av of [false,true]){
   const K=av?N:96,C=av?96:N,lda=av?N:D,ldc=av?D:N;
   const a=av?'s':'u',o=av?'u':'s';
   g.shader(`enable subgroups;
   enable chromium_experimental_subgroup_matrix;
   @group(0) @binding(0) var<storage,read> x:array<f32>;
   @group(0) @binding(1) var<storage,read> w:array<f32>;
   @group(0) @binding(2) var<storage,read_write> y:array<f32>;
   @compute @workgroup_size(32) fn main(@builtin(workgroup_id) g:vec3<u32>){
     let r=g.y*16u;let c=g.x*32u;
     let h=g.z%${heads}u*96u;let group=g.z/${heads}u;
     let s=g.z*${M*N}u;
     let u=group*${M*D}u+h;
     let v=group*${N*D*2}u+h;
     var acc:array<subgroup_matrix_result<f32,8,8>,8>;
     for(var d=0u;d<${K}u;d+=8u){
       ${seq(2,i=>'let x'+i+'=subgroupMatrixLoad<subgroup_matrix_left<f32,8,8>,row_major>(&x,'+a+'+(r+'+i*8+'u)*'+lda+'u+d,'+lda+'u);')}
       ${seq(4,j=>'let w'+j+'=subgroupMatrixLoad<subgroup_matrix_right<f32,8,8>,'+(av?'row_major>(&w,v+d*'+2*D+'u+'+(D+j*8)+'u+c':'col_major>(&w,v+(c+'+j*8+'u)*'+2*D+'u+d')+','+2*D+'u);')}
       ${seq(8,i=>'acc['+i+']=subgroupMatrixMultiplyAccumulate(x'+(i>>2)+',w'+(i%4)+',acc['+i+']);')}
     }
     ${seq(8,i=>'subgroupMatrixStore<row_major>(&y,'+o+'+r*'+ldc+'u+c+'+((i>>2)*8*ldc+i%4*8)+'u,acc['+i+'],'+ldc+'u);')}
   }`,[av?prob:q,kv,av?out:raw],[C/32,M/16,H]);
   if(!av){
     const lanes=32;
     g.shader(`enable subgroups;
     @group(0) @binding(0) var<storage,read> x:array<f32>;
     @group(0) @binding(1) var<storage,read_write> y:array<f32>;
     @compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) l:u32){
       let base=(g.y*${M}u+g.x)*${N}u;
       var hi=-1e30;var a:array<f32,${N/lanes}>;
       for(var i=0u;i<${N/lanes}u;i++){
         let j=i*${lanes}u+l;
         a[i]=select(-1e30,x[base+j]*${Math.LOG2E/Math.sqrt(96)},j<${live}u);
         hi=max(hi,a[i]);
       }
       hi=subgroupMax(hi);
       var total=0.0;
       for(var i=0u;i<${N/lanes}u;i++){a[i]=exp2(a[i]-hi);total+=a[i];}
       total=subgroupAdd(total);
       for(var i=0u;i<${N/lanes}u;i++){y[base+i*${lanes}u+l]=a[i]/total;}
     }`,[raw,prob],[M,H,1]);
   }
 }
}

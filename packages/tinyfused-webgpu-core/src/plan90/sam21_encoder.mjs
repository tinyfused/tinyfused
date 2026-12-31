// SPDX-License-Identifier: MIT
// Hiera Tiny, 1024 px. Reuse scratch across disjoint lifetimes in each block.
// The global attention path comes from sam21-source.mjs encoder('online').
import {attention} from './sam21_attention.mjs';
import {globalAttention,tokenAttention} from './sam21_flash.mjs';

// One CHW frame per graph execution. The caller owns all GPU buffers and
// validates device features before recording. Weights are OI(HW) FP32.
export function encodeSam21(g,pair,position){
 if(g?.gpu!==true)throw Error('SAM 2.1 requires WebGPU');
 const {alloc,linear,shader,point}=g;
 const matrix=g.subgroupMatrix===true;
 const B=65536*96;
 function check(values,length,name){
   if(!(values instanceof Float32Array)||values.length!==length)
     throw Error('Expected '+length+' FP32 values for SAM '+name);
   for(let i=0;i<length;i++){
     if(!Number.isFinite(values[i]))throw Error('Nonfinite SAM '+name);
   }
 }
 function params(name,out,width=1){
   const p=pair(name);
   if(!Array.isArray(p)||p.length!==2)throw Error('Expected SAM weight and bias for '+name);
   check(p[0],out*width,name+'.weight');
   check(p[1],out,name+'.bias');
   return p;
 }
 check(position,B,'position');
 const backbone='vision_encoder.backbone.';
 const [kernel,bias]=params(backbone+'patch_embed.projection',96,147);
 const buf=v=>alloc(v.length,v);
 const input=alloc(3*1024*1024);
 // The ONNX decoder binds each NCHW feature as a whole GPUBuffer, offset 0.
 const outputs=[alloc(32*256*256),alloc(64*128*128),alloc(256*64*64)];
 // The graph executes in order. Only reuse storage after a tensor's final
 // consumer. These five buffers total 216 MiB and span all twelve blocks.
 //   state      input and output residual stream
 //   res        windows -> pooled queries -> attention residual
 //   norm       first norm -> local scores -> attention result -> second norm
 //   queries    image patches -> pooled skip source -> queries -> probabilities -> grid
 //   keys       keys and values -> MLP hidden layer
 // Global blocks skip the window, pooling, score, probability and grid steps.
 const state=alloc(B),res=alloc(B),norm=alloc(B);
 const queries=alloc(2*B),keys=alloc(4*B);
 const patches=queries,skip=queries,ordered=queries;
 const windows=res,pooled=res,av=norm,ff=keys;
 const tmp={capacity:B,raw:norm,prob:queries};
 const index=new Map(),seq=(n,fn)=>Int32Array.from({length:n},(_,i)=>fn(i));
 function move(x,y,table,d,stride=0){
   const rows=table.length;
   if(!index.has(table))index.set(table,buf(table));
   const idx=index.get(table);
   point([x,idx,y],rows*d/4,`
     let j=b[i/${d/4}u];
     if(j<0){c[i]=vec4f();return;}
     let s=u32(j)*${d/4}u+i%${d/4}u;
     c[i]=${stride?'max(max(a[s],a[s+'+d/4+'u]),max(a[s+'+stride*d/4+'u],a[s+'+(stride+1)*d/4+'u]))':'a[s]'};`,
     ['vec4f','i32','vec4f']);
 }
 function ln(x,params,rows,d){
   const [w,b]=params.map(buf);
   shader(`enable subgroups;
     @group(0) @binding(0) var<storage,read> x:array<f32>;
     @group(0) @binding(1) var<storage,read> w:array<f32>;
     @group(0) @binding(2) var<storage,read> b:array<f32>;
     @group(0) @binding(3) var<storage,read_write> y:array<f32>;
     @compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) l:u32,@builtin(workgroup_id) p:vec3u){
       let u=(p.y*256u+p.x)*${d}u;
       var a:array<f32,${d/32}>;var s=0.;
       for(var i=0u;i<${d/32}u;i++){a[i]=x[u+i*32u+l];s+=a[i];}
       let m=subgroupAdd(s)/${d}.0;s=0.;
       for(var i=0u;i<${d/32}u;i++){a[i]-=m;s+=a[i]*a[i];}
       let r=inverseSqrt(subgroupAdd(s)/${d}.0+1e-6);
       for(var i=0u;i<${d/32}u;i++){let j=i*32u+l;y[u+j]=a[i]*r*w[j]+b[j];}
     }`,[x,w,b,norm],[256,rows/256,1]);
 }
 const weights=new Float32Array(96*160);
 for(let i=0;i<96;i++)weights.set(kernel.subarray(i*147,(i+1)*147),i*160);
 point([input,patches],65536*40,`
   let r=i/40u;var z=vec4f();
   for(var l=0u;l<4u;l++){
     let k=i%40u*4u+l;
     let y=r/256u*4u+(k%49u)/7u-3u;let x=r%256u*4u+k%7u-3u;
     if(k<147u&&x<1024u&&y<1024u){z[l]=a[k/49u*1048576u+y*1024u+x];}
   }
   b[i]=z;`,['f32','vec4f']);
 const pos=buf(position);
 linear(patches,weights,bias,65536,160,96,'BIAS_RESIDUAL_ADD',pos,state);
 const top=alloc(1024*256),neck=alloc(65536*32);
 function level(stage,size,d){
   const [a,b]=params('vision_encoder.neck.convs.'+(3-stage),256,d);
   let w=a,z=b;
   const cols=[32,64,256,256][stage],rows=size*size;
   if(stage<2){
     // Adjacent 1x1 projections, composed in float64 before FP32 storage.
     const [q,t]=params('mask_decoder.conv_s'+stage,cols,256);
     const v=new Float64Array(cols*d),u=Float64Array.from(t);
     for(let j=0;j<cols;j++)for(let k=0;k<256;k++){
       const scale=q[j*256+k];u[j]+=scale*b[k];
       for(let i=0;i<d;i++)v[j*d+i]+=scale*a[k*d+i];
     }
     w=Float32Array.from(v);z=Float32Array.from(u);
   }
   linear(state,w,z,rows,d,cols,'BIAS',null,stage===3?top:neck);
   // Keep the 64x64 level in neck until top (32x32) is ready.
   if(stage<2)write(stage,rows,cols);
 }
 function write(stage,rows,cols){
   const extra=stage===2,output=outputs[stage];
   point(extra?[neck,top,output]:[neck,output],rows*cols,`
     let j=i/${cols}u;let c0=i%${cols}u;
     ${extra?'c':'b'}[c0*${rows}u+j]=a[i]${extra?'+b[(j/128u*32u+j%64u/2u)*256u+c0]':''};`);
 }
 let d=96,size=256;
 const maps=new Map();
 for(let i=0;i<12;i++){
   const k=backbone+'blocks.'+i+'.',stride=[1,3,10].includes(i)?2:1;
   const w=[8,8,4,4,14,64,14,64,14,64,14,7][i],s=w/stride;
   const side=Math.ceil(size/w),groups=side*side;
   // Only the matrix kernels need tile-alignment tokens. Both paths retain
   // all w*w spatial tokens per window, including zero-padded boundaries.
   const N=matrix?Math.ceil(w*w/32)*32:w*w;
   const M=matrix?Math.ceil(s*s/16)*16:s*s;
   const D=d*stride,r=size/stride,rows=r*r;
   const tag=[size,w,stride].join('/');
   if(!maps.has(tag))maps.set(tag,{
     cells:seq(groups*N,j=>{
       const b=Math.floor(j/N),k=j%N,y=Math.floor(b/side)*w+Math.floor(k/w),x=b%side*w+k%w;
       return k>=w*w||y>=size||x>=size?-1:y*size+x;
     }),
     reduce:seq(groups*M,j=>j%M>=s*s?-1:Math.floor(j/M)*N+Math.floor(j%M/s)*stride*w+(j%M%s)*stride),
     down:seq(rows,j=>Math.floor(j/r)*2*size+(j%r)*2),
     grid:seq(rows,j=>{
       const y=Math.floor(j/r),x=j%r;
       return (Math.floor(y/s)*side+Math.floor(x/s))*M+(y%s)*s+x%s;
     })
   });
   const map=maps.get(tag);
   ln(state,params(k+'layer_norm1',d),size*size,d);
   if(stride===2){
     linear(norm,...params(k+'proj',D,d),size*size,d,D,'BIAS',null,skip);
     move(skip,state,map.down,D,size);
   }
   const [a,b]=params(k+'attn.qkv',3*D,d);
   const global=w===size;
   if(!global)move(norm,windows,map.cells,d);
   const v=global?norm:windows;
   linear(v,a.subarray(0,d*D),b.subarray(0,D),groups*N,d,D,'BIAS',null,queries);
   linear(v,a.subarray(d*D),b.subarray(D),groups*N,d,2*D,'BIAS',null,keys);
   if(!global)move(queries,pooled,map.reduce,D,stride===2?w:0);
   if(!matrix)tokenAttention(g,global?queries:pooled,keys,av,groups,D/96,M,N);
   else if(global)globalAttention(g,queries,keys,av);
   else attention(g,pooled,keys,av,groups,D/96,M,N,w*w,tmp);
   if(!global)move(av,ordered,map.grid,D);
   linear(global?av:ordered,...params(k+'attn.proj',D,D),rows,D,D,'BIAS_RESIDUAL_ADD',state,res);
   ln(res,params(k+'layer_norm2',D),rows,D);
   linear(norm,...params(k+'mlp.proj_in',4*D,D),rows,D,4*D,'BIAS_GELU',null,ff);
   linear(ff,...params(k+'mlp.proj_out',D,4*D),rows,4*D,D,'BIAS_RESIDUAL_ADD',res,state);
   d=D;size=r;
   if([0,2,9,11].includes(i))level([0,2,9,11].indexOf(i),size,d);
 }
 write(2,4096,256);
 return {input,outputs};
}

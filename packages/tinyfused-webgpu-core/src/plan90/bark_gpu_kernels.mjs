// SPDX-License-Identifier: MIT
// FP32 Bark-small. Each dispatch handles one batch row. A vector index
// spans four adjacent channels in the original [token, head, channel] order.
import {ACTIVATIONS} from '../common.mjs';
import {tiledMatmulWGSL} from '../wgsl/matmul_core.mjs';
import {flashAttnKernel, flashAttnParams} from '../wgsl/flash_attn.mjs';

export const PAGE=32768;
const shape='@group(0) @binding(0) var<uniform> dims:vec4u;'; // S,P,book,0
const buffers=(names,start=1)=>names.map((name,i)=>{
  const mode=name.startsWith('+')?'read_write':'read';
  return `@group(0) @binding(${start+i}) var<storage,${mode}> ${name.replace('+','')};`;
}).join('\n');

export function embedding(stage){
  const semantic=stage==='semantic',fine=stage==='fine';
  const pages=semantic?4:1;
  return `${shape}
${buffers(['ids:array<i32>',...Array.from({length:pages},(_,i)=>'e'+i+':array<vec4f>'),
  'position:array<vec4f>','+x:array<vec4f>'])}
${semantic?`
fn lookup(token:u32,c:u32)->vec4f {
  let slot=token%${PAGE}u * 192u+c;
  switch(token/${PAGE}u){
    case 0u:{return e0[slot];}
    case 1u:{return e1[slot];}
    case 2u:{return e2[slot];}
    default:{return e3[slot];}
  }
}`:''}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let r=id.y;
  let c=id.x;
  ${fine?`
  var v=e0[u32(ids[r*8u])*192u+c];
  for(var book=1u;book<=dims.z;book++){
    let word=u32(ids[r*8u+book]);
    v+=e0[(book*1056u+word)*192u+c];
  }`:semantic?`
  var v=lookup(u32(ids[r]),c);
  let hist=ids[r+dims.x];
  if(hist>=0){v+=lookup(u32(hist),c);}`:`
  let v=e0[u32(ids[r])*192u+c];`}
  x[r*192u+c]=v+position[(r+dims.y)*192u+c];
}`;
}

export function norm(fine,last){
  return `${shape}
${buffers(['x:array<vec4f>','gain:array<vec4f>',...(fine?['bias:array<vec4f>']:[]),'+y:array<vec4f>'])}
var<workgroup> partial:array<f32,64>;
fn reduce(i:u32,v:f32)->f32{
  partial[i]=v;
  workgroupBarrier();
  for(var s=32u;s>0u;s/=2u){
    if(i<s){partial[i]+=partial[i+s];}
    workgroupBarrier();
  }
  let sum=partial[0];
  workgroupBarrier();
  return sum;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) i:u32){
  let r=${last?'dims.x-1u':'min(wg.x,dims.x-1u)'};
  let a=r*192u+i;
  var v=array<vec4f,3>(x[a],x[a+64u],x[a+128u]);
  let sum=v[0]+v[1]+v[2];
  let mean=reduce(i,(sum.x+sum.y)+(sum.z+sum.w))/768.0;
  var m2=0.0;
  for(var j=0u;j<3u;j++){
    v[j]-=vec4f(mean);
    m2+=dot(v[j],v[j]);
  }
  let scale=inverseSqrt(reduce(i,m2)/768.0+1e-5);
  for(var j=0u;j<3u;j++){
    let c=i+64u*j;
    y[wg.x*192u+c]=(v[j]*scale)*gain[c]${fine?'+bias[c]':''};
  }
}`;
}

// Reconstruct the exact mixed history at every call. packed is token-major
// K|V for attention. Only new K and V are returned to the host because the
// input prefix is already present there with the required FP32 bits.
export const pack=`${shape}
${buffers(['qkv:array<vec4f>','past:array<vec4f>','+packed:array<vec4f>','+fresh:array<vec4f>'])}
@group(0) @binding(5) var<uniform> layer:vec4u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let c=id.x;
  let t=id.y;
  let h=c/16u;
  let d=c%16u;
  var k:vec4f;
  var v:vec4f;
  if(t<dims.y){
    let slots=(h*dims.y+t)*16u+d;
    k=past[slots];
    v=past[dims.y*192u+slots];
  }else{
    let r=t-dims.y;
    k=qkv[r*576u+192u+c];
    v=qkv[r*576u+384u+c];
    let dst=(layer.x*24u*dims.x+h*dims.x+r)*16u+d;
    fresh[dst]=k;
    fresh[dst+dims.x*192u]=v;
  }
  packed[t*384u+c]=k;
  packed[t*384u+192u+c]=v;
}`;

// For S=1 all P+1 keys are visible. Share key reduction across 128 lanes,
// avoiding a nearly empty tile of query threads on every decode call.
export const decode=`${shape}
${buffers(['qkv:array<vec4f>','kv:array<vec4f>','+y:array<vec4f>'])}
var<workgroup> scratch:array<f32,1024>;
var<workgroup> sums:array<f32,128>;
var<workgroup> values:array<vec4f,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_index) i:u32){
  let base=wg.x*16u;
  let count=dims.y+1u;
  var hi=-3.4e38;
  for(var j=i;j<count;j+=128u){
    var score=0.0;
    for(var d=0u;d<16u;d++){
      score+=dot(qkv[base+d],kv[j*384u+base+d]);
    }
    score*=0.125;
    scratch[j]=score;
    hi=max(hi,score);
  }
  sums[i]=hi;
  workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){
    if(i<s){sums[i]=max(sums[i],sums[i+s]);}
    workgroupBarrier();
  }
  let top=sums[0];
  for(var j=i;j<count;j+=128u){scratch[j]=exp(scratch[j]-top);}
  workgroupBarrier();
  let c=i%16u;
  var total=0.0;
  var result=vec4f();
  for(var j=i/16u;j<count;j+=8u){
    total+=scratch[j];
    result+=scratch[j]*kv[j*384u+192u+base+c];
  }
  sums[i]=total;
  values[i]=result;
  workgroupBarrier();
  for(var s=64u;s>=16u;s/=2u){
    if(i<s){
      sums[i]+=sums[i+s];
      values[i]+=values[i+s];
    }
    workgroupBarrier();
  }
  if(i<16u){y[base+i]=values[i]/sums[i];}
}`;

export const flash=flashAttnKernel({headDim:64,precision:'f32',layout:'tokens',mask:false,br:64});
export function attentionParams(S,P,fine){
  return flashAttnParams({
    S,Skv:P+S,Hq:12,headDim:64,scale:0.125,causal:!fine,
    tokens:{qRow:2304,kvRow:fine?2304:1536,oRow:768,qOff:0,kOff:fine?768:0,vOff:fine?1536:768},
  });
}

function epilogue(kind){
  const gelu=kind==='ff1',residual=kind==='out'||kind==='ff2';
  return `${gelu?ACTIVATIONS:''}
fn store(at:u32,v:vec4f){
  ${gelu?'y[at]=vec4f(tf_gelu(v.x),tf_gelu(v.y),tf_gelu(v.z),tf_gelu(v.w));':
    residual?'y[at]+=v;':'y[at]=v;'}
}`;
}

// ONNX matrices are already [K,N]. All channels divide the 32-column
// vector grid. Each lane accumulates four outputs from 1/32 of K.
export function vector(k,n,kind){
  return `${buffers(['x:array<f32>','w:array<vec4f>','+y:array<vec4f>'],0)}
${epilogue(kind)}
var<workgroup> partial:array<vec4f,256>;
@compute @workgroup_size(8,32)
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) loc:vec3u,
        @builtin(local_invocation_index) i:u32){
  let c=wg.x*8u+loc.x;
  var acc=vec4f();
  for(var j=loc.y;j<${k}u;j+=32u){
    acc=fma(vec4f(x[j]),w[j*${n/4}u+c],acc);
  }
  partial[i]=acc;
  workgroupBarrier();
  for(var s=128u;s>=8u;s/=2u){
    if(i<s){partial[i]+=partial[i+s];}
    workgroupBarrier();
  }
  if(i<8u){store(c,partial[i]);}
}`;
}

// Fine's final matrix is the dynamically selected embedding table [N,K].
// Guard all boundary loads, including the shared core's last K prefetch.
export function matrix(k,n,kind){
  const head=kind==='head';
  const tile=tiledMatmulWGSL({
    T:'f32',tile:'large',K:k+'u',rowA:(r,d)=>`readX(${r},${d})`,
    b:head?{layout:'nk',row:(c,d)=>`readW(${c},${d})`}:
      {layout:'kn',vec:(d,c)=>`readW(${c},${d})`},
  });
  return `${shape}
${buffers(['x:array<vec4f>','w:array<vec4f>','+y:array<vec4f>'])}
${epilogue(kind)}
fn readX(r:u32,d:u32)->vec4f{
  if(r>=dims.x||d>=${k}u){return vec4f();}
  return x[r*${k/4}u+d/4u];
}
fn readW(c:u32,d:u32)->vec4f{
  if(c>=${n}u||d>=${k}u){return vec4f();}
  return w[${head?'(dims.z*1056u+c)*192u+d/4u':`d*${n/4}u+c/4u`}];
}
fn st4(row:u32,col:u32,v:vec4f){
  if(row<dims.x&&col<${n}u){store(row*${n/4}u+col/4u,v);}
}
${tile.shared}
@compute @workgroup_size(${tile.workgroupSize.join(',')})
fn main(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) loc:vec3u,
        @builtin(local_invocation_index) lid:u32){
  let row0=wg.y*${tile.BM}u;
  let col0=wg.x*${tile.BN}u;
${tile.body}}`;
}

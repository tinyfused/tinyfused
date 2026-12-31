// SPDX-License-Identifier: MIT
// One row of the pinned SparseStructureFlowModel. Weight storage stays
// [out,in]. All scratch, accumulators and attention endpoints are FP32.
import {p90ElemSpec,p90LinearSpec,p90NormSpec} from '../wgsl/plan90_ops.mjs';
import {flashAttnKernel,flashAttnParams} from '../wgsl/flash_attn.mjs';

const S=4096, D=1024, C=1374;
export const IMAGE=8*S, CONDITION=C*D;
const flash=flashAttnKernel({headDim:64,layout:'tokens',mask:false,precision:'f32',br:64,bc:16});

const timestep=`
@group(0) @binding(0) var<storage,read> t: array<f32>;
@group(0) @binding(1) var<storage,read> freq: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) i: u32) {
  let phase = t[0] * freq[i];
  y[i] = cos(phase);
  y[i+128u] = sin(phase);
}`;

// One workgroup owns a token and a head. The graph normalizes Q and K
// separately with max(length, 1e-12), then applies gamma and sqrt(64).
// Neither cross attention nor V uses this operation.
const normalizeQk=`
@group(0) @binding(0) var<storage,read_write> qkv: array<f32>;
@group(0) @binding(1) var<storage,read> qg: array<f32>;
@group(0) @binding(2) var<storage,read> kg: array<f32>;
var<workgroup> squares: array<vec2<f32>,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let col = wg.y*64u+i;
  let j = wg.x*3072u+col;
  let pair = vec2<f32>(qkv[j],qkv[j+1024u]);
  squares[i] = pair*pair;
  workgroupBarrier();
  for (var stride=32u; stride>0u; stride >>= 1u) {
    if (i<stride) { squares[i] += squares[i+stride]; }
    workgroupBarrier();
  }
  let unit = pair / max(sqrt(squares[0]),vec2<f32>(1e-12));
  qkv[j] = unit.x*qg[col]*8.0;
  qkv[j+1024u] = unit.y*kg[col]*8.0;
}`;

export const kernels=Object.freeze({
  time:timestep, qk:normalizeQk, attention:flash.code,
  norm:p90NormSpec().code, elem:p90ElemSpec().code,
  edges:p90LinearSpec().code,
  tiled:p90LinearSpec({tiled:true,biasLast:true}).code,
  narrow:p90LinearSpec({tiled:true,small:true,biasLast:true}).code,
});

function params(words,index,value){
  const u=new Uint32Array(8);
  u.set(words);
  if(index!==undefined)new Float32Array(u.buffer)[index]=value;
  return u;
}

export function recordSsflow({storage,weight,uniform,add},freqs){
  const image=storage(IMAGE,true),cond=storage(CONDITION),t=storage(1);
  const x=storage(S*D),u=storage(S*D),v=storage(S*D),large=storage(S*4*D);
  const time=storage(D),ada=storage(6*D);
  const dummy=storage(1);
  function project(name,m,k,n,input,output,act=0){
    // The tiled kernel needs full K16 and N64 tiles. The boundary
    // projections have only eight channels on one side.
    const edge=k===8||n===8;
    const key=edge?'edges':m===1?'narrow':'tiled';
    const tileRows=edge?16:m===1?8:32;
    const grid=[Math.ceil(n/(edge?16:64)),Math.ceil(m/tileRows),1];
    const w=weight(name+'.weight',n,k),b=weight(name+'.bias',n);
    add(key,[uniform(params([m,k,n,n,k,1,act])),input,w,b,output],grid);
  }
  function norm(input,output,name=null,eps=1e-6){
    const w=name?weight(name+'.weight',D):dummy;
    const b=name?weight(name+'.bias',D):dummy;
    add('norm',[uniform(params([S,D,0,name?3:0],4,eps)),input,w,b,output],[S,1,1]);
  }
  function elem(op,a,b,c,y,...args){
    const transpose=op===11;
    const p=params([transpose?IMAGE:S*D,op,...args],7,1);
    // p90ElemSpec flattens y*grid.x+x. Split 65536 groups exactly.
    add('elem',[uniform(p),a,b,c,y],transpose?[512,1,1]:[32768,2,1]);
  }
  function attend(q,kv,out,cross){
    const tokens=cross?
      {qRow:D,kvRow:2*D,oRow:D,qOff:0,kOff:0,vOff:D}:
      {qRow:3*D,kvRow:3*D,oRow:D,qOff:0,kOff:D,vOff:2*D};
    const p=flashAttnParams({S,Skv:cross?C:S,Hq:16,headDim:64,tokens});
    add('attention',[uniform(new Uint32Array(flash.pack(p))),q,kv,kv,out],flash.dispatch(p));
  }

  // Transpose op 11 consumes (source d1, d2). The image buffer is
  // reused as the destination after the last block.
  elem(11,image,dummy,dummy,u,8,S);
  project('input_layer',S,8,D,u,v);
  elem(1,v,weight('pos_emb',S,D),dummy,x);
  add('time',[t,storage(128,false,freqs),u],[1,1,1]);
  project('t_embedder.mlp.0',1,256,D,u,v,2);
  project('t_embedder.mlp.2',1,D,D,v,time,2);

  function block(i){
    const p='blocks.'+i+'.',self=p+'self_attn.',cross=p+'cross_attn.';
    project(p+'adaLN_modulation.1',1,D,6*D,time,ada);
    norm(x,u);
    elem(7,u,ada,dummy,v,D,S,6*D,0,D);
    project(self+'to_qkv',S,D,3*D,v,large);
    add('qk',[large,weight(self+'q_rms_norm.gamma',16,64),
      weight(self+'k_rms_norm.gamma',16,64)],[S,16,1]);
    attend(large,large,u,false);
    project(self+'to_out',S,D,D,u,v);
    elem(8,x,ada,v,u,D,S,6*D,2*D);

    norm(u,v,p+'norm2');
    project(cross+'to_q',S,D,D,v,x);
    project(cross+'to_kv',C,D,2*D,cond,large);
    attend(x,large,v,true);
    project(cross+'to_out',S,D,D,v,x);
    elem(1,u,x,dummy,v);

    norm(v,u);
    elem(7,u,ada,dummy,x,D,S,6*D,3*D,4*D);
    project(p+'mlp.mlp.0',S,D,4*D,x,large,9);
    project(p+'mlp.mlp.2',S,4*D,D,large,u);
    elem(8,v,ada,u,x,D,S,6*D,5*D);
  }
  function finish(){
    norm(x,u,null,1e-5);
    project('out_layer',S,D,8,u,v);
    elem(11,v,dummy,dummy,image,S,8);
  }
  return {image,t,cond,block,finish};
}

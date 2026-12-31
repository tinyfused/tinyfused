// SPDX-License-Identifier: MIT
import { erfAS } from './wasm_ops.mjs';

const LANES=64, LAYERS=12, PANEL=128;
const ROOT_TWO=Math.fround(Math.SQRT2);
const padded=n=>Math.ceil(n/4)*4;

function read(get,name,shape){
  const value=get(name,shape);
  if(!(value instanceof Float32Array)||value.length!==shape.reduce((a,b)=>a*b))
    throw Error('Invalid Bark FP32 weight '+name);
  return value;
}

// ONNX MatMul supplies [in,out]. Both shared GEMV and GEMM take [out,in].
// Block the transpose to avoid walking an entire matrix between writes.
function transpose(target,source,k,n){
  for(let block=0;block<n;block+=32){
    const end=Math.min(block+32,n);
    for(let i=0;i<k;i++){
      for(let j=block;j<end;j++)target[j*k+i]=source[i*n+j];
    }
  }
}

function layout(alloc,{heads,context,input,vocab},fine){
  const d=heads*LANES,ff=d*4,row=context*d;
  const table=alloc((fine?8*vocab:input)*d);
  const zero=fine?null:alloc(d);
  function norm(name){
    return {gain:alloc(d,name+'.weight',[d]),bias:fine?alloc(d,name+'.bias',[d]):zero};
  }
  function matrix(name,k,n){
    return alloc(k*n,name+(fine?'.weight.T':'.weight'),[k,n],true);
  }
  const layers=Array.from({length:LAYERS},(_,i)=>{
    const p='layers.'+i+'.';
    return {
      pre:norm(p+'layernorm_1'), qkv:matrix(p+'attn.att_proj',d,3*d),
      out:matrix(p+'attn.out_proj',d,d), mid:norm(p+'layernorm_2'),
      up:matrix(p+'mlp.in_proj',d,ff), down:matrix(p+'mlp.out_proj',ff,d),
    };
  });
  const stride=padded(context);
  return {
    table, pos:alloc(row), layers, final:norm('layernorm_final'),
    head:fine?table:matrix('lm_head',d,vocab),
    // QKV and the FFN expansion have disjoint lifetimes. The normalized
    // input is also dead when its space is reused for attention context.
    x:alloc(row), z:alloc(row), delta:alloc(row), wide:alloc(4*row),
    logits:alloc((fine?context:1)*vocab), pack:alloc(16*ff),
    keys:alloc(stride*LANES), values:alloc(stride*LANES),
    queries:alloc(PANEL*LANES), scores:alloc(PANEL*stride),
  };
}

function prepare(memory,get,shape,fine){
  const d=shape.heads*LANES;
  // A single retained view would keep the whole ONNX snapshot alive.
  // Copy each bank once. Fine uses its table directly for its tied head.
  const table=fine?read(get,'tables',[8,shape.vocab,d]):
    read(get,'input_embeds_layer.weight',[shape.input,d]);
  const pos=read(get,fine?'position':'position_embeds_layer.weight',[shape.context,d]);
  let words=0;
  layout(n=>{words+=n;},shape,fine);
  const bytes=4*words;
  if(!Number.isSafeInteger(bytes)||bytes>=2**32)throw RangeError('Bark WASM memory limit');
  const missing=bytes-memory.buffer.byteLength;
  if(missing>0)memory.grow(Math.ceil(missing/65536));
  // No growth after this point. Scratch is private to one serial session.
  let offset=0;
  const a=layout((n,name,dims,transposed)=>{
    const target=new Float32Array(memory.buffer,offset,n);
    offset+=target.byteLength;
    if(name){
      const source=read(get,name,dims);
      if(transposed)transpose(target,source,...dims);
      else target.set(source);
    }
    return target;
  },shape,fine);
  a.table.set(table);
  a.pos.set(pos);
  return a;
}

function embed({x,table,pos},{ids,history,codebook},b,s,p,d,vocab,fine){
  for(let t=0;t<s;t++){
    const row=b*s+t,off=t*d;
    if(fine){
      // Include the current (usually pad) embedding and all previous
      // books in graph order, then add position just once.
      for(let book=0;book<=codebook;book++){
        const token=(book*vocab+ids[row*8+book])*d;
        if(!book)x.set(table.subarray(token,token+d),off);
        else for(let j=0;j<d;j++)x[off+j]+=table[token+j];
      }
    }else{
      const token=ids[row]*d;
      x.set(table.subarray(token,token+d),off);
      if(history&&history[row]!==-1){
        const add=history[row]*d;
        for(let j=0;j<d;j++)x[off+j]+=table[add+j];
      }
    }
    for(let j=0;j<d;j++)x[off+j]+=pos[(p+t)*d+j];
  }
}

// Load one head. Preserve external [B,H,T,64] exactly, including the
// unmodified prefix. V in SIMD scratch is transposed for probabilities @ V.
function loadHead(a,past,present,h,slot,d,s,p,stride){
  const {keys,values,wide}=a;
  const total=p+s, start=slot*total*LANES, old=slot*p*LANES;
  if(p){
    keys.set(past[0].subarray(old,old+p*LANES));
    const v=past[1].subarray(old,old+p*LANES);
    present[1].set(v,start);
    for(let j=0;j<LANES;j++)for(let t=0;t<p;t++)values[j*stride+t]=v[t*LANES+j];
  }
  for(let t=0;t<s;t++){
    const k=(t*3+1)*d+h*LANES, dst=(p+t)*LANES;
    for(let j=0;j<LANES;j++){
      keys[dst+j]=wide[k+j];
      values[j*stride+p+t]=wide[k+d+j];
    }
    if(present)present[1].set(wide.subarray(k+d,k+d+LANES),start+dst);
  }
  if(present)present[0].set(keys.subarray(0,total*LANES),start);
  if(total!==stride){
    keys.fill(0,total*LANES,stride*LANES);
    for(let j=0;j<LANES;j++)values.fill(0,j*stride+total,(j+1)*stride);
  }
}

function softmax(scores,off,n,stride){
  let peak=-Infinity;
  for(let i=off;i<off+n;i++)peak=Math.max(peak,scores[i]);
  let sum0=0,sum1=0,sum2=0,sum3=0;
  for(let j=0;j<n;j++){
    const value=Math.fround(Math.exp(Math.fround((scores[off+j]-peak)*0.125)));
    scores[off+j]=value;
    switch(j%4){
      case 0:sum0=Math.fround(sum0+value);break;
      case 1:sum1=Math.fround(sum1+value);break;
      case 2:sum2=Math.fround(sum2+value);break;
      default:sum3=Math.fround(sum3+value);
    }
  }
  const sum=Math.fround(Math.fround(sum0+sum1)+Math.fround(sum2+sum3));
  for(let i=off;i<off+n;i++)scores[i]/=sum;
  scores.fill(0,off+n,off+stride);
}

function attend(linear,a,past,present,b,s,p,heads){
  const d=heads*LANES,total=s+p,stride=padded(total);
  const {wide,keys,values,queries,scores,z}=a;
  // Retain the same panel reduction on a ragged final query block. Only
  // a genuinely single-token invocation goes through GEMV.
  const mode=s===1?'vector':'panel';
  for(let h=0;h<heads;h++){
    loadHead(a,past,present,h,b*heads+h,d,s,p,stride);
    for(let start=0;start<s;start+=PANEL){
      const count=Math.min(PANEL,s-start);
      for(let t=0;t<count;t++){
        const q=(start+t)*3*d+h*LANES;
        queries.set(wide.subarray(q,q+LANES),t*LANES);
      }
      linear(keys,queries,scores,count,LANES,stride,mode);
      for(let t=0;t<count;t++){
        // Fine sees the entire sequence. Causal rows see their full
        // supplied prefix and all new positions up to themselves.
        const n=present?p+start+t+1:total;
        softmax(scores,t*stride,n,stride);
      }
      linear(values,scores,queries,count,stride,LANES,mode);
      for(let t=0;t<count;t++)
        z.set(queries.subarray(t*LANES,(t+1)*LANES),(start+t)*d+h*LANES);
    }
  }
}

function validate(data,stage,{input,context,vocab}){
  const {ids,history,codebook,past,B,S,P}=data;
  const fine=stage==='fine';
  if(![1,2,4,8,16,32].includes(B)||!(ids instanceof Int32Array)||
     ids.length!==B*(fine?8*context:S)||!ids.every(id=>id>=0&&id<(fine?vocab:input)))
    throw RangeError('Invalid Bark IDs');
  if(fine){
    if(!Number.isInteger(codebook)||codebook<1||codebook>7)throw RangeError('Invalid Bark codebook');
    return;
  }
  if(!Number.isInteger(S)||!Number.isInteger(P)||S<1||P<0||S+P>context||
     !Array.isArray(past)||past.length!==LAYERS*2)throw RangeError('Invalid Bark causal dimensions');
  if(stage==='semantic'){
    if(!(history instanceof Int32Array)||history.length!==B*S||!history.every(id=>id>=-1&&id<input))
      throw RangeError('Invalid Bark history');
  }else if(history!==undefined)throw RangeError('Unexpected Bark history');
}

function bind(core,get,stage,shape,counter){
  const e=core.exports;
  if(core.path!=='simd128'||!core.simd()||
     !['layernorm_f32','gemv_f32','gemm_f32','gemm_packed_f32'].every(name=>typeof e[name]==='function'))
    throw Error('Bark requires WASM SIMD128');
  const fine=stage==='fine',{heads,context,vocab}=shape,d=heads*LANES;
  if(![heads,context,vocab,shape.input].every(n=>Number.isSafeInteger(n)&&n>0)||
     heads>12||context>1024||shape.input>129600||vocab>12096||vocab%16!==0)
    throw RangeError('Invalid Bark SIMD geometry');
  const a=prepare(core.memory,get,shape,fine);
  get=null;
  const {x,z,wide,delta}=a;

  function linear(w,source,target,m,k,n,mode=m===1?'vector':m>=32?'packed':'panel'){
    const pw=w.byteOffset,px=source.byteOffset,py=target.byteOffset;
    counter.dispatches++;
    if(mode==='vector')e.gemv_f32(pw,px,py,n,k);
    else if(mode==='packed')e.gemm_packed_f32(pw,px,py,m,k,n,a.pack.byteOffset);
    else e.gemm_f32(pw,px,py,m,k,n);
  }
  function norm(weight,rows,first=0){
    for(let t=0;t<rows;t++){
      counter.dispatches++;
      e.layernorm_f32(x.byteOffset+(first+t)*d*4,weight.gain.byteOffset,
        weight.bias.byteOffset,z.byteOffset+t*d*4,d,1e-5);
    }
  }
  function add(s){
    for(let i=0;i<s*d;i++)x[i]+=delta[i];
  }

  return data=>{
    validate(data,stage,shape);
    const {B,past}=data,s=fine?context:data.S,p=fine?0:data.P,rows=fine?s:1;
    if(!fine)for(const kv of past){
      if(!(kv instanceof Float32Array)||kv.length!==B*p*d)throw RangeError('Invalid Bark past');
    }
    const logits=new Float32Array(B*rows*vocab);
    const present=fine?null:Array.from({length:2*LAYERS},()=>new Float32Array(B*(p+s)*d));
    for(let b=0;b<B;b++){
      embed(a,data,b,s,p,d,vocab,fine);
      for(const [i,layer] of a.layers.entries()){
        norm(layer.pre,s);
        linear(layer.qkv,z,wide,s,d,3*d);
        const j=2*i;
        attend(linear,a,past?.slice(j,j+2),present?.slice(j,j+2),b,s,p,heads);
        linear(layer.out,z,delta,s,d,d);
        add(s);
        norm(layer.mid,s);
        linear(layer.up,z,wide,s,d,4*d);
        for(let q=0;q<s*4*d;q++){
          const v=wide[q],erf=Math.fround(erfAS(Math.fround(v/ROOT_TWO)));
          wide[q]=(v*0.5)*Math.fround(1+erf);
        }
        linear(layer.down,wide,delta,s,4*d,d);
        add(s);
      }
      norm(a.final,rows,s-rows);
      const head=fine?a.head.subarray(data.codebook*d*vocab):a.head;
      linear(head,z,a.logits,rows,d,vocab);
      logits.set(a.logits,b*rows*vocab);
    }
    return fine?{logits}:{logits,present};
  };
}

// Internal boundary for reduced synthetic graphs. The package factory
// above this layer fixes all dimensions and the session serializes runs.
export function barkTransformer(core,get,stage,shape){
  const counter={dispatches:0,submits:0};
  let run=bind(core,get,stage,{...shape},counter);
  core=get=null;
  return {
    run(data){
      if(!run)throw Error('Bark WASM closed');
      return run(data);
    },
    work:()=>({...counter}),
    close(){run=null;},
  };
}

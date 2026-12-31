// SPDX-License-Identifier: MIT
// EnCodec decoder of the pinned suno/bark-small graph. One private SIMD
// memory, one utterance at a time. All offsets below count FP32 elements.
import {WasmPlan90Ops} from './wasm_ops.mjs';
import {barkCodecLayout} from './bark_codec_layout.mjs';

const H=512, LANES=128, BOOKS=8, HOP=320;
const f=Math.fround;

// Read the ONNX tensors once, retaining only offsets across memory.grow.
// ConvTranspose projects [time,ci] to [time,2*stride,co] before overlap-add.
function bind(ops,get) {
  let end=0;
  const layout=barkCodecLayout((name,shape)=>{
    end+=shape.reduce((x,y)=>x*y);
    return get(name,shape);
  });
  ops._ensureBytes(4*end);
  const mem=new Float32Array(ops.mem.buffer);
  let cursor=0;
  function put(x){
    const at=cursor;
    mem.set(x,at);
    cursor+=x.length;
    return at;
  }
  function conv({w,b,ci,co,k},up=false) {
    const at=cursor;
    if(up){
      for(let c=0;c<ci;c++)for(let o=0;o<co;o++)for(let j=0;j<k;j++)
        mem[at+(j*co+o)*ci+c]=w[(c*co+o)*k+j];
      cursor+=w.length;
    }else put(w);
    return {ci,co,k,w:at,b:put(b)};
  }
  const books=layout.books.map(put),first=conv(layout.first);
  const lstm=layout.lstm.map(({w,r,b})=>{
    const row={w:put(w),r:put(r),b:put(b)};
    // ONNX supplies Wb and Rb separately, in the same IOFC order.
    for(let i=0;i<4*H;i++)mem[row.b+i]+=b[4*H+i];
    return row;
  });
  const blocks=layout.blocks.map(s=>({
    stride:s.stride,up:conv(s.up,true),conv1:conv(s.conv1),
    conv2:conv(s.conv2),shortcut:conv(s.shortcut),
  }));
  const last=conv(layout.last);
  if(cursor!==end)throw Error('Incomplete Bark codec binding');
  return {books,first,lstm,blocks,last,offset:Math.ceil(end/4)*4};
}

// Each input is time-major. Pack causal windows in ONNX [ci,k] order.
// The exporter extends very short inputs with zeros before reflecting.
function windows(a,x,out,n,ci,k,start,count){
  for(let i=0;i<count;i++){
    const t=start+i;
    if(t<k-1){
      for(let c=0;c<ci;c++)for(let j=0;j<k;j++){
        const frame=Math.abs(t-k+1+j);
        a[out++]=frame<n?a[x+frame*ci+c]:0;
      }
    }else{
      const base=x+(t-k+1)*ci;
      for(let c=0;c<ci;c++)for(let j=0;j<k;j++)a[out++]=a[base+c+j*ci];
    }
  }
}

function elu(a,x,n) {
  for(let j=x;j<x+n;j++)if(a[j]<0)a[j]=f(Math.exp(a[j]))-1;
}

function bias(a,x,n,b,width){
  for(let t=0;t<n;t++)for(let c=0;c<width;c++)a[x++]+=a[b+c];
}

function sigmoid(x){return f(1/(1+Math.exp(-x)));}

function decode(ops,params,counters,{B,T,codes}){
  const {books,first,lstm,blocks,last,offset:x}=params;
  // 320*32 elements per frame in the widest residual, three times
  // that for the causal k=3 patch matrix. Reuse this arena for all rows.
  const span=T*HOP*32,skip=x+span,tmp=skip+span;
  const h=tmp+3*span,cell=h+H,gates=cell+H,panel=gates+4*H;
  ops._ensureBytes(4*(panel+16*LANES*7));
  const a=new Float32Array(ops.mem.buffer);
  function gemm(w,src,dst,m,k,n){
    counters.dispatches++;
    ops.e.gemm_packed_f32(4*w,4*src,4*dst,m,k,n,4*panel);
  }
  function gemv(w,src,dst,n,k){
    counters.dispatches++;
    ops.e.gemv_f32(4*w,4*src,4*dst,n,k);
  }

  function embed(row) {
    a.fill(0,x,x+T*LANES);
    for(let q=0;q<BOOKS;q++)for(let t=0;t<T;t++){
      const table=books[q]+codes[(row*BOOKS+q)*T+t]*LANES;
      for(let c=0;c<LANES;c++)a[x+t*LANES+c]+=a[table+c];
    }
  }
  function causal(n,{ci,co,k,w,b}){
    windows(a,x,tmp,n,ci,k,0,n);
    gemm(w,tmp,x,n,k*ci,co);
    bias(a,x,n,b,co);
  }

  function recurrent(src,{w,r,b}){
    // Project every input before reusing its storage for layer two.
    gemm(w,src,tmp,T,H,4*H);
    a.fill(0,h,cell+H);
    for(let t=0;t<T;t++){
      gemv(r,h,gates,4*H,H);
      const at=tmp+t*4*H;
      for(let j=0;j<4*H;j++)a[gates+j]=f(a[at+j]+a[gates+j])+a[b+j];
      for(let j=0;j<H;j++){
        const input=sigmoid(a[gates+j]),output=sigmoid(a[gates+H+j]);
        const forget=sigmoid(a[gates+2*H+j]),candidate=f(Math.tanh(a[gates+3*H+j]));
        a[cell+j]=f(forget*a[cell+j])+f(input*candidate);
        a[h+j]=output*f(Math.tanh(a[cell+j]));
        a[skip+t*H+j]=a[h+j];
      }
    }
  }

  function upsample(n,{up,stride}){
    const {w,b,ci,co}=up;
    const half=stride*co;
    gemm(w,x,tmp,n,ci,2*half);
    // Keep the left edge, crop the rightmost stride. Each other output
    // combines this frame's left half and its predecessor's right half.
    for(let t=0;t<n;t++){
      const src=tmp+2*t*half,dst=x+t*half;
      for(let i=0;i<half;i++){
        const prev=t?a[src-half+i]:0;
        a[dst+i]=f(prev+a[src+i])+a[b+i%co];
      }
    }
  }

  function block(n,{conv1,conv2,shortcut}){
    const {ci,co}=conv2;
    gemm(shortcut.w,x,skip,n,co,co);
    bias(a,skip,n,shortcut.b,co);
    elu(a,x,n*co);
    causal(n,conv1);
    elu(a,x,n*ci);
    gemm(conv2.w,x,tmp,n,ci,co);
    bias(a,tmp,n,conv2.b,co);
    for(let i=0;i<n*co;i++)a[x+i]=a[skip+i]+a[tmp+i];
  }

  const audio=new Float32Array(B*T*HOP);
  for(let row=0;row<B;row++){
    embed(row);
    causal(T,first);
    recurrent(x,lstm[0]);
    recurrent(skip,lstm[1]);
    for(let i=0;i<T*H;i++)a[x+i]+=a[skip+i];
    let n=T;
    for(const s of blocks){
      elu(a,x,n*s.up.ci);
      upsample(n,s);
      n*=s.stride;
      block(n,s);
    }
    elu(a,x,n*last.ci);
    // The mono head is one dot per output. 128*T windows of width 224
    // fit inside the k=3 workspace, so even T=240 uses only three panels.
    for(let start=0;start<n;start+=128*T){
      const size=Math.min(n-start,128*T);
      windows(a,x,tmp,n,last.ci,last.k,start,size);
      gemv(tmp,last.w,skip,size,last.ci*last.k);
      for(let i=0;i<size;i++)audio[row*n+start+i]=a[skip+i]+a[last.b];
    }
  }
  return {audio};
}

export async function createBarkCodecWasm(get){
  const counters={dispatches:0,submits:0};
  let ops=new WasmPlan90Ops({batchedGemm:true,packedGemm:true}),params;
  function close(){
    const owner=ops;
    ops=null;
    params=null;
    owner?.destroy();
  }
  function abort(error){
    try{close();}catch{/* Preserve the original exception. */}
    throw error;
  }
  try{
    if(ops.isSimd!==true||ops.path!=='simd128'||typeof ops.e.gemm_packed_f32!=='function'||
        typeof ops.e.gemv_f32!=='function')throw Error('Bark codec SIMD unavailable');
    params=bind(ops,get);
  }catch(error){abort(error);}
  get=null;
  return {
    run({B,T,codes}){
      if(!ops)throw Error('Bark codec closed');
      if(![1,2,4,8,16,32].includes(B)||!Number.isInteger(T)||T<1||T>240||
          !(codes instanceof Int32Array)||codes.length!==B*BOOKS*T)
        throw RangeError('Invalid Bark codec inputs');
      for(let i=0;i<codes.length;i++)if(codes[i]<0||codes[i]>=1024)
        throw RangeError('Invalid Bark code');
      try{return decode(ops,params,counters,{B,T,codes});}
      catch(error){abort(error);}
    },
    work:()=>({...counters}),
    close,
  };
}

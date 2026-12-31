// SPDX-License-Identifier: MIT
import { geluExact } from './wasm_ops.mjs';

const LANES=64, LAYERS=4, POSITIONS=448, PREFIX=4, STEPS=PREFIX+64-1;
const MAX_BATCH=32;
const typedArray=Object.getPrototypeOf(Float32Array.prototype);
const type=Object.getOwnPropertyDescriptor(typedArray,Symbol.toStringTag).get;
const lengthOf=Object.getOwnPropertyDescriptor(typedArray,'length').get;

function finite(data, n, name) {
  if (!(data instanceof Float32Array) || type.call(data)!=='Float32Array' ||
      data.length!==n || lengthOf.call(data)!==n)
    throw new RangeError('Invalid Whisper decoder '+name);
  for (let i=0;i<n;i++) if (!Number.isFinite(data[i]))
    throw new RangeError('Nonfinite Whisper decoder '+name);
}

// The layout is sized before any views are created. No other user of
// this stage's private SIMD memory can allocate over resident weights.
function layout(alloc, {heads,frames,vocab}, batch) {
  const d=heads*LANES, ff=4*d;
  function weight(name,...shape) {
    return alloc(shape.reduce((x,y)=>x*y), 'model.decoder.'+name, shape);
  }
  function norm(name) {
    return {gain:weight(name+'.weight',d), bias:weight(name+'.bias',d)};
  }
  function linear(name,k=d,n=d,bias=true) {
    return {w:weight(name+'.weight',n,k), b:bias ? weight(name+'.bias',n) : null};
  }
  function kv(stride) {
    return {stride,keys:alloc(stride*d),values:alloc(stride*d)};
  }
  function attention(name,stride) {
    return {
      norm:norm(name+'_layer_norm'), q:linear(name+'.q_proj'),
      k:linear(name+'.k_proj',d,d,false), v:linear(name+'.v_proj'), out:linear(name+'.out_proj'),
      ...kv(stride),
    };
  }
  const fixed={
    embedding:weight('embed_tokens.weight',vocab,d), position:weight('embed_positions.weight',POSITIONS,d),
    layers:Array.from({length:LAYERS},(_,i)=>{
      const p='layers.'+i+'.';
      return {self:attention(p+'self_attn',STEPS), cross:attention(p+'encoder_attn',frames),
        norm:norm(p+'final_layer_norm'), up:linear(p+'fc1',d,ff), down:linear(p+'fc2',ff,d)};
    }),
    final:norm('layer_norm'),
    // Shared between the eight K/V matrix projections in start().
    source:alloc(frames*d), projected:alloc(frames*d), panel:alloc(16*d),
    x:alloc(d), normalized:alloc(d), delta:alloc(d), wide:alloc(ff),
    q:alloc(d), k:alloc(d), v:alloc(d), context:alloc(d),
  };
  // Keep the original weight offsets and 16-byte aligned K/V slabs. Only
  // the trailing softmax and logit scratch moves when more rows are added.
  const rows=[fixed.layers];
  while (rows.length<batch) {
    rows.push(fixed.layers.map(layer=>({
      ...layer,
      self:{...layer.self,...kv(STEPS)},
      cross:{...layer.cross,...kv(frames)},
    })));
  }
  return {
    ...fixed,rows,
    scores:alloc(Math.max(frames,STEPS)), sums:alloc(4), logits:alloc(vocab),
  };
}

function prepare(ops,get,dims,batch) {
  const entries=[];
  let elements=0;
  layout((n,name,shape)=>{
    elements+=n;
    if (get && name) {
      const data=get(name,shape);
      finite(data,n,'parameter '+name);
      entries.push(data);
    }
  },dims,batch);
  // memory.grow detaches every old view but preserves the bytes. A null
  // reader on growth binds the resident weights without reloading them.
  ops._ensureBytes(elements*4);
  let offset=0, index=0;
  return layout((n,name)=>{
    const view=new Float32Array(ops.mem.buffer,offset,n);
    offset+=view.byteLength;
    if (get && name) view.set(entries[index++]);
    return view;
  },dims,batch);
}

// One query, all currently available keys. The causal mask is implicit in
// the active prefix length. At step t+1 the query sees keys 0 through t.
function softmax(p,sums,length,stride) {
  let max=-Infinity;
  for (let i=0;i<length;i++)max=Math.max(max,p[i]);
  // Keep the 1,500-way normalization in FP32 with shorter reduction chains.
  sums.fill(0);
  for (let i=0;i<length;i++) {
    p[i]=Math.exp(Math.fround((p[i]-max)/8));
    sums[i%4]+=p[i];
  }
  const sum=Math.fround(Math.fround(sums[0]+sums[1])+Math.fround(sums[2]+sums[3]));
  for (let i=0;i<length;i++)p[i]/=sum;
  // V is transposed with a fixed stride. Only self attention needs this
  // tail. Its corresponding future V slots were cleared on start().
  p.fill(0,length,stride);
}

function bind(ops,get,dims,counter) {
  if (typeof get!=='function') throw new TypeError('Whisper decoder requires a checkpoint reader');
  if (ops.isSimd!==true || ops.path!=='simd128' ||
      !['gemm_packed_f32','gemv_f32','layernorm_f32'].every(k=>typeof ops.e?.[k]==='function'))
    throw Error('Whisper decoder SIMD unavailable');
  const {heads,frames,vocab}=dims;
  const d=heads*LANES;
  let a=prepare(ops,get,dims,1);
  function prepareBatch(batch) {
    if (batch>a.rows.length) a=prepare(ops,null,dims,batch);
  }

  // The resident path invokes the actual shared core exports directly.
  // Count completed calls, preserving partial work on an exception.
  function run(name,...args) {
    ops.e[name](...args);
    counter.dispatches++;
  }
  function normalize({gain,bias}) {
    run('layernorm_f32',a.x.byteOffset,gain.byteOffset,bias.byteOffset,a.normalized.byteOffset,d,1e-5);
  }
  function linear({w,b},src,dst) {
    run('gemv_f32',w.byteOffset,src.byteOffset,dst.byteOffset,dst.length,src.length);
    if (b) for(let j=0;j<dst.length;j++)dst[j]+=b[j];
  }
  function residual() {
    for(let j=0;j<d;j++)a.x[j]+=a.delta[j];
  }

  function projectCross(cache,key) {
    const {w,b}=key ? cache.k : cache.v;
    run('gemm_packed_f32',w.byteOffset,a.source.byteOffset,a.projected.byteOffset,
        frames,d,d,a.panel.byteOffset);
    // K[head,time,lane] and V[head,lane,time] allow both attention
    // products to use contiguous SIMD dot products, even on odd lengths.
    for(let t=0;t<frames;t++) {
      if (key) {
        for(let h=0;h<heads;h++) {
          const base=t*d+h*LANES;
          cache.keys.set(a.projected.subarray(base,base+LANES),(h*frames+t)*LANES);
        }
      } else {
        for(let j=0;j<d;j++)cache.values[j*frames+t]=a.projected[t*d+j]+b[j];
      }
    }
    finite(key ? cache.keys : cache.values,d*frames,'cross projection');
  }

  function start(hidden,row) {
    a.source.set(hidden);
    for(const {self,cross} of a.rows[row]) {
      self.values.fill(0);
      projectCross(cross,true);
      projectCross(cross,false);
    }
  }

  function attend(cache,length) {
    const {keys,values,stride}=cache;
    linear(cache.q,a.normalized,a.q);
    for(let h=0;h<heads;h++) {
      const c=h*LANES, offset=c*stride*4;
      run('gemv_f32',keys.byteOffset+offset,a.q.byteOffset+c*4,a.scores.byteOffset,length,LANES);
      softmax(a.scores,a.sums,length,stride);
      run('gemv_f32',values.byteOffset+offset,a.scores.byteOffset,a.context.byteOffset+c*4,LANES,stride);
    }
    linear(cache.out,a.context,a.delta);
    residual();
  }

  function block({self,cross,norm,up,down},t) {
    normalize(self.norm);
    linear(self.k,a.normalized,a.k);
    linear(self.v,a.normalized,a.v);
    for(let h=0;h<heads;h++)
      self.keys.set(a.k.subarray(h*LANES,(h+1)*LANES),(h*STEPS+t)*LANES);
    for(let j=0;j<d;j++)self.values[j*STEPS+t]=a.v[j];
    attend(self,t+1);
    normalize(cross.norm);
    attend(cross,frames);
    normalize(norm);
    linear(up,a.normalized,a.wide);
    for(let j=0;j<a.wide.length;j++)a.wide[j]=geluExact(a.wide[j]);
    linear(down,a.wide,a.delta);
    residual();
  }

  function step(id,t,row,emit) {
    for(let j=0;j<d;j++)a.x[j]=a.embedding[id*d+j]+a.position[t*d+j];
    for(const layer of a.rows[row])block(layer,t);
    finite(a.x,d,'residual');
    // A discarded token still populates every K/V slot and validates the residual.
    if (!emit || t<PREFIX-1)return null;
    normalize(a.final);
    linear({w:a.embedding},a.normalized,a.logits);
    finite(a.logits,vocab,'logits');
    return a.logits.slice();
  }
  return {prepareBatch,start,step};
}

// Internal stage boundary. Tests use tiny matrices with the same four
// layers and the same SIMD instructions. Public dimensions are fixed.
export function decoderStage(ops,get,dims) {
  const counter={dispatches:0,submits:0};
  const next=new Int8Array(MAX_BATCH);
  let active,batch=1,ready=0;
  function reset(size) {
    batch=size;
    ready=0;
    next.fill(-1);
  }
  function close() {
    active=null;
    const owner=ops;
    ops=null;
    owner?.destroy();
  }
  function checked(fn,validation=false) {
    if (!ops) throw Error('Whisper decoder closed');
    try { return fn(); }
    catch (error) {
      // Single-row callers can correct invalid inputs before any work.
      // Never resume a partial multi-row initialization or a native fault.
      if (!validation || batch>1) {
        try { close(); } catch { /* Preserve the launch error. */ }
      }
      throw error;
    }
  }
  function checkRow(row) {
    if (!Number.isInteger(row) || row<0 || row>=batch) throw RangeError('Invalid Whisper decoder row');
  }
  function token(id,row,emit) {
    checked(()=>{
      checkRow(row);
      if (ready!==batch || next[row]<0) throw Error('Whisper decoder must start every row before step');
      if (next[row]>=STEPS) throw RangeError('Whisper decoder step limit');
      if (!Number.isInteger(id) || id<0 || id>=dims.vocab) throw RangeError('Invalid Whisper decoder token');
    },true);
    const logits=checked(()=>active.step(id,next[row],row,emit));
    next[row]++;
    return logits;
  }
  active=checked(()=>bind(ops,get,dims,counter));
  get=null;
  return {
    kvBatchLimit:MAX_BATCH,
    prepareBatch(size) {
      checked(()=>{
        if (![1,2,4,8,16,MAX_BATCH].includes(size)) throw RangeError('Invalid Whisper decoder batch');
        active.prepareBatch(size);
        reset(size);
      });
    },
    start(hidden,row=0) {
      // Unprepared starts, including the first after a batch, are B1.
      if (row===0 && ready===batch) reset(1);
      checked(()=>{
        checkRow(row);
        if (row!==ready) throw Error('Whisper decoder start out of order');
        finite(hidden,dims.frames*dims.heads*LANES,'hidden');
      },true);
      checked(()=>active.start(hidden,row));
      next[row]=0;
      ready++;
    },
    step(id,row=0) { return token(id,row,true); },
    advance(id,row=0) { return token(id,row,false); },
    work:()=>({...counter}),
    close,
  };
}

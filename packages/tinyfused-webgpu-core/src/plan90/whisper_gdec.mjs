// SPDX-License-Identifier: MIT
import { bindGroup, GpuWorkError, lostReason } from '../gpu_work.mjs';
import { CHUNK, STEPS, VOCAB, kernels } from './whisper_gdec_kernels.mjs';

const D = 384, F = 1536, AUDIO = 1500;
// The largest binding is one slice of the tied token table. The KV
// projection uses two padded 16 x 17 tiles of vec4<f32> per workgroup.
const chunkBytes = CHUNK*D*Float32Array.BYTES_PER_ELEMENT;
const decoderLimits = {
  maxBufferSize:chunkBytes,
  maxStorageBufferBindingSize:chunkBytes,
  maxComputeWorkgroupsPerDimension:Math.ceil(VOCAB/16),
  maxStorageBuffersPerShaderStage:Math.ceil(VOCAB/CHUNK)+3,
  maxComputeWorkgroupSizeX:256,
  maxComputeWorkgroupSizeY:8,
  maxComputeInvocationsPerWorkgroup:256,
  maxComputeWorkgroupStorageSize:2*16*17*16,
};
const typed = Object.getPrototypeOf(Float32Array.prototype);
const tag = Object.getOwnPropertyDescriptor(typed,Symbol.toStringTag).get;
const length = Object.getOwnPropertyDescriptor(typed,'length').get;
function check(value,n,name) {
  if (!(value instanceof Float32Array) || tag.call(value)!=='Float32Array' ||
      length.call(value)!==n || value.length!==n) throw Error('Invalid Whisper '+name);
  for (let i=0;i<n;i++) if (!Number.isFinite(value[i])) throw Error('Nonfinite Whisper '+name);
  return value;
}

// Scope only synchronous GPU commands. Other engines may be sharing the
// device while we await a pipeline, a completion fence or a mapped buffer.
async function scoped(device,commands) {
  let opened = 0;
  const pending = [];
  try {
    for (const kind of ['validation','out-of-memory','internal']) {
      device.pushErrorScope(kind);
      opened++;
    }
    pending.push(commands());
  } catch (e) {
    pending.push(Promise.reject(e));
  } finally {
    while (opened-- > 0) {
      try { pending.push(device.popErrorScope()); }
      catch (e) { pending.push(Promise.reject(e)); }
    }
  }
  const [result,...errors] = await Promise.allSettled(pending);
  if (result.status==='rejected') throw result.reason;
  for (const error of errors) {
    if (error.status==='rejected') throw error.reason;
    if (error.value) throw new GpuWorkError('Whisper decoder: '+error.value.message);
  }
  return result.value;
}

const devices = new WeakMap();
function watch(device) {
  if (!devices.has(device)) {
    const state = {pending:new Set()};
    function lost(reason) {
      state.failure = new GpuWorkError(reason);
      for (const reject of state.pending) reject(state.failure);
      state.pending.clear();
    }
    device.lost.then(info=>lost(lostReason(info)),()=>lost('Whisper device unavailable'));
    devices.set(device,state);
  }
  const state = devices.get(device);
  return async commands=>{
    if (state.failure) throw state.failure;
    let rejectLoss;
    const loss = new Promise((_,reject)=>{rejectLoss=reject;});
    state.pending.add(rejectLoss);
    try {
      const result = await Promise.race([scoped(device,commands),loss]);
      if (state.failure) throw state.failure;
      return result;
    } finally { state.pending.delete(rejectLoss); }
  };
}

function build(device,get,resources,pipelines) {
  const limits = device.limits, usage = GPUBufferUsage;
  const maxBytes = Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize ?? Infinity);
  let total = 0;
  function alloc(n,values=null,flags=usage.COPY_DST|usage.STORAGE) {
    const size = n*4;
    total += size;
    if (!(size<=maxBytes) || total>150*1024**2) throw Error('Whisper decoder buffer budget');
    const buf = device.createBuffer({size,usage:flags});
    resources.add(buf);
    if (values) device.queue.writeBuffer(buf,0,values);
    return buf;
  }
  const upload = values=>alloc(values.length,values);
  function param(key,shape) {
    const name = 'model.decoder.'+key;
    return check(get(name,shape),shape.reduce((a,b)=>a*b),name);
  }
  function norm(key) {
    return [upload(param(key+'.weight',[D])),upload(param(key+'.bias',[D]))];
  }
  function linear(key,n=D,k=D) {
    return [upload(param(key+'.weight',[n,k])),upload(param(key+'.bias',[n]))];
  }
  // The missing K bias is exactly zero in both kinds of attention.
  function packed(key,letters) {
    const w = new Float32Array(letters.length*D*D), b = new Float32Array(letters.length*D);
    for (let j=0;j<letters.length;j++) {
      const path = key+'.'+letters[j]+'_proj';
      w.set(param(path+'.weight',[D,D]),j*D*D);
      if (letters[j]!=='k') b.set(param(path+'.bias',[D]),j*D);
    }
    return [upload(w),upload(b)];
  }
  const init = [], body = [], finish = [], layers = [];
  function operation(key,buffers,x=1,y=1) {
    const pipeline = pipelines[key];
    const group = bindGroup(device,'Whisper decoder',{
      layout:pipeline.getBindGroupLayout(0),
      entries:buffers.map((buffer,binding)=>({binding,resource:resources.has(buffer)?{buffer}:buffer})),
    });
    return {pipeline,group,x,y};
  }
  function record(plan,...args) {
    return plan.push(operation(...args))-1;
  }
  const tied = param('embed_tokens.weight',[VOCAB,D]), chunks = [];
  for (let i=0;i<VOCAB;i+=CHUNK) chunks.push(upload(tied.subarray(i*D,Math.min(i+CHUNK,VOCAB)*D)));
  // Validate all positions, then upload only the prefix reachable by step().
  const positions = upload(param('embed_positions.weight',[448,D]).subarray(0,STEPS*D));
  const token = alloc(2), hidden = alloc(AUDIO*D);
  const x = alloc(D), qkv = alloc(3*D), attn = alloc(D), partial = alloc(6*16*17*4), ff = alloc(F);
  record(body,'embed',[...chunks,positions,token,x]);
  for (let i=0;i<4;i++) {
    const path = 'layers.'+i+'.', self = path+'self_attn', cross = path+'encoder_attn';
    const kv = alloc(AUDIO*2*D), cache = alloc(STEPS*2*D);
    const weights = packed(cross,'kv');
    record(init,'kv',[hidden,...weights,kv],12,24);

    record(body,'pre',[x,...norm(self+'_layer_norm'),...packed(self,'qkv'),qkv],3*D/16);
    const selfIndex = record(body,'self',[qkv,cache,attn,token],6);
    record(body,'out',[attn,...linear(self+'.out_proj'),x],D/16);
    record(body,'pre',[x,...norm(cross+'_layer_norm'),...linear(cross+'.q_proj'),qkv],D/16);
    const crossIndex = record(body,'cross',[qkv,kv,partial],6,16);
    layers.push({weights,cache,kv,selfIndex,crossIndex});
    record(body,'combine',[partial,attn],6);
    record(body,'out',[attn,...linear(cross+'.out_proj'),x],D/16);
    record(body,'ff1',[x,...norm(path+'final_layer_norm'),...linear(path+'fc1',F,D),ff],F/16);
    record(body,'ff2',[ff,...linear(path+'fc2',D,F),x],D/16);
  }
  const logits = alloc(VOCAB,null,usage.STORAGE|usage.COPY_SRC);
  const staging = alloc(VOCAB,null,usage.MAP_READ|usage.COPY_DST);
  record(finish,'norm',[x,...norm('layer_norm'),attn]);
  record(finish,'logits',[...chunks,attn,logits],Math.ceil(VOCAB/16));
  get = null;
  const rows = [{init,body,predict:body.concat(finish)}];
  // Both starts finish before any step. The input buffer is then free until
  // the next reset, so its first 1,646,592 bytes hold all eight self caches.
  // A full upload would overwrite both self caches. For a single restart,
  // reuse only the retired row's four slots (4 * 67 * 2 frames). Each
  // window is eight whole tiles. The last 36 frames of overlap are written
  // twice with identical inputs so the shader never runs past either view.
  function windows(row,size,targets) {
    const offset=row*4*size, bytes=512*D*4;
    const source={buffer:hidden,offset,size:bytes};
    return [0,512,AUDIO-512].map(base=>{
      const ops=targets.map(({weights,buffer})=>{
        const out={buffer,offset:base*2*D*4,size:2*bytes};
        return operation('kv',[source,...weights,out],12,8);
      });
      return {offset,base:base*D,ops};
    });
  }
  function grow() {
    const size = STEPS*2*D*4;
    if (size%(limits.minStorageBufferOffsetAlignment ?? 256) || 2*layers.length*size>hidden.size)
      throw Error('Whisper decoder cache layout');
    for (const {cache} of layers) {
      resources.delete(cache);
      cache.destroy();
      total -= cache.size;
    }
    const init2 = [], body2 = body.slice(), targets = [[],[]];
    for (const [i,{weights,selfIndex,crossIndex}] of layers.entries()) {
      const kv = alloc(AUDIO*2*D);
      record(init2,'kv',[hidden,...weights,kv],12,24);
      targets[0].push({weights,buffer:layers[i].kv});
      targets[1].push({weights,buffer:kv});
      body2[crossIndex] = operation('cross',[qkv,kv,partial],6,16);
      for (const [row,plan] of [body,body2].entries()) {
        const slot = {buffer:hidden,offset:(row*layers.length+i)*size,size};
        plan[selfIndex] = operation('self',[qkv,slot,attn,token],6);
      }
    }
    rows[0].predict = body.concat(finish);
    rows.push({init:init2,body:body2,predict:body2.concat(finish)});
    rows.forEach((plan,row)=>{
      plan.createWindows=()=>windows(row,size,targets[row]);
    });
    layers.length = 0;
  }
  return {rows,grow,token,hidden,logits,staging};
}

async function read(staging) {
  await staging.mapAsync(GPUMapMode.READ,0,4*VOCAB);
  try {
    const range = staging.getMappedRange(0,4*VOCAB);
    return check(new Float32Array(range).slice(),VOCAB,'logits');
  } finally { staging.unmap(); }
}

/** FP32 Whisper Tiny decoder. start resets the valid self-attention prefix
 * to zero, so later queries can never see rows from the preceding input. */
export async function createWhisperGpuDecoder(device,get) {
  const limits = device.limits;
  for (const [key,minimum] of Object.entries(decoderLimits)) {
    const value = limits?.[key];
    if (!Number.isSafeInteger(value) || value<minimum)
      throw new RangeError('Whisper decoder exceeds WebGPU device limits');
  }
  const checked = watch(device), resources = new Set();
  const positions = [-1,-1];
  let graph, pending, needsSecond = false, closed = false, active, dispatches = 0, submits = 0;
  function dispose() {
    closed = true;
    graph = null;
    const owned = [...resources], failures = [];
    resources.clear();
    for (const buf of owned) {
      try { buf.destroy(); } catch (e) { failures.push(e); }
    }
    return failures;
  }
  try {
    const entries = await checked(()=>Promise.all(Object.entries(kernels).map(async ([name,code])=>{
      const label = 'p90_whisper_gdec_'+name;
      const module = device.createShaderModule({label,code});
      const pipeline = await device.createComputePipelineAsync({
        label,layout:'auto',compute:{module,entryPoint:'main'},
      });
      return [name,pipeline];
    })));
    graph = await checked(()=>build(device,get,resources,Object.fromEntries(entries)));
    get = null;
  } catch (e) { dispose(); throw e; }

  function available() {
    if (closed) throw Error('Whisper decoder closed');
    if (active) throw Error('Whisper decoder busy');
  }
  function prepareBatch(B) {
    available();
    if (B!==1 && B!==2) throw RangeError('Invalid Whisper GPU batch');
    positions.fill(-1);
    needsSecond = B===2;
    if (B===1 || graph.rows.length===2 || pending) return;
    // Allocate and bind synchronously. Drain deferred GPU scope errors under
    // the busy guard before the first upload or submission.
    let failed;
    pending = checked(()=>{
      try { graph.grow(); }
      catch (error) { failed={error}; throw error; }
    }).then(()=>null,error=>({error}));
    if (failed) { pending = null; dispose(); throw failed.error; }
  }
  function issue(plan,input,offset,data,predict) {
    device.queue.writeBuffer(input,offset,data);
    const enc = device.createCommandEncoder({label:'p90_whisper_gdec'});
    const pass = enc.beginComputePass();
    let count = 0;
    for (const {pipeline,group,x,y} of plan) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(x,y,1);
      count++;
    }
    pass.end();
    if (predict) enc.copyBufferToBuffer(graph.logits,0,graph.staging,0,4*VOCAB);
    const commands = enc.finish();
    try { device.queue.submit([commands]); }
    catch (cause) { throw new GpuWorkError('Whisper decoder submit failed',{cause}); }
    dispatches += count;
    submits++;
  }
  async function schedule(row,nextPosition,commands,partial=false) {
    let done;
    active = new Promise(resolve=>{done=resolve;});
    try {
      if (pending) {
        const failed = await pending;
        pending = null;
        if (failed) throw failed.error;
      }
      const target = graph.rows[row];
      // Drain deferred bind group errors before touching an existing KV row.
      if (partial && !target.windows) target.windows = await checked(target.createWindows);
      const result = await checked(()=>commands(target));
      // Commit the active prefix before releasing the busy guard.
      positions[row] = nextPosition;
      if (row===1) needsSecond = false;
      return result;
    } catch (e) { dispose(); throw e; }
    finally { active=null; done(); }
  }
  function submit(row,plan,input,data,nextPosition,partial=false) {
    return schedule(row,nextPosition,target=>{
      const predict = plan === target.predict;
      if (partial) {
        for (const {offset,base,ops} of target.windows)
          issue(ops,input,offset,data.subarray(base,base+512*D),false);
      } else issue(plan,input,0,data,predict);
      return predict ? read(graph.staging) : device.queue.onSubmittedWorkDone();
    },partial);
  }

  // Private to a last-logit session. Keep each token upload immediately
  // before its own submit: all steps share a single token buffer. Mapping
  // the last projection waits for every preceding command on this queue.
  async function prefill(tokens,row=0,attempt=()=>{}) {
    available();
    if (needsSecond || (row!==0 && row!==1) || positions[row]!==0)
      throw Error('Whisper prefill requires a fresh prefix');
    if (tag.call(tokens)!=='Int32Array' || length.call(tokens)<4 || length.call(tokens)>STEPS)
      throw RangeError('Invalid Whisper token sequence');
    const ids = new Int32Array(tokens);
    for (const id of ids)
      if (id<0 || id>=VOCAB) throw RangeError('Invalid Whisper token');
    return schedule(row,ids.length,target=>{
      const pair = new Uint32Array(2);
      for (let j=0;j<ids.length;j++) {
        const last = j===ids.length-1;
        pair[0] = ids[j];
        pair[1] = j;
        attempt();
        issue(last ? target.predict : target.body,graph.token,0,pair,last);
      }
      return read(graph.staging);
    });
  }

  async function start(hidden,row=0) {
    available();
    if (row!==0 && !(row===1 && needsSecond && positions[0]===0))
      throw RangeError('Invalid Whisper start order');
    check(hidden,AUDIO*D,'hidden');
    if (row===0) positions.fill(-1);
    await submit(row,graph.rows[row].init,graph.hidden,pending ? new Float32Array(hidden) : hidden,0);
  }
  async function restart(hidden,row) {
    available();
    if (row!==0 && row!==1) throw RangeError('Invalid Whisper row');
    if (needsSecond || positions[0]<4 || positions[0]!==positions[1] || !graph.rows[1])
      throw Error('Whisper restart requires two aligned prefixes');
    check(hidden,AUDIO*D,'hidden');
    // Take ownership across deferred validation. Only native subarrays
    // of this fixed-length snapshot may be used for bounded uploads.
    await submit(row,null,graph.hidden,new Float32Array(hidden),0,true);
  }
  async function consumeToken(id,row,wantLogits) {
    available();
    if (needsSecond) throw Error('Whisper decoder requires both starts before stepping');
    if (row!==0 && row!==1) throw RangeError('Invalid Whisper row');
    const position = positions[row];
    if (position<0 || position>=STEPS) throw Error('Whisper decoder position outside active prefix');
    if (!Number.isInteger(id) || id<0 || id>=VOCAB) throw RangeError('Invalid Whisper token');
    const predict = wantLogits && position>=3;
    const plan = graph.rows[row];
    const result = await submit(row,predict ? plan.predict : plan.body,graph.token,
                                new Uint32Array([id,position]),position+1);
    return predict ? result : null;
  }
  function step(id,row=0) { return consumeToken(id,row,true); }
  // An intermediate prefix token updates the same KV, even beyond the prompt.
  function advance(id,row=0) { return consumeToken(id,row,false); }
  async function close() {
    closed = true;
    if (active) await active;
    const failed = pending && await pending;
    pending = null;
    const failures = dispose();
    if (failed) throw failed.error;
    if (failures.length) throw new AggregateError(failures,'Whisper buffer cleanup failed');
  }
  return {kvBatchLimit:2,prepareBatch,start,restart,step,advance,prefill,work:()=>({dispatches,submits}),close};
}

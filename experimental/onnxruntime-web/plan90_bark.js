// SPDX-License-Identifier: MIT
// One original ONNX session per stage. Sampling and windowing belong to the caller.
import { Unsupported } from './onnx.js';
import { attachedRecord } from './session_adapter.js';
import { tensor } from './tensor_data.js';

const cache = Array.from({length:12},(_,i)=>['key_'+i,'value_'+i]).flat();
const stages = new Map([
  ['semantic',[771997232,'56787726ceb1123f5b0996a108d624d3f2e58254fe298cc7a57e04fa13d6619b']],
  ['coarse',[417315923,'032bef33ae2a34457b6007fc91d967216cfbd66bf0066a85a61b6074cd4ee164']],
  ['fine',[369027759,'494e60ba4b79aa6887a2f083f82553d1c8e77dba7d975cde7a14ffd5689d9617']],
  ['codec',[33936348,'32f33f3cd136495fa79558992868b171725dba931a000f6c11611a06808d859a']],
]);

export function barkProfile(stage) {
  if (!stages.has(stage)) throw new TypeError('Expected semantic, coarse, fine or codec');
  const [size,digest] = stages.get(stage);
  return {family:'llm_tts',version:'1.31.1',size,digest,barkSmall:stage};
}

const sessions = new WeakMap();
export function barkSmallWork(session) {
  const state = attachedRecord(sessions, session);
  if (state) return {...state.counts};
}

function names(stage) {
  if (stage === 'codec') return [['codes'],['audio']];
  if (stage === 'fine') return [['ids','codebook'],['logits']];
  const inputs = stage === 'semantic' ? ['ids','history'] : ['ids'];
  return [[...inputs,...cache.map(k=>'past_'+k)],['logits',...cache.map(k=>'present_'+k)]];
}
function same(actual,expected,field) {
  return Array.isArray(actual) && actual.length === expected.length &&
    expected.every((name,i)=>name === field(actual,i));
}

// Snapshot every public tensor at admission. In particular, past need not be
// the previous result, and callers may dispose or reuse it during the await.
function capture(feeds, stage, count, {Tensor,field,cpuTensorCopy}) {
  if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype || Reflect.ownKeys(feeds).length !== count)
    return;
  const dim = (key,i) => field(field(field(feeds,key),'dims'),i);
  function integers(key,shape,min,max) {
    const x = cpuTensorCopy(Tensor,field(feeds,key),shape,true);
    if (x && x.every(id=>id>=min && id<=max)) return x;
  }
  const B = dim(stage === 'codec' ? 'codes' : 'ids',0);
  if (![1,2,4,8,16,32].includes(B)) return;
  if (stage === 'codec') {
    const T = dim('codes',2);
    if (!Number.isInteger(T) || T<1 || T>240) return;
    const codes = integers('codes',[B,8,T],0,1023);
    if (codes) return {B,T,codes};
    return;
  }
  if (stage === 'fine') {
    const codebook = integers('codebook',[1],1,7);
    const ids = integers('ids',[B,1024,8],0,1055);
    if (codebook && ids) return {B,ids,codebook:codebook[0]};
    return;
  }
  const S = dim('ids',1), P = dim('past_key_0',2);
  if (!Number.isInteger(S) || !Number.isInteger(P) || S<1 || P<0 || P+S>1024) return;
  const semantic = stage === 'semantic';
  const ids = integers('ids',[B,S],0,semantic ? 129599 : 12095);
  if (!ids) return;
  const data = {B,S,P,ids,past:[]};
  if (semantic) {
    data.history = integers('history',[B,S],-1,129599);
    if (!data.history) return;
  }
  for (const key of cache) {
    const x = cpuTensorCopy(Tensor,field(feeds,'past_'+key),[B,12,P,64]);
    if (!x) return;
    data.past.push(x);
  }
  return data;
}

// A queued call can still be declined before launch. Rebuild only from
// the private snapshot, including the zero-length initial key/value cache.
function originalFeeds(Tensor, stage, {B,S,P,T,ids,history,past,codes,codebook}) {
  const ints = (values,dims) => new Tensor('int32',values,dims);
  if (stage === 'codec') return {codes:ints(codes,[B,8,T])};
  if (stage === 'fine') return {ids:ints(ids,[B,1024,8]),codebook:ints(Int32Array.of(codebook),[1])};
  const feeds = {ids:ints(ids,[B,S])};
  if (stage === 'semantic') feeds.history = ints(history,[B,S]);
  for (const [i,key] of cache.entries())
    feeds['past_'+key] = new Tensor('float32',past[i],[B,12,P,64]);
  return feeds;
}

function outputs(stage,{B,S,P,T},value,{Tensor,cpuStorage,field}) {
  const count = stage === 'fine' || stage === 'codec' ? 1 : 2;
  if (!value || typeof value !== 'object' || Reflect.ownKeys(value).length !== count)
    throw Error('Invalid Bark outputs');
  // Callers can mutate each returned tensor independently. Disjoint slices
  // are valid and need no copy, even if the engine used one large allocation.
  const views = [];
  function fp32(name,data,dims) {
    if (!cpuStorage(data,Float32Array)) throw Error('Invalid Bark '+name+' storage');
    if (views.some(x=>x.buffer === data.buffer && x.byteOffset < data.byteOffset + data.byteLength &&
        data.byteOffset < x.byteOffset + x.byteLength)) throw Error('Invalid overlapping Bark outputs');
    views.push(data);
    return tensor(Tensor,name,data,dims);
  }
  if (stage === 'codec') return {audio:fp32('audio',field(value,'audio'),[B,T*320])};
  const logits = field(value,'logits');
  if (stage === 'fine') return {logits:fp32('logits',logits,[B,1024,1056])};
  const width = stage === 'semantic' ? 10048 : 12096;
  const result = {logits:fp32('logits',logits,[B,width])};
  const present = field(value,'present');
  if (!Array.isArray(present) || present.length !== cache.length) throw Error('Invalid Bark KV outputs');
  for (const [i,key] of cache.entries()) {
    const name = 'present_'+key;
    result[name] = fp32(name,field(present,i),[B,12,P+S,64]);
  }
  return result;
}

const keys = ['dispatches','submits','runs'];
function counters(runner,state,gpu,field) {
  function read() {
    const raw = runner.work();
    const counts = {};
    for (const key of keys) counts[key] = field(raw,key);
    if (Reflect.ownKeys(raw).length !== keys.length ||
        keys.some(k=>!Number.isSafeInteger(counts[k]) || counts[k]<state.counts[k]))
      throw Error('Invalid Bark work');
    return counts;
  }
  function idle() {
    const now = read();
    if (keys.some(k=>now[k]!==state.counts[k])) throw Error('Unexpected Bark work before dispatch');
  }
  function observe() {
    const before = state.counts;
    const after = state.counts = read();
    if (after.runs !== before.runs+1 || after.dispatches === before.dispatches ||
        (gpu ? after.submits === before.submits : after.submits !== 0))
      throw Error('Invalid Bark work delta');
  }
  return {idle,observe};
}

function route({stage,runner,session,checks,env,device,io,backend,count}) {
  let pending = Promise.resolve(), failed = false;
  async function execute(data, admission) {
    if (failed) throw Error('Bark session failed');
    if (io.revalidate(admission)) return;
    if (backend === 'webgpu' && await env.webgpu.device !== device) throw Error('Bark device changed');
    checks.idle();
    if (io.revalidate(admission)) return;
    const {B,S,P,T} = data;
    let value;
    try {
      value = await runner.run(data);
    } catch (error) {
      try { checks.observe(); } catch { /* Preserve the original error and any partial work. */ }
      throw error;
    }
    checks.observe();
    if (backend === 'webgpu' && await env.webgpu.device !== device) throw Error('Bark device changed');
    return outputs(stage,{B,S,P,T},value,io);
  }
  return {
    backend,
    beginCall(n) { return io.expectFeeds(session,n,'Plan-90 Bark Small '); },
    readInputs(feeds, _plan, _Tensor, decline) {
      try {
        const data = capture(feeds,stage,count,io);
        if (data) return data;
      } catch { /* Let the original session report invalid tensors. */ }
      return decline('invalid feeds');
    },
    // Even a GPU refusal after entering the runner is terminal.
    replay:{allowed:()=>false, feeds:(Tensor,data)=>originalFeeds(Tensor,stage,data)},
    run(data, admission) {
      const current = pending.then(()=>execute(data, admission));
      pending = current.then(()=>{},()=>{failed=true;});
      return current;
    },
    dispose:()=>runner.close(),
  };
}

export async function barkPlan(core,profile,session,backend,env,bytes,io) {
  const stage = profile.barkSmall;
  const [inputs,expected] = names(stage);
  let matched = false;
  try {
    matched = bytes.byteLength === profile.size && same(session.inputNames,inputs,io.field) &&
      same(session.outputNames,expected,io.field) && await io.matchesSnapshot(bytes,profile.digest,io.revalidate);
  } catch (error) {
    if (error instanceof Unsupported) throw error;
    // Missing metadata or an unreadable graph cannot establish the pin.
  }
  if (!matched) throw new Unsupported('Plan-90 graph mismatch');
  io.ensureEligible(io.revalidate);
  const gpu = backend === 'webgpu';
  let runner;
  try {
    if (env.wasm.numThreads !== 1 || env.wasm.proxy) throw Error('Unsupported Bark environment');
    const device = gpu ? await env.webgpu.device : undefined;
    if (gpu && !device) throw Error('Missing ORT device');
    io.ensureEligible(io.revalidate);
    runner = gpu ? await core.createBarkSmallWebGpu(device,bytes,stage) :
      await core.createBarkSmallWasm(bytes,stage);
    if (typeof runner?.run !== 'function' || typeof runner.close !== 'function' ||
        (gpu && await env.webgpu.device !== device)) throw Error('Invalid Bark runner or device');
    const state = {counts:{dispatches:0,submits:0,runs:0}};
    const checks = counters(runner,state,gpu,io.field);
    checks.idle();
    sessions.set(session,state);
    return route({stage,runner,session,checks,env,device,io,backend,count:inputs.length});
  } catch (error) {
    try { await runner?.close(); } catch { /* Preserve the setup refusal. */ }
    if (error instanceof Unsupported) throw error;
    throw new Unsupported('Plan-90 Bark Small '+backend+' setup failed');
  }
}

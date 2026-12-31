// SPDX-License-Identifier: MIT
import { attachedRecord, sessionAdapter } from './session_adapter.js';
import { Unsupported } from './onnx.js';
import { tensor } from './tensor_data.js';

const path = 'ss_flow_img_dit_L_16l8_fp16.safetensors';
const label = 'Plan-90 TRELLIS SSFlow ';
const graphMismatch = 'Plan-90 graph mismatch';
const weightsMismatch = 'Plan-90 external weights mismatch';
const requirements = 'requires one thread, one provider and the original externalData options';
const invalidOptions = label+requirements;

export function ssflowProfile() {
  return {family:'trellis3d',version:'1.31.1',ssflow:{
    graphs:[
      {size:363237,digest:'39f0733f75e1e72e6b2ac058321d31326e26989f6e608ca894fc9bd43e580178',dynamic:false},
      {size:363241,digest:'2ba29f468dc1918e3e51737ea42ad883a1c14148433ce4ec6eafbf01738a31a8',dynamic:true},
    ],
    weights:{size:1130770840,digest:'96dc6bfd4136fd950af564dd16b4ae533c9ba6af8f26c670646b2a9f2789b1db'},
  }};
}

const sessions = new WeakMap();
export function trellisSsflowWork(session) {
  const state = attachedRecord(sessions, session);
  if (state) return {...state.counts};
}

// Select before the first await. The shared session adapter copies the
// graph. One private copy of the external file goes to both providers.
function admit(ort,model,options,profile,io) {
  if (io.disabled()) return 'disabled: TINYFUSED_DISABLE';
  if (ort.env?.versions?.web !== profile.version)
    return 'unsupported ONNX Runtime Web version, expected '+profile.version;
  if (ort.env.wasm.numThreads !== 1 || ort.env.wasm.proxy) return invalidOptions;
  const {graphs,weights} = profile.ssflow;
  if (!io.cpuStorage(model,Uint8Array) || !graphs.some(g=>g.size===model.byteLength))
    return graphMismatch;
  const snapshot = io.provider(options);
  if (snapshot?.graphOptimizationLevel !== 'all') return invalidOptions;
  const file = io.onlyEntry(io.field(options,'externalData'));
  if (!io.fields(file,Object.prototype,2) || io.field(file,'path') !== path) return invalidOptions;
  const raw = io.field(file,'data');
  if (!io.cpuStorage(raw,Uint8Array) || raw.byteLength !== weights.size) return weightsMismatch;
  snapshot.externalData = [{path,data:new Uint8Array(raw)}];
  return {snapshot};
}

function names(list,expected,field) {
  return Array.isArray(list) && list.length === expected.length &&
    expected.every((name,i)=>field(list,i)===name);
}

function supported(env,version) {
  return env.versions?.web === version && env.wasm.numThreads === 1 && !env.wasm.proxy;
}

async function verify(session,bytes,weights,graph,digest,io) {
  let reason = graphMismatch;
  try {
    if (names(session.inputNames,['x','t','cond'],io.field) &&
        names(session.outputNames,['output'],io.field) &&
        await io.matchesSnapshot(bytes,graph.digest,io.revalidate)) {
      io.ensureEligible(io.revalidate);
      reason = weightsMismatch;
      if (await io.matchesSnapshot(weights,digest,io.revalidate)) return;
    }
  } catch (error) {
    if (error instanceof Unsupported) throw error;
    // Missing metadata or unreadable bytes cannot establish either pin.
  }
  throw new Unsupported(reason);
}

function capture(feeds,dynamic,Tensor,io) {
  if (!io.fields(feeds,Object.prototype,3)) return;
  const main = io.field(feeds,'x');
  const B = io.field(io.field(main,'dims'),0);
  if (!(dynamic ? [1,2,4,8,16,32].includes(B) : B===1)) return;
  const x = io.cpuTensorCopy(Tensor,main,[B,8,16,16,16]);
  const t = io.cpuTensorCopy(Tensor,io.field(feeds,'t'),[B]);
  if (!x || !t) return;
  const cond = io.cpuTensorCopy(Tensor,io.field(feeds,'cond'),[B,1374,1024]);
  if (cond) return {B,x,t,cond};
}

const keys = ['dispatches','submits','runs'];
function counters(state,runner,gpu,field) {
  function read() {
    const raw = runner.work(), now = {};
    for (const key of keys) now[key] = field(raw,key);
    if (Reflect.ownKeys(raw).length !== keys.length ||
        keys.some(k=>!Number.isSafeInteger(now[k]) || now[k]<state.counts[k]))
      throw Error('Invalid SSFlow work');
    return now;
  }
  function idle() {
    const now = read();
    if (keys.some(k=>now[k]!==state.counts[k])) throw Error('Unexpected SSFlow work before dispatch');
  }
  function observe() {
    const before = state.counts;
    const after = state.counts = read();
    if (after.runs !== before.runs+1 || after.dispatches === before.dispatches ||
        (gpu ? after.submits === before.submits : after.submits !== 0))
      throw Error('Invalid SSFlow work delta');
  }
  return {idle,observe};
}

function route({runner,backend,device,env,Tensor,dynamic,io,session,checks,version}) {
  let tail = Promise.resolve(), failed = false;
  async function execute(data, admission) {
    if (failed) throw Error('SSFlow session failed');
    if (io.revalidate(admission)) return;
    if (device && await env.webgpu.device !== device) throw Error('SSFlow device changed');
    checks.idle();
    if (io.revalidate(admission)) return;
    const B = data.B;
    let value;
    try {
      value = await runner.run(data);
    } catch (error) {
      try { checks.observe(); } catch { /* Preserve the original failure and any partial work. */ }
      throw error;
    }
    checks.observe();
    if (device && await env.webgpu.device !== device) throw Error('SSFlow device changed');
    if (!io.cpuStorage(value,Float32Array)) throw Error('Invalid SSFlow output storage');
    return {output:tensor(Tensor,'output',value,[B,8,16,16,16])};
  }
  return {
    backend,
    beginCall(n) { return io.expectFeeds(session,n,label); },
    readInputs(feeds, _plan, _Tensor, decline) {
      try {
        if (!supported(env,version)) return decline(requirements);
        const data = capture(feeds,dynamic,Tensor,io);
        if (data) return data;
      } catch { /* Delegate uninspectable tensors unchanged. */ }
      return decline('invalid feeds');
    },
    replay:{
      allowed:()=>false,
      feeds(Tensor,{B,x,t,cond}) {
        return {
          x:new Tensor('float32',x,[B,8,16,16,16]),
          t:new Tensor('float32',t,[B]),
          cond:new Tensor('float32',cond,[B,1374,1024]),
        };
      },
    },
    run(data, admission) {
      const current = tail.then(()=>execute(data, admission));
      tail = current.then(()=>{},()=>{failed=true;});
      return current;
    },
    dispose:()=>runner.close(),
  };
}

async function open({core,session,backend,env,Tensor,bytes,weights,dynamic,io,device,version}) {
  const gpu = backend === 'webgpu';
  let runner;
  try {
    if (!supported(env,version) || (gpu && (!device || await env.webgpu.device !== device)))
      throw Error('SSFlow environment changed');
    io.ensureEligible(io.revalidate);
    runner = gpu ? await core.createTrellisSsflowWebGpu(device,bytes,weights) :
      await core.createTrellisSsflowWasm(bytes,weights);
    if (typeof runner?.run !== 'function' || typeof runner.close !== 'function' || !supported(env,version) ||
        (gpu && await env.webgpu.device !== device)) throw Error('Invalid SSFlow runner or device');
    const state = {counts:{dispatches:0,submits:0,runs:0}};
    const checks = counters(state,runner,gpu,io.field);
    checks.idle();
    sessions.set(session,state);
    io.activate(session);
    return route({runner,backend,device,env,Tensor,dynamic,io,session,checks,version});
  } catch (error) {
    try { await runner?.close(); } catch { /* Keep the setup refusal. */ }
    if (error instanceof Unsupported) throw error;
    throw new Unsupported(label+backend+' setup failed');
  }
}

export function ssflowSessions(ort,core,profile,io) {
  function beforeCreate(model,options) {
    try { return admit(ort,model,options,profile,io); }
    catch { return invalidOptions; }
  }
  // Each selection closes over its own options, even for concurrent creates.
  function select(_,size,options) {
    const graph = profile.ssflow.graphs.find(g=>g.size===size);
    const weights = options.externalData[0].data;
    async function compile(bytes,session,backend,env,Tensor) {
      // ORT may assign a fresh device per session. Pin this one before the
      // large asynchronous weight digest and check it again before setup.
      let device;
      try { if (backend === 'webgpu') device = await env.webgpu.device; }
      catch { throw new Unsupported(label+'webgpu setup failed'); }
      io.ensureEligible(io.revalidate);
      await verify(session,bytes,weights,graph,profile.ssflow.weights.digest,io);
      io.ensureEligible(io.revalidate);
      return open({core,session,backend,env,Tensor,bytes,weights,dynamic:graph.dynamic,
        io,device,version:profile.version});
    }
    compile.threads = 1;
    return {backend:options.executionProviders[0],compile};
  }
  return sessionAdapter(ort,()=>undefined,select,undefined,beforeCreate,{
    revalidate:io.revalidate, options:invalidOptions, setup:label+'setup failed',
  });
}

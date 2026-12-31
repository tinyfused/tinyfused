// SPDX-License-Identifier: MIT
import { bindGroup, GpuWorkError, lostReason } from '../gpu_work.mjs';
import { tiledMatmulWGSL } from '../wgsl/matmul_core.mjs';

const INPUT = 3 * 800 * 618, OUTPUT = 105, BYTES = OUTPUT * 4;
// The largest live stem grid is 400*309*64 floats. Reuse explicitly named
// buffers via dest. The session owns one page's buffers regardless of batch.
const MAX_BUFFER = 32 * 1024 * 1024, MAX_PAGE = 256 * 1024 * 1024;
const positive = n => Number.isSafeInteger(n) && n > 0;
const typed = Object.getPrototypeOf(Float32Array.prototype);
const tag = Object.getOwnPropertyDescriptor(typed, Symbol.toStringTag).get;
const length = Object.getOwnPropertyDescriptor(typed, 'length').get;
function fp32(x, n) {
  return x instanceof Float32Array && tag.call(x) === 'Float32Array' &&
    length.call(x) === n && x.length === n;
}

// Keep HF [N,K] weights. The shared portable core transposes four rows
// in workgroup memory. Guard both its next-K prefetch and M=15/500 tails.
function projection(m, k, n, ep) {
  const tile = m <= 32 || n <= 32 ? 'small' : 'large';
  const residual = ep === 'BIAS_RESIDUAL_ADD';
  const biased = 'v + bias[col/4u]';
  const output = residual ? biased + ' + resid[idx]' : ep === 'BIAS_RELU' ? 'max(' + biased + ', vec4f())' : biased;
  const core = tiledMatmulWGSL({
    T:'f32', tile, K:k+'u',
    rowA:(r,c)=>'loadX('+r+','+c+')',
    b:{layout:'nk',row:(r,c)=>'loadW('+r+','+c+')'},
  });
  const code = `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> w: array<vec4f>;
@group(0) @binding(2) var<storage,read> bias: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y: array<vec4f>;
${residual ? '@group(0) @binding(4) var<storage,read> resid: array<vec4f>;' : ''}
fn loadX(row:u32,col:u32) -> vec4f {
  if (row >= ${m}u || col >= ${k}u) { return vec4f(); }
  return x[row * ${k/4}u + col/4u];
}
fn loadW(row:u32,col:u32) -> vec4f {
  if (row >= ${n}u || col >= ${k}u) { return vec4f(); }
  return w[row * ${k/4}u + col/4u];
}
fn st4(row:u32,col:u32,v:vec4f) {
  if (row >= ${m}u || col >= ${n}u) { return; }
  let idx = row * ${n/4}u + col/4u;
  y[idx] = ${output};
}
${core.shared}
@compute @workgroup_size(${core.workgroupSize.join(',')})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) loc: vec3u,
        @builtin(local_invocation_index) lid: u32) {
  let row0 = wid.y * ${core.BM}u;
  let col0 = wid.x * ${core.BN}u;
  ${core.body}
}`;
  return {code, grid:[Math.ceil(n/core.BN), Math.ceil(m/core.BM), 1]};
}

// The ORT device is shared. Never hold an error scope across an await,
// including when building a pipeline or waiting for the result to map.
async function checked(device, commands) {
  const pending = [];
  let opened = 0;
  try {
    for (const kind of ['validation','out-of-memory','internal']) {
      device.pushErrorScope(kind);
      opened++;
    }
    pending.push(commands());
  } catch (error) {
    pending.push(Promise.reject(error));
  } finally {
    while (opened-- > 0) {
      try { pending.push(device.popErrorScope()); }
      catch (error) { pending.push(Promise.reject(error)); }
    }
  }
  const [out, ...checks] = await Promise.allSettled(pending);
  if (out.status === 'rejected') throw out.reason;
  for (const check of checks) {
    if (check.status === 'rejected') throw check.reason;
    if (check.value) throw new GpuWorkError('Table GPU error: ' + check.value.message);
  }
  return out.value;
}

async function compile(device, build, buffers) {
  const limits = device.limits;
  const dim = Math.min(65535, limits.maxComputeWorkgroupsPerDimension);
  const maxBytes = Math.min(MAX_BUFFER, limits.maxStorageBufferBindingSize, limits.maxBufferSize ?? MAX_BUFFER);
  if (!positive(dim) || !positive(maxBytes)) throw Error('Invalid Table device limits');
  const usage = GPUBufferUsage;
  const storage = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
  const steps = [], kernels = new Map(), pipelines = new Map();
  let total = 0, recording = true;
  function allocate(n, values, flags) {
    const bytes = 4*n;
    if (!recording || !positive(n) || bytes > maxBytes || total + bytes > MAX_PAGE ||
        (values !== null && (!ArrayBuffer.isView(values) || values.length !== n || values.byteLength !== bytes)))
      throw Error('Invalid Table allocation or device budget exceeded');
    const buffer = device.createBuffer({size:bytes, usage:flags, mappedAtCreation:values !== null});
    buffers.add(buffer);
    total += bytes;
    if (values !== null) {
      try {
        new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer, values.byteOffset, bytes));
      } finally { buffer.unmap(); }
    }
    return buffer;
  }
  const alloc = (n,values=null) => allocate(n,values,storage);
  function shader(code, bufs, grid) {
    if (!recording || typeof code !== 'string' || !code.trim() || /\b(f16|vec[234]h|mat[234]x[234]h)\b/.test(code) ||
        !Array.isArray(bufs) || !bufs.length || bufs.length > (limits.maxStorageBuffersPerShaderStage ?? 8) ||
        !Array.isArray(grid) || grid.length !== 3)
      throw Error('Invalid Table shader or dispatch');
    // Validate the copies. Array.every on a sparse descriptor skips holes.
    const step = {code, bufs:[...bufs], grid:[...grid]};
    if (!step.bufs.every(b=>buffers.has(b)) || !step.grid.every(d=>positive(d) && d <= dim))
      throw Error('Invalid Table bindings or grid');
    steps.push(step);
  }
  function point(bufs,count,body,types=bufs.map(()=>'f32'),prefix='') {
    if (!positive(count) || count > 0xffffffff || bufs.length > 8 || types.length !== bufs.length ||
        typeof body !== 'string' || !body.trim() || bufs.slice(0,-1).includes(bufs.at(-1)))
      throw Error('Invalid Table point operation');
    const groups = Math.ceil(count/64), gy = Math.ceil(groups/dim), gx = Math.ceil(groups/gy);
    if (gy > dim || gx * gy * 64 > 2**32) throw Error('Invalid Table point grid');
    const vars = bufs.map((_,i)=>{
      const access = i===bufs.length-1 ? 'read_write' : 'read';
      return `@group(0) @binding(${i}) var<storage,${access}> ${'abcdefgh'[i]}:array<${types[i]}>;`;
    }).join('\n');
    shader(`${vars}
${prefix}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let i = id.y * ${gx*64}u + id.x;
  if (i < ${count}u) { ${body} }
}`,bufs,[gx,gy,1]);
  }
  function linear(x,w,b,rows,k,n,ep='BIAS',res=null,dest=null) {
    const holds = (buf,count) => buffers.has(buf) && buf.size >= count*4;
    const residual = ep === 'BIAS_RESIDUAL_ADD';
    if (!recording || ![rows,k,n].every(positive) || k%4 || n%16 ||
        !fp32(w,k*n) || !fp32(b,n) || !holds(x,rows*k) ||
        (!residual && ep !== 'BIAS' && ep !== 'BIAS_RELU') || (residual ? !holds(res,rows*n) : res !== null) ||
        (dest !== null && (!holds(dest,rows*n) || dest === x || dest === res)))
      throw Error('Invalid Table linear layer');
    const y = dest ?? alloc(rows*n);
    const key = [rows,k,n,ep].join('/');
    if (!kernels.has(key)) kernels.set(key,projection(rows,k,n,ep));
    const {code,grid} = kernels.get(key);
    const args = [x,alloc(k*n,w),alloc(n,b),y];
    if (residual) args.push(res);
    shader(code,args,grid);
    return y;
  }
  const bindings = await checked(device,()=>{
    try {
      const {input,result} = build({gpu:true,alloc,shader,point,linear}) ?? {};
      if (!buffers.has(input) || input.size !== INPUT*4 || !buffers.has(result) ||
          result.size !== BYTES || !steps.some(s=>s.bufs.includes(input)) || steps.at(-1)?.bufs.at(-1) !== result)
        throw Error('Invalid Table graph IO or empty graph');
      const staging = allocate(OUTPUT,null,usage.MAP_READ | usage.COPY_DST);
      return {input,result,staging};
    } finally { recording=false; }
  });
  const codes = [...new Set(steps.map(s=>s.code))];
  await checked(device,()=>Promise.all(codes.map(async(code,i)=>{
    const label='p90_table_'+i;
    const module=device.createShaderModule({code,label});
    pipelines.set(code,await device.createComputePipelineAsync({label,layout:'auto',compute:{module,entryPoint:'main'}}));
  })));
  const plan=await checked(device,()=>steps.map(({code,bufs,grid})=>{
    const pipeline=pipelines.get(code);
    const group=bindGroup(device,'Table',{
      layout:pipeline.getBindGroupLayout(0),
      entries:bufs.map((buffer,binding)=>({binding,resource:{buffer}})),
    });
    return {pipeline,group,grid};
  }));
  return {...bindings,plan};
}

async function read(staging) {
  await staging.mapAsync(GPUMapMode.READ,0,BYTES);
  try {
    const bytes=staging.getMappedRange(0,BYTES);
    if (bytes.byteLength!==BYTES) throw new GpuWorkError('Truncated Table readback');
    const result=new Float32Array(bytes).slice();
    if (!result.every(Number.isFinite)) throw new GpuWorkError('Nonfinite Table result');
    return result;
  } finally { staging.unmap(); }
}

// A long-lived shared device must not retain closed sessions in lost.then().
const devices = new WeakMap();
function watch(device) {
  let state=devices.get(device);
  if (!state) {
    state={waiters:new Set()};
    function lost(message) {
      state.error=new GpuWorkError(message);
      for (const reject of state.waiters) reject(state.error);
      state.waiters.clear();
    }
    device.lost.then(info=>lost(lostReason(info)),()=>lost('Table device loss status unavailable'));
    devices.set(device,state);
  }
  return state;
}

// Do not rely on a pending map or pipeline promise resolving after loss.
// Remove the waiter as soon as the operation finishes on a live device.
async function untilLost(state,fn) {
  if (state.error) throw state.error;
  let fail;
  const unavailable=new Promise((_,reject)=>{fail=reject;});
  state.waiters.add(fail);
  try {
    const result=await Promise.race([fn(),unavailable]);
    if (state.error) throw state.error;
    return result;
  } finally { state.waiters.delete(fail); }
}

export async function createTableGraph(device,build) {
  const loss=watch(device), buffers=new Set();
  let graph, active, closed=false, dispatches=0, submits=0;
  function dispose() {
    closed=true;
    graph=null;
    // Detach ownership before calling device wrappers. A destroy failure
    // must not mask an uncertain submit or make a failed run replayable.
    const owned=[...buffers], errors=[];
    buffers.clear();
    for (const buffer of owned) {
      try { buffer.destroy(); } catch (error) { errors.push(error); }
    }
    return errors;
  }
  try {
    graph=await untilLost(loss,()=>compile(device,build,buffers));
  } catch (error) {
    dispose();
    throw error;
  }

  async function run(image) {
    if (closed) throw Error('Table graph closed');
    if (active) throw Error('Table graph busy');
    if (!fp32(image,INPUT)) throw Error('Invalid Table FP32 input');
    for (let i=0;i<INPUT;i++) if (!Number.isFinite(image[i])) throw Error('Nonfinite Table input');
    let done;
    active=new Promise(resolve=>{done=resolve;});
    try {
      return await untilLost(loss,()=>checked(device,()=>{
        device.queue.writeBuffer(graph.input,0,image);
        const encoder=device.createCommandEncoder({label:'p90_table_page'});
        const pass=encoder.beginComputePass();
        for (const {pipeline,group,grid} of graph.plan) {
          pass.setPipeline(pipeline);
          pass.setBindGroup(0,group);
          pass.dispatchWorkgroups(...grid);
        }
        pass.end();
        encoder.copyBufferToBuffer(graph.result,0,graph.staging,0,BYTES);
        const command=encoder.finish();
        // A queue wrapper can forward commands and then throw. Never retry
        // or report a successful submission if that outcome is unknown.
        try { device.queue.submit([command]); }
        catch (cause) { throw new GpuWorkError('Table submit failed',{cause}); }
        dispatches+=graph.plan.length;
        submits++;
        return read(graph.staging);
      }));
    } catch (error) {
      dispose();
      throw error;
    } finally { active=null; done(); }
  }
  async function close() {
    closed=true;
    if (active) await active;
    const errors=dispose();
    if (errors.length===1) throw errors[0];
    if (errors.length>1) throw new AggregateError(errors,'Table buffer cleanup failed');
  }
  return {run,close,work:()=>({dispatches,submits})};
}

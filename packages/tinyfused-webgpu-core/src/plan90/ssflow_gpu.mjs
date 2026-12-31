// SPDX-License-Identifier: MIT
import { GpuWorkError } from '../gpu_work.mjs';
import { CONDITION, IMAGE, kernels, recordSsflow } from './ssflow_gpu_plan.mjs';
import {
  bindBuffers, checkGpuLimits, compileKernelMap, createDeviceChecker, createGpuSession,
} from './ssflow_session.mjs';

function checkLimits(l) {
  const err = () => new GpuWorkError('SSFlow GPU limits');
  if (!(Math.min(l.maxBufferSize, l.maxStorageBufferBindingSize) >= (1 << 26))) throw err();
  checkGpuLimits(l, [
    ['maxComputeWorkgroupsPerDimension', 32768],
    ['maxComputeInvocationsPerWorkgroup', 256, 256],
    ['maxComputeWorkgroupSizeX', 256, 256],
    ['maxComputeWorkgroupSizeY', 16, 256],
    ['maxComputeWorkgroupStorageSize', 8192, 16384],
    ['maxStorageBuffersPerShaderStage', 4, 8],
    ['maxUniformBufferBindingSize', 64, 16384],
  ], err);
}

function createSsflowBuilder(device, get, owned, pipes) {
  const usage = GPUBufferUsage, steps = [], params = new Map();
  function buffer(size, flags, data) {
    const buf = device.createBuffer({ size, usage: flags | usage.COPY_DST });
    owned.add(buf);
    if (data) device.queue.writeBuffer(buf, 0, data);
    return buf;
  }
  function storage(count, copy = false, data) {
    return buffer(count * 4, usage.STORAGE | (copy ? usage.COPY_SRC : 0), data);
  }
  function weight(name, ...shape) {
    const a = get(name, shape);
    if (!(a instanceof Float32Array) || a.length !== shape.reduce((x, y) => x * y))
      throw Error('Invalid SSFlow tensor ' + name);
    return storage(a.length, false, a);
  }
  function uniform(words) {
    const key = words.join(',');
    if (!params.has(key)) params.set(key, buffer(words.byteLength, usage.UNIFORM, words));
    return params.get(key);
  }
  function add(key, buffers, grid) {
    const pipe = pipes.get(key);
    steps.push({ pipe, group: bindBuffers(device, key, pipe, buffers), grid });
  }
  return { buffer, storage, weight, uniform, add, steps };
}

async function setup(device, get, freqs, owned, checked) {
  checkLimits(device.limits);
  if (!(freqs instanceof Float32Array) || freqs.length !== 128 || !freqs.every(Number.isFinite))
    throw Error('Invalid SSFlow frequency table');
  const pipes = await checked(() => compileKernelMap(device, 'p90_ssflow_', Object.entries(kernels)));
  const builder = createSsflowBuilder(device, get, owned, pipes);
  const plan = await checked(() => recordSsflow(builder, freqs));
  // Drain staged weight uploads at every block boundary. The only
  // queue.submit calls and dispatches are in the actual forward.
  for (let i = 0; i < 24; i++) {
    await checked(() => {
      plan.block(i);
      return device.queue.onSubmittedWorkDone();
    });
  }
  return checked(() => {
    plan.finish();
    const staging = builder.buffer(IMAGE * 4, GPUBufferUsage.MAP_READ);
    return { image: plan.image, t: plan.t, cond: plan.cond, steps: builder.steps, staging };
  });
}

async function row(device,g,work,input,b,output){
  for(const [key,n] of [['x',IMAGE],['t',1],['cond',CONDITION]]){
    const buffer=key==='x'?g.image:g[key];
    device.queue.writeBuffer(buffer,0,input[key].subarray(b*n,(b+1)*n));
  }
  const encoder=device.createCommandEncoder({label:'p90_ssflow_row'});
  const pass=encoder.beginComputePass();
  for(const {pipe,group,grid} of g.steps){
    pass.setPipeline(pipe);
    pass.setBindGroup(0,group);
    work.dispatches++;
    pass.dispatchWorkgroups(...grid);
  }
  pass.end();
  const bytes=IMAGE*4;
  encoder.copyBufferToBuffer(g.image,0,g.staging,0,bytes);
  const command=encoder.finish();
  work.submits++;
  device.queue.submit([command]);
  await g.staging.mapAsync(GPUMapMode.READ,0,bytes);
  try{
    const data=g.staging.getMappedRange(0,bytes);
    if(data.byteLength!==bytes)throw Error('Short SSFlow readback');
    const words=new Float32Array(data);
    if(!words.every(Number.isFinite))throw Error('Non-finite SSFlow output');
    output.set(words,b*IMAGE);
  }finally{g.staging.unmap();}
}

// The session snapshots and checks values. Reject shape errors here too,
// before a short write can leave data from a previous row in scratch.
function valid({B,x,t,cond}){
  const floats=(a,n)=>a instanceof Float32Array&&a.length===B*n;
  return [1,2,4,8,16,32].includes(B)&&floats(x,IMAGE)&&floats(t,1)&&floats(cond,CONDITION);
}

export async function createSsflowGpu(device, get, freqs) {
  const owned = new Set(), checked = createDeviceChecker(device, 'SSFlow GPU'), work = { dispatches: 0, submits: 0 };
  const session = createGpuSession({
    label: 'SSFlow GPU', owned,
    setup: () => setup(device, get, freqs, owned, checked),
    validate: (_, input) => { if (!valid(input)) throw RangeError('Invalid SSFlow GPU geometry'); },
    execute: async (graph, input) => {
      const output = new Float32Array(IMAGE * input.B);
      for (let b = 0; b < input.B; b++) await checked(() => row(device, graph, work, input, b, output));
      return output;
    },
  });
  try { await session.init(); }
  finally { get = null; }
  return { run: session.run, close: session.close, work: () => ({ ...work }) };
}

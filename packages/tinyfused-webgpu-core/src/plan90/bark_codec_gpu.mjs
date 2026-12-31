// SPDX-License-Identifier: MIT
import { bindGroup } from '../gpu_work.mjs';
import { barkCodecLayout } from './bark_codec_layout.mjs';
import { lstm, mono, packTaps, projection, rvq, skip } from './bark_codec_gpu_kernels.mjs';
import { compileKernelMap, createDeviceChecker, destroyOwnedBuffers } from './ssflow_session.mjs';

const MAX_FRAMES = 240, HOP = 320;

function shaders(layout) {
  const sources = {
    rvq, lstm, mono, skip,
    first: projection(layout.first, 1, 1),
    project: projection({ ci: 512, co: 2048, k: 1 }, 1, 1),
  };
  let scale = 1;
  for (const [i, { stride, up, conv1, conv2, shortcut }] of layout.blocks.entries()) {
    sources['up' + i] = projection(up, scale, stride);
    scale *= stride;
    sources['bottleneck' + i] = projection(conv1, scale, 1, 'bottleneck');
    sources['branch' + i] = projection(conv2, scale, 1);
    sources['shortcut' + i] = projection(shortcut, scale, 1, 'residual');
  }
  return sources;
}

function createCodecAllocator(device, buffers) {
  const usage = GPUBufferUsage;
  function alloc(count, flags = usage.STORAGE) {
    const size = count * 4;
    if (size > device.limits.maxBufferSize ||
        ((flags & usage.STORAGE) && size > device.limits.maxStorageBufferBindingSize))
      throw RangeError('Bark codec buffer exceeds device limits');
    const buffer = device.createBuffer({ size, usage: flags });
    buffers.add(buffer);
    return buffer;
  }
  function upload(values) {
    const buf = alloc(values.length, usage.STORAGE | usage.COPY_DST);
    device.queue.writeBuffer(buf, 0, values);
    return buf;
  }
  return { alloc, upload };
}

function build(device, layout, pipelines, buffers) {
  const usage = GPUBufferUsage;
  const { alloc, upload } = createCodecAllocator(device, buffers);

  // Three time-major arenas suffice. The largest activation is the last
  // residual stage [240 * 320, 32], regardless of the total batch size.
  const activation=MAX_FRAMES*HOP*32;
  const a=alloc(activation), b=alloc(activation), c=alloc(activation);
  const gates=alloc(MAX_FRAMES*2048), cell=alloc(512);
  const frames=alloc(1,usage.UNIFORM|usage.COPY_DST);
  const codes=alloc(8*MAX_FRAMES,usage.STORAGE|usage.COPY_DST);
  const audio=alloc(MAX_FRAMES*HOP,usage.STORAGE|usage.COPY_SRC);
  const staging=alloc(MAX_FRAMES*HOP,usage.COPY_DST|usage.MAP_READ);
  const books=alloc(8*1024*128,usage.STORAGE|usage.COPY_DST);
  for(const [i,book] of layout.books.entries())device.queue.writeBuffer(books,i*book.byteLength,book);

  const plan=[];
  function group(pipeline,args){
    return bindGroup(device,'Bark codec',{
      layout:pipeline.getBindGroupLayout(0),
      entries:args.map((item,binding)=>({binding,resource:buffers.has(item)?{buffer:item}:item})),
    });
  }
  function record(name,args,x,scale,rows=1,z=1){
    const pipeline=pipelines[name];
    plan.push({pipeline,group:group(pipeline,args),x,scale,rows,z});
  }
  function conv(name,layer,src,dst,scale,stride=1,residual){
    const args=[src,upload(packTaps(layer,stride)),upload(layer.b),dst,frames];
    if(residual)args.push(residual);
    record(name,args,Math.ceil(layer.co/32),scale,16,stride);
  }
  record('rvq',[codes,books,a,frames],1,1);
  conv('first',layout.first,a,b,1);

  // The second layer consumes the entire first hidden sequence before
  // overwriting it. At t=0 no previous hidden or cell value is read.
  for(const [index,{w,r,b:bias}] of layout.lstm.entries()){
    conv('project',{ci:512,co:2048,k:1,w,b:bias.subarray(0,2048)},index?c:b,gates,1);
    const recurrent=upload(r), rb=upload(bias.subarray(2048));
    const steps=Array.from({length:MAX_FRAMES},(_,t)=>group(pipelines.lstm,[
      {buffer:gates,size:(t+1)*2048*4},recurrent,rb,c,cell,
    ]));
    plan.push({pipeline:pipelines.lstm,steps});
  }
  record('skip',[b,c,a],1,1);
  let scale=1;
  for(const [i,{stride,up,conv1,conv2,shortcut}] of layout.blocks.entries()){
    // Keep the unactivated upsample in b for the linear shortcut. The
    // bottleneck uses ELU on both sides and the sum feeds the next ELU.
    conv('up'+i,up,a,b,scale,stride);
    scale*=stride;
    conv('bottleneck'+i,conv1,b,a,scale);
    conv('branch'+i,conv2,a,c,scale);
    conv('shortcut'+i,shortcut,b,a,scale,1,c);
  }
  record('mono',[a,upload(packTaps(layout.last)),upload(layout.last.b),audio,frames],1,HOP,64);
  return {plan,frames,codes,audio,staging};
}

async function read(staging,bytes){
  await staging.mapAsync(GPUMapMode.READ,0,bytes);
  try {
    const data=staging.getMappedRange(0,bytes);
    if(data.byteLength!==bytes)throw Error('Bark codec readback length');
    return new Float32Array(data).slice();
  }
  finally { staging.unmap(); }
}

function validCodecInput({ B, T, codes }) {
  const dimsOk = Number.isInteger(T) && T >= 1 && T <= MAX_FRAMES && [1, 2, 4, 8, 16, 32].includes(B);
  return dimsOk && codes instanceof Int32Array && codes.length === B * 8 * T && codes.every(i => i >= 0 && i < 1024);
}

function dispatchCodecRow(device, graph, work, T, values) {
  const { plan, codes, frames, audio, staging } = graph;
  device.queue.writeBuffer(codes, 0, values);
  device.queue.writeBuffer(frames, 0, Uint32Array.of(T));
  const encoder = device.createCommandEncoder({ label: 'p90_bark_codec' });
  const pass = encoder.beginComputePass();
  const dispatch = (group, x, y, z) => {
    pass.setBindGroup(0, group);
    work.dispatches++;
    pass.dispatchWorkgroups(x, y, z);
  };
  for (const op of plan) {
    pass.setPipeline(op.pipeline);
    if (op.steps) {
      for (let i = 0; i < T; i++) dispatch(op.steps[i], 64, 1, 1);
    } else dispatch(op.group, op.x, Math.ceil(T * op.scale / op.rows), op.z);
  }
  pass.end();
  const bytes = T * HOP * 4;
  encoder.copyBufferToBuffer(audio, 0, staging, 0, bytes);
  const commands = encoder.finish();
  work.submits++;
  device.queue.submit([commands]);
  return read(staging, bytes);
}

export async function createBarkCodecGpu(device, get) {
  const guard = createDeviceChecker(device, 'Bark codec'), buffers = new Set();
  const work = { dispatches: 0, submits: 0 };
  let graph;
  function close() {
    graph = null;
    const failures = destroyOwnedBuffers(buffers);
    if (failures.length) throw new AggregateError(failures, 'Bark codec release failed');
  }
  try {
    const layout = barkCodecLayout(get);
    get = null;
    const pipes = await guard(() => compileKernelMap(device, 'p90_bark_codec_', Object.entries(shaders(layout))));
    graph = await guard(() => build(device, layout, Object.fromEntries(pipes), buffers));
  } catch (error) {
    try { close(); } catch { /* Preserve setup failure. */ }
    throw error;
  }

  async function run(input) {
    if (!graph) throw Error('Bark codec closed');
    if (!validCodecInput(input)) throw RangeError('Invalid Bark codec input');
    const { B, T, codes } = input;
    const audio = new Float32Array(B * T * HOP);
    for (let b = 0; b < B; b++) {
      const values = codes.subarray(b * T * 8, (b + 1) * T * 8);
      audio.set(await guard(() => dispatchCodecRow(device, graph, work, T, values)), b * T * HOP);
    }
    return { audio };
  }
  return { run, work: () => ({ ...work }), close };
}

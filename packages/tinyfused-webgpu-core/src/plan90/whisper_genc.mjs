// SPDX-License-Identifier: MIT
// One openai/whisper-tiny row from the original FP32 checkpoint.
import { CommandBatch } from '../runtime.mjs';
import { GpuWorkError } from '../gpu_work.mjs';
import { flashAttnKernel, flashAttnParams } from '../wgsl/flash_attn.mjs';
import { p90ElemSpec, p90LinearSpec, p90NormSpec } from '../wgsl/plan90_ops.mjs';
import { bindBuffers, createDeviceChecker, createGpuSession } from './ssflow_session.mjs';

const T = 3000, MELS = 80, S = 1500, D = 384, N = S*D;
const GELU = 3, BYTES = N*4;
const typed = Object.getPrototypeOf(Float32Array.prototype);
const tag = Object.getOwnPropertyDescriptor(typed, Symbol.toStringTag).get;
const length = Object.getOwnPropertyDescriptor(typed, 'length').get;
function finite(x,n,name) {
  if (!(x instanceof Float32Array) || tag.call(x) !== 'Float32Array' || length.call(x) !== n || x.length !== n)
    throw new TypeError('Invalid Whisper FP32 '+name);
  for (let i=0;i<n;i++) if (!Number.isFinite(x[i])) throw new RangeError('Nonfinite Whisper '+name);
  return x;
}

// Expand exactly three taps in HF [out, in, tap] order. The mel is NCL,
// but the first projection already writes time-major rows for the second.
// Left and right padding are explicit, including the final partial grid.
const windows = {
  name:'whisper_conv_windows_f32', entryPoint:'main',
  code:`
struct Params { channels:u32, width:u32, stride:u32, rows:u32 };
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(16,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let c=id.x;
  let row=id.y;
  if (c>=p.channels || row>=p.rows) { return; }
  let dst=(row*p.channels+c)*3u;
  for (var tap=0u; tap<3u; tap++) {
    let t=i32(row*p.stride+tap)-1;
    var value=0.0;
    if (t>=0 && t<i32(p.width)) {
      let idx=select(u32(t)*p.channels+c, c*p.width+u32(t), p.stride==1u);
      value=x[idx];
    }
    y[dst+tap]=value;
  }
}`,
};

function checkWhisperLimits(limits) {
  const maxBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  const bad = !(maxBytes >= 4 * BYTES && limits.maxComputeWorkgroupsPerDimension >= N / 64) ||
    limits.maxComputeInvocationsPerWorkgroup < 256 || limits.maxComputeWorkgroupSizeX < 256 ||
    limits.maxComputeWorkgroupSizeY < 8 || limits.maxComputeWorkgroupStorageSize < 8192 ||
    limits.maxStorageBuffersPerShaderStage < 4;
  if (bad) throw new RangeError('Whisper encoder exceeds WebGPU device limits');
}

function record(device, get, owned) {
  const usage = GPUBufferUsage;
  checkWhisperLimits(device.limits);

  function alloc(count,flags=usage.STORAGE,values=null) {
    const buffer=device.createBuffer({size:count*4,usage:flags,mappedAtCreation:values!==null});
    owned.add(buffer);
    if (values!==null) {
      const View=flags===usage.UNIFORM ? Uint32Array : Float32Array;
      try { new View(buffer.getMappedRange()).set(values); }
      finally { buffer.unmap(); }
    }
    return buffer;
  }
  const weights = (name,shape) => finite(get('model.encoder.'+name,shape),shape.reduce((x,y)=>x*y),'weight '+name);
  const store = data => alloc(data.length,usage.STORAGE,data);
  const weight = (name,...shape) => store(weights(name,shape));
  const input=alloc(MELS*T,usage.STORAGE|usage.COPY_DST);
  const staging=alloc(N,usage.COPY_DST|usage.MAP_READ);
  // Reuse the two stem workspaces as normalized states / attention context
  // and packed QKV / MLP activations. The two residuals need no extra copies.
  const x=alloc(N), out=alloc(N,usage.STORAGE|usage.COPY_SRC);
  const mid=alloc(2*N), large=alloc(4*N);
  const steps=[], uniforms=new Map();
  function add(spec,params,buffers,grid) {
    const key=params.join(',');
    if (!uniforms.has(key)) uniforms.set(key,alloc(params.length,usage.UNIFORM,new Uint32Array(params)));
    steps.push({spec,buffers:[uniforms.get(key),...buffers],grid});
  }

  const tiled=p90LinearSpec({tiled:true,biasLast:true});
  const plus=p90ElemSpec(), ln=p90NormSpec();
  const eps=new Uint32Array(new Float32Array([1e-5]).buffer)[0];
  const flash=flashAttnKernel({headDim:64,layout:'tokens',mask:false,precision:'f32',br:64,bc:16});
  const params=flashAttnParams({S,Hq:6,headDim:64,
    tokens:{qRow:3*D,kvRow:3*D,oRow:D,qOff:0,kOff:D,vOff:2*D}});
  const tokens=new Uint32Array(flash.pack(params));

  // K is divisible by 16 and N by 64 at every projection, including the
  // flattened convolution windows. The tiled shader masks the last M tile.
  function linear(a,w,b,y,m,k,n,act=0) {
    add(tiled,[m,k,n,n,k,1,act,0],[a,w,b,y],[n/tiled.tileN,Math.ceil(m/tiled.tileM),1]);
  }
  function norm(a,prefix,y) {
    const w=weight(prefix+'.weight',D), b=weight(prefix+'.bias',D);
    add(ln,[S,D,0,3,eps,0,0,0],[a,w,b,y],[S,1,1]);
  }
  function residual(a,b,y) {
    // op=1 ignores C. Bind a read-only alias rather than a dummy buffer.
    add(plus,[N,1,0,0,0,0,0,0x3f800000],[a,b,b,y],[N/64,1,1]);
  }
  function conv(a,name,c,stride,y) {
    const rows=T/stride;
    add(windows,[c,T,stride,rows],[a,large],[Math.ceil(c/16),Math.ceil(rows/8),1]);
    linear(large,weight(name+'.weight',D,c,3),weight(name+'.bias',D),y,rows,3*c,D,GELU);
  }
  conv(input,'conv1',MELS,1,mid);
  conv(mid,'conv2',D,2,out);
  residual(out,weight('embed_positions.weight',S,D),x);

  for (let layer=0;layer<4;layer++) {
    const p='layers.'+layer+'.';
    norm(x,p+'self_attn_layer_norm',mid);
    // Concatenate output rows once. Whisper has no k_proj.bias.
    const qkv=new Float32Array(3*D*D), bias=new Float32Array(3*D);
    for (const [j,key] of ['q','k','v'].entries()) {
      const prefix=p+'self_attn.'+key+'_proj.';
      qkv.set(weights(prefix+'weight',[D,D]),j*D*D);
      if (key!=='k') bias.set(weights(prefix+'bias',[D]),j*D);
    }
    linear(mid,store(qkv),store(bias),large,S,D,3*D);
    add(flash,tokens,[large,large,large,mid],flash.dispatch(params));
    linear(mid,weight(p+'self_attn.out_proj.weight',D,D),weight(p+'self_attn.out_proj.bias',D),out,S,D,D);
    residual(x,out,mid);
    norm(mid,p+'final_layer_norm',x);
    linear(x,weight(p+'fc1.weight',4*D,D),weight(p+'fc1.bias',4*D),large,S,D,4*D,GELU);
    linear(large,weight(p+'fc2.weight',D,4*D),weight(p+'fc2.bias',D),out,S,4*D,D);
    residual(mid,out,x);
  }
  norm(x,'layer_norm',out);
  return {input,out,staging,steps};
}

async function setup(device, get, owned, checked) {
  const { input, out, staging, steps } = await checked(() => record(device, get, owned));
  const specs = [...new Set(steps.map(s => s.spec))];
  const pipelines = await checked(() => Promise.all(specs.map(async spec => {
    const module = device.createShaderModule({ label: spec.name, code: spec.code });
    const pipe = await device.createComputePipelineAsync({
      label: spec.name, layout: 'auto', compute: { module, entryPoint: spec.entryPoint },
    });
    return [spec, pipe];
  })));
  const compiled = new Map(pipelines);
  const plan = await checked(() => steps.map(({ spec, buffers, grid }) => {
    const pipe = compiled.get(spec);
    return { pipe, group: bindBuffers(device, spec.name, pipe, buffers), grid };
  }));
  return { input, out, staging, plan };
}

async function read(staging) {
  await staging.mapAsync(GPUMapMode.READ, 0, BYTES);
  try {
    const data = staging.getMappedRange(0, BYTES);
    if (data.byteLength !== BYTES) throw new GpuWorkError('Truncated Whisper hidden states');
    return finite(new Float32Array(data).slice(), N, 'hidden states');
  } finally { staging.unmap(); }
}

export async function createWhisperGpuEncoder(device, get) {
  const owned = new Set(), checked = createDeviceChecker(device, 'Whisper encoder');
  let dispatches = 0, submits = 0;
  const session = createGpuSession({
    label: 'Whisper encoder', owned,
    setup: () => setup(device, get, owned, checked),
    validate: (_, mel) => { finite(mel, MELS * T, 'mel'); },
    execute: (graph, mel) => checked(() => {
      device.queue.writeBuffer(graph.input, 0, mel);
      const batch = new CommandBatch(device, { label: 'whisper_encoder_f32' });
      try {
        for (const { pipe, group, grid } of graph.plan) batch.dispatch(pipe, group, grid);
        batch.copy(graph.out, 0, graph.staging, 0, BYTES);
        const stats = batch.submit();
        dispatches += stats.dispatches;
        submits += stats.submits;
      } finally { batch.discard(); }
      return read(graph.staging);
    }),
  });
  try { await session.init(); }
  finally { get = null; }
  return { run: session.run, close: session.close, work: () => ({ dispatches, submits }) };
}

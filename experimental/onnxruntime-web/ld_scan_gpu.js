// SPDX-License-Identifier: MIT
import { bind, checked } from './gpu.js';
import { managed } from './gpu_lifetime.js';
import { accepted } from './gpu_refusal.js';

const samples = 510 * 480, harmonics = 9;
const dims = [1, harmonics, samples], bytes = harmonics * samples * 4;

// Each harmonic keeps its own FP32
// recurrence. Grouping adjacent samples would change the phase rounding.
const code = `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) g:vec3<u32>){
  var s=0.0;
  let start=g.x*${samples}u;
  for(var i=0u;i<${samples}u;i++){
    s+=x[start+i];
    y[start+i]=s;
  }
}`;

function fullWindow(shape) {
  return shape?.length === dims.length && dims.every((dim, i) => shape[i] === dim);
}

function inputBuffer(tensor) {
  if (!fullWindow(tensor?.dims) || tensor.location !== 'gpu-buffer' || tensor.type !== 'float32')
    throw Error('Loudr-1 scan requires a GPU float32 tensor [1,9,244800]');
  const buffer = tensor.gpuBuffer;
  if (!(buffer?.size >= bytes) || !(buffer.usage & GPUBufferUsage.STORAGE))
    throw Error('Invalid Loudr-1 scan storage buffer');
  return buffer;
}

function submit(device, pipeline, job) {
  const input = inputBuffer(job.input);
  return checked(device, () => {
    job.output = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const group = bind(device, pipeline, [input, job.output]);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(harmonics, 1, 1);
    pass.end();
    device.queue.submit([encoder.finish()]);
  });
}

function result(ort, buffer) {
  return ort.Tensor.fromGpuBuffer(buffer, {
    dataType: 'float32',
    dims: dims.slice(),
    dispose: () => buffer.destroy(),
  });
}

export async function scan(ort) {
  const device = await ort.env.webgpu.device;
  const plan = await managed(device, async () => {
    const module = await checked(device, () => device.createShaderModule({ code }));
    let pipeline = await accepted(device.createComputePipelineAsync({
      label: 'tinyfused.loudr1.scan.fp32.9x244800',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    }));
    return {
      predict: job => submit(device, pipeline, job),
      dispose() { pipeline = undefined; },
    };
  });

  // Keep the output reachable until both validation and the device-loss
  // check finish. Only a successfully constructed tensor takes ownership.
  return {
    async predict(input) {
      const job = { input };
      try {
        await plan.predict(job);
        return result(ort, job.output);
      } catch (error) {
        job.output?.destroy();
        throw error;
      }
    },
    dispose: plan.dispose,
  };
}

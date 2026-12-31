// SPDX-License-Identifier: MIT
import { qualifiedAdapter } from './vad_batch.js';
import { ownDevice, lostReason } from './tf_status.js';
import { sileroProgram } from './vad_shader.js';

async function checked(device, submit) {
  const scopes = ['internal', 'out-of-memory', 'validation'];
  for (const kind of scopes) device.pushErrorScope(kind);
  let result, errors, failure;
  try {
    result = submit();
  } catch (error) {
    failure = error;
  } finally {
    errors = Promise.all(scopes.map(() => device.popErrorScope()));
  }
  const error = (await errors).find(Boolean);
  if (failure) throw failure;
  if (error) throw new Error(error.message);
  return result;
}

function upload(device, values) {
  const buffer = device.createBuffer({
    size: values.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true,
  });
  try {
    new Float32Array(buffer.getMappedRange()).set(values);
    buffer.unmap();
    return buffer;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}

async function prepare(device, branch) {
  const { code, weights } = sileroProgram(branch);
  const module = device.createShaderModule({ code, label: 'Silero VAD' });
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto', compute: { module, entryPoint: 'main' },
  });
  const buffer = await checked(device, () => upload(device, weights));
  return { pipeline, buffer };
}

function submit(device, plan, args, size, batch) {
  const entries = [plan.buffer, args.input, args.result].map((buffer, binding) => ({
    binding, resource: { buffer },
  }));
  const bindings = device.createBindGroup({ layout: plan.pipeline.getBindGroupLayout(0), entries });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(plan.pipeline);
  pass.setBindGroup(0, bindings);
  pass.dispatchWorkgroups(batch);
  pass.end();
  encoder.copyBufferToBuffer(args.result, 0, args.read, 0, size);
  device.queue.submit([encoder.finish()]);
}

async function runStep(device, plan, samples, state, batch) {
  const values = new Float32Array(samples.length + state.length);
  values.set(samples);
  values.set(state, samples.length);
  const size = (batch + state.length) * 4;
  const args = {};
  try {
    await checked(device, () => {
      args.input = upload(device, values);
      args.result = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      args.read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      submit(device, plan, args, size, batch);
    });
    await args.read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(args.read.getMappedRange());
    return { output: data.slice(0, batch), stateN: data.slice(batch) };
  } finally {
    for (const buffer of Object.values(args)) buffer.destroy();
  }
}

export async function createSileroGPU(model, onLost = () => {}) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!qualifiedAdapter(adapter?.info)) return null;
  return ownDevice(adapter, {}, async device => {
    const plans = {};
    for (const rate of [8000, 16000]) {
      if (model[rate]) plans[rate] = await prepare(device, model[rate]);
    }
    let loss, closed = false;
    device.lost.then(info => {
      loss = info;
      if (!closed) onLost(lostReason(info));
    });
    return {
      path: 'webgpu',
      adapter: `${adapter.info.vendor}/${adapter.info.architecture}`,
      get unavailable() { return loss && lostReason(loss); },
      async run(input, state, rate, batch) {
        const result = await runStep(device, plans[rate], input, state, batch);
        if (loss) throw new Error(lostReason(loss));
        return result;
      },
      dispose() { closed = true; device.destroy(); },
    };
  });
}

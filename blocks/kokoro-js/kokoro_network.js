// SPDX-License-Identifier: MIT
// The network of Kokoro on our WebGPU kernels in FP32: decoder, generator and inverse STFT, on the tensors of the front
// part (kokoro_front.js).
import { bindGroup, gpuWork } from './gpu_work.mjs';
import { readInitializers } from './onnx_tap.js';
import { MEMO, OFF } from './gen_kernels.js';
import { GEN_INIT, makeGen } from './gen_build_v4.js';
import { HO_INIT, makeHandoff } from './handoff.js';
import { makeArena } from './pool.js';

const MAX_FRAMES = 4096; // 102 s of sound
const WIDTH = 32;        // columns of an excitation row: 22 values and padding

function transpose(name, values, columns, rows, width, frames) {
  if (values.length !== columns * rows) throw new RangeError(`kokoro: ${name} has ${values.length} values for ${frames} frames`);
  const out = new Float32Array(rows * width);
  for (let c = 0; c < columns; c++) for (let r = 0; r < rows; r++) out[r * width + c] = values[c * rows + r];
  return out;
}

/** The tensors of the front part, one row per time step as the kernels read them. */
export function frontRows({ frames, text, pitch, energy, excitation }) {
  if (!(frames > 0 && frames <= MAX_FRAMES)) throw new RangeError(`kokoro: ${frames} frames (allowed: 1 to ${MAX_FRAMES}); split the text`);
  const rows = (name, values, columns, length, width) => transpose(name, values, columns, length, width, frames);
  return {
    text: rows('text', text, 512, frames, 512), pitch: rows('pitch', pitch, 1, 2 * frames, 1),
    energy: rows('energy', energy, 1, 2 * frames, 1), excitation: rows('excitation', excitation, 22, 120 * frames + 1, WIDTH),
  };
}

/** Pipelines compile in the background. A bind group of an unfinished one is made when the pipeline is there. */
function deferredPipelines(device) {
  const pipelines = new Map(), pending = new Set(), groups = [];
  const real = (x) => (x?.lazy ? x.value : x);
  return {
    real,
    pipeline(code) {
      const hit = pipelines.get(code);
      if (hit) return real(hit) ?? hit;
      const entry = { lazy: true, value: null };
      pending.add(device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
        .then((value) => { entry.value = value; }));
      pipelines.set(code, entry);
      return entry;
    },
    group: (make) => (pipeline, buffers) => {
      if (real(pipeline)) return make(real(pipeline), buffers);
      const entry = { lazy: true, value: null, make: () => make(pipeline.value, buffers) };
      groups.push(entry);
      return entry;
    },
    async ready() {
      const waiting = [...pending];
      pending.clear();
      await Promise.all(waiting);
      for (const entry of groups.splice(0)) entry.value = entry.make();
    },
  };
}

export async function createNetwork({ device, model }) {
  const ini = readInitializers(model, [...new Set([...Object.values(GEN_INIT), ...Object.values(HO_INIT)])]);
  const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const upload = (values, usage = SU) => {
    const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(values.byteLength / 16) * 16), usage });
    device.queue.writeBuffer(buffer, 0, values);
    return buffer;
  };
  const { pipeline, group, ready, real } = deferredPipelines(device);
  const bg = group((p, buffers) => bindGroup(device, 'Kokoro', { layout: p.getBindGroupLayout(0), entries: buffers.map((b, binding) => ({ binding, resource: b.buffer ? b : { buffer: b } })) }));
  const context = { device, ini, P: pipeline, bg, mkP: upload, SU };
  MEMO.on = false;
  const generator = makeGen(context), handoff = makeHandoff(context), arena = makeArena(device, { name: 'gen' });
  arena.bg = group(arena.bg);
  // One build uploads every weight, so that none stays in memory twice.
  arena.begin();
  generator.build({ asr: { dims: [1, 512, 1] }, src: { dims: [1, 22, 121] }, style: new Float32Array(256), arena });
  await ready();
  for (const tensor of Object.values(ini)) tensor.data = null;

  let readback = null;
  function readbackOf(size) {
    if (readback && readback.size >= size) return readback;
    readback?.destroy();
    readback = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    return readback;
  }

  /** The steps of one call. `hold` uploads an input that lives as long as the call. */
  function stepsOf(front, rows, style, hold, work) {
    const { frames } = front;
    MEMO.on = true;
    arena.begin({ bgTag: 'x', dropBg: true });
    const net = generator.build({ asr: { dims: [1, 512, frames] }, src: { dims: [1, 22, 120 * frames + 1] }, style, arena });
    arena.finish(work);
    const inputs = handoff.build({
      frames, count: hold(Uint32Array.of(frames, 0, 0, 0), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      text: hold(rows.text), pitch: hold(rows.pitch), energy: hold(rows.energy), e0: net.bufs.bE0, fn: net.bufs.bFN,
    });
    MEMO.on = false;
    return { ...net, steps: [...inputs, ...net.steps] };
  }

  async function compute({ steps, bufs, L }, work) {
    const size = Math.ceil(L / 4) * 16, target = readbackOf(size);
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    for (const [, p, b, counts] of steps) { pass.setPipeline(real(p)); pass.setBindGroup(0, real(b)); pass.dispatchWorkgroups(...counts); }
    pass.end();
    encoder.copyBufferToBuffer(bufs.bWave, 0, target, 0, size);
    work.submit(() => [encoder.finish()]);
    await work.read(target, 0, size);
    const wave = new Float32Array(target.getMappedRange(0, size).slice(0, L * 4));
    target.unmap();
    return wave;
  }

  /** One call at a time: the arena and the readback buffer are shared. */
  async function synthesize(front, style) {
    const rows = frontRows(front), work = gpuWork(device), own = [];
    const hold = (values, usage) => { own.push(work.run(() => upload(values, usage))); return own.at(-1); };
    try {
      const net = stepsOf(front, rows, style, hold, work);
      await ready();
      work.run(() => device.queue.writeBuffer(net.bufs.bSrc, OFF * WIDTH * 4, rows.excitation));
      const wave = await compute(net, work), bad = wave.findIndex((x) => !Number.isFinite(x));
      if (bad >= 0) throw new Error(`kokoro: sample ${bad} of ${wave.length} is not a finite number`);
      return { wave };
    } finally {
      for (const buffer of own) buffer.destroy();
    }
  }
  return { synthesize };
}

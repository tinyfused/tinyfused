// SPDX-License-Identifier: MIT
import { Tensor } from 'onnxruntime-web';
import { checked, readBack } from './gpu.js';
import { compiled, encode } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { resident } from './gpu_tensor.js';
import { exact } from './ph_exact.js';
import { frameReader, readPrompt } from './ph_inputs.js';
import { attention, embed, gate, heads, linear, modulate, norm } from './ph_shaders.js';
import { weights } from './ph_weights.js';
import { bounded } from './tensor_data.js';

const width = 512, capacity = 148;
// One cache tensor holds eight heads of 64 floats per token.
const rowBytes = 64 * 4;

// Projections of the same input run together as adjacent rows [out, in].
function join(parts) {
  const [{ k, rows, weight: { length } }] = parts;
  const weight = new Float32Array(parts.length * length);
  parts.forEach((p, i) => weight.set(p.weight, i * length));
  return { weight, k, n: weight.length / k, rows };
}

function operations({ get }, { allocate, dispatch }) {
  function project(x, { weight, bias, k, n, rows }, { skip, act, y = allocate(rows * n) } = {}) {
    const { code, grid } = linear({ k, n, rows, bias: !!bias, skip: !!skip, act });
    dispatch(code, [x, weight, ...(bias ? [bias] : []), ...(skip ? [skip] : []), y], ...grid);
    return y;
  }
  function normalize(x, name, rows, y = allocate(rows * width)) {
    dispatch(norm, [x, get(name + '.weight'), get(name + '.bias'), y], rows, 1);
    return y;
  }
  return { project, normalize };
}

// Every layer reuses one set of activations. The two residual states swap
// roles within a layer, so each layer reads x and leaves its result there.
function transformer({ linear: load }, ops, { allocate, dispatch }, x, rot, rows) {
  const [normed, query, context, residual] = Array.from({ length: 4 }, () => allocate(rows * width));
  const packed = allocate(rows * 3 * width), hidden = allocate(rows * 4 * width);
  const split = heads(rows), attend = attention(rows, capacity);
  for (let i = 0; i < 6; i++) {
    const id = 'model.layers.' + i, cache = ['out' + 2 * i, 'out' + (2 * i + 1)];
    const matrix = name => load(`${id}.${name}`, rows);
    ops.normalize(x, id + '.input_layernorm', rows, normed);
    ops.project(normed, join(['q', 'k', 'v'].map(p => matrix(`self_attn.${p}_proj`))), { y: packed });
    dispatch(split, [packed, rot, query, ...cache], rows, 1);
    dispatch(attend, [query, ...cache, context], 8, rows);
    ops.project(context, matrix('self_attn.o_proj'), { skip: x, y: residual });
    ops.normalize(residual, id + '.post_attention_layernorm', rows, normed);
    ops.project(normed, matrix('mlp.fc1'), { act: 'gelu', y: hidden });
    ops.project(hidden, matrix('mlp.fc2'), { skip: residual, y: x });
  }
  return ops.normalize(x, 'model.norm', 1);
}

// The one-step sampler of ph_flow.js. Its first state is a constant.
function flow({ get, linear: load }, { project }, { allocate, constant, dispatch }, condition) {
  const c = project(condition, load('flow_head.cond_proj'), { skip: get('flow_head.time'), act: 'silu' });
  const scaled = allocate(width);
  let x = constant(get('flow_head.initial'));
  for (let i = 0; i < 6; i++) {
    const name = 'flow_head.layers.' + i;
    const params = project(c, load(name + '.adaln_proj'));
    dispatch(modulate(true), [x, params, get(name + '.norm.weight'), get(name + '.norm.bias'), scaled], 1, 1);
    const v = project(project(scaled, load(name + '.fc1'), { act: 'silu' }), load(name + '.fc2'));
    const next = allocate(width);
    dispatch(gate, [x, params, v, next], width / 256, 1);
    x = next;
  }
  dispatch(modulate(false), [x, project(c, load('flow_head.final_layer.adaln_proj')), scaled], 1, 1);
  return project(scaled, load('flow_head.final_layer.proj'));
}

function prompt({ get, linear: load, rotation }, { project }, { allocate, constant, dispatch }) {
  const voice = allocate(125 * width), ids = allocate(3), x = allocate(129 * width);
  project(voice, load('model.audio_prompt_proj', 125), { y: x });
  dispatch(embed, [ids, get('model.embed_tokens.weight'), get('bos'), x], 32, 1);
  return { inputs: [voice, ids], x, rot: constant(rotation()), rows: 129 };
}

function frame({ get, linear: load }, { project }, { allocate }) {
  const last = allocate(32), rot = allocate(128);
  const x = project(last, load('model.audio_latent_proj'), { skip: get('condition') });
  return { inputs: [last, rot], x, rot, rows: 1 };
}

function build(params, isPrompt, context) {
  const ops = operations(params, context);
  const { inputs, x, rot, rows } = (isPrompt ? prompt : frame)(params, ops, context);
  const condition = transformer(params, ops, context, x, rot, rows);
  const eos = ops.project(condition, params.linear('eos_head'));
  return { inputs, rows, eos, z: flow(params, ops, context, condition) };
}

function copyCache(encoder, past, present, prior, tokens) {
  for (const [i, source] of past.entries())
    for (let h = 0; h < 8; h++)
      encoder.copyBufferToBuffer(source, h * prior * rowBytes, present[i], h * tokens * rowBytes, prior * rowBytes);
}

function submit(device, { inputs, steps, rows, eos, z }, { data, past }, call) {
  const [{ size } = { size: 0 }] = past, prior = size / (8 * rowBytes), tokens = prior + rows;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  for (let i = 0; i < 12; i++) call.cache.push(device.createBuffer({ size: tokens * 8 * rowBytes, usage }));
  call.readback = device.createBuffer({ size: 33 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  inputs.forEach((handle, i) => device.queue.writeBuffer(handle, 0, data[i]));
  const encoder = device.createCommandEncoder();
  copyCache(encoder, past, call.cache, prior, tokens);
  encode(device, encoder, steps, Object.fromEntries(call.cache.map((b, i) => ['out' + i, b])));
  encoder.copyBufferToBuffer(z, 0, call.readback, 0, 32 * 4);
  encoder.copyBufferToBuffer(eos, 0, call.readback, 32 * 4, 4);
  device.queue.submit([encoder.finish()]);
}

// Submission happens before the first await. The caller may then dispose its
// CPU inputs, and overlapping calls can share the workspace. The caches on the
// device must stay until the call ends, because ORT reads them if the GPU
// refuses the work.
async function predict(device, plan, inputs) {
  const call = { cache: [] };
  try {
    await checked(device, () => submit(device, plan, inputs, call));
    const values = await readBack(call.readback);
    if (!values.every(Number.isFinite)) throw Error('Non-finite Phonon result');
    return { values, cache: call.cache };
  } catch (error) {
    for (const buffer of call.cache) buffer.destroy();
    throw error;
  } finally {
    call.readback?.destroy();
  }
}

// ORT computes some finite results from inputs whose squares overflow FP32.
// WGSL need not keep infinities, so such inputs stay with ORT. Up to this
// limit, the pinned weights keep every value below 1e21, except the bounded
// exponential in SiLU.
export const limit = 1e6;

// Only caches produced here are accepted again. Their contents came from
// bounded inputs and their device is known. The caller can wrap a buffer
// again, so its shape has to cover the buffer exactly.
const owners = new WeakMap();

function outputs(device, { values, cache }) {
  const result = {
    z: new Tensor('float32', values.slice(0, 32), [1, 1, 32]),
    eos: new Tensor('float32', values.slice(32), [1, 1]),
  };
  for (const [i, buffer] of cache.entries()) {
    owners.set(buffer, device);
    result['out' + i] = resident(Tensor, device, buffer, [1, 8, buffer.size / (8 * rowBytes), 64]);
  }
  return result;
}

function cacheReader(device) {
  return x => {
    if (x.location !== 'gpu-buffer' || owners.get(x.gpuBuffer) !== device) return;
    if (x.gpuBuffer.size === x.dims[2] * 8 * rowBytes) return x.gpuBuffer;
  };
}

export async function plan(params, inputNames, device) {
  const isPrompt = inputNames[0] === 'voice';
  const kernel = await managed(device, async () => {
    const program = await compiled(device, context => build(params, isPrompt, context));
    // The weights are on the device. Drop protobuf views of the ONNX file.
    params.release();
    return { predict: inputs => predict(device, program, inputs), dispose: program.dispose };
  });
  const read = isPrompt ? readPrompt : frameReader(cacheReader(device));
  return {
    backend: 'webgpu',
    dispose: kernel.dispose,
    readInputs(feeds) {
      const inputs = read(feeds);
      if (!inputs) return;
      const [first, second, past = []] = inputs, data = [first, second];
      if (data.every(x => bounded(x, limit))) return { data, past };
    },
    run: async inputs => outputs(device, await kernel.predict(inputs)),
  };
}

export async function compile(bytes, session, backend, env) {
  const device = await env.webgpu.device;
  if (!(await exact(device))) return;
  const params = weights(bytes, (weight, bias, k, n, rows) => ({ weight, bias, k, n, rows }));
  return plan(params, session.inputNames, device);
}

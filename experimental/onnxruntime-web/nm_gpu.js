// SPDX-License-Identifier: MIT
// One token of the Nemotron Parse decoder on ORT's own device, in one
// submission. The page's keys and values and the earlier tokens stay in the
// buffers of the application.
import { checked, readBack } from './gpu.js';
import { compiled, encode } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { embedding } from './nemotron.js';
import { exponentials, heads, joined, partial, rows, scores, selfAttention, spans, width } from './nm_shaders.js';
import { norm } from './vg_gpu_shaders.js';

function operations({ allocate, dispatch }, get) {
  function normalize(x, name, y) {
    dispatch(norm(false), [x, get(name + '.weight', width), get(name + '.bias', width), y], 1, 1);
    return y;
  }
  function project(x, name, y, { inputs = width, outputs = width, skip, ...options } = {}) {
    const parameters = [get(name + '.weight', outputs, inputs), get(name + '.bias', outputs)];
    dispatch(rows(inputs, { ...options, skip: !!skip }), [x, ...parameters, ...(skip ? [skip] : []), y], outputs / 4, 1);
    return y;
  }
  return { allocate, dispatch, normalize, project };
}

function crossAttention({ allocate, dispatch }, page) {
  const score = allocate(heads * page), weight = allocate(heads * page + heads);
  const parts = allocate(heads * spans(page) * width / heads);
  return (query, layer, y) => {
    dispatch(scores(page), [query, 'k' + layer, score], Math.ceil(heads * page / 64), 1);
    dispatch(exponentials(page), [score, weight], heads, 1);
    dispatch(partial(page), [weight, 'v' + layer, parts], spans(page), heads);
    dispatch(joined(page), [parts, weight, y], heads, 1);
    return y;
  };
}

// All layers share one set of activations. The residual stream leaves each
// layer in the buffer from which the layer read it.
function build(context, get, { layers, page, inner, columns, parts }) {
  const ops = operations(context, get);
  const { allocate, dispatch, normalize, project } = ops;
  const input = allocate(width), row = allocate(2 * layers * width);
  const [x, after, middle, normed, query, read, state] = Array.from({ length: 7 }, () => allocate(width));
  const hidden = allocate(inner), logits = allocate(parts * columns);
  const cross = crossAttention(ops, page);
  normalize(input, 'first', x);
  for (let i = 0; i < layers; i++) {
    const layer = `layers.${i}.`, self = layer + 'self_attn', other = layer + 'encoder_attn';
    normalize(x, self + '_layer_norm', normed);
    project(normed, self + '.q_proj', query);
    project(normed, self + '.k_proj', row, { offset: 2 * i * width });
    project(normed, self + '.v_proj', row, { offset: (2 * i + 1) * width });
    dispatch(selfAttention(i, layers), [query, 'past', row, 'mask', read], heads, 1);
    project(read, self + '.out_proj', after, { skip: x });
    project(normalize(after, other + '_layer_norm', normed), other + '.q_proj', query);
    project(cross(query, i, read), other + '.out_proj', middle, { skip: after });
    normalize(middle, layer + 'final_layer_norm', normed);
    project(normed, layer + 'fc1', hidden, { outputs: inner, act: true });
    project(hidden, layer + 'fc2', x, { inputs: inner, skip: middle });
  }
  normalize(x, 'norm', state);
  // The export stores the zero bias of the four vocabulary parts once.
  const bias = get('parts.0.bias', columns);
  for (let i = 0; i < parts; i++) {
    const table = get(`parts.${i}.weight`, columns, width);
    dispatch(rows(width, { offset: i * columns }), [state, table, bias, logits], columns / 4, 1);
  }
  return { input, row, state, logits };
}

function submit(device, { input, row, state, logits, steps }, { x, mask, named }, call) {
  const { STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
  call.mask = device.createBuffer({ size: mask.byteLength, usage: STORAGE | COPY_DST });
  call.row = device.createBuffer({ size: row.size, usage: STORAGE | COPY_DST | COPY_SRC });
  call.readback = device.createBuffer({ size: state.size + logits.size, usage: MAP_READ | COPY_DST });
  device.queue.writeBuffer(input, 0, x.map((v) => v * embedding));
  device.queue.writeBuffer(call.mask, 0, mask);
  const encoder = device.createCommandEncoder();
  encode(device, encoder, steps, { ...named, mask: call.mask });
  encoder.copyBufferToBuffer(row, 0, call.row, 0, row.size);
  encoder.copyBufferToBuffer(state, 0, call.readback, 0, state.size);
  encoder.copyBufferToBuffer(logits, 0, call.readback, state.size, logits.size);
  device.queue.submit([encoder.finish()]);
}

// Submission happens before the first await. Later changes of the CPU inputs do
// not reach this call, and overlapping calls can share the activations. The
// tensors on the device must stay as they are until the call ends, because ORT
// reads them if the GPU refuses the work.
async function predict(device, plan, inputs) {
  const call = {};
  try {
    await checked(device, () => submit(device, plan, inputs, call));
    const values = await readBack(call.readback);
    if (!values.every(Number.isFinite)) throw Error('Non-finite Nemotron result');
    return { y: values.slice(0, width), logits: values.slice(width), row: call.row };
  } catch (error) {
    call.row?.destroy();
    throw error;
  } finally {
    call.mask?.destroy();
    call.readback?.destroy();
  }
}

export function decoder(get, shape, device) {
  return managed(device, async () => {
    const plan = await compiled(device, (context) => build(context, get, shape));
    // The weights are on the device. Drop the views of the ONNX file.
    get = undefined;
    return { predict: (inputs) => predict(device, plan, inputs), dispose: plan.dispose };
  });
}

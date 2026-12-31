// SPDX-License-Identifier: MIT
// The SAM 2.1 online encoder in e2e/portfolio10 uses the 'store' GEMM variant.
import { bindGroup, GpuWorkError, lostReason } from '../gpu_work.mjs';
import { hasSubgroupMatrixF32 } from '../runtime.mjs';
import { gemmKernel, gemmParams, pickGemmTile } from '../wgsl/gemm.mjs';

const INPUT = 3 * 1024 * 1024;
const OUTPUTS = [32 * 256 * 256, 64 * 128 * 128, 256 * 64 * 64];
const RESULT_BYTES = (3 + 3 * 256 * 256) * Float32Array.BYTES_PER_ELEMENT;
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const typeOfView = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;
const lengthOfView = Object.getOwnPropertyDescriptor(typedArray, 'length').get;

// Layer norm and global attention each reduce a row across exactly 32 lanes.
export function supportsSam21Graph(device) {
  const info = device?.adapterInfo ?? device?.info;
  return info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32 && device.features?.has?.('subgroups') === true;
}

// Store all eight accumulators before the barrier. A drift in the core WGSL
// must fail compilation here instead of silently aliasing the shared tiles.
function storeKernel(epilogue) {
  const tile = { BM: 32, BN: 64, BK: 16, SM: 16, SN: 32 };
  const kernel = gemmKernel({ precision: 'f32', epilogue, tile, aligned: true, subgroupMatrix: true });
  let code = kernel.code;
  function change(from, to) {
    const updated = code.replace(from, to);
    if (updated === code) throw Error('SAM 2.1 store GEMM no longer matches core WGSL');
    code = updated;
  }
  change('Cs: array<f32, 256>', 'Cs: array<f32, 2048>');
  change('q * 64u, acc[t], 8u); }', '(q * 8u + t) * 64u, acc[t], 8u); } } workgroupBarrier(); for(var t=0u;t<8u;t++){');
  change('Cs[q * 64u + e]', 'Cs[(q*8u+t)*64u+e]');
  change(/workgroupBarrier\(\);\s+if \(owns\) \{\s+for \(var e/, 'if (owns) { for (var e');
  change(/workgroupBarrier\(\);\s+\}\s+\}\s+\}\s*$/, '} workgroupBarrier(); } }');
  return { code, dispatch: kernel.dispatch, pack: kernel.pack };
}

// Scopes are shared with the caller's decoder. Pop all three synchronously,
// before awaiting pipelines, queue completion, or the scope results.
async function checked(device, commands) {
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('internal');
  let result;
  try { result = commands(); } catch (error) { result = Promise.reject(error); }
  const [out, ...checks] = await Promise.allSettled([
    result, device.popErrorScope(), device.popErrorScope(), device.popErrorScope(),
  ]);
  if (out.status === 'rejected') throw out.reason;
  for (const check of checks) {
    if (check.status === 'rejected') throw check.reason;
    if (check.value) throw new GpuWorkError('SAM 2.1 GPU error: ' + check.value.message);
  }
  return out.value;
}

async function compile(device, build, buffers, complete) {
  // Use the ordinary WGSL tiled kernel unless this device already exposes
  // the exact matrix config. Never request a feature on the shared device.
  const info = device.adapterInfo ?? device.info;
  const subgroupMatrix = !!info.subgroupMatrixConfigs && hasSubgroupMatrixF32(device);
  const usage = GPUBufferUsage;
  const storage = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
  const steps = [], kernels = new Map(), pipelines = new Map();
  let recording = true;

  function alloc(n, values = null, kind = storage) {
    if (!recording || !Number.isSafeInteger(n) || n <= 0 ||
        (values !== null && (!ArrayBuffer.isView(values) || values.length !== n || values.byteLength !== 4 * n))) {
      throw Error('Invalid SAM 2.1 allocation');
    }
    const buffer = device.createBuffer({ size: 4 * n, usage: kind, mappedAtCreation: values !== null });
    buffers.add(buffer);
    if (values !== null) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
      buffer.unmap();
    }
    return buffer;
  }

  function shader(code, bufs, grid) {
    if (!recording || !code || !bufs.length || !bufs.every(b => buffers.has(b)) ||
        grid.length !== 3 || !grid.every(d => Number.isInteger(d) && d > 0 && d <= device.limits.maxComputeWorkgroupsPerDimension)) {
      throw Error('Invalid SAM 2.1 dispatch');
    }
    steps.push({ code, bufs: [...bufs], grid: [...grid] });
  }

  function point(bufs, count, body, types = bufs.map(() => 'f32'), prefix = '') {
    const vars = bufs.map((_, i) => {
      const access = i === bufs.length - 1 ? 'read_write' : 'read';
      return '@group(0) @binding(' + i + ') var<storage,' + access + '> ' + 'abcdefgh'[i] + ':array<' + types[i] + '>;';
    }).join('\n');
    shader(vars + '\n' + prefix + '\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;if(i<' +
      count + 'u){' + body + '}}', bufs, [Math.ceil(count / 64), 1, 1]);
  }

  function linear(x, w, b, rows, k, n, ep = 'BIAS', res = null, dest = null) {
    if (![rows, k, n].every(d => Number.isSafeInteger(d) && d > 0) || k % 4 || n % 16 ||
        !(w instanceof Float32Array) || w.length !== k * n || !(b instanceof Float32Array) || b.length !== n ||
        !['BIAS', 'BIAS_GELU', 'BIAS_RESIDUAL_ADD'].includes(ep) || (ep === 'BIAS_RESIDUAL_ADD') !== (res !== null) ||
        x.size < rows * k * 4 || dest?.size < rows * n * 4 || res?.size < rows * n * 4) {
      throw Error('Invalid SAM 2.1 linear layer');
    }
    const tile = subgroupMatrix ? 'store' : pickGemmTile(rows, n);
    const key = ep + '/' + tile;
    if (!kernels.has(key)) {
      kernels.set(key, subgroupMatrix ? storeKernel(ep) :
        gemmKernel({ precision: 'f32', epilogue: ep, tile, aligned: true }));
    }
    const kernel = kernels.get(key);
    const params = gemmParams({ M: rows, K: k, N: n, strideA: 0, aligned: true });
    const u = alloc(8, new Uint32Array(kernel.pack(params)), usage.UNIFORM);
    const wt = new Float32Array(k * n);
    for (let i = 0; i < k; i++) for (let j = 0; j < n; j++) wt[i * n + j] = w[j * k + i];
    const y = dest ?? alloc(rows * n);
    const bufs = [u, x, alloc(k * n, wt), y, alloc(n, b)];
    if (res) bufs.push(res);
    shader(kernel.code, bufs, kernel.dispatch(params));
    return y;
  }

  const bindings = await checked(device, () => {
    let io;
    try { io = build({ gpu: true, subgroupMatrix, alloc, shader, point, linear }); }
    finally { recording = false; }
    if (!steps.length || !Array.isArray(io?.outputs) || io.outputs.length !== 3 ||
        new Set([io.input, ...io.outputs]).size !== 4 ||
        ![io.input, ...io.outputs].every((b, i) => buffers.has(b) && b.size === (i ? OUTPUTS[i - 1] : INPUT) * 4 &&
          steps.some(s => s.bufs.includes(b)))) {
      throw Error('Invalid SAM 2.1 graph IO or empty graph');
    }
    if (!complete) return { input: io.input, outputs: [...io.outputs] };
    const result = io.result;
    if (!buffers.has(result) || result.size !== RESULT_BYTES || !(result.usage & usage.COPY_SRC) ||
        result === io.input || io.outputs.includes(result) || steps.at(-1).bufs.at(-1) !== result) {
      throw Error('Invalid SAM 2.1 decoder output');
    }
    // Only the three scores and three masks leave the GPU. Reuse this
    // staging buffer across runs, after unmapping the previous result.
    const staging = device.createBuffer({ size: RESULT_BYTES, usage: usage.MAP_READ | usage.COPY_DST });
    buffers.add(staging);
    return { input: io.input, result, staging };
  });
  await checked(device, () => Promise.all([...new Set(steps.map(s => s.code))].map(async code => {
    const module = device.createShaderModule({ code });
    pipelines.set(code, await device.createComputePipelineAsync({ label: 'p90_sam21_f32', layout: 'auto', compute: { module, entryPoint: 'main' } }));
  })));
  const plan = await checked(device, () => steps.map(({ code, bufs, grid }) => {
    const pipeline = pipelines.get(code);
    const group = bindGroup(device, 'SAM 2.1', {
      layout: pipeline.getBindGroupLayout(0),
      entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return { pipeline, group, grid };
  }));
  return { ...bindings, plan };
}

async function readResult(staging) {
  await staging.mapAsync(GPUMapMode.READ, 0, RESULT_BYTES);
  try {
    const bytes = staging.getMappedRange(0, RESULT_BYTES);
    if (bytes.byteLength !== RESULT_BYTES) throw new GpuWorkError('Truncated SAM 2.1 readback');
    const result = new Float32Array(bytes).slice();
    for (let i = 0; i < result.length; i++) {
      if (!Number.isFinite(result[i])) throw new GpuWorkError('Nonfinite SAM 2.1 decoder output at ' + i);
    }
    return result;
  } finally { staging.unmap(); }
}

// A shared ORT device may outlive many sessions. Subscribing from inside
// createSam21Graph would retain each graph's buffers until device loss.
const devices = new WeakMap();
function lossState(device) {
  let state = devices.get(device);
  if (!state) {
    state = {};
    devices.set(device, state);
    device.lost.then(info => { state.info = info; });
  }
  return state;
}

/** One CHW frame per call. By default the three neck buffers stay on the caller's GPU. */
export async function createSam21Graph(device, build, complete = false) {
  if (!supportsSam21Graph(device)) throw Error('SAM 2.1 requires 32-lane subgroups');
  const buffers = new Set();
  let graph, active, closed = false, dispatches = 0, submits = 0, decoderCalls = 0;
  const loss = lossState(device);
  if (loss.info) throw new GpuWorkError(lostReason(loss.info));
  function dispose() {
    closed = true;
    for (const buffer of buffers) buffer.destroy();
    buffers.clear();
    graph = null;
  }
  try {
    graph = await compile(device, build, buffers, complete);
    if (loss.info) throw new GpuWorkError(lostReason(loss.info));
  } catch (error) {
    dispose();
    throw error;
  }

  async function run(img) {
    if (closed) throw Error('SAM 2.1 graph is closed');
    if (active) throw Error('SAM 2.1 graph is busy');
    if (!(img instanceof Float32Array) || typeOfView.call(img) !== 'Float32Array' ||
        lengthOfView.call(img) !== INPUT || img.length !== INPUT) throw Error('Expected SAM 2.1 FP32 CHW input');
    for (let i = 0; i < INPUT; i++) if (!Number.isFinite(img[i])) throw Error('Nonfinite SAM 2.1 image');
    // Reserve the graph before calling into any user-owned device methods.
    let drained;
    active = new Promise(resolve => { drained = resolve; });
    try {
      const result = await checked(device, () => {
        if (loss.info) throw new GpuWorkError(lostReason(loss.info));
        device.queue.writeBuffer(graph.input, 0, img);
        const encoder = device.createCommandEncoder({ label: 'p90-forward' });
        const pass = encoder.beginComputePass();
        for (const { pipeline, group, grid } of graph.plan) {
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(...grid);
        }
        pass.end();
        if (complete) encoder.copyBufferToBuffer(graph.result, 0, graph.staging, 0, RESULT_BYTES);
        const command = encoder.finish();
        try {
          device.queue.submit([command]);
        } catch (cause) {
          // A queue wrapper can forward the command before throwing. The
          // complete route must neither retry nor count uncertain work.
          if (!complete) throw cause;
          throw new GpuWorkError('SAM 2.1 submit failed: ' + (cause?.message ?? 'unknown error'), {cause});
        }
        dispatches += graph.plan.length;
        submits++;
        return complete ? readResult(graph.staging) : device.queue.onSubmittedWorkDone();
      });
      if (loss.info) throw new GpuWorkError(lostReason(loss.info));
      if (!complete) return graph.outputs.slice();
      decoderCalls++;
      return result;
    } catch (error) {
      dispose();
      throw error;
    } finally { active = null; drained(); }
  }

  async function close() {
    closed = true;
    if (active) await active;
    dispose();
  }
  const work = () => complete ? { dispatches, submits, decoderCalls } : { dispatches, submits };
  return { run, close, work };
}

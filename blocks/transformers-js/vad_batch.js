// SPDX-License-Identifier: MIT
export function platformReason(device, web, browser) {
  if (device !== undefined) return 'explicit SDK device';
  if (!browser?.gpu) return 'WebGPU unavailable';
  if (web !== '1.31.0-dev.20260914-8d85527a0') return 'unqualified ORT Web version';
  const chromium = browser.userAgentData?.brands?.find(item => item.brand === 'Chromium');
  if (chromium?.version !== '159') return 'requires Chromium 159';
}

export function qualifiedAdapter(info) {
  return info?.vendor === 'apple' && info.architecture === 'metal-3' && info.isFallbackAdapter === false;
}

function bounded(values, limit) {
  for (const value of values) if (!(Math.abs(value) <= limit)) return false;
  return true;
}

function supportsBatch({ B, N, sr, x, state }) {
  return B >= 32 && B <= 64 && N * 1000 === sr * 32
    && x instanceof Float32Array && state instanceof Float32Array;
}

async function initialize(load) {
  try {
    const gpu = await load();
    if (gpu) return gpu;
    return { unavailable: 'unqualified WebGPU adapter' };
  } catch (error) {
    return { unavailable: 'WebGPU initialization failed: ' + String(error).slice(0, 200) };
  }
}

// On the default browser route, amortize submission across independent
// 32 ms streams. An explicit SDK device never selects this optimization.
export function batchEngine(cpu, load) {
  let ready, unavailable;
  function local({ x, state, sr, B, N }) {
    return { ...cpu.run(x, state, sr, B, N), backend: `wasm ${cpu.path}` };
  }

  async function run(call) {
    const { B, sr, x, state } = call;
    if (!load || unavailable) return local(call);
    if (!supportsBatch(call)) return local(call);
    // Compilation may yield. Keep the two input tensors from the same call.
    const snapshot = { ...call, x: x.slice(), state: state.slice() };
    // Restrict WGSL to normalized audio and bounded recurrent state.
    if (!bounded(snapshot.x, 1) || !bounded(snapshot.state, 256)) return local(snapshot);
    const gpu = await (ready ??= initialize(load));
    unavailable = gpu.unavailable;
    if (unavailable) return local(snapshot);
    try {
      const result = await gpu.run(snapshot.x, snapshot.state, sr, B);
      return { ...result, backend: 'webgpu', adapter: gpu.adapter };
    } finally {
      unavailable = gpu.unavailable;
    }
  }

  async function dispose() {
    const gpu = await ready;
    await gpu?.dispose?.();
  }
  return { run, dispose, get unavailable() { return unavailable; } };
}

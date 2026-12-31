// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { split } from './ld_partition.js';
import { gpuOptions } from './ld_pin.js';
import { bounded, read } from './tensor_data.js';
import { queue } from './speech_queue.js';

const shapes = { mel: [1, 80, 510], phase: [1, 9, 1], noise: [1, 9, 244800] };

function snapshot(Tensor, feeds) {
  const values = read(Tensor, feeds, shapes);
  if (!values || !Object.values(values).every((v) => bounded(v, Number.MAX_VALUE))) return;
  return Object.fromEntries(
    Object.entries(values).map(([name, value]) => [
      name,
      new Tensor('float32', value, shapes[name].slice()),
    ]),
  );
}

async function vocode({ osc, tail, kernel, frequency, delta, phase }, feeds) {
  const signals = await osc.run({ mel: feeds.mel });
  let sum;
  try {
    sum = await kernel.predict(signals[delta]);
    return await tail.run({ ...feeds, [frequency]: signals[frequency], [phase]: sum });
  } finally {
    sum?.dispose();
    for (const signal of Object.values(signals)) signal.dispose();
  }
}

function options(backend, oscillator) {
  if (backend === 'wasm') return { executionProviders: ['wasm'] };
  const opts = gpuOptions();
  if (oscillator) opts.preferredOutputLocation = 'gpu-buffer';
  return opts;
}

export async function loudPlan(ort, { osc, tail, frequency, delta, phase }, backend, kernel) {
  const sessions = { frequency, delta, phase, kernel };
  const dispose = () =>
    Promise.all(
      [() => kernel.dispose(), () => sessions.osc?.release(), () => sessions.tail?.release()].map(
        async (release) => release(),
      ),
    );
  try {
    sessions.osc = await ort.InferenceSession.create(osc, options(backend, true));
    sessions.tail = await ort.InferenceSession.create(tail, options(backend, false));
  } catch (e) {
    await dispose();
    throw e;
  }
  return queue(sessions, dispose, (feeds) => snapshot(ort.Tensor, feeds), vocode, backend);
}

export async function compile(ort, bytes, backend) {
  const graphs = split(proto.onnx.ModelProto.decode(bytes));
  const module =
    backend === 'wasm' ? await import('./ld_scan_simd.js') : await import('./ld_scan_gpu.js');
  return loudPlan(ort, graphs, backend, await module.scan(ort));
}

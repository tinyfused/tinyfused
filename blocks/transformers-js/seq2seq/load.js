// SPDX-License-Identifier: MIT
import { loaderReasons } from '../stock_load.js';
import { announce, cpuDevice, cpuReason, fallbackStatus, setStatus, short, tfOptions, transformersDisableReason } from '../tf_status.js';
function supportsDevice(T, device) {
  const cpu = cpuDevice(T);
  return cpu && (device === cpu || (cpu === 'wasm' && device === 'webgpu'));
}
// Transformers.js 4.3.2 defaults to 8 bit on WASM and to FP32 on WebGPU.
function mayTakeFp32({ dtype, device }) {
  return dtype === 'fp32' || (dtype == null && device === 'webgpu');
}
// transformers.js_config of the model can replace that default. The SDK records its choice on every session.
function tookFp32(pipe) {
  const sessions = Object.values(pipe.model?.sessions ?? {});
  return sessions.length > 0 && sessions.every((session) => session.config?.dtype === 'fp32');
}
function qualify(T, { name, revision, precision }, opts, settings) {
  const disabled = transformersDisableReason();
  if (disabled) return [disabled];
  const reasons = loaderReasons(T, opts, { browserRevision: revision });
  if (settings.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (!mayTakeFp32(opts)) reasons.push(precision);
  if (!supportsDevice(T, opts.device)) reasons.push(name + ' device');
  const allowed = ['device', 'dtype', 'revision', 'subfolder', 'progress_callback'];
  for (const k of Object.keys(opts)) if (!allowed.includes(k)) reasons.push(k);
  const slower = cpuReason(T, opts.device, settings);
  if (slower && !reasons.length) reasons.push(slower);
  return reasons;
}

export async function load(T, task, id, options, { name, revision, prepare, attach, observe, pending }) {
  const { opts, tinyfused } = tfOptions(options);
  const precision = name + ' requires explicit fp32';
  const reasons = qualify(T, { name, revision, precision }, opts, tinyfused);
  if (pending && tinyfused.accelerate !== true) reasons.push(pending);
  const source = !reasons.length && observe?.(T.env, id, opts);
  const pipe = await T.pipeline(task, id, source?.options ?? opts);
  if (!reasons.length && opts.dtype == null && !tookFp32(pipe)) reasons.push(precision);
  if (!reasons.length) {
    let run;
    try {
      run = await prepare(id, opts, source);
      attach(T.Tensor, pipe, run.backend, run.weights, run.device, tinyfused);
      announce(task, id, true, [], run.device);
      return pipe;
    } catch (error) {
      run?.backend.dispose();
      reasons.push(name + ' preparation: ' + short(error));
    }
  }
  announce(task, id, false, reasons);
  setStatus(pipe, fallbackStatus(reasons));
  return pipe;
}

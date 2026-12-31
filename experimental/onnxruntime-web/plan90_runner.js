// SPDX-License-Identifier: MIT
import { finiteBlock } from './tensor_data.js';
import { GpuRefusal } from './gpu_refusal.js';

// One runner owns the scratch buffers and counters of one model. The adapter
// is responsible for matching a pinned graph and validating its exact shapes.
const viewLength = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Float32Array.prototype), 'length').get;

// A single FLAN call returns up to 16,449,536 logits. Keep the complete
// finite check in an indexed loop without calling a method on the result.
function allFinite(view, minimumLength = 0) {
  const length = viewLength.call(view);
  if (length < minimumLength || length !== view.length) return false;
  return finiteBlock(view, length);
}

function snapshot(family, key, value) {
  if (family === 'detr_ext' && key === 'level_shapes') {
    if (!Array.isArray(value) || !value.length) throw Error('Invalid Plan-90 input');
    return Array.from(value, pair => {
      if (!Array.isArray(pair) || pair.length !== 2) throw Error('Invalid Plan-90 input');
      const dims = [pair[0], pair[1]];
      if (dims.every(v => Number.isSafeInteger(v) && v > 0)) return dims;
      throw Error('Invalid Plan-90 input');
    });
  }
  if (Number.isFinite(value)) return value;
  if (value instanceof Int32Array) return new Int32Array(value);
  if (value instanceof Float32Array) {
    const copy = new Float32Array(value);
    if (allFinite(copy)) return copy;
  }
  throw Error('Invalid Plan-90 input');
}

// A truncated tensor or a short level table can still yield finite logits.
// Validate the snapped inputs against the geometry the engine will actually read.
function checkDetr(config, { B, Q, S, level_shapes, memory, queries, ref_pts }) {
  const { d_model: D, num_levels: levels } = config ?? {};
  const matches = (tensor, length) => tensor instanceof Float32Array && tensor.length === length;
  const positive = v => Number.isSafeInteger(v) && v > 0;
  if (![B, Q, D].every(positive) || !matches(queries, B * Q * D))
    throw Error('Invalid Plan-90 DETR input shape');
  if (config.heads_only === true) {
    if (config.num_layers !== 0 || [S, level_shapes, memory, ref_pts].some(v => v !== undefined))
      throw Error('Invalid Plan-90 DETR heads input');
    return;
  }
  if (![S, levels].every(positive) ||
      level_shapes?.length !== levels ||
      level_shapes.reduce((sum, [h, w]) => sum + h * w, 0) !== S ||
      !matches(memory, B * S * D) ||
      !matches(ref_pts, B * Q * levels * 2)) {
    throw Error('Invalid Plan-90 DETR input shape');
  }
}

function validOutput(value, Type) {
  return value instanceof Type && ArrayBuffer.isView(value) && allFinite(value, 1);
}

// Do not run core-provided accessors during validation or a second time
// while building the two ORT tensors. Keep the existing FP32 storage.
function wavBaseSnapshot(output) {
  function field(key) {
    const descriptor = output && Object.getOwnPropertyDescriptor(output, key);
    const data = descriptor && Object.hasOwn(descriptor, 'value') && descriptor.value;
    if (!ArrayBuffer.isView(data) || Object.getPrototypeOf(data) !== Float32Array.prototype ||
        ['length', 'byteLength', 'byteOffset', 'buffer', 'constructor', Symbol.toStringTag].some(k => Object.hasOwn(data, k)))
      throw Error('Invalid Plan-90 output');
    return data;
  }
  return { last_hidden_state:field('last_hidden_state'), extract_features:field('extract_features') };
}

function checkOutput(output, family, backend, wavBase) {
  if (wavBase)
    return validOutput(output?.last_hidden_state, Float32Array) && validOutput(output?.extract_features, Float32Array);
  if (family === 'detr_ext' && backend === 'wasm')
    return validOutput(output?.cls, Float32Array) && validOutput(output?.box, Float32Array);
  return validOutput(output, family === 'llm_tts' ? Int32Array : Float32Array);
}

// An operations implementation can opt out in its constructor or expose a
// read-only field. Never force a different choice on that implementation.
function prefer(ops, flag) {
  if (ops[flag] === undefined) Reflect.set(ops, flag, true);
  return ops[flag] === true;
}

function reuseFlan(ops) {
  return prefer(ops, 'flanEncoderReuse') && prefer(ops, 'flanCrossKvReuse');
}

// Only the authenticated S6 graph can request the private resident path.
// Keep both activation caches and the S16 suffix schedule off.
function sixKernel(ops, owned) {
  const ready = ops.flan6FmaReady;
  const plain = owned && ops.flan6ResidentReady === true && ready === false;
  if (!plain && (ready === undefined || ready === false)) return;
  const e = ops.e;
  if (typeof ops._reserveFlanHead !== 'function') throw Error('Invalid FLAN S6 reservation');
  if (plain) {
    if (typeof e?.gemm_f32 !== 'function' || e.gemm_fma_f32 !== undefined)
      throw Error('Inconsistent FLAN S6 SIMD setup');
    return e.gemm_f32;
  }
  if (ready !== true || typeof e?.gemm_fma_f32 !== 'function' || e.gemm_fma_f32 === e.gemm_f32)
    throw Error('Inconsistent FLAN S6 FMA setup');
  return e.gemm_fma_f32;
}

// The S16 kernel shares the ordinary encoder and decoder caches. Keep the
// same projection across cache hits, including a one-token suffix.
function sixteenKernel(ops) {
  const ready = ops.flan16FmaReady;
  const { gemm_f32:gemm, gemm_fma_f32:fma } = ops.e ?? {};
  const reserve = ops._reserveFlanHead;
  if (typeof ready !== 'boolean' || ops.path !== 'simd128' || ops.isSimd !== true ||
      typeof gemm !== 'function' || typeof reserve !== 'function' ||
      (ready ? typeof fma !== 'function' || fma === gemm : fma !== undefined) ||
      typeof ops._reserveFlan !== 'function' || ops.flanEncoderReuse !== true ||
      ops.flanCrossKvReuse !== true || ops.flanSuffixReuse !== true || ops.flanResidentWeights !== true)
    throw Error('Inconsistent FLAN S16 FMA setup');
  return { gemm, fma, reserve, memory:ops.mem };
}

// A successful reservation may grow memory before returning the pack.
// Check the final view even on plain SIMD, where no FMA check pins it.
function currentWeights(memory, ops, pack) {
  const { bytes, buffer, byteOffset, manifest } = pack;
  return ops.mem === memory && ops.e.memory === memory && memory.buffer === buffer &&
    bytes.buffer === buffer && bytes.byteOffset === byteOffset &&
    bytes.byteLength > 0 && bytes.byteLength === manifest.total_bytes;
}

// Independently predict the native calls from the admitted tokens, before
// the engine can change its cache. A new encoder needs 40 extra projections
// and 8 layers of 6 heads over 12 input tokens. Each changed decoder row
// needs 8 layers of 6 heads twice (self and cross), plus 49 projections
// per call. A one-row plain SIMD projection uses one GEMV instead of GEMM.
function sixteenWork({ B, enc_ids, dec_ids }, prev) {
  const enc = new Int32Array(enc_ids), dec = new Int32Array(dec_ids);
  if (!prev || prev.enc.length !== enc.length || !enc.every((v,i) => v === prev.enc[i]) || !dec.some(Boolean))
    return { enc, dec, count:89 + 2112 * B };
  let rows = 0;
  for (let i = 0; i < dec.length; i += 16) {
    let j = i;
    while (j < i + 16 && dec[j] === prev.dec[j]) j++;
    rows += i + 16 - j;
  }
  // An unchanged request still runs the entire decoder.
  return { enc, dec, count:49 + 96 * (rows || dec.length) };
}

// On setup failure there is no runner for the caller to close. Drain any
// asynchronous release before delegating, preserving the original failure.
async function failedSetup(ops, error) {
  try { await ops.destroy?.(); } catch { /* The setup error takes precedence. */ }
  throw error;
}

// Only the pinned dynamic FP32 ViT route opts in. Older cores ignore unknown
// flags, so check the prototype without invoking the instance getter.
async function prepareVitWasm(Ops, flags) {
  if (!('vitFmaReady' in (Ops.prototype ?? {}))) return { ops:new Ops(flags) };
  let ops;
  try {
    ops = new Ops({ ...flags, vitPanel:true, packedGemm:true, vitFma:true });
  } catch (error) {
    // Missing relaxed SIMD or non-fused rounding has a specific refusal.
    // Do not swallow unrelated constructor failures or invoke accessors.
    let message;
    try {
      if (typeof Error.isError === 'function' ? Error.isError(error) : error instanceof Error)
        message = Object.getOwnPropertyDescriptor(error, 'message')?.value;
    } catch { /* opaque error */ }
    if (typeof message !== 'string' || !message.startsWith('ViT FMA unavailable:')) throw error;
    return { ops:new Ops(flags) };
  }
  try {
    const ready = ops.vitFmaReady === true && ops.isSimd === true && ops.path === 'simd128';
    const e = ready ? ops.e : undefined;
    const gemm = e?.gemm_f32, packed = e?.gemm_packed_f32;
    if (dispatchCount(ops) !== 0) throw Error('Unexpected ViT setup dispatch');
    if (ready && typeof gemm === 'function' && typeof packed === 'function' && packed !== gemm)
      return { ops };
  } catch (error) {
    return failedSetup(ops, error);
  }
  await ops.destroy?.();
  return { ops:new Ops(flags) };
}

// Wrap the instance so async return never probes an operations.then getter.
async function prepare(core, backend, device, forceScalar, reuseQk, family, projection, wavNcl, wavWide, wavK23, wavResident, wavFeature, wavBase, ownedSix, request16, ownedSixteen) {
  const audioConv = reuseQk && family === 'wav2vec2';
  if (backend === 'wasm') {
    // The Base sequence has 49 frames. Keep tuning independent of the
    // 164-frame CTC pack and its specialized FC1 and PV kernels.
    if (wavBase) {
      const ops = new core.WasmPlan90Ops({
        forceScalar, batchedQk:true, batchedGemm:true, batchedConv:true,
        packedGemm:true, wavFc1:false, wavPv:false, wavTapMajor:false,
      });
      try {
        if (forceScalar || ops.isSimd !== true || ops.path !== 'simd128' ||
            typeof ops.e?.gemm_f32 !== 'function' || typeof ops.e?.gemm_packed_f32 !== 'function')
          throw Error('SIMD packed GEMM unavailable');
        return { ops };
      } catch (error) {
        return failedSetup(ops, error);
      }
    }
    const flags = {
      forceScalar, batchedQk: reuseQk, batchedGemm: reuseQk, batchedConv: audioConv,
      // Only the pinned dynamic speech route uses aligned FC1 packing.
      // The fixed B1 model and all other projections retain their order.
      wavFc1: audioConv && !forceScalar,
      wavPv: audioConv && !forceScalar,
      longAttention: reuseQk && family === 'asr_ext',
    };
    if (request16) {
      flags.flan16Fma = true;
      if (ownedSixteen !== undefined)
        return { ops:core.WasmPlan90Ops._fromFlan16Snapshot(flags, ownedSixteen) };
    }
    if (projection === 'flan-six') {
      flags.flan6Fma = true;
      if (ownedSix !== undefined)
        return { ops:core.WasmPlan90Ops._fromFlanSnapshot(flags, ownedSix) };
    }
    if (family === 'vit' && projection === 'vit' && reuseQk === true && !forceScalar)
      return prepareVitWasm(core.WasmPlan90Ops, flags);
    const winograd = projection === 'sd-panel-fma-softmax-winograd';
    const softmax = winograd || projection === 'sd-panel-fma-softmax';
    const fma = softmax || projection === 'sd-panel-fma';
    const panel = fma || projection === 'sd-panel';
    if (family !== 'unet_sd' || (!panel && projection !== 'sd-pv')) return { ops:new core.WasmPlan90Ops(flags) };
    const variant = winograd ? 'SD Winograd' : softmax ? 'SD panel FMA softmax' :
      fma ? 'SD panel FMA' : panel ? 'SD panel' : 'SD PV';
    if (!reuseQk || forceScalar) throw Error(variant + ' requires batched SIMD');
    flags[panel ? 'sdPanel' : 'sdPv'] = true;
    if (fma) flags.sdFma = true;
    if (softmax) flags.sdSoftmax = true;
    if (winograd) flags.sdWinograd = true;
    const ops = new core.WasmPlan90Ops(flags);
    try {
      // Older cores can ignore constructor flags and expose only generic GEMM.
      const { isSimd, path, e } = ops;
      const gemm = e?.gemm_f32, fused = fma && e?.gemm_fma_f32;
      const normalize = softmax && e?.sd_softmax_f32;
      if (isSimd !== true || path !== 'simd128' || typeof gemm !== 'function' ||
          (panel ? ops.sdPanelReady !== true : typeof e?.sd_pv_f32 !== 'function') ||
          (fma && (ops.sdFmaReady !== true || typeof fused !== 'function' || fused === gemm)) ||
          (softmax && (ops.sdSoftmaxReady !== true || typeof normalize !== 'function' ||
            normalize === gemm || normalize === fused)) ||
          (winograd && ops.sdWinogradReady !== true))
        throw Error(variant + ' SIMD kernel unavailable');
      return { ops };
    } catch (error) {
      return failedSetup(ops, error);
    }
  }
  const ops = new core.WebGpuPlan90Ops(device);
  try {
    await ops.init();
    // Keep Bolt on standard tiled linear. The small variant changes the
    // pipeline selected for the short encoder and decoder sequences.
    if (projection === 'chronos-bolt') {
      await ops.setSharedAttention(true);
      await ops.setTiledLinear(true);
      return { ops };
    }
    if (reuseQk) {
      const vit = projection === 'vit' && typeof ops.tryVitAttention === 'function' && prefer(ops, 'vitClsOnly');
      const sdOnline = projection === 'sd-online' && family === 'unet_sd';
      const sd = sdOnline || (projection === 'sd' && family === 'unet_sd');
      const flanSix = projection === 'flan-six-packed' && 'flanSixAttentionReady' in ops;
      if (flanSix && ops.flanSixAttentionReady !== false) throw Error('Invalid FLAN S6 initial state');
      const flags = sd ? { sd } : vit ? { vit } : flanSix ? { flanSix } : undefined;
      if (sdOnline) flags.sdOnline = true;
      await ops.setSharedAttention(true, flags);
      if (sd && ops.sdAttentionReady !== true) throw Error('SD attention unavailable');
      if (sdOnline && ops.sdOnlineReady !== true) throw Error('SD online attention unavailable');
      // setTiledLinear compiles the indexed pipeline only when requested.
      if (projection === 'flan' && typeof ops.splitCrossKV === 'function' && reuseFlan(ops) &&
          typeof ops.projectFlanRows === 'function') prefer(ops, 'flanPrefixReuse');
      await ops.setTiledLinear(true, { small: true, flan: family === 't5bart' });
      if (flanSix) {
        const packedSix = ops.flanSixAttentionReady;
        if (typeof packedSix !== 'boolean') throw Error('Invalid FLAN S6 attention state');
        return { ops, packedSix };
      }
      if (wavBase) {
        await ops.setTiledConv(true);
      } else if (audioConv) {
        const flash = typeof ops.tryWavAttention === 'function' && prefer(ops, 'wavFlash');
        if (wavNcl) {
          if (!flash || typeof ops.groupNormNcl !== 'function') throw Error('NCL kernel unavailable');
          const features = { wavOrder:true, wavFlash:true, wavNcl:true };
          if (wavWide) features.wavWide = true;
          if (wavK23) features.wavK23 = true;
          if (wavResident) features.wavResident = true;
          if (wavFeature) features.wavFeature = true;
          await ops.setTiledConv(true, features);
          if (ops.wavNclReady !== true) throw Error('NCL pipeline unavailable');
          if (wavWide && ops.wavWideReady !== true) throw Error('Wav2Vec2 wide projection unavailable');
          if (wavK23 && ops.wavK23Ready !== true) throw Error('Wav2Vec2 K23 pipeline unavailable');
          if (wavResident && ops.wavResidentReady !== true) throw Error('Wav2Vec2 resident layout unavailable');
          if (wavFeature && ops.wavFeatureReady !== true) throw Error('Wav2Vec2 feature pipeline unavailable');
        } else {
          await ops.setTiledConv(true, flash ? { wavOrder: true, wavFlash: true } : { wavOrder: true });
        }
      }
    }
    return { ops };
  } catch (error) {
    return failedSetup(ops, error);
  }
}

// Classifying a thrown Proxy can itself throw or change the answer on a
// second read. Record non-refusals by identity, including frozen objects.
const dispatchedErrors = new WeakSet();
export function mayReplayPlan90(error) {
  if (dispatchedErrors.has(error)) return false;
  try { return error instanceof GpuRefusal; } catch { return false; }
}

export function afterPlan90Work(error) {
  if (!mayReplayPlan90(error)) {
    if (error !== null && (typeof error === 'object' || typeof error === 'function'))
      dispatchedErrors.add(error);
    return error;
  }
  let message;
  try { message = Object.getOwnPropertyDescriptor(error, 'message')?.value; } catch { /* opaque error */ }
  return Error(typeof message === 'string' ? message : 'Plan-90 failed after dispatch', {cause:error});
}

// A prototype value, accessor or mutable flag cannot bind a dispatch schedule
// to this specific engine. Do not invoke an accessor while checking support.
function boltCapability(engine, key, hidden = false) {
  const marker = Object.getOwnPropertyDescriptor(engine, key);
  return marker && Object.hasOwn(marker, 'value') && marker.value === true &&
    !marker.writable && !marker.configurable && (!hidden || !marker.enumerable);
}

// Limited devices retain the last supported schedule. A conflicting answer
// makes the schedule ambiguous and must stop setup.
async function negotiateBoltDispatches(ops, count, negotiateDirect) {
  const configure = ops.setChronosBoltFused;
  if (typeof configure !== 'function') throw Error('Chronos-Bolt fusion setup unavailable');
  const fused = await Reflect.apply(configure, ops, []);
  if (typeof fused !== 'boolean' || ops.chronosBoltFusedReady !== fused ||
      ops.chronosBoltReady !== true || ops.totalDispatches !== count)
    throw Error('Inconsistent Chronos-Bolt fusion setup');
  if (!negotiateDirect) return fused ? 117 : 185;

  // Fusion resets direct attention. Only a separate, successful
  // negotiation may replace the six four-dispatch groups.
  if (ops.chronosBoltDirectReady !== false || ops.totalDispatches !== count)
    throw Error('Inconsistent Chronos-Bolt direct state');
  if (!fused) return 185;
  const configureDirect = ops.setChronosBoltDirect;
  if (typeof configureDirect !== 'function') throw Error('Chronos-Bolt direct setup unavailable');
  const direct = await Reflect.apply(configureDirect, ops, []);
  if (typeof direct !== 'boolean' || ops.chronosBoltDirectReady !== direct ||
      ops.chronosBoltFusedReady !== true || ops.chronosBoltReady !== true || ops.totalDispatches !== count)
    throw Error('Inconsistent Chronos-Bolt direct setup');
  return direct ? 99 : 117;
}

// Check each sample before subtraction can coerce a foreign value or
// collapse an unsafe integer pair into a plausible dispatch delta.
function dispatchCount(ops) {
  const count = ops.totalDispatches;
  if (!Number.isSafeInteger(count) || count < 0) throw Error('Plan-90 dispatch counter unavailable');
  return count;
}

// The single-file reader has already inspected the last export descriptor.
// Invoke that exact function with the original receiver, without a second
// get on the wrapper. Keep the ordinary path unchanged for other plans.
function runWasm(core, admission, family, tfw, inputs, ops) {
  if (admission && Object.hasOwn(admission, 'monoRun'))
    return Reflect.apply(admission.monoRun, core, [family, tfw, inputs, { ops }]);
  return core.runPlan90Wasm(family, tfw, inputs, { ops });
}

export async function openPlan90(core, {
  family, tfw, backend, device, forceScalar = false, reuseQk = false, verifiedFlan = false, projection, initializeFlan, ownedSix, ownedSixteen,
  flan16Fma = false,
  wavNcl = false, wavWide = false, wavK23 = false, wavResident = false, wavFeature = false, wavBase = false,
}, revalidate = undefined, initializeGpu = undefined) {
  if (backend !== 'wasm' && backend !== 'webgpu') throw Error('Invalid Plan-90 backend');
  const gpu = backend === 'webgpu';
  const six = projection === 'flan-six';
  if (flan16Fma !== false && (flan16Fma !== true || gpu || family !== 't5bart' ||
      reuseQk !== true || forceScalar || verifiedFlan !== true || projection !== 'flan' ||
      tfw !== undefined || typeof initializeFlan !== 'function' || ownedSix !== undefined))
    throw Error('FLAN S16 FMA requires a verified WASM graph');
  // A legacy peer must see the exact options it previously accepted.
  const request16 = flan16Fma && 'flan16FmaReady' in (core.WasmPlan90Ops?.prototype ?? {});
  if (ownedSixteen !== undefined && (!request16 || typeof core.WasmPlan90Ops._fromFlan16Snapshot !== 'function'))
    throw Error('Invalid FLAN S16 snapshot');
  if (projection === 'flan-six-packed' && (!gpu || family !== 't5bart' || !reuseQk || forceScalar ||
      verifiedFlan || !tfw || initializeFlan || ownedSix))
    throw Error('Packed FLAN S6 requires a verified WebGPU graph');
  if (six && (gpu || family !== 't5bart' || !reuseQk || forceScalar || verifiedFlan ||
      tfw !== undefined || typeof initializeFlan !== 'function'))
    throw Error('FLAN S6 requires a verified WASM graph');
  if (wavBase && (core.WAV2VEC2_BASE_OUTPUTS !== true || family !== 'wav2vec2' || !reuseQk || wavNcl))
    throw Error('Wav2Vec2 Base requires dual outputs on the dynamic encoder route');
  if (wavFeature && !wavResident) throw Error('Fused Wav features require resident projections');
  if (wavResident && !wavK23) throw Error('Resident projections require K23');
  if (wavK23 && !wavWide) throw Error('K23 requires wide Wav2Vec2 projections');
  if (wavWide && !wavNcl) throw Error('Wide Wav2Vec2 projections require NCL');
  if (wavNcl && (!gpu || !reuseQk || family !== 'wav2vec2'))
    throw Error('NCL requires the dynamic WebGPU Wav2Vec2 route');
  const registry = gpu ? core.PLAN90_WEBGPU_ENGINES : core.PLAN90_WASM_ENGINES;
  if (!Object.hasOwn(registry, family)) throw Error('Unknown Plan-90 family');
  const bolt = projection === 'chronos-bolt';
  let negotiateFusion = false, negotiateDirect = false;
  if (bolt) {
    const engine = Object.getOwnPropertyDescriptor(registry, 'ts_fm')?.value;
    const run = gpu ? core.runPlan90WebGpu : core.runPlan90Wasm;
    if (family !== 'ts_fm' || tfw.arch !== 'chronos_bolt' || !reuseQk || forceScalar ||
        typeof run !== 'function' || typeof engine !== 'function' || !boltCapability(engine, 'chronosBolt'))
      throw Error('Chronos-Bolt engine unavailable');
    if (gpu && 'chronosBoltFused' in engine) {
      if (!boltCapability(engine, 'chronosBoltFused')) throw Error('Invalid Chronos-Bolt fusion marker');
      negotiateFusion = true;
    }
    if (gpu && 'chronosBoltDirect' in engine) {
      if (!negotiateFusion || !boltCapability(engine, 'chronosBoltDirect', true))
        throw Error('Invalid Chronos-Bolt direct marker');
      negotiateDirect = true;
    }
  }
  const { ops, packedSix } = await prepare(core, backend, device, forceScalar, reuseQk, family, projection, wavNcl, wavWide, wavK23, wavResident, wavFeature, wavBase, ownedSix, request16, ownedSixteen);
  let path, flanSession, lastFlanCount, sixProjection, sixteenProjection, priorTokens, boltGpuCount = 185;
  try {
    const count = dispatchCount(ops);
    if (packedSix !== undefined && count !== 0) throw Error('Unexpected FLAN S6 setup dispatch');
    if (!gpu && family === 't5bart') lastFlanCount = count;
    path = gpu ? 'webgpu' : ops.path;
    if (bolt && (ops.chronosBoltReady !== true ||
        (!gpu && (path !== 'simd128' || ops.isSimd !== true || typeof ops.e?.gemm_f32 !== 'function'))))
      throw Error('Chronos-Bolt kernels unavailable');
    if (negotiateFusion) boltGpuCount = await negotiateBoltDispatches(ops, count, negotiateDirect);
    const flan = !gpu && family === 't5bart' && verifiedFlan === true;
    const simdFlan = flan && projection === 'flan' && !forceScalar && path === 'simd128' && ops.isSimd === true;
    if (simdFlan) reuseFlan(ops);

    const cache = flan && ops.flanEncoderReuse === true && ops.flanCrossKvReuse === true;
    const resident = cache && simdFlan && prefer(ops, 'flanSuffixReuse') &&
      typeof ops._residentFlan === 'function' && prefer(ops, 'flanResidentWeights');
    if (six) {
      if (ownedSix !== undefined && ops.mem !== ownedSix) throw Error('Foreign FLAN snapshot');
      if (count !== 0) throw Error('Unexpected FLAN setup dispatch');
      sixProjection = sixKernel(ops, ownedSix);
      if (sixProjection && !prefer(ops, 'flanResidentWeights')) throw Error('Invalid FLAN S6 reservation');
      tfw = await initializeFlan(sixProjection ? ops : undefined);
      initializeFlan = undefined;
      if (sixKernel(ops, ownedSix) !== sixProjection || dispatchCount(ops) !== 0)
        throw Error('Invalid FLAN S6 initialization');
    } else if (initializeFlan !== undefined) {
      if (!flan || projection !== 'flan' || tfw !== undefined || count !== 0)
        throw Error('Invalid FLAN weight initialization');
      if (request16) {
        if (ownedSixteen !== undefined && ops.mem !== ownedSixteen) throw Error('Foreign FLAN snapshot');
        ownedSixteen = undefined;
        sixteenProjection = sixteenKernel(ops);
        if (!resident) throw Error('Invalid FLAN S16 reservation');
      }
      // The adapter hashes the private copy before binding the reader.
      // A refused reservation retains a JS snapshot without retrying growth.
      tfw = await initializeFlan(resident && typeof ops._reserveFlan === 'function' ? ops : undefined);
      initializeFlan = undefined;
      if (request16 && !sameProjection()) throw Error('Invalid FLAN S16 initialization');
      if (dispatchCount(ops) !== 0) throw Error('Unexpected FLAN setup dispatch');
    } else if (resident) {
      tfw = ops._residentFlan(tfw) ?? tfw;
    }
    if (cache) {
      flanSession = { current:null };
      Object.defineProperty(tfw, 'flanCrossKvSession', { value: flanSession });
    }
  } catch (error) {
    return failedSetup(ops, error);
  }
  function invalidate() {
    if (flanSession) flanSession.current = null;
    priorTokens = undefined;
  }

  function sameProjection() {
    try {
      const { gemm, fma, reserve } = sixteenKernel(ops);
      return gemm === sixteenProjection.gemm && fma === sixteenProjection.fma &&
        reserve === sixteenProjection.reserve && currentWeights(sixteenProjection.memory, ops, tfw);
    }
    catch { return false; }
  }

  // Only an admitted SDK call can delegate. Reserve for this batch in
  // queue order, so a failed growth need not disable smaller requests.
  function flanRefused(inputs, admission, before) {
    if (gpu || family !== 't5bart' || (!admission && !request16)) return false;
    const reserve = request16 ? sixteenProjection.reserve : ops._reserveFlanHead;
    const valid = !request16 || (inputs.Sd === 16 && sameProjection());
    if (sixProjection && (sixKernel(ops, ownedSix) !== sixProjection || typeof reserve !== 'function'))
      throw Error('Invalid FLAN S6 reservation');
    // A wrapper can change settings even when the optional hook is absent.
    const ready = valid && (typeof reserve !== 'function' || Reflect.apply(reserve, ops, [tfw, inputs.B * inputs.Sd]));
    const changed = request16 && (!valid || !sameProjection());
    if (dispatchCount(ops) !== before) throw Error('Unexpected FLAN reservation dispatch');
    if (typeof ready !== 'boolean') throw Error('Invalid FLAN reservation result');
    if (revalidate?.(admission)) return true;
    if (ready && !changed) return false;
    const reason = changed ? 'FLAN S16 projection unavailable' : 'FLAN WASM scratch unavailable';
    if (!admission) throw Error(reason);
    admission.transient = reason;
    return true;
  }

  async function execute(inputs, admission) {
    if (family === 'detr_ext') checkDetr(tfw.config, inputs);
    // Only the pinned session can request dual output, never a caller feed.
    if (wavBase) inputs.returnFeatures = true;
    // The ordinary six-position GPU plan calls the checked engine directly.
    // Move its init barrier here, between the two admission checks.
    if (gpu && initializeGpu) await initializeGpu(ops);
    let before;
    try {
      before = dispatchCount(ops);
      // Reading a foreign counter may itself change the session settings.
      if (revalidate?.(admission) || flanRefused(inputs, admission, before)) {
        invalidate();
        return;
      }
    } catch (error) {
      if (lastFlanCount === undefined || !admission) throw error;
      // A reservation hook or its getter can dispatch before throwing.
      // If the initial read failed, compare against the last verified count.
      let idle = false;
      try { idle = ops.totalDispatches === (before ?? lastFlanCount); } catch { /* unknown */ }
      throw idle ? error : afterPlan90Work(error);
    }
    // The pinned SIMD schedule switches to direct attention at B=16.
    // Read B before the engine receives the mutable request.
    const boltCount = bolt && (gpu ? boltGpuCount : inputs.B <= 8 ? 102+432*inputs.B : 174+384*inputs.B);
    // Packed S6 consumes all 16 QKV and 8 KV projections without the
    // 48 + 16 split dispatches. Older WebGPU cores keep their own schedule.
    const sixCount = packedSix ? 211 : sixProjection ? 89 + 1152 * inputs.B : 0;
    const work = sixteenProjection && sixteenWork(inputs, priorTokens);
    let output, returned = false;
    try {
      output = gpu
        ? await core.runPlan90WebGpu(family, tfw, inputs, ops)
        : await runWasm(core, admission, family, tfw, inputs, ops);
      returned = true;
      const after = dispatchCount(ops);
      if (lastFlanCount !== undefined) lastFlanCount = after;
      const dispatches = after - before;
      if (!Number.isSafeInteger(dispatches) || dispatches <= 0) throw Error('No Plan-90 dispatch recorded');
      if (bolt && dispatches !== boltCount) throw Error('Unexpected Chronos-Bolt dispatch count');
      if ((sixProjection || packedSix) && dispatches !== sixCount) throw Error('Unexpected FLAN S6 dispatch count');
      if (work && dispatches !== work.count) throw Error('Unexpected FLAN S16 dispatch count');
      // The pinned SD 1.5 B1 schedule adds 19,648 transforms and replaces
      // 22 convolutions with 1,296 GEMMs. Reject a stale softmax-only runner
      // even if its ops object advertises Winograd support.
      if (!gpu && family === 'unet_sd' && projection === 'sd-panel-fma-softmax-winograd' &&
          dispatches !== 118068) throw Error('Unexpected SD Winograd dispatch count');
      // Pinned Wav2Vec2 Flash has 128 dispatches. Native channel-major
      // normalization eliminates both transposes in its feature extractor.
      // The feature kernel also folds GroupNorm into the first convolution.
      if (wavNcl && dispatches !== (wavFeature ? 125 : 126)) throw Error('Unexpected Wav2Vec2 NCL dispatch count');
      if (wavBase) output = wavBaseSnapshot(output);
      if (!checkOutput(output, family, backend, wavBase)) throw Error('Invalid Plan-90 output');
      if (work) priorTokens = work;
      return { output, dispatches };
    } catch (error) {
      // ViT counts completed WASM exports. Its first projection can write
      // before returning, so an unchanged count cannot prove it was idle.
      if (!gpu && family === 'vit' && projection === 'vit') throw afterPlan90Work(error);
      // Check the counter before touching the foreign exception. Only an
      // unchanged, readable counter can establish that no work took place.
      let idle = false;
      if (!returned && Number.isSafeInteger(before) && before >= 0) {
        try { idle = ops.totalDispatches === before; } catch { /* no replay */ }
      }
      throw idle ? error : afterPlan90Work(error);
    }
  }

  let pending = Promise.resolve(), closing;
  return {
    path,
    async run(inputs, admission = undefined) {
      if (closing) throw Error('Plan-90 runner closed');
      let copy;
      try {
        copy = Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, snapshot(family, k, v)]));
      } catch (error) {
        if (flanSession) pending = pending.then(invalidate);
        throw error;
      }
      const result = pending.then(() => {
        // A queued snapshot can outlive its admission settings. Only the
        // adapter supplies this check and can delegate its private feeds.
        if (revalidate?.(admission)) {
          invalidate();
          return;
        }
        return execute(copy, admission);
      });
      // One failure belongs to its caller. Later calls and close still run.
      pending = result.then(() => {}, invalidate);
      return result;
    },
    close() {
      return (closing ??= pending.then(() => {
        invalidate();
        tfw = null;
        // A retained runner must not pin the graph via the exported WASM function.
        ownedSix = sixProjection = sixteenProjection = undefined;
        return ops.destroy?.();
      }));
    },
  };
}

// SPDX-License-Identifier: MIT
import {WasmPlan90Ops} from './wasm_ops.mjs';
import {encodeSam21Wasm} from './sam21_wasm_encoder.mjs';
import {decodeSam21Wasm} from './sam21_wasm_decoder.mjs';
import {sam21WasmMasks} from './sam21_wasm_masks.mjs';

function tensor(a, length, name) {
  if (!(a instanceof Float32Array) || a.length !== length) throw Error('Invalid SAM ' + name);
  for (let i=0; i<length; i++) if (!Number.isFinite(a[i])) throw Error('Nonfinite SAM ' + name);
  return a;
}

// The SDK also verifies the identities of all assets before calling this
// factory. Retain private views so later caller mutations cannot change them.
function prepare(weights, layout, position) {
  if (!(weights instanceof Float32Array) || weights.length !== 31441233) throw Error('Invalid SAM pack');
  if (!(position instanceof Float32Array) || position.length !== 256*256*96) throw Error('Invalid SAM position');
  const entries = Object.entries(layout ?? {});
  if (entries.length !== 309) throw Error('Invalid SAM layout');
  const ranges = entries.map(([name, entry]) => {
    if (!Array.isArray(entry) || entry.length !== 2) throw Error('Invalid SAM layout');
    const [start, dims] = entry;
    if (!Number.isSafeInteger(start) || !Array.isArray(dims) || !dims.length) throw Error('Invalid SAM layout');
    let end = 1;
    for (const n of dims) {
      if (!Number.isSafeInteger(n) || n < 1) throw Error('Invalid SAM layout');
      end *= n;
    }
    return {name, start, end:start + end};
  }).sort((a,b)=>a.start-b.start);
  const pack = tensor(new Float32Array(weights), weights.length, 'pack');
  const params = new Map();
  let next = 0;
  for (const {name,start,end} of ranges) {
    if (start !== next || end > pack.length) throw Error('Invalid SAM layout');
    params.set(name, pack.subarray(start,end));
    next = end;
  }
  if (next !== pack.length) throw Error('Invalid SAM layout');
  function values(key) {
    if (!params.has(key)) throw Error('Missing SAM parameter ' + key);
    return params.get(key);
  }
  const pair = key => [values(key+'.weight'), values(key+'.bias')];
  return {values, pair, position:tensor(new Float32Array(position), position.length, 'position')};
}

function execute(ops, assets, image) {
  function stage(fn) {
    const before = ops.totalDispatches;
    const value = fn();
    if (!Number.isSafeInteger(ops.totalDispatches) || ops.totalDispatches <= before)
      throw Error('Missing SAM SIMD work');
    return value;
  }
  const {pair, values, position} = assets;
  const features = stage(()=>encodeSam21Wasm(ops, pair, position, image));
  if (!Array.isArray(features) || features.length !== 3) throw Error('Invalid SAM features');
  tensor(features[0], 256*256*32, 's0');
  tensor(features[1], 128*128*64, 's1');
  tensor(features[2], 64*64*256, 'neck');
  const decoded = stage(()=>decodeSam21Wasm(ops, pair, values, features));
  tensor(decoded.queries, 8*256, 'queries');
  tensor(decoded.keys, 4096*256, 'keys');
  const output = stage(()=>sam21WasmMasks(ops, pair, decoded, features));
  tensor(output, 196611, 'output');
  for (let i=0; i<3; i++) if (output[i]<0 || output[i]>1) throw Error('Invalid SAM output score');
  return output;
}

function runner(ops, assets) {
  let dispatches=0, decoderCalls=0, closed=false, pending=null, closing;
  return {
    work:()=>({dispatches, submits:0, decoderCalls}),
    async run(image) {
      if (closed) throw Error('SAM runner closed');
      if (pending) throw Error('SAM runner busy');
      if (!(image instanceof Float32Array) || image.length !== 3*1024*1024) throw Error('Invalid SAM image');
      const input = tensor(new Float32Array(image), 3*1024*1024, 'image');
      pending = Promise.resolve().then(()=>execute(ops, assets, input));
      try {
        const output = await pending;
        decoderCalls++;
        return output;
      } finally {
        // Keep partial work visible to the adapter so it cannot replay.
        dispatches = ops.totalDispatches;
        pending = null;
      }
    },
    close() {
      closed = true;
      return closing ??= (async()=>{
        try { await pending; } catch { /* the caller of run receives the error */ }
        try { ops.destroy(); } finally { assets = ops = null; }
      })();
    },
  };
}

/** B1 Hiera Tiny, fixed positive point (480,270). No ORT or GPU stages. */
export async function createSam21CompleteWasm(weights, layout, position) {
  const ops = new WasmPlan90Ops({batchedGemm:true, packedGemm:true, batchedQk:true});
  try {
    if (ops.isSimd !== true || ops.path !== 'simd128' || typeof ops.samAttention !== 'function' ||
        !['gemm_f32','gemm_packed_f32','gemv_f32','layernorm_f32'].every(k=>typeof ops.e?.[k]==='function'))
      throw Error('SAM SIMD unavailable');
    return runner(ops, prepare(weights, layout, position));
  } catch (error) {
    ops.destroy();
    throw error;
  }
}

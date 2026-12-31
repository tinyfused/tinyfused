// SPDX-License-Identifier: MIT
import { barkPlan } from './plan90_bark.js';
import { monoCoreReady } from './flan/repack.js';
import { ssflowSessions } from './plan90_ssflow.js';
import { matchesDigest, Unsupported } from './onnx.js';
import { afterPlan90Work, mayReplayPlan90, openPlan90 } from './plan90_runner.js';
import { attachedRecord, sessionAdapter, permanentReason, pin, queuedPlan, matchesEntry, takeFlanCopy, finalSwitch } from './session_adapter.js';
import { GpuRefusal } from './gpu_refusal.js';
import { borrowed, finiteBlock, read, snapshot as tensorSnapshot, tensor } from './tensor_data.js';

// Only the registered tokenizer layout is eligible. Empty text still
// contains CLS and SEP. All padding follows SEP and uses token ID zero.
function miniLMRows(ids, mask, width) {
  for (let start = 0; start < ids.length; start += width) {
    const end = start + width;
    let i = start;
    while (i < end && mask[i] === 1) {
      if (ids[i] === 0) return false;
      i++;
    }
    if (i - start < 2 || ids[start] !== 101 || ids[i - 1] !== 102) return false;
    for (; i < end; i++) if (mask[i] !== 0 || ids[i] !== 0) return false;
  }
  return true;
}

// Internal. Each session factory receives a separate descriptor.
export function miniLMDynamic() {
  const S = 14;
  return {
    shapes: { input_ids: [S], attention_mask: [S] },
    integer: ['input_ids', 'attention_mask'],
    accepts: ({input_ids, attention_mask}) =>
      input_ids.every(id => id >= 0 && id < 30522) && miniLMRows(input_ids, attention_mask, S),
    inputs: (B, xs) => ({ B, S, ...xs }),
    output: 'sentence_embedding',
    result: [384],
  };
}

export function flanDynamic(Sd) {
  const vocab = 32128;
  return {
    shapes: { input_ids: [12], decoder_input_ids: [Sd] },
    integer: ['input_ids', 'decoder_input_ids'],
    accepts: xs => Object.values(xs).every(ids => ids.every(id => id >= 0 && id < vocab)),
    inputs: (B, xs) => ({ B, S:12, Sd, enc_ids:xs.input_ids, dec_ids:xs.decoder_input_ids }),
    result: [Sd, vocab],
    // The full lm_head.w is bound as FP32 even for a mixed-precision pack.
    flanLogits: true,
    weightBindingBytes: 512 * vocab * Float32Array.BYTES_PER_ELEMENT,
    bindingBytesPerItem: Sd * vocab * Float32Array.BYTES_PER_ELEMENT,
  };
}

// The pinned 1 s Wav2Vec2Model graph returns the normalized features before
// projection as well as the final encoder state, in this specific order.
const wavBaseOutputs = { last_hidden_state:[49,768], extract_features:[49,512] };
export function wavBaseDynamic() {
  const T = 16000;
  return {
    wavBase:true, shapes:{input_values:[T]}, integer:[],
    // First convolution activation and positional convolution weights.
    bindingBytesPerItem:3199*512*Float32Array.BYTES_PER_ELEMENT,
    weightBindingBytes:768*48*128*Float32Array.BYTES_PER_ELEMENT,
    accepts:({input_values}) => input_values.every(v => v >= -16 && v <= 16),
    inputs:(B,{input_values:audio}) => ({ B, T, audio }),
  };
}

// Pinned Vocos.decode receives channels-first log mel features. The centered
// inverse STFT trims one FFT window across the two ends of each waveform.
export function vocosDynamic() {
  const T = 128;
  return {
    shapes:{mel:[100,T]}, integer:[], output:'audio', result:[(T-1)*256],
    bindingBytesPerItem:T*1536*Float32Array.BYTES_PER_ELEMENT,
    weightBindingBytes:512*1536*Float32Array.BYTES_PER_ELEMENT,
    accepts:({mel})=>mel.every(Number.isFinite),
    inputs:(B,{mel})=>({B,T,mel}),
  };
}

// The upstream AST feed is time-major, the existing engines consume
// frequency-major spectrograms. Keep each sample in its own contiguous span.
export function astDynamic() {
  const H=128, W=1024, stride=H*W;
  return {
    shapes:{input_values:[W,H]}, integer:[], result:[527],
    bindingBytesPerItem:1214*3072*Float32Array.BYTES_PER_ELEMENT,
    accepts:({input_values})=>input_values.every(Number.isFinite),
    inputs:(B,{input_values:x})=>{
      const spec=new Float32Array(B*stride);
      for(let b=0;b<B;b++)for(let f=0;f<H;f++)for(let t=0;t<W;t++)
        spec[b*stride+f*W+t]=x[b*stride+t*H+f];
      return {B,H,W,spec};
    },
  };
}

// ImageNet RGB preprocessing is performed by the caller. Allow rounding
// at the two normalized FP32 endpoints of each color channel.
const cropPlane = 224 * 224;
const rgbBounds = [[0.485,0.229], [0.456,0.224], [0.406,0.225]].map(
  ([mean, std]) => [-mean / std - 1e-6, (1 - mean) / std + 1e-6]
);

function imageNetPixels({pixel_values: data}, plane = cropPlane) {
  for (let offset = 0; offset < data.length; offset += plane) {
    const [min, max] = rgbBounds[(offset / plane) % 3];
    for (let i = offset; i < offset + plane; i++)
      if (!(data[i] >= min && data[i] <= max)) return false;
  }
  return true;
}

function nhwc(B, data, plane = cropPlane) {
  const pixels = new Float32Array(data.length);
  for (let b = 0; b < B; b++) {
    const base = b * 3 * plane;
    for (let i = 0; i < plane; i++) {
      pixels[base + 3*i] = data[base + i];
      pixels[base + 3*i + 1] = data[base + plane + i];
      pixels[base + 3*i + 2] = data[base + 2*plane + i];
    }
  }
  return pixels;
}

export function sam21Geometry() {
  const side = 1024, plane = side * side;
  return {
    shape: [1,3,side,side], resultShape: [1,3 + 3 * 256 ** 2],
    accepts: data => data.length === 3 * plane && imageNetPixels({pixel_values:data}, plane),
    inputs: data => ({ B:1, H:side, W:side, img:nhwc(1, data, plane) }),
  };
}

export function imageDynamic(family) {
  if (family !== 'cnn' && family !== 'swin_segformer') throw Error('Unknown image family');
  const resnet = family === 'cnn';
  return {
    shapes: { pixel_values:[3,224,224] }, integer: [], result: [1000],
    // ResNet stem or Swin stage 0 QKV. Only FC1 is split into chunks.
    // The largest FP32 weights are
    // [512,512,3,3] and [3072,768] respectively.
    bindingBytesPerItem: (resnet ? 112*112*64 : 56*56*288) * Float32Array.BYTES_PER_ELEMENT,
    weightBindingBytes: 3072 * 768 * Float32Array.BYTES_PER_ELEMENT,
    accepts: imageNetPixels,
    inputs: (B, {pixel_values}) => ({ B, H:224, W:224, [resnet ? 'x' : 'img']:nhwc(B, pixel_values) }),
  };
}

// PatchTST rescales forecast errors by each channel's own standard deviation.
// The pinned 64-window bank peaks at 747.24 in magnitude and 102.755 in
// population deviation. Output accuracy still requires separate checks.
function patchSeriesInRange(x, start, steps, stride) {
  const end = start + steps * stride;
  let sum = 0;
  for (let i = start; i < end; i += stride) {
    if (!(Math.abs(x[i]) <= 747.24)) return false;
    sum += x[i];
  }
  const mean = sum / steps;
  let squared = 0;
  for (let i = start; i < end; i += stride) squared += (x[i] - mean) ** 2;
  return squared <= steps * 103 ** 2;
}

// Dynamic Granite export with seven complete histories and no observed mask.
export function patchTSTDynamic() {
  const S = 512, channels = 7;
  return {
    shapes: { past_values: [S,channels] }, integer: [], maxBatch: 64,
    // FC1 runs on 42 patches plus a CLS position for each series.
    bindingBytesPerItem: channels * 43 * 512 * Float32Array.BYTES_PER_ELEMENT,
    accepts({past_values}) {
      for (let base = 0; base < past_values.length; base += S * channels) {
        for (let c = 0; c < channels; c++)
          if (!patchSeriesInRange(past_values, base + c, S, channels)) return false;
      }
      return true;
    },
    inputs: (B, {past_values}) => ({ B, S, x:past_values }),
    output: 'prediction_outputs',
    result: [96,channels],
  };
}

const boltModel = 'autogluon/chronos-bolt-small';

// Classify a refusal during the initial read. An older call cannot update
// the reason of a later one, even if a getter starts another run.
function boltInputs(feeds, Tensor, device, profile, decline) {
  const input = fields(feeds, Object.prototype, 1) ? field(feeds, 'context') : undefined;
  if (input === undefined) return decline('expected only context');
  if (!(input instanceof Tensor) || Object.getPrototypeOf(input) !== Tensor.prototype)
    return decline('expected CPU float32 context');
  const dims = input.dims, B = dims?.[0];
  if (dims?.length !== 2 || dims[1] !== 96 || !Number.isSafeInteger(B))
    return decline('expected context shape [B,96]');
  if (![1,2,4,8,16,32].includes(B)) return decline('unsupported batch B=' + B);
  if (device) {
    const bytes = B * profile.bindingBytesPerItem;
    if (!(device.limits?.maxBufferSize >= bytes && device.limits.maxStorageBufferBindingSize >= bytes))
      return decline('activation binding unavailable');
  }
  const context = tensorSnapshot(Tensor, input, [B,96]);
  if (!context) return decline('expected CPU float32 context');
  // Accumulating in JS can hide overflow in the original FP32 reduction,
  // even on a constant series. 96 * (2^60)^2 leaves headroom for rounding.
  for (let i=0; i<context.length; i++) {
    const value = context[i];
    if (!Number.isFinite(value)) return decline('non-finite context');
    if (Math.abs(value) > 2 ** 59) return decline('normalization overflow risk');
  }
  return {B, values:{context}};
}

export function chronosBoltDynamic() {
  return {
    chronosBolt:true, shapes:{context:[96]}, integer:[],
    // The largest weight is a 576x2048 matrix. Six patches plus the
    // regression token occupy seven rows per example in the feedforward layer.
    weightBindingBytes:576*2048*4, bindingBytesPerItem:7*2048*4,
    inputs:(B, {context}) => ({B, context}),
    output:'quantile_preds', result:[9,12],
  };
}

const boltWork = new WeakMap();
export function chronosBoltWork(session) {
  const work = attachedRecord(boltWork, session);
  if (work) return { dispatches:work.dispatches };
}

// dynamicPlan has already checked B in 1..32 and copied the complete
// float32 [B,80,3000] input before calling accepts.
export function whisperTinyDynamic() {
  return {
    shapes: { mel: [80,3000] }, integer: [],
    accepts: ({mel}) => finiteBlock(mel, mel.length),
    inputs: (B, {mel}) => ({ B, T:3000, mel }),
    output: 'hidden',
    result: [1500,384],
  };
}

const sdPlane = 64 * 64;

// ORT exposes NCHW on both boundaries. Only the latent changes layout.
function sdLayout(B, data, toNhwc) {
  if (data.length !== B * 4 * sdPlane) throw Error('Invalid out_sample');
  const out = new Float32Array(data.length);
  for (let b = 0; b < B; b++) {
    const start = b * 4 * sdPlane;
    for (let p = 0; p < sdPlane; p++) {
      for (let c = 0; c < 4; c++) {
        const chw = start + c * sdPlane + p, hwc = start + p * 4 + c;
        if (toNhwc) out[hwc] = data[chw];
        else out[chw] = data[hwc];
      }
    }
  }
  return out;
}

// The optional graph tiles 4096/1024-token self-attention over queries
// and 4096-token LayerNorm over rows. Both graphs address the same checkpoint.
export function unetSd15Graph(sliced = false) {
  return sliced === true ? {
    size:1424109,
    digest:'716c587c4610b2444cac8c26d4fb8a14c5aae18401670deb659c91f6b35f3f3d',
  } : {
    size:1325135,
    digest:'fe4ee521623e9c6b919f2d7e462ddbd0e852ea560d1b662e504c52ee3946288e',
  };
}

export function unetSd15Dynamic() {
  return {
    shapes:{sample:[4,64,64], timestep:[], encoder_hidden_states:[77,768]},
    integer:[], output:'out_sample', result:[4,64,64],
    // The widened GEGLU projection and largest 3x3 skip convolution.
    bindingBytesPerItem:sdPlane*320*8*4, weightBindingBytes:1280*2560*9*4,
    accepts:values=>Object.values(values).every(v=>finiteBlock(v,v.length)),
    inputs:(B, {sample,timestep,encoder_hidden_states})=>({
      B, H:64, W:64, ctx_len:77, x:sdLayout(B,sample,true), ts:timestep, ctx:encoder_hidden_states,
    }),
    unpack:(B,output)=>sdLayout(B,output,false),
  };
}

const sdWork = new WeakMap();
export function unetSd15Work(session) {
  const work = attachedRecord(sdWork, session);
  if (work) return { ...work };
}

// Earlier cores accept one utterance. Check only the chosen provider and
// keep the descriptor shared by other sessions unchanged.
function whisperBatchProfile(dynamic, core, backend) {
  const registry = backend === 'webgpu' ? core.PLAN90_WEBGPU_ENGINES : core.PLAN90_WASM_ENGINES;
  const engine = registry?.asr_ext;
  const limit = engine && Object.getOwnPropertyDescriptor(engine, 'whisperMaxBatch')?.value;
  return limit === 32 ? dynamic : { ...dynamic, maxBatch: 1 };
}

// Keep dimensions in each request so queued calls cannot change another
// call's shape. Only the leading axis of the pinned export is symbolic.
function dynamicPlan(profile, runner, Tensor, device, work) {
  const { shapes, integer, accepts, inputs, result, maxBatch = 32 } = profile;
  const name = profile.output ?? 'logits';
  const entries = Object.entries(shapes);
  return {
    readInputs(feeds, _plan, _Tensor, decline) {
      if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype) return decline('invalid feeds');
      const first = Object.getOwnPropertyDescriptor(feeds, entries[0][0])?.value;
      if (!(first instanceof Tensor) || Object.getPrototypeOf(first) !== Tensor.prototype) return decline('invalid feeds');
      const B = first.dims[0];
      if (!Number.isSafeInteger(B) || B < 1 || B > maxBatch) return decline('unsupported batch');
      if (device && profile.bindingBytesPerItem) {
        const bytes = B * profile.bindingBytesPerItem;
        if (!bindingFits(device, bytes))
          return decline('activation binding unavailable');
      }
      const dims = Object.fromEntries(entries.map(([name, tail]) => [name, [B, ...tail]]));
      const values = read(Tensor, feeds, dims, ...integer);
      if (!values) return decline('invalid feeds');
      if (!accepts(values)) return decline('unsupported input values');
      return { B, values };
    },
    async run({B, values}, admission) {
      if (device && admission && profile.flanLogits)
        admission.flanBytes = B * profile.bindingBytesPerItem;
      const prediction = await runner.run(inputs(B, values), admission);
      if (prediction === undefined) return;
      const {output, dispatches} = prediction;
      try {
        if (profile.wavBase === true) {
          return Object.fromEntries(Object.entries(wavBaseOutputs).map(([key, tail]) =>
            [key, tensor(Tensor, key, output[key], [B, ...tail])]));
        }
        const data = profile.unpack ? profile.unpack(B, output) : output;
        const value = tensor(Tensor, name, data, [B, ...result]);
        if (work) work.dispatches += dispatches;
        return { [name]: value };
      } catch (error) { throw afterPlan90Work(error); }
    },
  };
}

// Both inputs are already private snapshots. Avoid a further full-size
// WebCrypto copy of each on Node. Yield between slices during large loads.
async function matchesSnapshot(bytes, digest, check) {
  const chunk = 4 * 1024 * 1024;
  const node = globalThis.process;
  if (bytes.byteLength <= chunk || !node?.versions?.node) return matchesDigest(bytes, digest);
  const createHash = node.getBuiltinModule?.('node:crypto')?.createHash;
  const yieldTask = node.getBuiltinModule?.('node:timers/promises')?.setImmediate;
  if (!createHash || !yieldTask) return matchesDigest(bytes, digest);
  const hash = createHash('sha256');
  for (let start = 0; start < bytes.byteLength; start += chunk) {
    if (start) {
      await yieldTask();
      ensureEligible(check);
    }
    hash.update(bytes.subarray(start, start + chunk));
  }
  return hash.digest('hex') === digest;
}

// A local repack changes the source path and cache signature. Bolt uses
// the original safetensors file, whose mapping has no local fields.
function repackedMetadata({ model_id, sig, ...metadata }) { return metadata; }

function boltSource(source) {
  if (!source || Object.getPrototypeOf(source) !== Object.prototype)
    throw new Unsupported('Plan-90 Chronos-Bolt source required');
  const weights = field(source, 'weights'), manifest = field(source, 'manifest');
  if (!(weights instanceof Uint8Array)) throw new Unsupported('Plan-90 Chronos-Bolt weights required');
  if (!manifest || Object.getPrototypeOf(manifest) !== Object.prototype)
    throw new Unsupported('Plan-90 Chronos-Bolt manifest required');
  if (Reflect.ownKeys(source).length !== 2)
    throw new Unsupported('Plan-90 Chronos-Bolt unexpected source fields');
  return {weights, manifest};
}

function boltMetadata(manifest) {
  let json;
  try { json = JSON.stringify(manifest); } catch { /* malformed or circular metadata */ }
  if (!json) throw new Unsupported('Plan-90 Chronos-Bolt invalid manifest');
  return json;
}

// The published FP32 packs keep full floats in the slots normally read as f16.
function fullPrecisionPack(core, bytes, manifest, vitWasm = false) {
  class FullPrecisionWeights extends core.TfwWeights {
    f16(name, count) { return this.f32(name, count); }
  }
  const proto = FullPrecisionWeights.prototype;
  const f16 = proto.f16;
  const reader = new FullPrecisionWeights(bytes, manifest);
  if (vitWasm) {
    // This class belongs to the adapter. Do not inspect or change the reader,
    // which a different core can freeze or return through a proxy.
    try {
      Object.defineProperty(FullPrecisionWeights, Symbol.for('@tinyfused/plan90/vit-wasm-fp32-reader-v2'), {
        value: new WeakMap([[reader, { proto, f16 }]]),
      });
    } catch { /* A constructor may seal new.target. Keep ordinary projections. */ }
  }
  return reader;
}

async function checkedPackBytes(weights, digest, reserved, check) {
  let bytes;
  if (reserved === undefined) {
    bytes = new Uint8Array(weights);
  } else {
    // Reserve only private storage. A sliced Buffer can share its backing
    // allocation with an unrelated view. Copy exactly the caller's range.
    if (!(reserved instanceof Uint8Array) || !(reserved.buffer instanceof ArrayBuffer) ||
        reserved.buffer === weights.buffer || reserved.byteLength !== weights.byteLength)
      throw new Unsupported('Plan-90 FLAN weight reservation mismatch');
    Uint8Array.prototype.set.call(reserved, weights);
    bytes = reserved;
  }
  if (!(await matchesSnapshot(bytes, digest, check)))
    throw new Unsupported('Plan-90 weights mismatch');
  return bytes;
}

// Only called after the graph and manifest pins match. No reader, cache or
// executable plan exists until the copy in the chosen memory passes its SHA.
function flanInitializer(core, weights, pinned, digest, check) {
  return async ops => {
    ensureEligible(check);
    const reserved = ops?._reserveFlan(pinned);
    ensureEligible(check);
    if (ops && ops.totalDispatches !== 0) throw new Unsupported('Unexpected FLAN setup dispatch');
    const bytes = await checkedPackBytes(weights, digest, reserved, check);
    ensureEligible(check);
    const pack = fullPrecisionPack(core, bytes, pinned);
    ensureEligible(check);
    if (reserved !== undefined && ops._residentFlan(pack) !== pack)
      throw new Unsupported('Plan-90 FLAN resident pack mismatch');
    ensureEligible(check);
    return pack;
  };
}

function bindingFits(device, required) {
  try {
    const limits = device?.limits;
    const buffer = limits?.maxBufferSize;
    if (!Number.isSafeInteger(buffer) || buffer < required) return false;
    const binding = limits.maxStorageBufferBindingSize;
    return Number.isSafeInteger(binding) && binding >= required;
  } catch {
    return false;
  }
}

// The runner rechecks the size for this call before starting queued work.
// Read the device first so a change to the live settings is still observed.
function queuedFlanCheck(device, check) {
  return admission => {
    if (admission?.flanBytes && !bindingFits(device, admission.flanBytes))
      return rememberRefusal(admission, 'Plan-90 activation binding unavailable');
    return check(admission);
  };
}

// The legacy FLAN 6 sidecar authenticates the checkpoint, but expanding its
// FP16 matrices loses bits. Recover them from the already verified ORT graph.
async function flanGraphPack(core, graph, profile, check, device, env) {
  const greedy = Object.hasOwn(profile, 'flan32');
  const pins = greedy ? profile.flan32 : profile.sixFp32;
  const label = greedy ? 'Plan-90 FLAN 16 FP32 ' : 'Plan-90 FLAN 6 FP32 ';
  ensureEligible(check);
  const { flanManifest, repackStandalone } = await import('./flan/mono.js');
  ensureEligible(check);
  const manifest = flanManifest();
  const metadata = new TextEncoder().encode(JSON.stringify(manifest));
  if (!(await matchesDigest(metadata, pins.manifestDigest)))
    throw new Unsupported(label + 'manifest mismatch');
  ensureEligible(check);
  let bytes;
  try {
    bytes = new Uint8Array(manifest.total_bytes);
    await repackStandalone(graph, bytes, { eligible:()=>ensureEligible(check) });
  } catch (error) {
    if (error instanceof Unsupported) throw error;
    ensureEligible(check);
    throw new Unsupported(label + 'repack failed');
  }
  ensureEligible(check);
  if (!(await matchesSnapshot(bytes, pins.weightsDigest, check)))
    throw new Unsupported(label + 'weights mismatch');
  ensureEligible(check);
  if (device) {
    const current = await env.webgpu.device;
    ensureEligible(check);
    if (current !== device || !bindingFits(device, profile.dynamic.weightBindingBytes))
      throw new Unsupported('Plan-90 FLAN weight binding unavailable');
    ensureEligible(check);
  }
  return fullPrecisionPack(core, bytes, manifest);
}

async function verifiedWeights(core, { weights, manifest }, profile, backend, check) {
  // Execute only the metadata that we hash, including every byte offset.
  const json = profile.dynamic?.chronosBolt ? boltMetadata(manifest) : JSON.stringify(repackedMetadata(manifest));
  const pinned = JSON.parse(json);
  // Choose both together from the same serialized snapshot.
  const fp32 = profile.flan32 ?? profile.sixFp32;
  const fullFlan = profile.family === 't5bart' && !!fp32 &&
    pinned?.format === 'plan90_flan_fp32';
  const pins = fullFlan ? fp32 : profile;
  if (!(await matchesDigest(new TextEncoder().encode(json), pins.manifestDigest)))
    throw new Unsupported('Plan-90 manifest mismatch');
  ensureEligible(check);
  if (!(weights instanceof Uint8Array) || weights.length !== pinned.total_bytes)
    throw new Unsupported('Plan-90 weights size mismatch');
  if (profile.sixFp32 && !fullFlan) {
    // Drop the private mixed snapshot before allocating the final FP32 pack.
    await checkedPackBytes(weights, pins.weightsDigest, undefined, check);
    return { recoverSix:true, fullFlan:false };
  }
  const flan = fullFlan && pinned.arch === 't5' && pinned.version === 2;
  if (flan && backend === 'wasm' && projection(profile, true, backend) === 'flan' &&
      typeof core.WasmPlan90Ops?.prototype?._reserveFlan === 'function')
    return { fullFlan, initializeFlan:flanInitializer(core, weights, pinned, pins.weightsDigest, check) };
  const bytes = await checkedPackBytes(weights, pins.weightsDigest, undefined, check);
  ensureEligible(check);
  if (profile.fullPrecision || fullFlan) {
    const vit = profile.family === 'vit' && pinned.arch === 'vit_cls' && pinned.format === 'plan90_vit_fp32';
    const wav = profile.family === 'wav2vec2' && pinned.arch === 'wav2vec2' && pinned.format === 'plan90_wav_fp32';
    const mini = profile.family === 'text_enc' && pinned.model_type === 'bert' &&
      pinned.format === 'diagnostic_minilm_fp32' && pinned.config?.num_labels === 0;
    const patch = profile.family === 'ts_fm' && pinned.arch === 'ts_fm_patchtst_cls' &&
      pinned.format === 'plan90_patchtst_fp32';
    const vocos = profile.family === 'vocoder' && pinned.arch === 'vocos' && pinned.version === 2 &&
      pinned.format === 'plan90_vocos_fp32' && pinned.config?.mode === 0;
    const ast = profile.family === 'audio_ext' && pinned.arch === 'ast' && pinned.version === 2 &&
      pinned.format === 'plan90_ast_fp32';
    const image = pinned.version === 2 && (
      (profile.family === 'cnn' && pinned.arch === 'hf_resnet' && pinned.format === 'plan90_resnet_fp32') ||
      (profile.family === 'swin_segformer' && pinned.arch === 'hf_swin' && pinned.format === 'plan90_swin_fp32')
    );
    if (!vit && !wav && !mini && !patch && !ast && !flan && !vocos && !image)
      throw new Unsupported('Plan-90 FP32 pack mismatch');
    return { tfw: fullPrecisionPack(core, bytes, pinned, vit && backend === 'wasm'), fullFlan:fullFlan && !profile.sixFp32 };
  }
  return { tfw: new core.TfwWeights(bytes, pinned), fullFlan: false };
}

// The fixed profile supplies an engines.csv family. Only aliases applying
// to this checkpoint from the native _suite.py Hook tables are eligible.
// In particular, never infer a routing ID from a sidecar or graph name.
const barkModel = 'suno/bark-small';
const ssflowModel = 'microsoft/TRELLIS-image-large';
const samModel = 'facebook/sam2.1-hiera-tiny';
const tableModel = 'microsoft/table-transformer-detection';
const aliases = new Map([
  [barkModel, ['llm_tts','bark']],
  [ssflowModel, ['trellis3d','trellis','ssflow']],
  [tableModel, ['detr_ext']],
  [samModel, ['sam23']],
  ['unet_sd', ['diffusers', 'sd']],
  ['t5bart', ['t5']],
  ['text_enc', ['sentence-transformers', 'embeddings', 'bert']],
  ['ts_fm', ['granite-tsfm']],
  [boltModel, ['ts_fm', 'ts_forecaster', 'chronos-bolt']],
  ['asr_ext', ['whisper_hf']],
  ['audio_ext', ['ast']],
  ['vocoder', ['vocos']],
  ['cnn', ['resnet']],
  ['swin_segformer', ['swin']],
]);

function disabledBy(value, family, entry) {
  if (value === true || value === 1) return true;
  if (typeof value !== 'string') return false;
  // Same global values as packages/tinyfused-js/src/core.mjs. IDs stay
  // case-sensitive even when the global switch is case-insensitive.
  if (/^(1|true|yes|on)$/i.test(value.trim())) return true;
  return value.split(',').some(token => {
    const id = token.trim();
    return id === family || aliases.get(family)?.includes(id) || (entry && matchesEntry(id, entry));
  });
}

function disabled(family, entry, final = false) {
  const matches = value => disabledBy(value, family, entry);
  if (!final) return matches(globalThis.TINYFUSED_DISABLE) || matches(globalThis.process?.env?.TINYFUSED_DISABLE);
  return finalSwitch(matches, unreadable);
}

const active = new WeakMap();
const latest = new WeakMap();
const unreadable = 'Plan-90 cannot revalidate session configuration';
// These messages already identify the setting. The dispatcher publishes one
// only if it actually forwards this call to ORT, including a queued fallback.
class ConfigurationRefusal {
  constructor(message) { this.message = message; }
}

function rememberRefusal(admission, why) {
  if (admission && why && why !== 'disabled: TINYFUSED_DISABLE')
    admission.transient ??= new ConfigurationRefusal(why);
  return why;
}

export function reason(session) {
  const family = attachedRecord(active, session);
  try {
    if (family && disabled(family)) return 'disabled: TINYFUSED_DISABLE';
  } catch { return unreadable; }
  return permanentReason(session) ?? latest.get(session)?.reason;
}

// Capture the record before reading even the disable switch. Reentrant
// getters and delayed retries can write only to their own admission.
function reportCall(session, count, label = 'Plan-90 ', unsupported = 'fetches or run options unsupported') {
  const call = {};
  latest.set(session, call);
  function report(why) {
    call.reason = why instanceof ConfigurationRefusal ? why.message : label + why;
  }
  if (count !== 1) report(unsupported);
  return report;
}

function expectFeeds(session, count, label) {
  return reportCall(session, count, label, 'expects run(feeds)');
}

// The dispatcher checks policy before and after each reader. Keep the
// reader itself free of extra, unguarded reads of user settings.
function routed(session, family, plan, dynamic) {
  active.set(session, family);
  return {
    beginCall(count) { return reportCall(session, count); },
    ...plan,
    replay: {
      allowed: mayReplayPlan90,
      // Both providers already own validated CPU snapshots. Restore tensors
      // only on refusal, without re-reading any caller-controlled buffers.
      feeds(Tensor, request) {
        const values = dynamic ? request.values : {[plan.input]:request};
        return Object.fromEntries(Object.entries(values).map(([key, data]) => {
          const dims = dynamic ? [request.B, ...dynamic.shapes[key]] : plan.shape.slice();
          return [key, new Tensor(data instanceof Int32Array ? 'int32' : 'float32', data, dims)];
        }));
      },
    },
  };
}

// The normal ORT import has its own live switch in addition to the model's.
// Bind only small settings here: the session may outlive its graph bytes.
function singleGraphSettings(ort, entry, version, gpu, id = 'vit', label = 'ViT') {
  const ordinary = pin(ort, entry);
  if (typeof ordinary === 'string') throw new Unsupported(ordinary);
  const family = planCheck(ort, id, version, entry);
  return admission => {
    try {
      if (!gpu) return rememberRefusal(admission, ordinary()) ?? family(admission);
      if (gpu.retired) return rememberRefusal(admission, label + ' WebGPU kernel retired');
      const env = ort.env, webgpu = env.webgpu, current = webgpu.device;
      const changed = label + ' WebGPU device changed';
      if (current !== gpu.source && current !== gpu.device) return rememberRefusal(admission, changed);
      if (Object.hasOwn(gpu, 'required') && !bindingFits(gpu.device, gpu.required))
        return rememberRefusal(admission, 'Plan-90 FLAN weight binding unavailable');
      const why = rememberRefusal(admission, ordinary()) ?? family(admission, env);
      if (why) return why;
      // The switch or any sibling getter can replace the GPU. Check both
      // data properties after the last read, without invoking getters again.
      if (!stablePin(env, 'webgpu', webgpu) || !stablePin(webgpu, 'device', current))
        return rememberRefusal(admission, changed);
    } catch { return rememberRefusal(admission, unreadable); }
  };
}

function latestReason(session) {
  return latest.get(session)?.reason;
}

// Keep the ordinary ViT path on the same input snapshots and execution
// queue. The caller already owns exactly one ORT session.
export async function openVitGraph(ort, entry, graph, session, backend, profile, prepare, pins) {
  const gpu = backend === 'webgpu' && singleGraphDevice(pins, 'ViT');
  const device = gpu?.device;
  const check = singleGraphSettings(ort, entry, profile.version, gpu);
  const eligible = () => ensureEligible(check);
  eligible();
  if (session.inputNames.length !== 1 || session.inputNames[0] !== 'pixel_values' ||
      session.outputNames.length !== 1 || session.outputNames[0] !== 'logits')
    throw new Unsupported('ViT session mismatch');
  const matches = (bytes, digest) => matchesSnapshot(bytes, digest, check);
  const {core, weights, manifest} = await prepare(graph, backend, matches, eligible);
  eligible();
  const Tensor = ort.Tensor;
  const tfw = fullPrecisionPack(core, weights, manifest, backend === 'wasm');
  eligible();
  const provider = gpu ? singleGraphGpu(core, gpu, 'vit', 'ViT') : core;
  const runner = await openPlan90(provider, {
    family:'vit', backend, device, tfw, reuseQk:true, projection:projection(profile, false, backend),
  }, check, gpu ? provider.initialize : undefined);
  const plan = routed(session, 'vit', {
    backend, ...dynamicPlan(profile.dynamic, runner, Tensor, device), dispose:runner.close,
  }, profile.dynamic);
  return queuedPlan(plan, check, latestReason);
}

// Both providers can change memory before their counters advance. Only
// reservation and other preflight refusals may delegate to ORT.
function flanGraphWasm(core) {
  if (!monoCoreReady(core)) throw new Unsupported('Plan-90 FLAN WASM core unavailable');
  return {
    PLAN90_WASM_ENGINES: core.PLAN90_WASM_ENGINES,
    WasmPlan90Ops: core.WasmPlan90Ops,
    async runPlan90Wasm(...args) {
      try { return await core.runPlan90Wasm(...args); }
      catch (error) { throw afterPlan90Work(error); }
    },
  };
}

function singleGraphGpu(core, gpu, family, label) {
  const engine = core.PLAN90_WEBGPU_ENGINES?.[family];
  if (typeof engine !== 'function' || typeof core.WebGpuPlan90Ops !== 'function' ||
      typeof core.TfwWeights !== 'function')
    throw new Unsupported('Plan-90 ' + label + ' WebGPU core unavailable');
  // runPlan90WebGpu awaits ops.init() even when ready. The runner performs
  // that await before its final revalidation. Enter the same checked engine
  // synchronously here so no switch or device change can slip into the gap.
  return {
    PLAN90_WEBGPU_ENGINES: core.PLAN90_WEBGPU_ENGINES,
    WebGpuPlan90Ops: core.WebGpuPlan90Ops,
    // The ordinary import retires its device on failure. Explicit plans
    // retain the runner's existing error and dispatch-count semantics.
    async initialize(ops) {
      // Only a known idle init may delegate a refusal to the original.
      let before;
      try {
        before = ops.totalDispatches;
        if (!Number.isSafeInteger(before) || before < 0) throw Error('Invalid WebGPU dispatch count');
        await ops.init();
        if (ops.totalDispatches !== before) throw Error('Unexpected WebGPU setup dispatch');
      } catch (error) {
        if (gpu) gpu.retired = true;
        let idle = false;
        try { idle = Number.isSafeInteger(before) && before >= 0 && ops.totalDispatches === before; }
        catch { /* No replay without a readable counter. */ }
        throw idle ? error : afterPlan90Work(error);
      }
    },
    async runPlan90WebGpu(_key, pack, input, ops) {
      try { return await engine(pack, input, ops); }
      catch (error) {
        if (!gpu) throw error;
        gpu.retired = true;
        throw afterPlan90Work(error);
      }
    },
  };
}

function singleGraphDevice({ initial, published }, label) {
  if (!initial || !published) throw new Unsupported(unreadable);
  const { source, resolved:device } = published;
  if (initial.source != null && initial.source !== source && initial.resolved !== device)
    throw new Unsupported(label + ' WebGPU device changed');
  // Importing the graph module yields to settled promises. A pending
  // device must not hold up an already usable ORT session.
  if (!device || typeof device.then === 'function')
    throw new Unsupported(label + ' WebGPU device unavailable');
  return { source, device, retired:false };
}

// Private to the ordinary imports. The graph supplies every initializer.
// WASM authenticates both decoder widths in the graph-only reader.
// WebGPU keeps the same standalone FP32 pack for both profiles.
export async function openFlanGraph(ort, entry, graph, session, backend, profile, load, pins, unsupported) {
  const greedy = Object.hasOwn(profile, 'flan32');
  const mono = backend === 'wasm';
  if (graph.byteLength !== profile.size || session.inputNames.length !== 2 ||
      session.inputNames[0] !== 'input_ids' || session.inputNames[1] !== 'decoder_input_ids' ||
      session.outputNames.length !== 1 || session.outputNames[0] !== 'logits' ||
      (!mono && !(await matchesSnapshot(graph, profile.digest)))) throw new Unsupported(unsupported);
  const dynamic = flanDynamic(greedy ? 16 : 6);
  // Only the ordinary graph reader passes this exact profile. Sidecars and
  // the S16 decoder keep their own cache policy and pipeline selection.
  const packed = backend === 'webgpu' && !greedy && profile === (await import('./flan/profile.js')).flanSix;
  const flan16Fma = mono && greedy && profile === (await import('./flan/profile.js')).flanSixteen;
  const route = packed ? 'flan-six-packed' :
    mono && !greedy ? 'flan-six' : projection({ ...profile, dynamic }, greedy, backend);
  ensureEligible(singleGraphSettings(ort, entry, profile.version, undefined, profile.family));
  const gpu = backend === 'webgpu' && { ...singleGraphDevice(pins, 'FLAN'), required:dynamic.weightBindingBytes };
  const device = gpu?.device;
  const check = singleGraphSettings(ort, entry, profile.version, gpu, profile.family, 'FLAN');
  ensureEligible(check);
  // Hash exactly once before loading the provider. Keep the wrapper
  // so a write before the first counter cannot replay on ORT.
  const reader = mono && await import('./flan/mono.js');
  const prepared = mono ? await (greedy ? reader.fromMono : reader.fromSix)(graph, {
    source:'onnx', backend, projection:route, profile, check, load, unsupported,
    ownedSix:greedy ? undefined : takeFlanCopy(graph),
    ownedSixteen:flan16Fma ? takeFlanCopy(graph) : undefined,
    Unsupported, matchesSnapshot, fullPrecisionPack,
  }) : undefined;
  const core = prepared ? prepared.core : await load(backend);
  ensureEligible(check);
  const provider = gpu ? singleGraphGpu(core, gpu, profile.family, 'FLAN') : flanGraphWasm(core);
  const tfw = prepared ? undefined : await flanGraphPack(core, graph, { ...profile, dynamic }, check, device, ort.env);
  ensureEligible(check);
  const Tensor = ort.Tensor;
  const runner = await openPlan90(provider, {
    family:profile.family, backend, device, tfw, reuseQk:true,
    verifiedFlan:greedy, projection:route, flan16Fma, initializeFlan:prepared?.initializeFlan, ownedSix:prepared?.ownedSix,
    ownedSixteen:prepared?.ownedSixteen,
  }, check, gpu ? provider.initialize : undefined);
  const plan = routed(session, profile.family, {
    backend, ...dynamicPlan(dynamic, runner, Tensor, device), dispose:runner.close,
  }, dynamic);
  return queuedPlan(plan, check, latestReason);
}

// Choose only among the SDK's fixed profiles, after graph and pack validation.
// The six-position FLAN export and mixed packs keep the original projection.
function projection({ family, dynamic, fullPrecision, sdOnline, sdPv, sdPanel, sdFma, sdSoftmax, sdWinograd }, fullFlan, backend) {
  if (!dynamic) return;
  if (family === 'ts_fm' && dynamic.chronosBolt === true) return 'chronos-bolt';
  if (family === 'unet_sd') {
    if (backend === 'wasm' && sdPanel === true) {
      if (sdFma !== true) return 'sd-panel';
      if (sdSoftmax !== true) return 'sd-panel-fma';
      return sdWinograd === true ? 'sd-panel-fma-softmax-winograd' : 'sd-panel-fma-softmax';
    }
    if (backend === 'wasm' && sdPv === true) return 'sd-pv';
    return sdOnline === true ? 'sd-online' : 'sd';
  }
  const { shapes, result } = dynamic;
  const matches = (dims, ...sizes) => dims?.length === sizes.length && sizes.every((n,i) => dims[i] === n);
  if (fullFlan && matches(shapes.input_ids, 12) && matches(shapes.decoder_input_ids, 16) &&
      matches(result, 16, 32128)) return 'flan';
  if (family === 'vit' && fullPrecision && matches(shapes.pixel_values, 3, 224, 224) &&
      matches(result, 1000)) return 'vit';
}

const samWork = new WeakMap();

// The session counters describe public calls. Keep the two stages visible
// separately, including a prefix that succeeded before a failed tail.
export function sam21Work(session) {
  const work = attachedRecord(samWork, session);
  if (work) return { ...work };
}

// Setup has already failed. Drain both private resources independently so
// a secondary cleanup error cannot replace the reason for using stock ORT.
async function cleanupSamSetup(runner, privateSession) {
  try { await runner?.close(); } catch { /* Continue with the ORT session. */ }
  try { await privateSession?.release(); } catch { /* Keep the setup error. */ }
}

// Thrown values can contain tensors or even throw during inspection. Return
// a local error so the session adapter never has to inspect the foreign value.
function samSetupRefusal(stage, error) {
  const reason = 'Plan-90 SAM ' + stage + ' setup failed';
  try {
    // Error objects can come from the provider's realm.
    if (typeof Error.isError === 'function' ? Error.isError(error) : error instanceof Error) {
      const message = Object.getOwnPropertyDescriptor(error, 'message')?.value;
      if (typeof message === 'string') {
        if (stage !== 'decoder' && error instanceof Unsupported) return new Unsupported(message);
        if (stage === 'encoder' || stage === 'decoder') return new Unsupported(reason + ': ' + message);
        // The prompt path reports only recognized failures.
        if (error instanceof GpuRefusal) return new GpuRefusal(Error(message));
        if (stage === 'prefix' && message === 'Plan-90 dispatch counter unavailable')
          return new Unsupported(reason + ': dispatch counter unavailable');
      }
    }
  } catch { /* Opaque values still get a stage-specific refusal. */ }
  return new Unsupported(reason);
}

async function samPlan(ort, core, source, profile, session, tfw, backend, device, check) {
  const spec = profile.samTail;
  const registry = backend === 'webgpu' ? core.PLAN90_WEBGPU_ENGINES : core.PLAN90_WASM_ENGINES;
  if (profile.family !== 'sam23' || registry?.sam23?.samBlock0 !== true)
    throw new Unsupported('Plan-90 SAM block 0 unavailable');
  if (backend === 'webgpu' && !(device?.limits?.maxBufferSize >= spec.binding &&
      device.limits.maxStorageBufferBindingSize >= spec.binding))
    throw new Unsupported('Plan-90 SAM image binding unavailable');
  const bytes = source.tail;
  if (!(bytes instanceof Uint8Array) || bytes.byteLength !== spec.size)
    throw new Unsupported('Plan-90 SAM tail size mismatch');
  const snapshot = new Uint8Array(bytes);
  if (!(await matchesSnapshot(snapshot, spec.digest)))
    throw new Unsupported('Plan-90 SAM tail mismatch');

  // Use the unmodified ORT constructor for the graph downstream of Hiera 0.
  // Never send the full original graph to a second session on this path.
  let tail, runner, stage = 'tail';
  try {
    tail = await ort.InferenceSession.create(snapshot, { executionProviders: [backend] });
    if (tail.inputNames.length !== 1 || tail.inputNames[0] !== 'block0' ||
        tail.outputNames.length !== 1 || tail.outputNames[0] !== 'y')
      throw new Unsupported('Plan-90 SAM tail boundary mismatch');
    stage = 'prefix';
    ensureEligible(check);
    runner = await openPlan90(core, { backend, family: 'sam23', device, tfw, reuseQk: true }, check);
    if (backend === 'wasm' && runner.path !== 'simd128')
      throw new Unsupported('Plan-90 SAM requires WASM SIMD128');
  } catch (error) {
    if (tail) await cleanupSamSetup(runner, tail);
    throw samSetupRefusal(stage, error);
  }
  const work = { prefixCalls: 0, tailCalls: 0, dispatches: 0 };
  samWork.set(session, work);
  // One queue covers both the prefix scratch buffers and the private ORT
  // session. The adapter has already taken a snapshot of the caller's feed.
  let pending = Promise.resolve();
  async function execute(data, admission) {
    if (check(admission)) return;
    const prediction = await runner.run(profile.inputs(data), admission);
    if (prediction === undefined) return;
    const { output, dispatches } = prediction;
    work.prefixCalls++;
    work.dispatches += dispatches;
    try {
      const block0 = tensor(ort.Tensor, 'block0', output, spec.shape);
      const result = await tail.run({ block0 });
      work.tailCalls++;
      const values = read(ort.Tensor, result, { y: profile.resultShape });
      if (!values) throw Error('Invalid SAM mask output');
      return { y: tensor(ort.Tensor, 'y', values.y, profile.resultShape) };
    } catch (error) { throw afterPlan90Work(error); }
  }
  return routed(session, 'sam23', {
    backend, input: 'x', shape: profile.shape, accepts: profile.accepts,
    run(data, admission) {
      const current = pending.then(() => execute(data, admission));
      pending = current.then(() => {}, () => {});
      return current;
    },
    async dispose() {
      try { await runner.close(); }
      finally { await tail.release(); }
    },
  });
}

// The pinned decoder reads three feature maps directly from the shared ORT
// device. These are borrowed buffers. Their lifetime spans the decoder run.
const neckWork = new WeakMap();
export function sam21NeckWork(session) {
  const work = attachedRecord(neckWork, session);
  if (work) return { ...work };
}

async function samAssets(source, pins, strict = false) {
  if (strict && !fields(source, Object.prototype, 3))
    throw new Unsupported('Plan-90 SAM requires weights, layout and position');
  const assets = {};
  for (const [key, pin] of Object.entries(pins)) {
    const bytes = strict ? field(source,key) : source?.[key];
    if (!(bytes instanceof Uint8Array) || !ArrayBuffer.isView(bytes) || bytes.byteLength !== pin.size)
      throw new Unsupported('Plan-90 SAM ' + key + ' size mismatch');
    const copy = new Uint8Array(bytes);
    if (!(await matchesSnapshot(copy, pin.digest)))
      throw new Unsupported('Plan-90 SAM ' + key + ' mismatch');
    assets[key] = copy;
  }
  return assets;
}

// The encoder and readback use borrowed GPU storage. Do not start a new
// encoder while a previous decoder or readback is still using its maps.
function samGraphRoute(session, id, profile, backend, execute, dispose) {
  let pending = Promise.resolve();
  return routed(session, id, {
    backend, input:'x', shape:profile.shape, accepts:profile.accepts, dispose,
    run(data, admission) {
      const current = pending.then(() => execute(data, admission));
      pending = current.then(() => {}, () => {});
      return current;
    },
  });
}

const completeWork = new WeakMap();
export function sam21CompleteWork(session) {
  const work = attachedRecord(completeWork, session);
  if (work) return { ...work };
}

async function samCompletePlan(ort, core, source, profile, session, backend, device, check) {
  const wasm = backend === 'wasm';
  if (wasm) {
    if (typeof core?.createSam21CompleteWasm !== 'function')
      throw new Unsupported('Plan-90 SAM complete needs WASM SIMD');
  } else if (backend !== 'webgpu' || core?.supportsSam21Graph?.(device) !== true ||
      typeof core.createSam21Complete !== 'function') {
    throw new Unsupported('Plan-90 SAM complete needs WebGPU with 32-lane subgroups');
  }
  const assets = await samAssets(source, profile.samComplete.pins, true);
  const work = {encoderCalls:0, decoderCalls:0, dispatches:0, submits:0};
  let runner;
  function checkIdle() {
    const {dispatches, submits, decoderCalls} = runner.work();
    if (dispatches !== work.dispatches || submits !== work.submits || decoderCalls !== work.decoderCalls)
      throw new Unsupported('Invalid SAM complete counters before dispatch');
  }
  try {
    const weights = new Float32Array(assets.weights.buffer);
    const layout = JSON.parse(new TextDecoder().decode(assets.layout));
    const position = new Float32Array(assets.position.buffer);
    runner = wasm ? await core.createSam21CompleteWasm(weights, layout, position) :
      await core.createSam21Complete(device, weights, layout, position);
    if (typeof runner?.run !== 'function' || typeof runner.work !== 'function' ||
        typeof runner.close !== 'function' || (!wasm && await ort.env.webgpu.device !== device))
      throw new Unsupported('Invalid SAM complete runner or device');
    checkIdle();
  } catch (error) {
    await cleanupSamSetup(runner);
    throw error;
  }
  completeWork.set(session, work);
  async function execute(data, admission) {
    if (check(admission)) return;
    if (!wasm && await ort.env.webgpu.device !== device) throw Error('SAM device changed');
    checkIdle();
    if (check(admission)) return;
    let output, dispatches, submits, decoded, completed;
    try {
      try {
        // Preserve the original snapshot if a provider mutates it and refuses.
        output = await runner.run(new Float32Array(data));
      } finally {
        const after = runner.work();
        dispatches = workDelta(work.dispatches, after.dispatches);
        submits = workDelta(work.submits, after.submits);
        decoded = workDelta(work.decoderCalls, after.decoderCalls);
        if (dispatches > 0) work.dispatches += dispatches;
        if (submits > 0) work.submits += submits;
        // The two WebGPU schedules include 66 prompt and decoder dispatches.
        // WASM counts SIMD exports and never submits to a GPU queue.
        const valid = wasm ? dispatches > 0 && submits === 0 :
          (dispatches === 204 || dispatches === 222) && submits === 1;
        completed = valid && decoded === 1;
        if (completed) {
          work.encoderCalls++;
          work.decoderCalls++;
        }
      }
      if (!completed) throw Error('Invalid SAM complete work');
      return {y:tensor(ort.Tensor, 'y', output, profile.resultShape)};
    } catch (error) {
      if (dispatches === 0 && submits === 0 && decoded === 0) throw error;
      throw afterPlan90Work(error);
    }
  }
  return samGraphRoute(session, samModel, profile, backend, execute, () => runner.close());
}

function workDelta(from, to) {
  // Unknown or reset counters cannot prove a zero-work refusal.
  return Number.isSafeInteger(from) && from >= 0 && Number.isSafeInteger(to) && to >= from ? to - from : NaN;
}

async function samNeckPlan(ort, core, source, profile, session, backend, device, check) {
  if (backend !== 'webgpu' || profile.family !== 'sam23' ||
      !core?.supportsSam21Graph?.(device) || typeof core.createSam21Neck !== 'function' ||
      typeof ort.Tensor.fromGpuBuffer !== 'function')
    throw new Unsupported('Plan-90 SAM encoder needs WebGPU with 32-lane subgroups');
  const { pins, names, shapes } = profile.samNeck;
  const assets = await samAssets(source, pins);
  let decoder, runner;
  try {
    decoder = await ort.InferenceSession.create(assets.decoder, { executionProviders: [backend] });
  } catch (error) {
    throw samSetupRefusal('decoder', error);
  }
  try {
    if (decoder.inputNames.length !== names.length || names.some((n,i) => n !== decoder.inputNames[i]) ||
        decoder.outputNames.length !== 1 || decoder.outputNames[0] !== 'y')
      throw new Unsupported('Plan-90 SAM decoder boundary mismatch');
    if (await ort.env.webgpu.device !== device)
      throw new Unsupported('Plan-90 SAM decoder changed device');
    runner = await core.createSam21Neck(device, new Float32Array(assets.weights.buffer),
      JSON.parse(new TextDecoder().decode(assets.layout)), new Float32Array(assets.position.buffer));
  } catch (error) {
    await cleanupSamSetup(runner, decoder);
    throw samSetupRefusal('encoder', error);
  }
  const work = { encoderCalls: 0, decoderCalls: 0, dispatches: 0, submits: 0 };
  neckWork.set(session, work);
  async function execute(data, admission) {
    if (check(admission)) return;
    if (await ort.env.webgpu.device !== device) throw Error('SAM device changed');
    // A provider can return the same mutable work object on each call.
    const {dispatches:start, submits:submitted} = runner.work();
    if (check(admission)) return;
    let buffers, dispatches, submits;
    try {
      try {
        // The external encoder may mutate its input before declining.
        // Preserve the validated snapshot for a zero-work ORT retry.
        buffers = await runner.run(new Float32Array(data));
      } finally {
        // A validation or device error may arrive after the queue submission.
        const after = runner.work();
        dispatches = workDelta(start, after.dispatches);
        submits = workDelta(submitted, after.submits);
        if (Number.isSafeInteger(dispatches) && dispatches > 0) work.dispatches += dispatches;
        if (Number.isSafeInteger(submits) && submits > 0) work.submits += submits;
      }
      if (!Number.isSafeInteger(dispatches) || dispatches < 1 || submits !== 1)
        throw Error('Invalid SAM encoder work');
      work.encoderCalls++;
      return await decode(buffers);
    } catch (error) {
      if (dispatches === 0 && submits === 0) throw error;
      throw afterPlan90Work(error);
    }
  }
  async function decode(buffers) {
    if (!Array.isArray(buffers) || buffers.length !== 3 || new Set(buffers).size !== 3 ||
        shapes.some((shape,i) => buffers[i]?.size !== shape.reduce((a,b) => a*b, 4)))
      throw Error('Invalid SAM feature buffers');
    const feeds = {};
    let result;
    try {
      for (const [i,name] of names.entries()) {
        feeds[name] = ort.Tensor.fromGpuBuffer(buffers[i], { dataType:'float32', dims:shapes[i].slice() });
      }
      result = await decoder.run(feeds);
      work.decoderCalls++;
      const values = read(ort.Tensor, result, { y:profile.resultShape });
      if (!values || !finiteBlock(values.y, values.y.length)) throw Error('Invalid SAM mask output');
      return { y:tensor(ort.Tensor, 'y', values.y, profile.resultShape) };
    } finally {
      try { result?.y?.dispose?.(); }
      finally { for (const input of Object.values(feeds)) input.dispose(); }
    }
  }
  return samGraphRoute(session, 'sam23', profile, backend, execute, async () => {
    try { await decoder.release(); }
    finally { await runner.close(); }
  });
}

const tableWork = new WeakMap();
export function tableTransformerWork(session) {
  const state = attachedRecord(tableWork, session);
  if (state) return {...state.counts};
}

const arrayTag = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Int32Array.prototype), Symbol.toStringTag).get;
const resizable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'resizable')?.get;
function fixedStorage(view) {
  const buffer = view.buffer;
  return buffer instanceof ArrayBuffer && !resizable?.call(buffer);
}

// A valid int64 mask is fully described by B,H,W. Scan its native words
// once without allocating a BigInt per element or retaining caller storage.
const [oneLow, oneHigh] = new Uint32Array(BigInt64Array.of(1n).buffer);
function fullMask(Tensor, mask, B, H, W) {
  if (!(mask instanceof Tensor) || Object.getPrototypeOf(mask) !== Tensor.prototype ||
      Object.hasOwn(mask,'data') || mask.location !== 'cpu' || mask.type !== 'int64') return false;
  const dims = mask.dims;
  if (dims?.length !== 3 || dims[0] !== B || dims[1] !== H || dims[2] !== W) return false;
  const data = mask.data;
  if (!ArrayBuffer.isView(data) || Object.getPrototypeOf(data) !== BigInt64Array.prototype ||
      arrayTag.call(data) !== 'BigInt64Array' ||
      ['length','buffer','byteLength','byteOffset'].some(key => Object.hasOwn(data,key)) ||
      data.length !== B*H*W || !fixedStorage(data)) return false;
  const words = new Uint32Array(data.buffer, data.byteOffset, 2*data.length);
  for (let i=0; i<words.length; i+=2)
    if (words[i] !== oneLow || words[i+1] !== oneHigh) return false;
  return true;
}

function tableInputs(feeds, Tensor, H, W, decline) {
  if (!fields(feeds, Object.prototype, 2)) return decline('expected pixel_values and pixel_mask');
  const image = field(feeds, 'pixel_values'), mask = field(feeds, 'pixel_mask');
  const B = image instanceof Tensor && image.dims?.[0];
  if (![1,2,4,8,16,32].includes(B)) return decline('unsupported batch');
  if (!fullMask(Tensor, mask, B, H, W)) return decline('expected all-ones CPU int64 pixel_mask');
  const values = borrowed(Tensor, image, [B,3,H,W]);
  if (!values || !fixedStorage(values)) return decline('expected CPU float32 pixel_values');
  const pixels = new Float32Array(values);
  if (!finiteBlock(pixels,pixels.length)) return decline('non-finite pixel_values');
  return {B,pixels};
}

async function checkpointWeights(source, {weightsSize,weightsDigest}, model, check) {
  try {
    const raw = fields(source,Object.prototype,1) && field(source,'weights');
    if (raw instanceof Uint8Array && ArrayBuffer.isView(raw) &&
        arrayTag.call(raw) === 'Uint8Array' && raw.byteLength === weightsSize) {
      const weights = new Uint8Array(raw);
      if (weights.length === weightsSize && await matchesSnapshot(weights,weightsDigest,check)) return weights;
    }
  } catch (error) {
    if (error instanceof Unsupported) throw error;
    // Treat inaccessible bytes as a pin failure.
  }
  throw new Unsupported('Plan-90 ' + model + ' weights mismatch');
}

async function tablePlan(Tensor, core, source, spec, session, backend, env, check) {
  const {height:H, width:W} = spec;
  const weights = await checkpointWeights(source,spec,'Table Transformer',check);
  ensureEligible(check);
  const gpu = backend === 'webgpu', counts = {dispatches:0, submits:0, pages:0};
  let device, runner;
  function checkIdle() {
    const {dispatches, submits, pages} = runner.work();
    if (dispatches !== counts.dispatches || submits !== counts.submits || pages !== counts.pages)
      throw Error('Invalid Table Transformer counters before dispatch');
  }
  try {
    if (gpu) {
      device = await env.webgpu.device;
      if (!device) throw Error('Missing ORT device');
      ensureEligible(check);
      runner = await core.createTableTransformerWebGpu(device,weights);
    } else {
      runner = await core.createTableTransformerWasm(weights);
    }
    if (typeof runner?.run !== 'function' || typeof runner.close !== 'function' ||
        (gpu && await env.webgpu.device !== device)) throw Error('Invalid Table Transformer runner or device');
    checkIdle();
  } catch (error) {
    try { await runner?.close(); } catch { /* Preserve setup refusal. */ }
    if (error instanceof Unsupported) throw error;
    throw new Unsupported('Plan-90 Table Transformer ' + backend + ' setup failed');
  }

  async function execute({pixels,B}, admission) {
    if (check(admission)) return;
    let dispatches, submits, pages, output;
    try {
      if (gpu && await env.webgpu.device !== device) throw Error('Table Transformer device changed');
      checkIdle();
      if (check(admission)) return;
      try {
        // A custom runner may mutate its input before refusing. Keep the
        // original snapshot private for a proven pre-dispatch rollback.
        output = await runner.run(pixels.slice(),B);
      } finally {
        const after = runner.work();
        dispatches = workDelta(counts.dispatches,after.dispatches);
        submits = workDelta(counts.submits,after.submits);
        pages = workDelta(counts.pages,after.pages);
        if (dispatches > 0) counts.dispatches += dispatches;
        if (submits > 0) counts.submits += submits;
        if (pages > 0) counts.pages += pages;
      }
      if (!(dispatches > 0 && submits === (gpu ? B : 0) && pages === B))
        throw Error('Invalid Table Transformer work');
      if (!fields(output,Object.prototype,2)) throw Error('Invalid Table Transformer outputs');
      return {
        logits:tensor(Tensor,'logits',field(output,'logits'),[B,15,3]),
        pred_boxes:tensor(Tensor,'pred_boxes',field(output,'pred_boxes'),[B,15,4]),
      };
    } catch (error) {
      if (dispatches === 0 && submits === 0 && pages === 0) throw error;
      throw afterPlan90Work(error);
    }
  }

  tableWork.set(session,{counts});
  active.set(session,tableModel);
  let pending = Promise.resolve();
  return {
    backend,
    beginCall(count) { return expectFeeds(session, count, 'Plan-90 Table Transformer '); },
    readInputs(feeds, _plan, _Tensor, decline) {
      return tableInputs(feeds, Tensor, H, W, decline);
    },
    replay:{
      allowed:mayReplayPlan90,
      feeds(Tensor,{pixels,B}) {
        return {
          pixel_values:new Tensor('float32',pixels,[B,3,H,W]),
          pixel_mask:new Tensor('int64',new BigInt64Array(B*H*W).fill(1n),[B,H,W]),
        };
      },
    },
    run(data, admission) {
      const current = pending.then(() => execute(data, admission));
      pending = current.then(() => {}, () => {});
      return current;
    },
    dispose:() => runner.close(),
  };
}

const whisperWork = new WeakMap();
export function whisperTinyWork(session) {
  const state = attachedRecord(whisperWork, session);
  if (state) return {...state.counts};
}

const whisperPrefix = [50258,50259,50359,50363];
function whisperTokens(tokens, B, L) {
  for (let b=0; b<B; b++) {
    for (let i=0; i<L; i++) {
      const id = tokens[b*L+i];
      if (i<4 ? id !== whisperPrefix[i] : id<0 || id>50257) return false;
    }
  }
  return true;
}

function cpuStorage(data, Type) {
  return ArrayBuffer.isView(data) && Object.getPrototypeOf(data) === Type.prototype &&
    arrayTag.call(data) === Type.name &&
    !['length','buffer','byteLength','byteOffset'].some(key => Object.hasOwn(data,key)) && fixedStorage(data);
}

// Only plain dense CPU tensors, with fixed storage and the native element
// representation. Capture the full call before the session queue can yield.
function cpuTensorCopy(Tensor, value, dims, integer = false) {
  if (!(value instanceof Tensor) || Object.getPrototypeOf(value) !== Tensor.prototype ||
      Object.hasOwn(value,'data') || field(value,'type') !== (integer ? 'int32' : 'float32')) return;
  for (const key of ['location','cpuData','dataLocation']) {
    const own = Object.getOwnPropertyDescriptor(value,key);
    if (own && !Object.hasOwn(own,'value')) return;
  }
  if (value.location !== 'cpu') return;
  const shape = field(value,'dims');
  if (!Array.isArray(shape) || shape.length !== dims.length ||
      !fields(shape,Array.prototype,dims.length+1) ||
      dims.some((n,i) => field(shape,i) !== n)) return;
  const data = value.data, Type = integer ? Int32Array : Float32Array;
  if (!cpuStorage(data,Type) || data.length !== dims.reduce((a,b) => a*b)) return;
  const copy = new Type(data);
  if (integer || finiteBlock(copy,copy.length)) return copy;
}

function whisperInputs(feeds, Tensor, decoder, decline) {
  try {
    if (!fields(feeds,Object.prototype,decoder ? 2 : 1)) return decline('invalid feeds');
    const main = field(feeds,decoder ? 'tokens' : 'mel');
    if (!(main instanceof Tensor)) return decline('invalid feeds');
    const shape = field(main,'dims');
    const B = shape && field(shape,0);
    if (![1,2,4,8,16,32].includes(B)) return decline('unsupported batch');
    if (!decoder) {
      const mel = cpuTensorCopy(Tensor,main,[B,80,3000]);
      return mel ? {B,mel} : decline('expected CPU float32 mel');
    }
    const L = field(shape,1);
    if (!Number.isInteger(L) || L<4 || L>67) return decline('invalid token sequence');
    const tokens = cpuTensorCopy(Tensor,main,[B,L],true);
    if (!tokens) return decline('expected int32 tokens');
    if (!whisperTokens(tokens,B,L)) return decline('invalid token sequence');
    const hidden = cpuTensorCopy(Tensor,field(feeds,'hidden'),[B,1500,384]);
    return hidden ? {B,L,tokens,hidden} : decline('expected CPU float32 hidden');
  } catch { return decline('invalid feeds'); }
}

// The adapter checks the schedule independently of the runner. Older
// runners must still report a full restart if even one row changed.
function whisperHits(previous, {B,L,tokens,hidden}, partial) {
  if (!previous || previous.B !== B || previous.L+1 !== L) return 0;
  // Check all token prefixes before scanning up to 32 large hidden rows.
  const mixed = partial && B === 2;
  let missed = -1;
  for (let b=0; b<B; b++) {
    for (let i=0; i<previous.L; i++) {
      if (previous.tokens[b*previous.L+i] === tokens[b*L+i]) continue;
      if (!mixed || missed !== -1) return 0;
      missed = b;
      break;
    }
  }
  const before = new Uint32Array(previous.hidden.buffer), current = new Uint32Array(hidden.buffer);
  const stride = 1500*384;
  let hits = 0;
  for (let b=0; b<B; b++) {
    if (b === missed) continue;
    const end = (b+1)*stride;
    let i = b*stride;
    while (i<end && before[i] === current[i]) i++;
    if (i===end) hits++;
    else if (!mixed) return 0;
  }
  return hits;
}

function whisperExpected(gpu, {B,L}, hits, lastLogits) {
  if (!L) return {rows:B, starts:0, steps:0, dispatches:(gpu ? 42 : 13766)*B, submits:gpu ? B : 0};
  const starts = B-hits, steps = hits + starts*L;
  // A single replacement projects three windows instead of one full input.
  const windows = hits && starts ? 3 : starts;
  const projections = lastLogits ? B : steps-3*starts;
  const dispatches = (gpu ? 4 : 8)*windows + (gpu ? 37 : 140)*steps + 2*projections;
  return {rows:B, starts, steps, dispatches, submits:gpu ? windows+steps : 0};
}

function whisperCounters() {
  const counts = {dispatches:0, submits:0, rows:0, starts:0, steps:0};
  const keys = Object.keys(counts);
  function idle(runner) {
    const now = runner.work();
    if (now.incomplete || keys.some(k => field(now,k) !== counts[k]))
      throw Error('Invalid Whisper Tiny counters before dispatch');
  }
  function observe(runner, expected) {
    const after = runner.work();
    let empty = true, valid = true;
    for (const key of keys) {
      const delta = workDelta(counts[key],field(after,key));
      if (delta > 0) counts[key] += delta;
      if (delta !== 0) empty = false;
      if (delta !== expected[key]) valid = false;
    }
    return {empty:empty && !after.incomplete, valid:valid && !after.incomplete};
  }
  return {counts,idle,observe};
}

// Each capability is independent. A missing method preserves the old
// schedule, but an advertised method must confirm it synchronously.
function whisperCapability(runner, key, expected, fallback) {
  if (!(key in runner)) return fallback;
  const enable = Object.getOwnPropertyDescriptor(runner,key)?.value;
  if (typeof enable !== 'function') throw Error('Invalid Whisper Tiny capability');
  return whisperConfirmation(Reflect.apply(enable,runner,[]),expected);
}

function whisperConfirmation(result,expected) {
  if (result !== expected) {
    // A nonconforming asynchronous method must not leak a late rejection.
    // Promise instances from another realm do not inherit our prototype.
    // Invoke the built-in directly to avoid inspecting arbitrary thenables.
    try { Reflect.apply(Promise.prototype.then,result,[undefined,()=>{}]); }
    catch { /* Invalid capability results still fail synchronously below. */ }
    throw Error('Invalid Whisper Tiny capability result');
  }
  return result;
}

function whisperRoute(Tensor, session, backend, runner, counters, {batchLimit,lastLogits,partial}, env, device, check) {
  const decoder = batchLimit > 0;
  const gpu = backend === 'webgpu';
  const bindCheck = Object.getOwnPropertyDescriptor(runner,'checkBeforeStart')?.value;
  if ('checkBeforeStart' in runner && typeof bindCheck !== 'function') throw Error('Invalid Whisper Tiny admission');
  whisperWork.set(session,{counts:counters.counts});
  active.set(session,'asr_ext');
  // Only this private signal can enter the adapter's replay path. Even a
  // GpuRefusal thrown after a launch must reach the caller by identity.
  const refused = new GpuRefusal(Error('Plan-90 Whisper Tiny backend refused before dispatch'));
  let previous, pending = Promise.resolve(), failed = false;
  async function execute(data, admission) {
    if (failed) throw Error('Whisper Tiny session failed');
    if (check(admission)) return;
    if (gpu && await env.webgpu.device !== device) throw Error('Whisper Tiny device changed');
    counters.idle(runner);
    if (!bindCheck && check(admission)) return;
    const {B,L,tokens,hidden,mel} = data;
    const hits = decoder && B<=batchLimit ? whisperHits(previous,data,partial) : 0;
    const expected = whisperExpected(gpu,data,hits,lastLogits);
    // Keep the admitted snapshot for rollback and exact prefix checks.
    const request = decoder ? {B,L,tokens:tokens.slice(),hidden:hidden.slice()} : {B,mel:mel.slice()};
    // The core has its own queue. Check settings there, immediately before
    // touching KV or dispatching work. Older cores use the check above.
    let output, allowed, armed = false, checks = 0;
    function ready() {
      if (++checks !== 1 || !armed) throw Error('Invalid Whisper Tiny admission');
      allowed = !check(admission);
      return allowed;
    }
    try {
      if (bindCheck) {
        whisperConfirmation(Reflect.apply(bindCheck,runner,[request,ready]),undefined);
        counters.idle(runner);
        if (checks) throw Error('Premature Whisper Tiny admission');
      }
      armed = true;
      output = await runner.run(request);
    } catch (error) {
      let empty = false;
      try { empty = counters.observe(runner,expected).empty; } catch { /* Unknown work forbids replay. */ }
      if (armed && empty && checks === 0 && mayReplayPlan90(error)) {
        // A refusal before the inner queue never touched its KV snapshot.
        // Once the inner check runs, the engine can already be changing KV
        // even if its first operation fails before reporting any dispatch.
        if (!bindCheck) previous = undefined;
        throw refused;
      }
      throw error;
    } finally { armed = false; }
    const observed = counters.observe(runner,expected);
    if (bindCheck && (checks !== 1 || allowed !== true)) {
      // Only a confirmed no-work veto can delegate the original snapshot.
      if (checks === 1 && allowed === false && output === undefined && observed.empty) return;
      throw Error('Invalid Whisper Tiny admission');
    }
    if (!observed.valid) throw Error('Invalid Whisper Tiny work');
    if (!cpuStorage(output,Float32Array)) throw Error('Invalid Whisper Tiny output storage');
    const result = decoder ? {logits:tensor(Tensor,'logits',output,[B,51865])} :
      {hidden:tensor(Tensor,'hidden',output,[B,1500,384])};
    previous = B <= batchLimit ? {B,L,tokens,hidden} : undefined;
    return result;
  }
  return {
    backend,
    beginCall(count) { return expectFeeds(session, count, 'Plan-90 Whisper Tiny '); },
    readInputs(feeds, _plan, _Tensor, decline) {
      return whisperInputs(feeds,Tensor,decoder,decline);
    },
    replay:{
      allowed:error => error === refused,
      feeds(Tensor,{B,L,tokens,hidden,mel}) {
        return decoder ? {
          tokens:new Tensor('int32',tokens,[B,L]),
          hidden:new Tensor('float32',hidden,[B,1500,384]),
        } : {mel:new Tensor('float32',mel,[B,80,3000])};
      },
    },
    run(data, admission) {
      const current = pending.then(() => execute(data, admission));
      pending = current.then(() => {}, error => {
        if (error !== refused) { previous = undefined; failed = true; }
      });
      return current;
    },
    dispose() {
      previous = undefined;
      return runner.close();
    },
  };
}

async function whisperPlan(Tensor, core, source, profile, session, backend, env, bytes, check) {
  const spec = profile.whisperFp32, stage = spec.stage, decoder = stage === 'decoder';
  const names = decoder ? ['tokens','hidden'] : ['mel'];
  if (bytes.byteLength !== profile.size || (!decoder && stage !== 'encoder') || !Array.isArray(session.inputNames) ||
      !Array.isArray(session.outputNames) || session.inputNames.length !== names.length ||
      names.some((name,i) => name !== session.inputNames[i]) || session.outputNames.length !== 1 ||
      session.outputNames[0] !== (decoder ? 'logits' : 'hidden') || !(await matchesSnapshot(bytes,profile.digest,check)))
    throw new Unsupported('Plan-90 graph mismatch');
  ensureEligible(check);
  const weights = await checkpointWeights(source,spec,'Whisper Tiny',check);
  ensureEligible(check);
  const counters = whisperCounters(), gpu = backend === 'webgpu';
  let device,runner;
  try {
    if (env.wasm.numThreads !== 1 || env.wasm.proxy) throw Error('Unsupported Whisper environment');
    if (gpu) {
      device = await env.webgpu.device;
      if (!device) throw Error('Missing ORT device');
      ensureEligible(check);
      runner = await core.createWhisperTinyWebGpu(device,weights,stage);
    } else {
      runner = await core.createWhisperTinyWasm(weights,stage);
    }
    if (typeof runner?.run !== 'function' || typeof runner.close !== 'function' ||
        (gpu && await env.webgpu.device !== device)) throw Error('Invalid Whisper Tiny runner or device');
    counters.idle(runner);
    const batchLimit = decoder ? whisperCapability(runner,'enableBatchKV',gpu ? 2 : 32,1) : 0;
    if (batchLimit > 1) counters.idle(runner);
    const lastLogits = decoder && whisperCapability(runner,'enableLastLogits',true,false);
    if (lastLogits) counters.idle(runner);
    const partial = gpu && batchLimit===2 && lastLogits && whisperCapability(runner,'enablePartialKV',true,false);
    if (partial) counters.idle(runner);
    return whisperRoute(Tensor,session,backend,runner,counters,{batchLimit,lastLogits,partial},env,device,check);
  } catch (error) {
    try { await runner?.close(); } catch { /* Preserve setup refusal. */ }
    if (error instanceof Unsupported) throw error;
    throw new Unsupported('Plan-90 Whisper Tiny '+backend+' setup failed');
  }
}

function fields(value, prototype, count) {
  return value && Object.getPrototypeOf(value) === prototype && Reflect.ownKeys(value).length === count;
}

function field(object, key) {
  const entry = Object.getOwnPropertyDescriptor(object, key);
  return entry?.enumerable ? entry.value : undefined;
}

function onlyEntry(list) {
  if (Array.isArray(list) && list.length === 1 && fields(list, Array.prototype, 2)) return field(list, 0);
}

// Reject getters and extra settings. Check the exact graph and the external
// file independently: the graph digest alone says nothing about weight data.
function externalSelection(size, options, profile, compile) {
  if (size !== profile.size || !fields(options, Object.prototype, 5)) return;
  if (field(options,'graphOptimizationLevel') !== 'disabled' ||
      field(options,'enableCpuMemArena') !== false || field(options,'enableMemPattern') !== false) return;
  const backend = onlyEntry(field(options,'executionProviders'));
  const file = onlyEntry(field(options,'externalData'));
  if ((backend !== 'wasm' && backend !== 'webgpu') ||
      !fields(file,Object.prototype,2) || field(file,'path') !== 'weights.bin') return;
  const raw = field(file,'data');
  if (!(raw instanceof Uint8Array) || !ArrayBuffer.isView(raw) || raw.byteLength !== profile.external.size) return;
  const data = new Uint8Array(raw);
  const snapshot = {
    executionProviders:[backend], graphOptimizationLevel:'disabled',
    enableCpuMemArena:false, enableMemPattern:false, externalData:[{path:'weights.bin',data}],
  };
  async function checked(...args) {
    if (!(await matchesSnapshot(data, profile.external.digest)))
      throw new Unsupported('Plan-90 external weights mismatch');
    return compile(...args);
  }
  checked.threads = compile.threads;
  return {backend, snapshot, compile:checked};
}

// A caller can reuse options after ORT writes its provider defaults.
// Accept the same defaults as session_adapter, with no other nested keys.
function singleProviderOptions(options, allowAll = false, external = false) {
  if (!options || Object.getPrototypeOf(options) !== Object.prototype) return;
  const backend = onlyEntry(field(options, 'executionProviders'));
  if (backend !== 'wasm' && backend !== 'webgpu') return;
  const snapshot = {executionProviders:[backend]};
  for (const key of Reflect.ownKeys(options)) {
    if (key === 'executionProviders' || (external && key === 'externalData')) continue;
    if (allowAll && key === 'graphOptimizationLevel' && field(options,key) === 'all') {
      snapshot.graphOptimizationLevel = 'all';
      continue;
    }
    if (key === 'enableMemPattern' && backend === 'webgpu' && field(options, key) === false) {
      snapshot.enableMemPattern = false;
      continue;
    }
    if (key !== 'extra') return;
    const extra = field(options, key);
    if (!fields(extra, Object.prototype, 1)) return;
    const session = field(extra, 'session');
    if (!fields(session, Object.prototype, 1) || field(session, 'use_ort_model_bytes_directly') !== '1')
      return;
    snapshot.extra = {session:{use_ort_model_bytes_directly:'1'}};
  }
  return snapshot;
}

// Reading one pin can change another or remove its own accessor. Check
// the final values without running the getters again. ORT can omit proxy.
function stablePin(object, key, observed, absent = false) {
  const field = Object.getOwnPropertyDescriptor(object, key);
  if (!field) return absent;
  return Object.hasOwn(field, 'value') && field.value === observed;
}

// The live session needs only these pins. Do not retain source graphs or
// caller-owned sidecars via the factory's closure.
function planCheck(ort, family, version, entry) {
  function inspect(expectedEnv) {
    if (disabled(family, entry)) return 'disabled: TINYFUSED_DISABLE';
    const env = ort.env, wasm = env?.wasm, versions = env?.versions;
    const threads = wasm?.numThreads, proxy = wasm?.proxy, web = versions?.web;
    // Namespace wrappers may expose env through a getter. Complete its
    // identity read and the optional property query before looking for
    // changes to the switch and sibling pins.
    const sameEnv = ort.env === env && (!expectedEnv || expectedEnv === env);
    const absentProxy = proxy === undefined && wasm != null && !('proxy' in wasm);
    if (disabled(family, entry, true)) return 'disabled: TINYFUSED_DISABLE';
    if (web !== version) return 'ONNX Runtime Web version changed, expected ' + version;
    if (proxy) return 'Plan-90 WASM proxy enabled';
    if (threads !== 1) return 'Plan-90 requires one ORT thread';
    if (!sameEnv || !stablePin(wasm,'proxy',proxy,absentProxy) || !stablePin(wasm,'numThreads',threads) ||
        !stablePin(versions,'web',web) || !stablePin(env,'wasm',wasm) ||
        !stablePin(env,'versions',versions))
      return 'Plan-90 cannot revalidate dynamic ORT settings';
  }
  // Keep the reason on this admission even if the caller restores the
  // settings before querying reason(). A live disable clears immediately.
  return (admission, expectedEnv) => {
    let why;
    try { why = inspect(expectedEnv); }
    catch { why = unreadable; }
    return rememberRefusal(admission, why);
  };
}

function ensureEligible(check) {
  const why = check?.();
  if (why) throw new Unsupported(why);
}

function flanGraphSource(model, size) {
  if (typeof model === 'string') return true;
  try {
    const proto = Object.getPrototypeOf(model);
    for (const key of ['buffer', 'byteOffset', 'byteLength', 'length'])
      if (Object.hasOwn(model, key)) return false;
    if (proto === ArrayBuffer.prototype) {
      const length = Object.getOwnPropertyDescriptor(proto, 'byteLength').get;
      return length.call(model) === size;
    }
    return ArrayBuffer.isView(model) && arrayTag.call(model) === 'Uint8Array' &&
      (proto === Uint8Array.prototype || proto === globalThis.Buffer?.prototype) &&
      model.byteLength === size;
  } catch {
    // Let the original SDK decide how to handle opaque objects.
    return false;
  }
}

// Only the explicitly selected FLAN graph can supply its own FP32 weights.
// Validate the provider before opening a file or inspecting caller storage.
function flanGraphOptions(model, options, size, settings, check) {
  const why = settings();
  if (why) return why;
  let snapshot;
  try { snapshot = singleProviderOptions(options); }
  catch { return 'Plan-90 FLAN cannot inspect WASM options'; }
  if (snapshot?.executionProviders[0] !== 'wasm')
    return 'Plan-90 FLAN single-file setup requires WASM only';
  if (!flanGraphSource(model, size)) return 'Plan-90 graph mismatch';
  return check() ?? {snapshot};
}

function flanEligibility(settings, core) {
  return admission => {
    const why = settings(admission);
    if (why) return why;
    if (!monoCoreReady(core, admission))
      return rememberRefusal(admission, 'Plan-90 FLAN WASM core unavailable');
    // A wrapper inspecting the exports may itself have changed ORT settings.
    return settings(admission);
  };
}

// Internal only. The package entry point chooses a fixed profile, never one
// provided by the caller alongside its model or sidecar files.
export function plan90Sessions(ort, core, source, profile) {
  if (profile.family === 'trellis3d' && Object.hasOwn(profile, 'ssflow'))
    return ssflowSessions(ort,core,profile,{
      field,fields,onlyEntry,cpuStorage,cpuTensorCopy,matchesSnapshot,expectFeeds,
      provider:options=>singleProviderOptions(options,true,true),
      disabled:()=>disabled(ssflowModel),
      revalidate:planCheck(ort, ssflowModel, profile.version), ensureEligible,
      activate:session=>active.set(session,ssflowModel),
    });
  const wavBase = profile.family === 'wav2vec2' && profile.dynamic?.wavBase === true;
  const mono = source === 'onnx' && profile.family === 't5bart' && !!profile.flan32;
  const bolt = profile.family === 'ts_fm' && profile.dynamic?.chronosBolt === true;
  const complete = profile.family === 'sam23' && Object.hasOwn(profile, 'samComplete');
  const table = profile.family === 'detr_ext' && Object.hasOwn(profile, 'table');
  const whisper = profile.family === 'asr_ext' && Object.hasOwn(profile, 'whisperFp32');
  const bark = profile.family === 'llm_tts' && Object.hasOwn(profile, 'barkSmall');
  const disableId = bark ? barkModel : bolt ? boltModel : complete ? samModel : table ? tableModel : profile.family;
  const settings = planCheck(ort, disableId, profile.version);
  const check = mono ? flanEligibility(settings, core) : settings;
  async function compile(bytes, session, backend, env, Tensor) {
    if (bark) {
      const plan = await barkPlan(core,profile,session,backend,env,bytes,{
        Tensor,field,cpuTensorCopy,cpuStorage,matchesSnapshot,expectFeeds,
        revalidate:check, ensureEligible,
      });
      active.set(session,disableId);
      return plan;
    }
    if (whisper) return whisperPlan(Tensor, core, source, profile, session, backend, env, bytes, check);
    if (env.wasm.numThreads !== 1) return;
    const names = table ? ['pixel_values','pixel_mask'] : profile.dynamic ? Object.keys(profile.dynamic.shapes) : ['x'];
    const outputs = table ? ['logits','pred_boxes'] : wavBase ? Object.keys(wavBaseOutputs) :
      [profile.dynamic ? (profile.dynamic.output ?? 'logits') : 'y'];
    if (session.inputNames.length !== names.length || names.some((name,i)=>name!==session.inputNames[i]) ||
        session.outputNames.length !== outputs.length || outputs.some((name,i)=>name!==session.outputNames[i]) ||
        (!mono && !(await matchesSnapshot(bytes, profile.digest, check))))
      throw new Unsupported('Plan-90 graph mismatch');
    ensureEligible(check);
    if (table) return tablePlan(Tensor, core, source, profile.table, session, backend, env, check);
    if (complete) {
      try {
        const device = backend === 'webgpu' ? await env.webgpu.device : undefined;
        ensureEligible(check);
        return await samCompletePlan(ort, core, source, profile, session, backend, device, check);
      } catch (error) {
        throw samSetupRefusal('complete', error);
      }
    }
    if (profile.samNeck || profile.samTail) {
      try {
        const pack = profile.samNeck ? undefined : await verifiedWeights(core, source, profile, backend, check);
        ensureEligible(check);
        const device = backend === 'webgpu' ? await env.webgpu.device : undefined;
        ensureEligible(check);
        if (profile.samNeck) return await samNeckPlan(ort, core, source, profile, session, backend, device, check);
        return await samPlan(ort, core, source, profile, session, pack.tfw, backend, device, check);
      } catch (error) {
        throw samSetupRefusal(profile.samNeck ? 'capability' : 'prefix', error);
      }
    }
    if (profile.wavNcl && backend !== 'webgpu')
      throw new Unsupported('Plan-90 Wav2Vec2 NCL requires WebGPU');
    // Both routes authenticate the graph before consuming any weights. The
    // single-file reader also verifies the final bytes in the WASM reservation.
    const { tfw, fullFlan, initializeFlan, recoverSix } = mono
      ? await (await import('./flan/mono.js')).fromMono(bytes, {
        core, source, profile, backend, check, Unsupported, matchesSnapshot, fullPrecisionPack,
        projection:projection(profile, true, backend),
      })
      : await verifiedWeights(core, bolt ? boltSource(source) : source, profile, backend, check);
    ensureEligible(check);
    const device = backend === 'webgpu' ? await env.webgpu.device : undefined;
    ensureEligible(check);
    const required = profile.dynamic?.weightBindingBytes;
    if (backend === 'webgpu' && required && !bindingFits(device, required))
      throw new Unsupported(wavBase ? 'Plan-90 Wav2Vec2 Base weight binding unavailable' :
        bolt ? 'Plan-90 Chronos-Bolt weight binding unavailable' :
        profile.family === 't5bart' ? 'Plan-90 FLAN weight binding unavailable' :
        profile.family === 'vocoder' ? 'Plan-90 vocoder weight binding unavailable' :
        'Plan-90 image weight binding unavailable');
    let reader = tfw;
    if (recoverSix) {
      reader = await flanGraphPack(core, bytes, profile, check, device, env);
      ensureEligible(check);
    }
    const route = projection(profile, fullFlan, backend);
    let dynamic = profile.dynamic;
    if (dynamic && profile.family === 'asr_ext') dynamic = whisperBatchProfile(dynamic, core, backend);
    // Restrict only this WASM session. The same factory can also open WebGPU.
    if (route === 'sd-panel-fma-softmax' || route === 'sd-panel-fma-softmax-winograd')
      dynamic = { ...dynamic, maxBatch:1 };
    const flanGpu = device && dynamic?.flanLogits ? singleGraphGpu(core, null, profile.family, 'FLAN') : null;
    let runner;
    try {
      runner = await openPlan90(flanGpu ?? core, {
        backend, family: profile.family, device, tfw:reader, reuseQk: !!profile.dynamic, verifiedFlan: fullFlan, initializeFlan,
        projection: route, wavNcl: profile.wavNcl === true, wavWide: profile.wavWide === true,
        wavK23: profile.wavK23 === true, wavResident: profile.wavResident === true,
        wavFeature: profile.wavFeature === true, wavBase,
      }, flanGpu ? queuedFlanCheck(device, check) : check, flanGpu?.initialize);
    } catch (error) {
      if (profile.external || bolt) {
        let reason = bolt ? 'Plan-90 Chronos-Bolt setup failed' : 'Plan-90 SD setup failed';
        try {
          // A provider can throw an opaque value. Do not invoke accessors or
          // stringify it when reporting why the original session was kept.
          const message = Object.getOwnPropertyDescriptor(error, 'message')?.value;
          if (typeof message === 'string' && message) reason += ': ' + message;
        } catch { /* use the local reason */ }
        throw new Unsupported(reason);
      }
      if (wavBase) throw new Unsupported('Plan-90 Wav2Vec2 Base setup failed: ' + (error?.message ?? error));
      if (!profile.wavNcl) throw error;
      throw new Unsupported('Plan-90 Wav2Vec2 NCL setup failed: ' + (error?.message ?? error));
    }
    const counters = bolt ? boltWork : profile.family === 'unet_sd' ? sdWork : undefined;
    const work = counters && { dispatches:0 };
    if (work) counters.set(session, work);
    const plan = dynamic ? dynamicPlan(dynamic, runner, Tensor, device, work) : {
      input: 'x', shape: profile.shape, accepts: profile.accepts,
      async run(data, admission) {
        const result = await runner.run(profile.inputs(data), admission);
        if (result === undefined) return;
        const { output } = result;
        try { return { y: tensor(Tensor, 'y', output, profile.resultShape) }; }
        catch (error) { throw afterPlan90Work(error); }
      },
    };
    if (bolt) {
      plan.beginCall = count => reportCall(session, count, 'Plan-90 Chronos-Bolt ');
      plan.readInputs = (feeds, _plan, _Tensor, decline) => boltInputs(feeds, Tensor, device, dynamic, decline);
    }
    return routed(session, disableId, { backend, ...plan, dispose:runner.close }, dynamic);
  }
  compile.threads = 1;
  function beforeCreate(model, options) {
    if (mono) return flanGraphOptions(model, options, profile.size, settings, check);
    if (disabled(disableId)) return 'disabled: TINYFUSED_DISABLE';
    if (wavBase && core?.WAV2VEC2_BASE_OUTPUTS !== true)
      return 'Plan-90 Wav2Vec2 Base outputs unavailable';
    if (ort.env?.versions?.web !== profile.version)
      return 'unsupported ONNX Runtime Web version, expected ' + profile.version;
    if (bolt || complete || table || whisper || bark) {
      const snapshot = singleProviderOptions(options,bark);
      if (ort.env.wasm.numThreads !== 1 || ort.env.wasm.proxy || !snapshot)
        return 'Plan-90 ' + (bark ? 'Bark Small' : whisper ? 'Whisper Tiny' : table ? 'Table Transformer' :
          complete ? 'SAM complete' : 'Chronos-Bolt') +
          ' requires one thread and a single provider without extra options';
      if (bark && typeof model === 'string' && snapshot.graphOptimizationLevel === 'all')
        return 'Plan-90 Bark Small requires graph bytes for explicit optimization';
      if ((whisper || bark) && typeof model !== 'string' && !(model instanceof ArrayBuffer) &&
          (!(model instanceof Uint8Array) || !ArrayBuffer.isView(model) || arrayTag.call(model) !== 'Uint8Array'))
        return 'Plan-90 graph mismatch';
      if (typeof model !== 'string' && model?.byteLength !== profile.size)
        return 'Plan-90 graph mismatch';
      if (typeof model === 'string' || model instanceof Uint8Array || model instanceof ArrayBuffer)
        return {snapshot};
    }
  }
  // The original Bark calls explicitly set ORT's 'all' default. The
  // shared adapter's ordinary route only accepts unset graph optimization.
  function barkSelection(_, size, options) {
    if (size === profile.size && options.graphOptimizationLevel === 'all')
      return {backend:options.executionProviders[0],compile};
  }
  const fallback = {
    revalidate:check,
    options:'Plan-90 unsupported graph source or session options',
    setup:'Plan-90 backend setup failed',
  };
  // Never admit the external graph via the ordinary single-file lookup.
  if (profile.external) return sessionAdapter(ort, () => undefined,
    (_, size, options) => externalSelection(size, options, profile, compile),
    undefined, beforeCreate, fallback);
  return sessionAdapter(ort, (size, env, backend, strict) => {
    // Whisper and Bark already verify URL-loaded graphs in their compiler.
    if (!whisper && !bark && size !== profile.size) return 'Plan-90 graph mismatch';
    if (!strict && env.versions.web === profile.version) return compile;
  }, bark ? barkSelection : undefined, undefined, beforeCreate, fallback);
}

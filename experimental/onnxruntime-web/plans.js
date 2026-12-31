// SPDX-License-Identifier: MIT
import { layaCompiler } from './ly_pin.js';
import { pinnedCompiler } from './pinned_graphs.js';
import { vggtCompiler } from './vg_pins.js';
import { pinLoader } from './biref_wasm.js';
import { hostDecoder } from './nm_pin.js';
import { generators } from './ph_pin.js';
import { matchesDigest } from './onnx.js';
import { registerWavCompiler } from './session_adapter.js';

// A byte count only selects a candidate. Verify the complete ONNX file before
// loading kernels. ORT keeps all other graphs, versions and input shapes.
function fixedModel({ digest, ...spec }) {
  return async (bytes, session, backend, env) => {
    if (await matchesDigest(bytes, digest)) return fixedPlan(spec, bytes, session, backend, env);
  };
}

// `model` is the file, or its weights by name if the structure was checked.
export async function fixedPlan({ wasm, webgpu, ...spec }, model, session, backend, env) {
  const kernel =
    backend === 'webgpu'
      ? await (await webgpu()).compile(model, await env.webgpu.device)
      : await (await wasm()).compile(model);
  return {
    input: session.inputNames[0],
    output: session.outputNames[0],
    ...spec,
    backend,
    ...kernel,
  };
}

export function imageNetCrop(data) {
  const limit = Math.fround(2.65);
  return data.every((value) => value >= -limit && value <= limit);
}

export function normalizedCrop(data) {
  return data.every((value) => value >= -1 && value <= 1);
}

export function melWindow(data) {
  return data.every((value) => value >= -2 && value <= 2);
}

export function observations(data) {
  return Float32Array.prototype.every.call(data, (value) => value >= -64 && value <= 64);
}

export function unitRGB(data) {
  return data.every((value) => value >= 0 && value <= 1);
}

export const yolo11n = {
  shape: [1, 3, 640, 640],
  resultShape: [1, 84, 8400],
  accepts: unitRGB,
  wasm: () => import('./yolo_wasm.js'),
  webgpu: () => import('./yolo_gpu.js'),
};

const vision = {
  wasm: () => import('./vision_wasm.js'),
  webgpu: () => import('./vision_gpu.js'),
};

const buffaloBytes = 174383860;
const buffalo = fixedModel({
  ...vision,
  digest: '4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43',
  shape: [1, 3, 112, 112],
  resultShape: [1, 512],
  accepts: normalizedCrop,
});

export function speech(data) {
  return data.every((v) => v >= -16 && v <= 16);
}

export function table(data) {
  if (data.length !== 2048) return false;
  if (!data.subarray(0, 1920).every((v) => Math.abs(v) <= 8)) return false;
  let classes = 0;
  for (let i = 1920; i < 2048; i++) {
    const label = data[i];
    if (!Number.isInteger(label) || label < 0 || label > 2) return false;
    classes |= 1 << label;
  }
  return classes === 7;
}

function graphCompiler(digest, load, { threads } = {}) {
  return Object.assign(async (bytes, ...context) => {
    if (!(await matchesDigest(bytes, digest))) return;
    return (await load()).compile(bytes, ...context);
  }, { threads });
}

export function latent(data) {
  return data.every((value) => value >= -32 && value <= 32);
}

function reconstruction(value) {
  if (!(value instanceof Float32Array) || value.length !== 49152 || !value.every(Number.isFinite))
    throw Error('Invalid SDXL decoder output');
}

const maskBytes = 1037268399;
function maskCompiler(backend, env) {
  if (backend !== 'wasm' && backend !== 'webgpu') return;
  const load = () => import('./biref.js');
  const loader = backend === 'wasm' && env ? pinLoader(globalThis, env, load) : load;
  if (loader) return graphCompiler(
    'b0e6e65947e6d6468cfa0a70172c5349ad591b60d209c8c238846d4d40ef2817', loader,
    // Its loader accepts exactly the one runtime with eight threads.
    { threads: 'any' },
  );
}

const models = new Map([
  [134742173, fixedModel({
    digest: '6950991f07ecc7c33e7248961901ef493f8d752ff4340b5b97870c2e82923685',
    shape: [1, 512],
    resultShape: [1, 65792],
    accepts: observations,
    wasm: async () => (await import('./surya.js')).wasm,
    webgpu: async () => (await import('./surya.js')).webgpu,
  })],
  // Only the SDK-tagged Kitten export opts into ARM64 quantization.
  [6608873, graphCompiler(
    '63e7fc4f5e954ff4397f51c838d4414fb127e82d2bf425567d225fea7538c3d9',
    () => import('./kitten.js'),
    // On WebGPU, ORT runs the rest of the prefix on WASM.
    { threads: 1 },
  )],
  [44683708, graphCompiler(
    'c3157fb9b54a8914c6b5e4f25c76b2c0deb22207704f484b123b70ecc8b46330',
    () => import('./moss.js'),
    { threads: 'any' },
  )],
  [5994730, graphCompiler(
    'ec73918c6b6304c65932e86aab171f7485836dc9ef155cd4922c30fb8b8df404',
    async () => (await import('./pyannote.js')).segmenter,
    { threads: 'any' },
  )],
  [26540714, graphCompiler(
    '4381154adefadd86ee9d8c7aa908fae3c65f6d74bff28716be3e04f603e75318',
    async () => (await import('./pyannote.js')).embedder,
    { threads: 'any' },
  )],
  [42603561, graphCompiler(
    '4981c72b6f47455e4f4e4be62886114fa70e9551be1024f6d0f5c0be837b280e',
    () => import('./phonon.js'),
    { threads: 'any' },
  )],
  [42737449, graphCompiler(
    '877b6060454dac2f9c3f67e5714eab7fa264a95ef7b795fd00e32165c3ac3c71',
    () => import('./phonon.js'),
    { threads: 'any' },
  )],
  [1954042, graphCompiler(
    '7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916',
    () => import('./deepfilter.js'),
    { threads: 'any' },
  )],
  [151090178, graphCompiler(
    'afb81c150e7718c3873efc85d8eb6210fe01850d94b6728f93eb477acc0859fa',
    () => import('./sam21.js'),
    { threads: 'any' },
  )],
  [
    198321082,
    fixedModel({
      digest: '4688bf0ddcb0f0a5658c9e43799c42d115d0386c8d776bf778c0ac2bad2fb0ce',
      shape: [1, 4, 16, 16],
      resultShape: [1, 3, 128, 128],
      accepts: latent,
      validate: reconstruction,
      wasm: () => import('./sdxl_wasm.js'),
      webgpu: () => import('./sdxl_gpu.js'),
    }),
  ],
  [217541227, graphCompiler(
    '6a99523086156110a13ad24d3a2861ed181f3ca034ba029899e4df6901fa6ce4',
    () => import('./gliner.js'),
    { threads: 'any' },
  )],
  [478237407, graphCompiler(
    '77b073ae74a77ec7b4d94900a664fb5c20856608cb0bb7535284d82e7ffbadee',
    () => import('./chronos.js'),
    { threads: 'any' },
  )],
  [
    10710811,
    fixedModel({
      digest: '62d6b32fe2dfdb23c7fbe946a0366663c2ec8cc280873b02ba2583939a99b277',
      ...yolo11n,
    }),
  ],
  [
    106307872,
    fixedModel({
      digest: 'b35af64220452dcdd066e3c638dcff5f29191f3c1fdb9be9a63a98af138a3044',
      shape: [1, 2048],
      resultShape: [1, 32, 3],
      accepts: table,
      wasm: () => import('./tabicl_wasm.js'),
      webgpu: () => import('./tabicl_gpu.js'),
    }),
  ],
  [
    377741643,
    registerWavCompiler(fixedModel({
      digest: '3df8d704fced05558ccec2522f83cf7081049aed1cd69a1f2a0b8daf9af3b488',
      shape: [1, 52800],
      resultShape: [1, 164, 32],
      accepts: speech,
      finiteOutput: true,
      wasm: () => import('./wav_wasm.js'),
      webgpu: () => import('./wav_gpu.js'),
    })),
  ],
  [buffaloBytes, buffalo],
  [
    133684334,
    fixedModel({
      digest: '75785a405096353ff36d2efb1fd862d56e5180ebb6904b343e0127b20ca4d49d',
      shape: [1, 256, 192, 3],
      resultShape: [1, 64, 48, 17],
      accepts: imageNetCrop,
      wasm: () => import('./pose_wasm.js'),
      webgpu: () => import('./pose_gpu.js'),
    }),
  ],
  [
    2552202,
    fixedModel({
      digest: '25eb25b40b6e81865cac9b067e3742a3e5272e13e13a58a3b9b2e9b5a1791ddd',
      shape: [1, 512, 7],
      resultShape: [1, 96, 7],
      accepts: observations,
      wasm: () => import('./patch_wasm.js'),
      webgpu: () => import('./patch_gpu.js'),
    }),
  ],
  [
    102146221,
    fixedModel({
      ...vision,
      digest: 'c99f65e488fa4709623196bbd876f85bf016aaf2c97d873501131ce7d436aa92',
      shape: [1, 3, 224, 224],
      resultShape: [1, 1000],
      accepts: imageNetCrop,
    }),
  ],
  [
    32411198,
    fixedModel({
      digest: 'ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be',
      shape: [1, 80, 800],
      resultShape: [1, 1],
      accepts: melWindow,
      wasm: () => import('./turn_wasm.js'),
      webgpu: () => import('./turn_gpu.js'),
    }),
  ],
  [
    17961277,
    fixedModel({
      digest: 'f373dd9034fde1822f31f4182c5a824310ca036a3424a4a64ee7a1c0412b7aae',
      shape: [1, 3, 64, 64],
      resultShape: [1, 3, 256, 256],
      accepts: unitRGB,
      wasm: () => import('./sr_wasm.js'),
      webgpu: () => import('./sr_gpu.js'),
    }),
  ],
]);

const singleProvider = new Map([
  [185316477, ['webgpu', graphCompiler(
    '18cf536028938ee9b4a65a84703ab2144eab836c32ea50de3d1dc99876292b58',
    () => import('./demucs.js'),
  )]],
  [185364997, ['wasm', graphCompiler(
    '819d81f2aed4a93fb94d679c349fe91bd08ed0c8eec3ca4dd00d86d6dc8b73b7',
    () => import('./demucs.js'),
    { threads: 'any' },
  )]],
  [63201294, ['wasm', graphCompiler(
    '5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f',
    () => import('./piper_wasm.js'),
  )]],
  [325532232, ['wasm', graphCompiler(
    '8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb',
    () => import('./kokoro_wasm.js'),
  )]],
  ...generators.map(([size, digest]) => [size, ['wasm', graphCompiler(
    digest, () => import('./ph_wasm.js'),
  )]]),
  [hostDecoder.size, ['wasm', graphCompiler(hostDecoder.digest, hostDecoder.load)]],
  // Only the SDK-reference export opts in to different TopK rounding.
  [108509948, ['wasm', graphCompiler(
    '5d3a4f777bf538d32b33e0acd8c9e99b104c80042ea64c715643c5ed272f2301',
    () => import('./rf_wasm.js'),
  )]],
  [108411992, ['webgpu', graphCompiler(
    '751a213ab9822d6ee33cc12a451c6809fa4112436de0dbab0e1abc85e209943a',
    () => import('./rf_nano.js'),
  )]],
]);

function currentCompiler(size, backend) {
  const laya = backend === 'wasm' && layaCompiler(size);
  if (laya) return laya;
  const entry = singleProvider.get(size);
  if (!entry) return models.get(size) ?? vggtCompiler(size, backend) ?? pinnedCompiler(size);
  if (entry[0] === backend) return entry[1];
}

export function compilerFor(size, version, backend, env) {
  if (version === '1.31.1' && size === maskBytes) return maskCompiler(backend, env);
  if (version === '1.31.1') return currentCompiler(size, backend);
  if (version !== '1.22.0') return;
  if (size === buffaloBytes && backend === 'wasm') return buffalo;
  if (size <= 4 * 1024 * 1024) return compileForest;
}

async function compileForest(bytes, session, backend, env) {
  const { forest } = await import('./forest.js');
  const layout = forest(bytes, session);
  if (!layout) return;
  const kernel =
    backend === 'webgpu'
      ? await (await import('./gpu.js')).compile(layout, await env.webgpu.device)
      : { predict: await (await import('./wasm.js')).compile(layout) };
  return {
    input: layout.input,
    output: layout.output,
    shape: [layout.rows, 32],
    resultShape: [layout.rows, 1],
    backend,
    ...kernel,
  };
}
compileForest.threads = 'any';

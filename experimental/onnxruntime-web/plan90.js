// SPDX-License-Identifier: MIT
import { flanSix, flanSixteen } from './flan/profile.js';
import { astDynamic, chronosBoltDynamic, flanDynamic, imageDynamic, miniLMDynamic, patchTSTDynamic, plan90Sessions, sam21Geometry, unetSd15Dynamic, unetSd15Graph, vocosDynamic, wavBaseDynamic, whisperTinyDynamic } from './plan90_adapter.js';
import { barkProfile } from './plan90_bark.js';
import { ssflowProfile } from './plan90_ssflow.js';
import { vit } from './vit_profile.js';
export { trellisSsflowWork } from './plan90_ssflow.js';
export { barkSmallWork } from './plan90_bark.js';
export { status } from './session_adapter.js';
export { chronosBoltWork, reason, sam21Work, sam21NeckWork, sam21CompleteWork, tableTransformerWork, unetSd15Work } from './plan90_adapter.js';

// One full noise prediction from stable-diffusion-v1-5 @ 451f4fe1.
// The ONNX graph references a separate FP16 checkpoint by byte range.
export function unetSd15Candidate(ort, core, source, options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options) ||
      Reflect.ownKeys(options).some(key => !['online','sdPv','sdPanel','sdFma','sdSoftmax','sdWinograd','sliced'].includes(key)))
    throw new TypeError('Expected an options object with optional online, sdPv, sdPanel, sdFma, sdSoftmax, sdWinograd and sliced flags');
  function flag(key) {
    const value = Object.hasOwn(options, key) ? options[key] : false;
    if (typeof value !== 'boolean') throw new TypeError('Expected ' + key + ' to be a boolean');
    return value;
  }
  const sdPv = flag('sdPv'), sdPanel = flag('sdPanel'), sdFma = flag('sdFma');
  const sdSoftmax = flag('sdSoftmax'), sdWinograd = flag('sdWinograd');
  if (sdPv && sdPanel) throw new TypeError('Choose only one SD attention variant');
  if (sdFma && !sdPanel) throw new TypeError('SD FMA requires sdPanel');
  if (sdSoftmax && !sdFma) throw new TypeError('SD softmax requires sdPanel and sdFma');
  if (sdWinograd && !sdSoftmax) throw new TypeError('SD Winograd requires sdPanel, sdFma and sdSoftmax');
  return plan90Sessions(ort, core, source, {
    family:'unet_sd', version:'1.31.1', ...unetSd15Graph(flag('sliced')),
    external:{
      size:1719125304,
      digest:'c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21',
    },
    weightsDigest:'62110541e18d19226515ccf623c51390b46d2317f085881e085434690410fa05',
    manifestDigest:'901a380baf017458130615fdfe84299554b0d8ce054d85e5dee43987f30b3a30',
    dynamic:unetSd15Dynamic(), sdOnline:flag('online'), sdPv, sdPanel, sdFma, sdSoftmax, sdWinograd,
  });
}

// SAM 2.1 Hiera-Tiny, one positive point baked into the original ONNX.
// The full-precision prefix uses explicit fp32.* slots. The remaining graph
// has its own pin and is not accepted in place of the original session.
const sam21 = {
  family: 'sam23', version: '1.31.1',
  size: 151090178,
  digest: 'afb81c150e7718c3873efc85d8eb6210fe01850d94b6728f93eb477acc0859fa',
  weightsDigest: 'e307a6854bebbf190de24c85e8a057defe36cca393a0a47f31aa537db8c1bf8d',
  manifestDigest: 'a648b71b1b683127690385d4df98a329eadf064d4588cd094cefd976a08601f3',
  ...sam21Geometry(),
  samTail: {
    shape: [1,256,256,96], binding: 256 * 256 * 384 * 4,
    size: 125379872,
    digest: '3dc8f9e775a4adfc46da8c50f74708e05d8e804b093b74b34241a635a5948e9c',
  },
};

export function sam21ImageCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, sam21);
}

// The same FP32 pack contains the prompt, image encoder and mask decoder.
const samGraph = {
  family:sam21.family, version:sam21.version, size:sam21.size, digest:sam21.digest,
  ...sam21Geometry(),
};
const samPins = {
  weights:{ size:125764932, digest:'219e8ee578226c0b1e605e22237dd700a37e26d6c6124f1a2cb4ff43bc099f26' },
  layout:{ size:23350, digest:'290f7eb163aa99baa2807bed2de1e3b014191fef73388415d961547d376e98b3' },
  position:{ size:25165824, digest:'67d179a363c0732001b382d66e5af59fd9824c84e5c895f2a4444c3fcec3ce55' },
};
const samComplete = { ...samGraph, samComplete:{pins:samPins} };

export function sam21CompleteCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, samComplete);
}

// microsoft/table-transformer-detection @ 2357cbe2, complete FP32 page detector.
const tableTransformer = {
  family:'detr_ext', version:'1.31.1', size:115738785,
  digest:'1c21d11d086ed7bdf2fe797f56637eeca86965d55ae26b51dc35da398c4f2257',
  table:{
    height:800, width:618, weightsSize:115317516,
    weightsDigest:'8f1aa73170102c038d40155e2734b343bf07e0fe12594228a8590943b01dccf7',
  },
};

export function tableTransformerCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, tableTransformer);
}

// The hybrid route uses a private ORT decoder and separate counters.
const samNeck = {
  ...samGraph,
  samNeck:{
    pins:{
      ...samPins,
      decoder:{ size:16515034, digest:'c9cc181e5237d841b230b2c4831c2e2beec984eff8d750de0b98efe1b67a7300' },
    },
    names:['/net/conv_s0/Conv_output_0','/net/conv_s1/Conv_output_0','/net/vision_encoder/neck/Add_output_0'],
    shapes:[[1,32,256,256],[1,64,128,128],[1,256,64,64]],
  },
};

export function sam21NeckCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, samNeck);
}

// Experimental FP16-packed checkpoint, independent from the production
// compiler table. Keep this explicit opt-in until both providers qualify.
const wav = {
  family: 'wav2vec2', version: '1.31.1',
  size: 377741643,
  digest: '3df8d704fced05558ccec2522f83cf7081049aed1cd69a1f2a0b8daf9af3b488',
  weightsDigest: 'ce41a66d4bc574fe9430d4b02eeb67a21463cfdf2e0ac4ecda5c0225ccf5f783',
  manifestDigest: '06a1c31c0294719e5c1789d4493d8441a112e743ee04abd586f02756752f0f98',
  shape: [1, 52800], resultShape: [1, 164, 32],
  accepts: data => data.every(v => v >= -16 && v <= 16),
  inputs: audio => ({ B: 1, T: 52800, audio }),
};

export function wav2vec2Candidate(ort, core, source) {
  return plan90Sessions(ort, core, source, wav);
}

// facebook/wav2vec2-base @ f30924bb. The encoder has no CTC head.
export function wav2vec2BaseCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, {
    family:wav.family, version:wav.version, fullPrecision:true,
    size:377623791,
    digest:'74ad3e9756117fb2618c53379fb0dda2d7ae652f2cffe5542ab191378b980445',
    weightsDigest:'c0a2bd11c8869b043a2a315a5caedfdb7174ccd30baa4fbfaab1a43da39c88ee',
    manifestDigest:'4be64d6117dfa8695d52ca5926d49b5125897a9f1a3165f97f2145f57f54edc9',
    dynamic:wavBaseDynamic(),
  });
}

// Keep the fixed B=1 graph and its opt-in entry point independently usable.
const wavBatch = {
  family: wav.family, version: wav.version,
  size: 377741653,
  digest: '56df55ca06bb49ce066707c8fe19d421e10776c4415ce3079221f684da5bdf88',
  fullPrecision: true,
  weightsDigest: 'd5f114dcd56d178ca6a15cf0b8c826b197558eb049902583fe24af85baba48ba',
  manifestDigest: '27e307b30662ced40746fbc36b9c57dd3c0ddf9f7f678c1dff60b39f6b9a5fe0',
  dynamic: {
    shapes: { x: [52800] }, integer: [], output: 'y',
    // The pinned extractor's first activation is its largest binding.
    bindingBytesPerItem: 10559 * 512 * Float32Array.BYTES_PER_ELEMENT,
    accepts: xs => wav.accepts(xs.x),
    inputs: (B, xs) => ({ B, T:52800, audio:xs.x }),
    result: [164,32],
  },
};

export function wav2vec2BatchCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, wavBatch);
}

// Explicit FP32 WebGPU experiment. Keep the existing Flash and WASM routes
// independently selectable with exactly the same model and sidecars.
export function wav2vec2NclCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, { ...wavBatch, wavNcl:true });
}

// Keep the narrow NCL path for small batches. This entry point opts in
// to wide transformer projections for the larger batch sizes.
export function wav2vec2WideCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, { ...wavBatch, wavNcl:true, wavWide:true });
}

// Independent trial for the six stride-two feature convolutions.
export function wav2vec2K23Candidate(ort, core, source, options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options))
    throw new TypeError('Expected an options object with optional resident flag');
  const resident = Object.hasOwn(options, 'resident') ? options.resident : undefined;
  if (resident !== undefined && typeof resident !== 'boolean')
    throw new TypeError('Expected resident to be a boolean');
  const feature = Object.hasOwn(options, 'feature') ? options.feature : undefined;
  if (feature !== undefined && typeof feature !== 'boolean')
    throw new TypeError('Expected feature to be a boolean');
  if (feature && !resident) throw new TypeError('Fused feature extraction requires resident weights');
  return plan90Sessions(ort, core, source, {
    ...wavBatch, wavNcl:true, wavWide:true, wavK23:true, wavResident:resident === true,
    wavFeature:feature === true,
  });
}

const flan = { ...flanSix, dynamic: flanDynamic(6) };

// A separate pinned graph returns all 16 causal positions. Passing it to
// the six-position factory (or vice versa) must retain the original ORT run.
const flanGreedy = { ...flanSixteen, dynamic: flanDynamic(16) };

export function flanT5Candidate(ort, core, source) {
  return plan90Sessions(ort, core, source, flan);
}

export function flanT5GreedyCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, flanGreedy);
}

export function vitCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, vit);
}

// sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41.
// The graph includes masked mean pooling and L2 normalization.
const miniLM = {
  family: 'text_enc', version: '1.31.1',
  size: 90379730,
  digest: '12cbbeab4e22c0dbc57a02b2160ad88c03eb3476bee6f9f9bc902fc5da472b0e',
  fullPrecision: true,
  weightsDigest: 'b3696ab5cd4dd0e0d10a502310ea083b047890db9a51e622800440d03ee5ff51',
  manifestDigest: '57047ba14e57cfd873641a196bd9859a5c76e4fada3014cbde70ce12f2e80011',
  dynamic: miniLMDynamic(),
};

export function miniLMCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, miniLM);
}

// ibm-granite/granite-timeseries-patchtst. Only the dynamic forecast export
// with 4×4×4×8 reductions, separate from the static W12 session.
const patchTST = {
  family: 'ts_fm', version: '1.31.1',
  size: 2558918,
  digest: '5cda82df6098f46b7ee97601e2133c2e42941700862f3ec0a156fb78144e275d',
  fullPrecision: true,
  weightsDigest: '259e920fd0028fc82638b3100598c53aa36bc361e0cc84232874b1a57d41a121',
  manifestDigest: 'ef6a989d3e8092d71a6bce48d7bf0a373d1e500d38e74ba9bfe81c8924d64fed',
  dynamic: patchTSTDynamic(),
};

export function patchTSTCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, patchTST);
}

// autogluon/chronos-bolt-small @ 494c09911d0cf763e05547b502909872afcaeff2.
// The v5 export fixes 96 observations and the first 12 forecast steps.
const chronosBolt = {
  family:'ts_fm', version:'1.31.1',
  size:191211256,
  digest:'3b24574ffab142d062dd03adad348d8513075822728e92a0c44f5596e38bfcf0',
  weightsDigest:'06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd',
  manifestDigest:'362d5c8d2f5bc9bdf681b953462d8a8e37e6372bec11cd4572fc1ebaf67f0796',
  dynamic:chronosBoltDynamic(),
};

export function chronosBoltCandidate(ort, core, source) {
  if (arguments.length !== 3) throw new TypeError('Expected only ORT, core and Chronos-Bolt source');
  return plan90Sessions(ort, core, source, chronosBolt);
}

// Only the pinned openai/whisper-tiny encoder. The caller owns decoding.
const whisperTinyEncoder = {
  family: 'asr_ext', version: '1.31.1',
  size: 32886858,
  digest: 'e250857d3762472d4f40c478d506d55c33a59fbcf97844143d356d57489ed390',
  weightsDigest: '14806be5968816b70272ff5a40cbd3f1e2b3a69d81c65d69ea0d94281f68449a',
  manifestDigest: 'd59854d635fd51e023124dd1e8ecfa05e4c404431ba2770e3555830358e08c3d',
  dynamic: whisperTinyDynamic(),
};

export function whisperTinyEncoderCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, whisperTinyEncoder);
}

// suno/bark-small, one pinned W65 ONNX graph per stage. The caller
// passes ordinary ORT feeds and owns sampling and all past/present tensors.
export function barkSmallCandidate(ort, core, stage) {
  if (arguments.length !== 3) throw new TypeError('Expected only ORT, core and Bark stage');
  return plan90Sessions(ort, core, undefined, barkProfile(stage));
}

// One FP32 SparseStructureFlowModel.forward. The original weights travel
// through ORT's externalData option alongside the static or dynamic graph.
export function trellisSsflowCandidate(ort, core) {
  if (arguments.length !== 2) throw new TypeError('Expected only ORT and core');
  return plan90Sessions(ort, core, undefined, ssflowProfile());
}

// The FP32 pair uses the two original ORT graphs. Each session accepts
// the same feeds as its unmodified counterpart. The caller chooses tokens.
export { whisperTinyWork } from './plan90_adapter.js';
function whisperSession(ort, core, source, stage) {
  const encoder = stage === 'encoder';
  return plan90Sessions(ort, core, source, {
    family:'asr_ext', version:'1.31.1',
    size:encoder ? whisperTinyEncoder.size : 198804016,
    digest:encoder ? whisperTinyEncoder.digest :
      'd8ae3ea8e2469f258edaebd5c2613c63c6dab564f991ef930ecba42bf6b07412',
    whisperFp32:{
      stage, weightsSize:151061672,
      weightsDigest:'7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395',
    },
  });
}

export function whisperTinyFp32EncoderCandidate(ort, core, source) {
  if (arguments.length !== 3) throw new TypeError('Expected only ORT, core and Whisper source');
  return whisperSession(ort, core, source, 'encoder');
}

export function whisperTinyDecoderCandidate(ort, core, source) {
  if (arguments.length !== 3) throw new TypeError('Expected only ORT, core and Whisper source');
  return whisperSession(ort, core, source, 'decoder');
}

// charactr/vocos-mel-24khz at 0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21.
// Accept only the complete decoder export and its full-precision sidecar.
export function vocosCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, {
    family:'vocoder', version:'1.31.1', fullPrecision:true,
    size:58492955,
    digest:'1e3225e3f273e620eeac7562ef691cc092513fab9293f435fb2a29c114c6c0f4',
    weightsDigest:'7db5fce9f19869598f0cbb70dbaec20ba064e0e5835eada1e84b2e7d97de6017',
    manifestDigest:'81a3dbda33d470f5c441cd278449383dd7dfab261c1d5ead09cfda0fbc5cfee7',
    dynamic:vocosDynamic(),
  });
}

// MIT/ast-finetuned-audioset-10-10-0.4593, the complete AudioSet head.
// Keep the original SDK for any other graph, sidecar or weight file.
export function astCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, {
    family:'audio_ext', version:'1.31.1', fullPrecision:true,
    size:346614677,
    digest:'f6f1419af7b6fe5354f08fa5051a9a13ff856c603d19b74a4e7bd45055f4a862',
    weightsDigest:'7171aaf9edcc28ea097a2da72328b45df1578df9dd2d33d444531e602af86207',
    manifestDigest:'bd9c99394fe382eebc14d4e3cebe7a392a3c6d7292d1cc3129a4b487f3034a10',
    dynamic:astDynamic(),
  });
}

// microsoft/resnet-50, revision 34c2154c194f829b11125337b98c8f5f9965ff19.
export function resnetCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, {
    family:'cnn', version:'1.31.1', fullPrecision:true,
    size:102159472,
    digest:'80a8174b7ad38f13f7a1c070195083b7490f5bfbcc28016547c7e3cdd54bacbf',
    weightsDigest:'35ff78e5eae74390251ce3dadcd8fb33730f1e10589be41a24e19f5d22440e75',
    manifestDigest:'ac060623cebb90520b52d3f2e8ea21f1ce537412bc744b2694ddc1f1b9371e0f',
    dynamic:imageDynamic('cnn'),
  });
}

// microsoft/swin-tiny-patch4-window7-224, revision d00d478bfaf1f417d34a1186673ad4b4be264c51.
export function swinCandidate(ort, core, source) {
  return plan90Sessions(ort, core, source, {
    family:'swin_segformer', version:'1.31.1', fullPrecision:true,
    size:115125614,
    digest:'7aa645091309fa513dfbf114c4baba0b268c5a2ec6a597e3fc33f8f8a24eee48',
    weightsDigest:'5fd15d1593dd1c198fa5a003df996b588c4e8f3127e890f0f5f9f4aa244c90dd',
    manifestDigest:'3263058f034fa83125d35e5da30cb5ee634e66f7687b747bc7c48cf4fe66dfad',
    dynamic:imageDynamic('swin_segformer'),
  });
}

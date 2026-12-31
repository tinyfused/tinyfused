// SPDX-License-Identifier: MIT
// Experimental first layer of the 960h CTC encoder. A workgroup owns a
// complete [clip, filter] row so convolution values never leave the lanes.
const SAMPLES = 52800, FILTERS = 512, K = 10, STRIDE = 5, LANES = 256;
const FRAMES = Math.floor((SAMPLES - K) / STRIDE) + 1;
const PER_LANE = Math.ceil(FRAMES / LANES);
const NAME = 'p90_wav_feature_f32';

// Only the bias-free K10, stride-5, one-channel, unpadded path with
// GroupNorm(eps=1e-5, groups=512) followed by GELU can use this plan.
export function wavFeaturePlan(B, samples = SAMPLES) {
  if (!Number.isSafeInteger(B) || B < 1 || B > 32 || samples !== SAMPLES) {
    throw new RangeError('Wav feature requires B=1..32 and 52800 unpadded samples');
  }
  return { words: [B, FRAMES, 0, 0], grid: [FILTERS, B, 1], T: FRAMES, length: B * FILTERS * FRAMES };
}

function repeat(n, emit) {
  return Array.from({ length: n }, (_, i) => emit(i)).join('\n  ');
}

// Only the ten taps are unrolled. The uniform loop bound keeps the original
// NCL reduction order on Metal. Unrolling the 41 or 42 frames per lane can
// change the worst-frame error in the downstream CTC logits.
export function wavFeatureSpec() {
  return {
    name: NAME, key: NAME, label: NAME, entryPoint: 'main',
    threadsX: LANES, threadsY: 1, workgroupBytes: LANES * 4,
    code: `
@group(0) @binding(0) var<uniform> P: vec4<u32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
var<workgroup> partial: array<f32, ${LANES}>;

fn p90_erf(x: f32) -> f32 {
  let s = select(1.0, -1.0, x < 0.0);
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t) - 0.284496736) * t + 0.254829592) * t;
  return s * (1.0 - poly * exp(clamp(-ax * ax, -80.0, 0.0)));
}
fn p90_gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + p90_erf(x * 0.7071067811865475));
}

fn conv(x: u32, w: u32) -> f32 {
  var acc = 0.0;
  ${repeat(K, k => `acc = fma(X[x + ${k}u], Wt[w + ${k}u], acc);`)}
  return acc;
}

fn reduce(value: f32, lane: u32) -> f32 {
  partial[lane] = value;
  workgroupBarrier();
  for (var step = ${LANES / 2}u; step > 0u; step >>= 1u) {
    if (lane < step) { partial[lane] += partial[lane + step]; }
    workgroupBarrier();
  }
  return partial[0];
}

@compute @workgroup_size(${LANES}, 1, 1)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  if (g.y >= P.x) { return; }
  let x = g.y * ${SAMPLES}u + lane * ${STRIDE}u;
  let w = g.x * ${K}u;
  let y = (g.y * ${FILTERS}u + g.x) * ${FRAMES}u + lane;


  var vals:array<f32,${PER_LANE}>;
  var sum=0.0;
  for(var i=lane;i<P.y;i+=${LANES}u){
   let v=conv(x+(i-lane)*${STRIDE}u,w);
   vals[i>>8u]=v;
   sum+=v;
  }
  let mean=reduce(sum,lane)/f32(P.y);
  var sq=0.0;
  for(var i=lane;i<P.y;i+=${LANES}u){
   let d=vals[i>>8u]-mean;
   sq+=d*d;
  }
  workgroupBarrier();
  let inv=inverseSqrt(reduce(sq,lane)/f32(P.y)+bitcast<f32>(P.z));
  for(var i=lane;i<P.y;i+=${LANES}u){
    Y[y+i-lane]=p90_gelu((vals[i>>8u]-mean)*inv*W[g.x]+Bias[g.x]);
  }
}`,
  };
}

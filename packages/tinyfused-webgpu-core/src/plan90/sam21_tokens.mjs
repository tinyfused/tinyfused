// SPDX-License-Identifier: MIT
// Fixed SAM 2.1 Hiera Tiny export, one positive click, no box, mask or memory.
const CHANNELS = 256;
const PIXELS = 64 * 64;
const FEATURE_BYTES = [32 * 256 * 256 * 4, 64 * 128 * 128 * 4, CHANNELS * PIXELS * 4];

// Each workgroup transposes two 16x16 tiles, one for each Fourier half.
// Independent NCHW reads and row-major writes are contiguous across local x.
// The 17th column pads the transposed shared-memory access.
const imageAndPosition = `
@group(0) @binding(0) var<storage, read> neck: array<f32>;
@group(0) @binding(1) var<storage, read> noMem: array<f32>;
@group(0) @binding(2) var<storage, read> noMask: array<f32>;
@group(0) @binding(3) var<storage, read> basis: array<f32>;
@group(0) @binding(4) var<storage, read_write> imageRows: array<f32>;
@group(0) @binding(5) var<storage, read_write> peRows: array<f32>;
var<workgroup> tile: array<vec2f, 272>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let src = (wg.y * 16u + lid.y) * 4096u + wg.x * 16u + lid.x;
  tile[lid.y * 17u + lid.x] = vec2f(neck[src], neck[src + 128u * 4096u]);
  workgroupBarrier();

  let pixel = wg.x * 16u + lid.y;
  let ch = wg.y * 16u + lid.x;
  let dst = pixel * 256u + ch;
  let v = tile[lid.x * 17u + lid.y];
  imageRows[dst] = (v.x + noMem[ch]) + noMask[ch];
  imageRows[dst + 128u] = (v.y + noMem[ch + 128u]) + noMask[ch + 128u];

  let pos = vec2f(f32(pixel % 64u), f32(pixel / 64u));
  let xy = (pos + vec2f(0.5)) * (2.0 / 64.0) - vec2f(1.0);
  let phase = (xy.x * basis[ch] + xy.y * basis[128u + ch]) * 6.283185307179586;
  peRows[dst] = sin(phase);
  peRows[dst + 128u] = cos(phase);
}
`;

export function sam21Tokens(g, values, features) {
  if (g?.gpu !== true || !Array.isArray(features) || features.length !== 3 ||
      new Set(features).size !== 3 || FEATURE_BYTES.some((size, i) => features[i]?.size !== size))
    throw Error('Invalid SAM 2.1 WebGPU features');

  function param(key, n = CHANNELS) {
    const data = values(key);
    if (!(data instanceof Float32Array) || data.length !== n || !data.every(Number.isFinite))
      throw Error('Invalid SAM 2.1 parameter ' + key);
    return data;
  }
  const memory = param('no_memory_embedding');
  const dense = param('prompt_encoder.no_mask_embed.weight');
  const basis = param('shared_image_embedding.positional_embedding');
  const promptBasis = param('prompt_encoder.shared_embedding.positional_embedding');
  if (!basis.every((value, i) => value === promptBasis[i]))
    throw Error('Inconsistent SAM 2.1 shared positional embeddings');

  // The graph has no runtime prompt input. Pack six learned outputs followed
  // by label 1 and the label -1 padding embedding once at graph creation.
  const data = new Float32Array(8 * CHANNELS);
  data.set(param('mask_decoder.obj_score_token.weight'));
  data.set(param('mask_decoder.iou_token.weight'), CHANNELS);
  data.set(param('mask_decoder.mask_tokens.weight', 4 * CHANNELS), 2 * CHANNELS);
  data.set(param('prompt_encoder.not_a_point_embed.weight'), 7 * CHANNELS);
  const point = param('prompt_encoder.point_embed.weight', 4 * CHANNELS);
  const x = 2 * (480 + 0.5) / 1024 - 1;
  const y = 2 * (270 + 0.5) / 1024 - 1;
  const f = Math.fround;
  const tau = f(2 * Math.PI);
  for (let j = 0; j < 128; j++) {
    // Both coordinate axes reach ±63/64 at the image-grid corners.
    const wx = basis[j], wy = basis[128+j];
    if (!Number.isFinite(f(tau * (63 / 64) * (Math.abs(wx) + Math.abs(wy)))))
      throw Error('Invalid SAM 2.1 position projection');
    const phase = f(tau * f(f(x * wx) + f(y * wy)));
    data[6 * CHANNELS + j] = point[CHANNELS + j] + f(Math.sin(phase));
    data[6 * CHANNELS + 128 + j] = point[CHANNELS + 128 + j] + f(Math.cos(phase));
  }

  const upload = array => g.alloc(array.length, array);
  const tokens = upload(data);
  const image = g.alloc(PIXELS * CHANNELS);
  const pe = g.alloc(PIXELS * CHANNELS);
  g.shader(imageAndPosition, [features[2], upload(memory), upload(dense), upload(basis), image, pe], [256, 8, 1]);
  return {tokens, image, pe};
}

// SPDX-License-Identifier: MIT
// Vocos at 24 kHz. Keep each frame local to one workgroup, then normalize
// the centered overlap-add in a second dispatch without inter-frame atomics.
export const inverse = {
  key:'p90_vocos_ifft1024_f32', name:'p90_vocos_ifft1024_f32', entryPoint:'main',
  code:`
@group(0) @binding(0) var<uniform> count: u32;
@group(0) @binding(1) var<storage, read> spec: array<f32>;
@group(0) @binding(2) var<storage, read_write> frames: array<f32>;
var<workgroup> data: array<vec2<f32>,1024>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let frame = wg.y * groups.x + wg.x;
  if (frame >= count) { return; }
  let offset = frame * 1026u;
  // Bit-reversed, Hermitian input. DC and Nyquist have no imaginary part.
  for (var k = lane; k <= 512u; k += 128u) {
    let mag = min(exp(spec[offset + k]), 100.0);
    let phase = spec[offset + 513u + k];
    let re = mag * cos(phase);
    let im = select(mag * sin(phase), 0.0, k == 0u || k == 512u);
    data[reverseBits(k) >> 22u] = vec2<f32>(re, im);
    if (k > 0u && k < 512u) {
      data[reverseBits(1024u - k) >> 22u] = vec2<f32>(re, -im);
    }
  }
  workgroupBarrier();

  // Every butterfly owns a disjoint pair until the next stage.
  for (var span = 1u; span < 1024u; span *= 2u) {
    for (var pair = lane; pair < 512u; pair += 128u) {
      let j = pair & (span - 1u);
      let i = pair * 2u - j;
      let theta = 3.141592653589793 * f32(j) / f32(span);
      let w = vec2<f32>(cos(theta), sin(theta));
      let a = data[i];
      let b = data[i + span];
      let wb = w * b.x + vec2<f32>(-w.y, w.x) * b.y;
      data[i] = a + wb;
      data[i + span] = a - wb;
    }
    workgroupBarrier();
  }
  for (var n = lane; n < 1024u; n += 128u) {
    frames[frame * 1024u + n] = data[n].x * (1.0 / 1024.0);
  }
}`,
};

export const overlap = {
  key:'p90_vocos_overlap_f32', name:'p90_vocos_overlap_f32', entryPoint:'main',
  code:`
@group(0) @binding(0) var<uniform> count: u32;
@group(0) @binding(1) var<storage, read> frames: array<f32>;
@group(0) @binding(2) var<storage, read> win: array<f32>;
@group(0) @binding(3) var<storage, read_write> audio: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let idx = gid.y * groups.x * 128u + gid.x;
  if (idx >= count) { return; }
  let b = idx / 32512u;
  let pos = idx % 32512u + 512u;
  let end = pos / 256u + 1u;
  var acc = 0.0;
  var energy = 0.0;
  for (var t = max(4u, end) - 4u; t < min(128u, end); t++) {
    let n = pos - t * 256u;
    let w = win[n];
    acc += frames[(b * 128u + t) * 1024u + n] * w;
    energy += w * w;
  }
  audio[idx] = acc / max(energy, 1e-8);
}`,
};

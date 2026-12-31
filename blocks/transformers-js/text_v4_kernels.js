// SPDX-License-Identifier: MIT
// text_v4_kernels.js — the one WGSL kernel the text_v4 encoders add to webgpu_core (tinyfused, MIT):
//   ropeSplitKernel  packed qkv [B·S, 3E] → q / k / v [B, H, S, D] with rotate_half applied to the first rotDim dims
//                    of q and k from host tables cos / sin [S, rotDim / 2] (f32, computed as the export computes them:
//                    f32(pos · inv_freq) then cos / sin — the core's fusedQkvRope derives its angles from θ on the GPU,
//                    which differs from the export's stored inv_freq in the last bits).
import { ceilDiv, foldGrid, header, kernel, scalar, uniformBlock } from './webgpu_core/common.mjs';

const F = [['B', 'u32'], ['S', 'u32'], ['H', 'u32'], ['D', 'u32'], ['rotDim', 'u32'], ['pad0', 'u32'], ['pad1', 'u32'], ['pad2', 'u32']];
export function ropeSplitKernel({ precision = 'f32' } = {}) {
  const T = scalar(precision);
  const code = `${header({ precision })}${uniformBlock(F)}
@group(0) @binding(1) var<storage, read> qkv: array<${T}>;
@group(0) @binding(2) var<storage, read_write> q: array<${T}>;
@group(0) @binding(3) var<storage, read_write> k: array<${T}>;
@group(0) @binding(4) var<storage, read_write> v: array<${T}>;
@group(0) @binding(5) var<storage, read> cosT: array<f32>;
@group(0) @binding(6) var<storage, read> sinT: array<f32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.y * nwg.x * 64u + gid.x;
  let E = P.H * P.D;
  if (idx >= P.B * P.S * E) { return; }
  let d = idx % P.D;
  let s = (idx / P.D) % P.S;
  let h = (idx / (P.D * P.S)) % P.H;
  let b = idx / (P.D * P.S * P.H);
  let src = (b * P.S + s) * 3u * E + h * P.D;
  v[idx] = qkv[src + 2u * E + d];
  let hr = P.rotDim / 2u;
  if (d >= P.rotDim) { q[idx] = qkv[src + d]; k[idx] = qkv[src + E + d]; return; }
  let j = d % hr;
  let c = cosT[s * hr + j];
  let sn = sinT[s * hr + j];
  // rotate_half: [x1, x2] → [x1·c − x2·s, x2·c + x1·s]
  let other = select(d - hr, d + hr, d < hr);
  let sg = select(1.0, -1.0, d < hr);
  q[idx] = ${T}(f32(qkv[src + d]) * c + sg * f32(qkv[src + other]) * sn);
  k[idx] = ${T}(f32(qkv[src + E + d]) * c + sg * f32(qkv[src + E + other]) * sn);
}
`;
  return kernel({ name: `text_rope_split_${T}`, code, workgroupSize: [64, 1, 1], fields: F,
    bindings: [{ name: 'qkv', kind: 'read' }, { name: 'q', kind: 'storage' }, { name: 'k', kind: 'storage' }, { name: 'v', kind: 'storage' }, { name: 'cos', kind: 'read' }, { name: 'sin', kind: 'read' }],
    variant: { precision: T }, dispatch: ({ B, S, H, D }) => foldGrid(ceilDiv(B * S * H * D, 64)) });
}
export const ropeSplitParams = ({ B, S, H, D, rotDim }) => ({ B, S, H, D, rotDim, pad0: 0, pad1: 0, pad2: 0 });

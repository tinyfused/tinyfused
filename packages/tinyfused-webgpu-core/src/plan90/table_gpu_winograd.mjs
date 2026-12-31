// SPDX-License-Identifier: MIT
import { WINOGRAD_AT, WINOGRAD_BT, WINOGRAD_G, WINOGRAD_G_SCALE } from '../wgsl/vision_conv.mjs';
import { tiledMatmulWGSL } from '../wgsl/matmul_core.mjs';

// Balanced F(4,3) as in vision_conv. F(2,3) keeps a 512x512 transformed
// filter in 16 MiB. A 36-plane version would exceed the graph's 32 MiB cap.
const four = {
  bt:WINOGRAD_BT, at:WINOGRAD_AT,
  g:WINOGRAD_G.map((row,i)=>row.map(v=>v*WINOGRAD_G_SCALE[i])),
};
const two = {
  bt:[[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]],
  g:[[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]],
  at:[[1,1,1,0],[0,1,-1,-1]],
};

// Per-session transform of OIHW. Round G g Gᵀ once on storage and give
// each GEMM plane a contiguous [input,output] matrix for vec4 loads.
function weights(filter,c,G) {
  const size = G.length, stride = c*c;
  const u = new Float32Array(size*size*stride);
  for (let k=0;k<c;k++) for (let n=0;n<c;n++) {
    const src = 9*(n*c+k), dst = k*c+n;
    for (let y=0;y<size;y++) {
      const row = G[y];
      const a = row[0]*filter[src]   + row[1]*filter[src+3] + row[2]*filter[src+6];
      const b = row[0]*filter[src+1] + row[1]*filter[src+4] + row[2]*filter[src+7];
      const d = row[0]*filter[src+2] + row[1]*filter[src+5] + row[2]*filter[src+8];
      for (let x=0;x<size;x++) {
        const col = G[x], j = (y*size+x)*stride+dst;
        u[j] = a*col[0] + b*col[1] + d*col[2];
        if (!Number.isFinite(u[j])) throw Error('Nonfinite Table Winograd weight');
      }
    }
  }
  return u;
}

// Generate F d Fᵀ without dynamic private arrays. A lane owns one channel
// and one tile. Rows are contiguous in channels even at the image edges.
function transform(F,read,write) {
  const size = F[0].length, out = F.length;
  const lines = [];
  function dot(row,term) {
    return row.flatMap((v,i)=>v === 0 ? [] :
      [`(${Number.isInteger(v) ? v.toFixed(1) : v} * ${term(i)})`]).join(' + ');
  }
  for (let x=0;x<size;x++) {
    for (let y=0;y<size;y++) lines.push(`let d${y}_${x} = ${read(y,x)};`);
    for (let y=0;y<out;y++) lines.push(`let h${y}_${x} = ${dot(F[y],i=>`d${i}_${x}`)};`);
  }
  for (let y=0;y<out;y++) for (let x=0;x<out;x++) {
    const name = `z${y}_${x}`;
    lines.push(`let ${name} = ${dot(F[x],i=>`h${y}_${i}`)};`,write(y,x,name));
  }
  return lines.join('\n');
}

// One batched GEMM. Keep the transform plane in the high bits of col so
// st4 can address it without globals. Guard M tails and speculative K loads.
function multiply(g,V,U,M,tiles,c,planes) {
  const tile = tiles <= 130 ? {BM:32,BN:64,BK:16,TM:4,TN:4} : 'large';
  const core = tiledMatmulWGSL({
    T:'f32', tile, K:c+'u',
    rowA:(r,k)=>`loadV(wg.z, ${r}, ${k})`,
    b:{layout:'kn',vec:(k,n)=>`loadU(${k}, ${n})`},
  });
  const code = `
@group(0) @binding(0) var<storage,read> V: array<vec4f>;
@group(0) @binding(1) var<storage,read> U: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> M: array<vec4f>;
${core.shared}
fn loadV(plane:u32, row:u32, k:u32) -> vec4f {
  if (row >= ${tiles}u || k >= ${c}u) { return vec4f(); }
  return V[((plane * ${tiles}u + row) * ${c}u + k) / 4u];
}
fn loadU(k:u32, col:u32) -> vec4f {
  if (k >= ${c}u) { return vec4f(); }
  return U[((col / ${c}u * ${c}u + k) * ${c}u + col % ${c}u) / 4u];
}
fn st4(row:u32, col:u32, v:vec4f) {
  if (row >= ${tiles}u) { return; }
  M[((col / ${c}u * ${tiles}u + row) * ${c}u + col % ${c}u) / 4u] = v;
}
@compute @workgroup_size(${core.workgroupSize.join(',')})
fn main(@builtin(workgroup_id) wg:vec3u, @builtin(local_invocation_id) loc:vec3u,
        @builtin(local_invocation_index) lid:u32) {
  let row0 = wg.y * ${core.BM}u;
  let col0 = wg.z * ${c}u + wg.x * ${core.BN}u;
${core.body}}`;
  g.shader(code,[V,U,M],[c/core.BN,Math.ceil(tiles/core.BM),planes]);
}

// The first 400x309x64 RGB output becomes V after pooling. M is sized
// for the largest [36,50*39,64] set of products across all 13 convolutions.
export const TABLE_PRODUCTS = 36*50*39*64;

export function tableWinograd(g,V,M,src,dest,filter,affine,residual,h,w,c) {
  const {bt,at,g:G} = c === 512 ? two : four;
  const step = at.length, cols = Math.ceil(w/step), tiles = cols*Math.ceil(h/step);
  const count = tiles*c, planes = bt.length**2, bytes = count*planes*4;
  if (V.size < bytes || M.size < bytes || V === M) throw Error('Invalid Table Winograd scratch');
  const u = weights(filter,c,G);
  const coords = `
  let ch = i % ${c}u;
  let t = i / ${c}u;
  let x0 = (t % ${cols}u) * ${step}u;
  let y0 = (t / ${cols}u) * ${step}u;
`;
  const load = `
fn tableRead(y:u32,x:u32,ch:u32) -> f32 {
  if (y >= ${h}u || x >= ${w}u) { return 0.0; }
  return a[(y * ${w}u + x) * ${c}u + ch];
}`;
  const plane = (y,x)=>`${(y*bt.length+x)*count}u + i`;
  const input = transform(bt,
    (y,x)=>`tableRead(y0 + ${y}u - 1u, x0 + ${x}u - 1u, ch)`,
    (y,x,v)=>`b[${plane(y,x)}] = ${v};`);
  g.point([src,V],count,coords+input,undefined,load);
  multiply(g,V,g.alloc(u.length,u),M,tiles,c,planes);

  const args = [M,g.alloc(affine.length,affine)];
  if (residual) args.push(residual);
  const store = `
fn tableWrite(y:u32,x:u32,ch:u32,v:f32) {
  if (y >= ${h}u || x >= ${w}u) { return; }
  let idx = (y * ${w}u + x) * ${c}u + ch;
  let z = v * b[ch] + b[${c}u + ch];
  ${residual ? 'd[idx] = max(z + c[idx], 0.0);' : 'c[idx] = max(z, 0.0);'}
}`;
  const output = transform(at,
    (y,x)=>`a[${plane(y,x)}]`,
    (y,x,v)=>`tableWrite(y0 + ${y}u, x0 + ${x}u, ch, ${v});`);
  g.point([...args,dest],count,coords+output,undefined,store);
}

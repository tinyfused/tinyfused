// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { encoder } from './gpu_encoder.js';
import { point } from './gpu_matrix.js';
import { builder } from './sr_gpu.js';
import { layout, lower } from './sdxl.js';

const post = point(['x', 'w', 'b'], 1024, `
  let j=i%4u;
  var t=b[j];
  for(var z=0u;z<4u;z++){t+=x[i/4u+z*256u]*w[j*4u+z];}
  y[i]=t;`);

// Each group spans every pixel and a contiguous range of channels.
// Reduce across 256 lanes without requiring subgroup features or size 32.
export function groupNorm({ channels, count }, act) {
  const width = channels / (32 * 4), vectors = count / (32 * 4);
  return `
    @group(0) @binding(0) var<storage, read> x:array<vec4f>;
    @group(0) @binding(1) var<storage, read> w:array<vec4f>;
    @group(0) @binding(2) var<storage, read> b:array<vec4f>;
    @group(0) @binding(3) var<storage, read_write> y:array<vec4f>;
    var<workgroup> stats:array<vec2f,256>;
    @compute @workgroup_size(256)
    fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
      let start=g.x*${width}u;
      var sum=vec4f();
      var squares=vec4f();
      for(var i=lane;i<${vectors}u;i+=256u){
        let j=start+i%${width}u;
        let v=x[i/${width}u*${channels / 4}u+j];
        sum+=v;
        squares+=v*v;
      }
      stats[lane]=vec2f(dot(sum,vec4f(1)),dot(squares,vec4f(1)));
      workgroupBarrier();
      for(var d=128u;d>0u;d>>=1u){
        if(lane<d){stats[lane]+=stats[lane+d];}
        workgroupBarrier();
      }
      let moments=stats[0]/${count / 32}.0;
      let inv=inverseSqrt(max(0.,moments.y-moments.x*moments.x)+1e-6);
      for(var i=lane;i<${vectors}u;i+=256u){
        let j=start+i%${width}u;
        let p=i/${width}u*${channels / 4}u+j;
        let v=(x[p]-moments.x)*inv*w[j]+b[j];
        y[p]=${act ? 'v/(1.+exp(-v))' : 'v'};
      }
    }`;
}

export function compile(bytes, device) {
  return graph(device, (context) => {
    const ops = builder(context);
    ops.post = (dst, src, params) => context.dispatch(post, [src, ...params, dst], 16, 1);
    ops.norm = (dst, src, params, act) =>
      context.dispatch(groupNorm(dst, act), [src.handle, ...params, dst.handle], 32, 1);
    return lower(bytes, ops, encoder(context, layout));
  });
}

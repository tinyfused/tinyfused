// SPDX-License-Identifier: MIT
// W91 16x32x16 FP32, 4x4 outputs per invocation. Fixed 32 rows and
// 512 columns, K in {512,2048}. No partial tiles or padded columns.
export function p90BoltDecodeSpecs() {
  return { boltDecode: shader(false), boltDecodeRes: shader(true) };
}

function shader(residual) {
  const name = residual ? 'p90_w91_dec_res_f32' : 'p90_w91_dec_f32';
  return { name, key: name, entryPoint: 'main', code: `
struct Params { m:u32, k:u32, n:u32, pad:u32 }
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage, read> X:array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W:array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y:array<vec4<f32>>;
${residual?'@group(0) @binding(4) var<storage, read> R:array<vec4<f32>>;':''}
var<workgroup> tileX:array<vec4<f32>,64>;
var<workgroup> tileW:array<vec4<f32>,128>;

fn store_y(i:u32, v:vec4<f32>) {
  Y[i] = v${residual?' + R[i]':''};
}

@compute @workgroup_size(8,4,1)
fn main(@builtin(workgroup_id) wg:vec3<u32>,
        @builtin(local_invocation_id) loc:vec3<u32>,
        @builtin(local_invocation_index) lane:u32) {
  let stride=P.k/4u;
  let q=lane%4u;
  let t=lane/4u;
  var acc0=vec4<f32>(0.0);
  var acc1=vec4<f32>(0.0);
  var acc2=vec4<f32>(0.0);
  var acc3=vec4<f32>(0.0);
  for(var kb=0u; kb<stride; kb+=4u){
    if(lane<16u){
      let src=(wg.y*16u+t*4u)*stride+kb+q;
      let a=X[src];
      let b=X[src+stride];
      let c=X[src+2u*stride];
      let d=X[src+3u*stride];
      let dst=q*16u+t;
      tileX[dst]     =vec4<f32>(a.x,b.x,c.x,d.x);
      tileX[dst+4u]  =vec4<f32>(a.y,b.y,c.y,d.y);
      tileX[dst+8u]  =vec4<f32>(a.z,b.z,c.z,d.z);
      tileX[dst+12u] =vec4<f32>(a.w,b.w,c.w,d.w);
    }
    {
      let src=(wg.x*32u+t*4u)*stride+kb+q;
      let a=W[src];
      let b=W[src+stride];
      let c=W[src+2u*stride];
      let d=W[src+3u*stride];
      let dst=q*32u+t;
      tileW[dst]     =vec4<f32>(a.x,b.x,c.x,d.x);
      tileW[dst+8u]  =vec4<f32>(a.y,b.y,c.y,d.y);
      tileW[dst+16u] =vec4<f32>(a.z,b.z,c.z,d.z);
      tileW[dst+24u] =vec4<f32>(a.w,b.w,c.w,d.w);
    }
    workgroupBarrier();
    for(var k=0u;k<16u;k++){
      let x=tileX[k*4u+loc.y];
      let w=tileW[k*8u+loc.x];
      acc0=fma(vec4<f32>(x.x),w,acc0);
      acc1=fma(vec4<f32>(x.y),w,acc1);
      acc2=fma(vec4<f32>(x.z),w,acc2);
      acc3=fma(vec4<f32>(x.w),w,acc3);
    }
    workgroupBarrier();
  }
  let dst=(wg.y*16u+loc.y*4u)*128u+wg.x*8u+loc.x;
  store_y(dst,acc0);
  store_y(dst+128u,acc1);
  store_y(dst+256u,acc2);
  store_y(dst+384u,acc3);
}` };
}

// SPDX-License-Identifier: MIT
const buffers = (names) =>
  names
    .split(' ')
    .map(
      (name, i, a) =>
        `@group(0) @binding(${i}) var<storage,${i === a.length - 1 ? 'read_write' : 'read'}> ${name}:array<f32>;`,
    )
    .join('\n');

// Match the 128-term blocks of the single-thread native projection.
export function linear(k, n, activation = false) {
  return `
 @group(0) @binding(0) var<storage,read> x:array<f32>;
 @group(0) @binding(1) var<storage,read> w:array<vec4f>;
 @group(0) @binding(2) var<storage,read> b:array<vec4f>;
 @group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
 @group(0) @binding(4) var<storage,read> length:array<f32>;
 @compute @workgroup_size(32,2)
 fn main(@builtin(global_invocation_id) id:vec3u){
   let row=id.y;
   let col=id.x;
   if(row>=u32(length[0]) || col>=${n / 4}u){return;}
   var total=vec4f();
   for(var start=0u;start<${k}u;start+=128u){
     var block=vec4f();
     for(var j=start;j<start+128u;j++){
       block=fma(vec4f(x[row*${k}u+j]),w[j*${n / 4}u+col],block);
     }
     total+=block;
   }
   let z=total+b[col];
   y[row*${n / 4}u+col]=${activation ? '(0.5*z)*(1.0+tanh(0.79788456*(z*(1.0+0.044715*z*z))))' : 'z'};
 }`;
}

export const norm = `${buffers('x residual w b length y')}
 @compute @workgroup_size(32)
 fn main(@builtin(global_invocation_id) id:vec3u){
   if(id.x>=u32(length[0])){return;}
   let base=id.x*384u;
   var mean=0.0;
   var squares=0.0;
   for(var j=0u;j<384u;j++){
     let a=x[base+j]+residual[base+j];
     let delta=a-mean;
     mean+=delta/f32(j+1u);
     squares=fma(delta,a-mean,squares);
   }
   let sd=sqrt(squares/384.0+1e-12);
   for(var j=0u;j<384u;j++){
     let a=x[base+j]+residual[base+j];
     y[base+j]=fma((a-mean)/sd,w[j],b[j]);
   }
 }`;

// Adapted from the MLAS polynomial in kitten_attention.js (see LICENSE).
// The exponent reconstruction can flush subnormals to zero on the GPU.
export const attention = `${buffers('q k v length y')}
fn exponential(x:f32)->f32{
 if (x < -88.0) {return 0.;}
 let m=fma(x,1.4426950408889634,12582912.)-12582912.;
 let t=fma(-m,1.42860677e-6,fma(-m,0.693145751953125,x));
 var p=0x169400p-30;
 p=fma(p,t,0x1125edcp-31);
 p=fma(p,t,0x1555b5ap-29);
 p=fma(p,t,0x1555450p-27);
 p=fma(p,t,0x1fffff6p-26);
 return fma(fma(p,t,1.),t,1.)*bitcast<f32>(u32(i32(m)+127)<<23u);
}
var<workgroup> scores:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let n=u32(length[0]);
 let row=g.x;
 let head=g.y*64u;
 let base=row*384u+head;
 if(lane<n && row<n){
  var z=0.;
  for(var t=0u;t<64u;t++){
    z=fma(q[base+t]*0.3535533905932738,k[lane*384u+head+t]*0.3535533905932738,z);
  }
  scores[lane]=z;
 }
 workgroupBarrier();
 if(lane==0u && row<n){
   var peak=scores[0];
   for(var j=1u;j<n;j++){peak=max(peak,scores[j]);}
   var parts=vec4f();
   for(var j=0u;j<n;j++){
      scores[j]=exponential(scores[j]-peak);
      if(j<(n&~3u)){parts[j%4u]+=scores[j];}
   }
   var sum=(parts.x+parts.y)+(parts.z+parts.w);
   for(var j=n&~3u;j<n;j++){sum+=scores[j];}
   let inv=1./sum;
   for(var j=0u;j<n;j++){scores[j]*=inv;}
 }
 workgroupBarrier();
 if(row<n){
   var z=0.;
   for(var j=0u;j<n;j++){z=fma(scores[j],v[j*384u+head+lane],z);}
   y[base+lane]=z;
 }
}`;

// SPDX-License-Identifier: MIT
// Activations are [time, channel]. Ordinary ONNX weights are [out, in, tap].
// Transposed weights are [in, out, tap]. For stride s, phase p sees just
// tap p of the current frame and tap p+s of the preceding frame. Generating
// exactly s phases per frame implements the decoder's right-only crop.
export function packTaps({w,ci,co,k},stride=1) {
  const packed=new Float32Array(w.length);
  for(let tap=0;tap<k;tap++){
    const slot=stride===1?tap:2*(tap%stride)+Math.floor(tap/stride);
    for(let i=0;i<ci;i++) for(let j=0;j<co;j++){
      const channel=stride===1?j*ci+i:i*co+j;
      packed[(slot*ci+i)*co+j]=w[channel*k+tap];
    }
  }
  return packed;
}

const elu=`
fn elu(x:vec4f) -> vec4f {
  let zero=vec4f(0.0);
  return select(exp(min(x,zero))-vec4f(1.0),x,x>=zero);
}`;

export const rvq=`
@group(0) @binding(0) var<storage, read> codes:array<u32>;
@group(0) @binding(1) var<storage, read> books:array<vec4f>;
@group(0) @binding(2) var<storage, read_write> latent:array<vec4f>;
@group(0) @binding(3) var<uniform> frames:u32;
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) c:u32,@builtin(workgroup_id) g:vec3u){
  var value=vec4f(0.0);
  for(var i=0u;i<8u;i++){
    let id=codes[i*frames+g.y];
    value+=books[(i*1024u+id)*32u+c];
  }
  latent[g.y*32u+c]=value;
}`;

// A tile covers 16 frames by 32 channels (16 on the narrowest bottleneck).
// All channels are divisible by 16. Causal convolutions reflect left using
// the HF zero extension for frames shorter than the reflection width.
export function projection({ci,co,k},scale,stride,kind) {
  const lanes=Math.min(co,32)/4;
  const up=stride>1, bottleneck=kind==='bottleneck', residual=kind==='residual';
  const position=up?'row-tap':`u32(abs(i32(row+tap)-${k-1}))`;
  return `${elu}
@group(0) @binding(0) var<storage, read> src:array<vec4f>;
@group(0) @binding(1) var<storage, read> weights:array<vec4f>;
@group(0) @binding(2) var<storage, read> bias:array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst:array<vec4f>;
@group(0) @binding(4) var<uniform> frames:u32;
${residual?'@group(0) @binding(5) var<storage, read> branch:array<vec4f>;':''}
var<workgroup> xs:array<vec4f,64>;
var<workgroup> ws:array<vec4f,${lanes*16}>;
@compute @workgroup_size(${lanes},16)
fn main(@builtin(global_invocation_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){
  let n=frames*${scale}u;
  let row=g.y;
  var sum=vec4f(0.0);
  for(var tap=0u;tap<${up?2:k}u;tap++){
    let pos=${position};
    let slot=${up?'g.z*2u+tap':'tap'};
    for(var base=0u;base<${ci}u;base+=16u){
      if(l.x<4u){
        var v=vec4f(0.0);
        if(pos<n){ v=src[pos*${ci/4}u+base/4u+l.x]; }
        xs[l.y*4u+l.x]=${bottleneck?'elu(v)':'v'};
      }
      ws[l.y*${lanes}u+l.x]=weights[(slot*${ci}u+base+l.y)*${co/4}u+g.x];
      workgroupBarrier();
      for(var j=0u;j<4u;j++){
        let a=xs[l.y*4u+j];
        let p=j*${4*lanes}u+l.x;
        sum+=a.x*ws[p];
        sum+=a.y*ws[p+${lanes}u];
        sum+=a.z*ws[p+${2*lanes}u];
        sum+=a.w*ws[p+${3*lanes}u];
      }
      workgroupBarrier();
    }
  }
  if(row<n){
    let outIndex=(row*${stride}u+g.z)*${co/4}u+g.x;
    let value=sum+bias[g.x];
    dst[outIndex]=${residual?'elu(value+branch[outIndex])':bottleneck?'elu(value)':'value'};
  }
}`;
}

// W*x + Wb for all timesteps is computed by one tiled projection. Each
// subsequent dispatch advances the entire recurrent state by one timestep.
// The projection binding ends at the current timestep, so all steps can be
// encoded in one pass without updating a uniform between dispatches.
export const lstm=`
@group(0) @binding(0) var<storage, read> projected:array<f32>;
@group(0) @binding(1) var<storage, read> recurrent:array<vec4f>;
@group(0) @binding(2) var<storage, read> bias:array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden:array<f32>;
@group(0) @binding(4) var<storage, read_write> cell:array<f32>;
var<workgroup> sums:array<vec4f,128>;
@compute @workgroup_size(16,8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u,
        @builtin(local_invocation_index) tid:u32){
  let t=arrayLength(&projected)/2048u-1u;
  let i=g.x*8u+l.y;
  var acc=vec4f(0.0);
  if(t>0u){
    for(var j=l.x;j<128u;j+=16u){
      let p=(t-1u)*512u+j*4u;
      let h=vec4f(hidden[p],hidden[p+1u],hidden[p+2u],hidden[p+3u]);
      let r=i*128u+j;
      acc+=vec4f(dot(h,recurrent[r]),dot(h,recurrent[r+65536u]),
                 dot(h,recurrent[r+131072u]),dot(h,recurrent[r+196608u]));
    }
  }
  sums[tid]=acc;
  workgroupBarrier();
  for(var stepSize=8u;stepSize>0u;stepSize=stepSize/2u){
    if(l.x<stepSize){ sums[tid]+=sums[tid+stepSize]; }
    workgroupBarrier();
  }
  if(l.x==0u){
    let p=t*2048u+i;
    let wx=vec4f(projected[p],projected[p+512u],projected[p+1024u],projected[p+1536u]);
    let rb=vec4f(bias[i],bias[i+512u],bias[i+1024u],bias[i+1536u]);
    let gates=wx+(sums[tid]+rb);
    // ONNX orders the gates input, output, forget, cell.
    let e=exp(-abs(gates.xyz));
    let iof=select(e,vec3f(1.0),gates.xyz>=vec3f(0.0))/(vec3f(1.0)+e);
    // FP32 tanh already rounds to +/-1 at +/-10. Avoid nonfinite device
    // results for larger arguments without clipping the stored cell.
    var c=iof.x*tanh(clamp(gates.w,-10.0,10.0));
    if(t>0u){ c+=iof.z*cell[i]; }
    cell[i]=c;
    hidden[t*512u+i]=iof.y*tanh(clamp(c,-10.0,10.0));
  }
}`;

export const skip=`${elu}
@group(0) @binding(0) var<storage, read> initial:array<vec4f>;
@group(0) @binding(1) var<storage, read> hidden:array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst:array<vec4f>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g:vec3u){
  let i=g.y*128u+g.x;
  dst[i]=elu(initial[i]+hidden[i]);
}`;

// The final mono channel has no post-activation. No padding or output
// quantization is applied to the returned waveform.
export const mono=`
@group(0) @binding(0) var<storage, read> src:array<vec4f>;
@group(0) @binding(1) var<storage, read> weights:array<vec4f>;
@group(0) @binding(2) var<storage, read> bias:array<f32>;
@group(0) @binding(3) var<storage, read_write> audio:array<f32>;
@group(0) @binding(4) var<uniform> frames:u32;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g:vec3u){
  let row=g.y*64u+g.x;
  if(row>=frames*320u){ return; }
  var sum=0.0;
  for(var tap=0u;tap<7u;tap++){
    let pos=u32(abs(i32(row+tap)-6));
    for(var j=0u;j<8u;j++){ sum+=dot(src[pos*8u+j],weights[tap*8u+j]); }
  }
  audio[row]=sum+bias[0];
}`;

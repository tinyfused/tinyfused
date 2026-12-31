// SPDX-License-Identifier: MIT
// F(4,3) on the four stride-one ResNet18 maps. The balanced transform is
// the same as sd_winograd, but the maps are rectangular, include partial
// tiles, and use the standard FP32 packed GEMM (no relaxed SIMD).
import {
  ADD, GEU, I32, V128, VADD, VMUL, VSUB, f32, get, i32, inc, loop, section,
  set, splat, str, uleb, vec,
} from '../wasm/encoder.mjs';

const BT = [
  [1,0,-1.25,0,0.25,0], [0,-1,-1,0.25,0.25,0], [0,1,-1,-0.25,0.25,0],
  [0,-1,-0.5,1,0.5,0], [0,1,-0.5,-1,0.5,0], [0,1,0,-1.25,0,0.25],
];
const G = [
  [1,0,0], [-2/3,-2/3,-2/3], [-2/3,2/3,-2/3],
  [1/12,1/6,1/3], [1/12,-1/6,1/3], [0,0,4],
];
const AT = [
  [1,1,1,1,1,0], [0,1,-1,2,-2,0], [0,1,1,4,4,0], [0,1,-1,8,-8,1],
];

// Compile F x Fᵀ over a row of tiles, or over a block of OHWI filters.
// Dimensions and strides here are in floats. SIMD lanes span channels.
function transform(name,F,c,count,read,write,srcStep,dstStep) {
  const src=0, dst=1, end=2, limit=3, tmp=4;
  const n=F[0].length, m=F.length, mid=tmp+n;
  function dot(row,index) {
    const bytes=[];
    for (let i=0;i<n;i++) {
      const coeff=F[row][i];
      if (!coeff) continue;
      const more=bytes.length!==0;
      const factor=more ? Math.abs(coeff) : coeff;
      bytes.push(...get(index(i)));
      if (factor!==1) bytes.push(...f32(factor),...splat,...VMUL);
      if (more) bytes.push(...(coeff>0 ? VADD : VSUB));
    }
    return bytes;
  }
  const ops=[];
  for (let x=0;x<n;x++) {
    for (let y=0;y<n;y++)
      ops.push(...get(src),0xfd,0,4,...uleb(read(y,x)*4),...set(tmp+y));
    for (let y=0;y<m;y++)
      ops.push(...dot(y,k=>tmp+k),...set(mid+y*n+x));
  }
  for (let y=0;y<m;y++) for (let x=0;x<m;x++)
    ops.push(...get(dst),...dot(x,k=>mid+y*n+k),0xfd,0x0b,4,...uleb(write(y,x)*4));
  const body=[
    ...vec([[2,I32],[n+m*n,V128]]),
    ...get(src),...i32(count*srcStep*4),ADD,...set(limit),
    ...loop([...get(src),...get(limit),GEU],[
      ...get(src),...i32(c*4),ADD,...set(end),
      ...loop([...get(src),...get(end),GEU],[...ops,...inc(src,16),...inc(dst,16)]),
      ...inc(src,(srcStep-c)*4),...inc(dst,(dstStep-c)*4),
    ]),0x0b,
  ];
  return {name,body:[...uleb(body.length),...body]};
}

// Import the existing memory so the 36 products consume transformed data
// directly. Other layers can grow it. Never retain a typed view across calls.
function compile(memory,c,p,w,tiles) {
  const kernels=[
    transform('weights',G,c,p,(y,x)=>(y*3+x)*c,(y,x)=>(y*6+x)*p*c,9*c,c),
    transform('input',BT,c,w/4,(y,x)=>(y*(w+2)+x)*c,(y,x)=>(y*6+x)*tiles*c,4*c,c),
    transform('output',AT,p,w/4,(y,x)=>(y*6+x)*tiles*p,(y,x)=>(y*w+x)*c,p,4*c),
  ];
  const bytes=new Uint8Array([
    0,0x61,0x73,0x6d,1,0,0,0,
    ...section(1,vec([[0x60,2,I32,I32,0]])),
    ...section(2,vec([[...str('env'),...str('memory'),2,0,1]])),
    ...section(3,vec(kernels.map(()=>[0]))),
    ...section(7,vec(kernels.map(({name},i)=>[...str(name),0,i]))),
    ...section(10,vec(kernels.map(k=>k.body))),
  ]);
  return new WebAssembly.Instance(new WebAssembly.Module(bytes),{env:{memory}}).exports;
}

// The packed projections below call exports directly, outside ops.linear.
// Account for completed private exports separately, including partial failures.
const states=new WeakMap();
export function tableStemWork(ops) {
  return ops.totalDispatches+(states.get(ops)?.done ?? 0);
}

// Limit each strip to 13 tile rows and each product to 128 outputs.
// In order: transformed filters, input, product, packed GEMM scratch,
// temporary (padded input reused for OHWI), then padded output.
function prepare(mem,c,w,rows) {
  const p=Math.min(128,c), tiles=rows*w/4;
  const v=36*p*c, m=v+36*tiles*c, scratch=m+36*tiles*p;
  const temp=scratch+16*c, out=temp+Math.max((rows*4+2)*(w+2)*c,9*p*c);
  const bytes=(out+rows*4*w*c)*4;
  if (bytes>16*1024**2) throw RangeError('Table Transformer Winograd scratch');
  const wasm=compile(mem,c,p,w,tiles);
  return {mem,p,w,rows,tiles,v,m,scratch,temp,out,bytes,wasm};
}

export function tableWinograd(ops,weight,{data,h,w},c) {
  const mem=ops.mem, e=ops.e;
  if (!(mem instanceof WebAssembly.Memory) || e?.memory!==mem || ops.isSimd!==true ||
      ops.path!=='simd128' || typeof e.gemm_packed_f32!=='function' || e.gemm_packed_f32===e.gemm_f32)
    throw Error('Table Transformer Winograd requires packed SIMD');
  // The first pooled map is 200x155. Each stage halves the previous
  // extent (round up) and doubles channels, ending at 25x20x512.
  const scale=c/64;
  if (![64,128,256,512].includes(c) || !Number.isInteger(h) || !Number.isInteger(w) ||
      h<=0 || w<=0 || h>200/scale || w>Math.ceil(155/scale) ||
      !(data instanceof Float32Array) || data.length!==h*w*c || data.buffer===mem.buffer ||
      !(weight instanceof Float32Array) || weight.length!==9*c*c || weight.buffer===mem.buffer)
    throw RangeError('Table Transformer Winograd input or weights');
  if (!states.has(ops)) states.set(ops,{done:0,programs:new Map()});
  const state=states.get(ops);
  if (state.busy) throw Error('Table Transformer Winograd busy');
  const cols=Math.ceil(w/4), width=4*cols, rows=Math.min(13,Math.ceil(h/4));
  let plan=state.programs.get(c);
  if (plan?.mem!==mem || plan.w!==width || plan.rows!==rows) {
    plan=prepare(mem,c,width,rows);
    state.programs.set(c,plan);
  }
  const {p,tiles,v,m,scratch,temp,out,bytes,wasm}=plan;
  state.busy=true;
  try {
    ops._ensureBytes(bytes);
    const buf=new Float32Array(mem.buffer,0,bytes/4);
    const result=new Float32Array(data.length);
    for (let start=0;start<h;start+=rows*4) {
      const height=Math.min(rows*4,h-start), nr=Math.ceil(height/4);
      const pitch=(width+2)*c;
      // The one-pixel halo crosses strip boundaries in both directions.
      buf.fill(0,temp,temp+(nr*4+2)*pitch);
      for (let y=Math.max(0,start-1);y<Math.min(h,start+nr*4+1);y++)
        buf.set(data.subarray(y*w*c,(y+1)*w*c),temp+(y-start+1)*pitch+c);
      for (let r=0;r<nr;r++) {
        wasm.input(4*(temp+r*4*pitch),4*(v+r*cols*c));
        state.done++;
      }
      for (let o=0;o<c;o+=p) {
        // A single output block is reusable across strips of this call.
        if (start===0 || p!==c) {
          buf.set(weight.subarray(o*9*c,(o+p)*9*c),temp);
          wasm.weights(4*temp,0);
          state.done++;
        }
        for (let i=0;i<36;i++) {
          e.gemm_packed_f32(4*i*p*c,4*(v+i*tiles*c),4*(m+i*tiles*p),nr*cols,c,p,4*scratch);
          state.done++;
        }
        for (let r=0;r<nr;r++) {
          wasm.output(4*(m+r*cols*p),4*(out+r*4*width*c+o));
          state.done++;
        }
      }
      for (let y=0;y<height;y++)
        result.set(buf.subarray(out+y*width*c,out+(y*width+w)*c),(start+y)*w*c);
    }
    return result;
  } finally { state.busy=false; }
}

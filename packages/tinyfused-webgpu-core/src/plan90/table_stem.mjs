// SPDX-License-Identifier: MIT
// Table Transformer detection, timm ResNet18. One normalized CHW page per
// call. The private get function identifies immutable FP32 checkpoint bytes.
import { tableWinograd } from './table_simd_winograd.mjs';

const BACKBONE = 'model.backbone.conv_encoder.model.';
const prepared = new WeakMap();
const f = Math.fround;

function tensor(get, key, shape) {
  const x = get(key,shape);
  if (!(x instanceof Float32Array) || x.length !== shape.reduce((a,b)=>a*b))
    throw Error('Invalid Table Transformer tensor ' + key);
  return x;
}

export function prepareConv(get, name, norm, cin, cout, k) {
  const source = tensor(get,BACKBONE+name+'.weight',[cout,cin,k,k]);
  // The CHW stem preserves OIHW order and pads 147 coefficients to a SIMD
  // multiple. Later layers read OHWI patches directly from the NHWC state.
  const depth = k===7 ? 148 : k*k*cin;
  const weight = k===1 ? source : new Float32Array(cout*depth);
  if (k===7) {
    for (let o=0; o<cout; o++) weight.set(source.subarray(o*147,(o+1)*147),o*depth);
  } else if (k===3) {
    for (let o=0; o<cout; o++) for (let i=0; i<cin; i++) for (let p=0; p<9; p++)
      weight[(o*9+p)*cin+i] = source[(o*cin+i)*9+p];
  }
  // FrozenBatchNorm2d. Preserve the FP32 convolution before the affine map.
  const read = key => tensor(get,BACKBONE+norm+'.'+key,[cout]);
  const gamma = read('weight'), beta = read('bias');
  const mean = read('running_mean'), variance = read('running_var');
  const scale = new Float32Array(cout), bias = new Float32Array(cout);
  for (let o=0; o<cout; o++) {
    scale[o] = gamma[o]*f(1/Math.sqrt(f(variance[o]+f(1e-5))));
    bias[o] = beta[o]-f(mean[o]*scale[o]);
  }
  return {weight,scale,bias,cin,cout,k,depth};
}

function prepare(get) {
  if (prepared.has(get)) return prepared.get(get);
  const stem = prepareConv(get,'conv1','bn1',3,64,7);
  const blocks = [];
  let cin = 64;
  for (let stage=1; stage<=4; stage++) {
    const cout = 64*2**(stage-1);
    for (let block=0; block<2; block++) {
      const prefix = 'layer'+stage+'.'+block+'.';
      const first = prepareConv(get,prefix+'conv1',prefix+'bn1',cin,cout,3);
      const second = prepareConv(get,prefix+'conv2',prefix+'bn2',cout,cout,3);
      const skip = cin===cout ? null :
        prepareConv(get,prefix+'downsample.0',prefix+'downsample.1',cin,cout,1);
      blocks.push({first,second,skip});
      cin = cout;
    }
  }
  const weight = tensor(get,'model.input_projection.weight',[256,512,1,1]);
  const bias = tensor(get,'model.input_projection.bias',[256]);
  const plan = {stem,blocks,weight,bias};
  prepared.set(get,plan);
  return plan;
}

function applyNorm(data, {cout,scale,bias}, relu, skip=null) {
  for (let i=0; i<data.length; i+=cout) {
    for (let c=0; c<cout; c++) {
      let x = f(f(data[i+c]*scale[c])+bias[c]);
      if (skip) x += skip[i+c];
      data[i+c] = relu ? Math.max(x,0) : x;
    }
  }
}

function patchStrip(image, h, w, start, rows, width, col) {
  let row = 0;
  for (let y=start; y<start+rows; y++) for (let x=0; x<width; x++) {
    let dst = row++ * 148;
    for (let c=0; c<3; c++) for (let dy=-3; dy<=3; dy++) {
      const iy = y*2+dy, base = (c*h+iy)*w;
      for (let dx=-3; dx<=3; dx++) {
        const ix = x*2+dx;
        col[dst++] = iy>=0 && iy<h && ix>=0 && ix<w ? image[base+ix] : 0;
      }
    }
  }
}

// Scatter each activated row to the one or two overlapping 3x3/s2 pools
// that consume it. A zero initial maximum is valid only after the ReLU.
function poolStrip(data, h, w, strip, start, width, channels) {
  const pitch = width*channels;
  for (let row=0; row<strip.length/pitch; row++) {
    const y = start+row;
    const y0 = y>>1, y1 = Math.min((y+1)>>1,h-1);
    for (let x=0; x<w; x++) {
      const center = row*pitch + 2*x*channels;
      const left = x===0 ? center : center-channels;
      const right = 2*x+1===width ? center : center+channels;
      const a = (y0*w+x)*channels, b = (y1*w+x)*channels;
      for (let c=0; c<channels; c++) {
        const v = Math.max(strip[left+c],strip[center+c],strip[right+c]);
        data[a+c] = Math.max(data[a+c],v);
        if (a!==b) data[b+c] = Math.max(data[b+c],v);
      }
    }
  }
}

export function stemPool(ops, conv, image, height, width) {
  const oh = Math.ceil(height/2), ow = Math.ceil(width/2);
  const h = Math.ceil(oh/2), w = Math.ceil(ow/2);
  const data = new Float32Array(h*w*conv.cout);
  // 16 rows of 309x148, not the full 400-row im2col or unpooled map.
  const col = new Float32Array(Math.min(16,oh)*ow*conv.depth);
  for (let start=0; start<oh; start+=16) {
    const rows = Math.min(16,oh-start);
    patchStrip(image,height,width,start,rows,ow,col);
    const strip = ops.linear(col,conv.weight,null,rows*ow,conv.depth,conv.cout);
    applyNorm(strip,conv,true);
    poolStrip(data,h,w,strip,start,ow,conv.cout);
  }
  return {data,h,w};
}

// Bound im2col for the residual path. At the largest depth (9x512)
// the output map already has only 500 rows. No page scratch is retained.
function convolve(ops, conv, input, stride, relu, skip) {
  const {cin,cout,k,depth,weight} = conv;
  const h = Math.ceil(input.h/stride), w = Math.ceil(input.w/stride);
  if (stride===1 && k===3 && cin===cout && cin>=64) {
    const data=tableWinograd(ops,weight,input,cin);
    applyNorm(data,conv,relu,skip);
    return {data,h,w};
  }
  const size = h*w, pad = k>>1;
  const col = new Float32Array(Math.min(1024,size)*depth);
  const data = new Float32Array(size*cout);
  for (let start=0; start<size; start+=1024) {
    const count = Math.min(1024,size-start);
    for (let row=0; row<count; row++) {
      const y = Math.floor((start+row)/w)*stride-pad;
      const x = ((start+row)%w)*stride-pad;
      const x0 = Math.max(0,x), x1 = Math.min(input.w,x+k);
      const dst = row*depth;
      if (y<0 || x<0 || y+k>input.h || x+k>input.w) col.fill(0,dst,dst+depth);
      for (let iy=Math.max(0,y); iy<Math.min(input.h,y+k); iy++) {
        const src = (iy*input.w+x0)*cin;
        col.set(input.data.subarray(src,src+(x1-x0)*cin),dst+((iy-y)*k+x0-x)*cin);
      }
    }
    data.set(ops.linear(col,weight,null,count,depth,cout),start*cout);
  }
  applyNorm(data,conv,relu,skip);
  return {data,h,w};
}

export function residualBlock(ops, {first,second,skip}, input) {
  const x = convolve(ops,first,input,skip ? 2 : 1,true);
  const residual = skip ? convolve(ops,skip,input,2,false) : input;
  return convolve(ops,second,x,1,true,residual.data);
}

export function tableStem(ops, get, image) {
  if (!(image instanceof Float32Array) || image.length!==3*800*618)
    throw Error('Expected Table Transformer FP32 CHW image [3,800,618]');
  const {stem,blocks,weight,bias} = prepare(get);
  let x = stemPool(ops,stem,image,800,618);
  for (const block of blocks) x = residualBlock(ops,block,x);
  // Preserve the odd widths 309 -> 155 -> 78 -> 39 -> 20.
  if (x.h!==25 || x.w!==20) throw Error('Unexpected Table Transformer feature map');
  return ops.linear(x.data,weight,bias,500,512,256);
}

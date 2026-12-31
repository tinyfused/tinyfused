// SPDX-License-Identifier: MIT
// SAM 2.1 Hiera-Tiny, one FP32 CHW frame. All states and decoder features
// are contiguous NHWC. The runner checks finiteness of the pinned inputs.
import { geluExact } from './wasm_ops.mjs';

const BACKBONE = 'vision_encoder.backbone.';
const WINDOWS = [8,8,4,4,14,64,14,64,14,64,14,7];
const LEVELS = [0,2,9,11];
const ROWS = 1024;

function check(x, length, name) {
  if (!(x instanceof Float32Array) || x.length !== length)
    throw Error('Expected ' + length + ' FP32 values for SAM ' + name);
}

function params(pair, name, n, k=1) {
  const p = pair(name);
  if (!Array.isArray(p) || p.length !== 2) throw Error('Missing SAM parameters ' + name);
  check(p[0], n*k, name + '.weight');
  check(p[1], n, name + '.bias');
  return p;
}

function add(x, residual) {
  for (let i=0; i<x.length; i++) x[i] += residual[i];
  return x;
}

// Preserve OIHW order for the 7x7 stride-4 convolution. Zero extension
// from 147 to 160 inputs keeps the projection on the packed SIMD path.
export function patchRows(image, first, count) {
  const patches = new Float32Array(count*160);
  for (let r=0; r<count; r++) {
    const y0 = ((first+r) >> 8)*4 - 3;
    const x0 = ((first+r) & 255)*4 - 3;
    for (let c=0; c<3; c++) for (let dy=0; dy<7; dy++) {
      const y = y0 + dy;
      if (y<0 || y>=1024) continue;
      const src = (c*1024+y)*1024;
      const dst = r*160+c*49+dy*7;
      for (let dx=0; dx<7; dx++) {
        const x = x0+dx;
        if (x>=0 && x<1024) patches[dst+dx] = image[src+x];
      }
    }
  }
  return patches;
}

function stem(ops, pair, position, image) {
  const [kernel,b] = params(pair,BACKBONE+'patch_embed.projection',96,147);
  const w = new Float32Array(96*160);
  for (let i=0; i<96; i++) w.set(kernel.subarray(i*147,(i+1)*147),i*160);
  const state = new Float32Array(position.length);
  for (let r=0; r<65536; r+=ROWS)
    state.set(ops.linear(patchRows(image,r,ROWS),w,b,ROWS,160,96),r*96);
  return add(state,position);
}

// Only position-wise operations can be split at arbitrary row boundaries.
function mapRows(x, k, n, fn) {
  const rows = x.length/k;
  if (rows<=ROWS) return fn(x,rows);
  const out = new Float32Array(rows*n);
  for (let i=0; i<rows; i+=ROWS) {
    const count = Math.min(ROWS,rows-i);
    out.set(fn(x.subarray(i*k,(i+count)*k),count),i*n);
  }
  return out;
}

// Gather into zero-initialized windows after LN but before QKV bias.
// Scatter crops the padded boundary after attention, never masking keys.
function copyWindows(grid, windows, size, w, d, first, count, scatter) {
  const side = Math.ceil(size/w);
  for (let b=0; b<count; b++) {
    const y = Math.floor((first+b)/side)*w;
    const x = ((first+b)%side)*w;
    const width = Math.min(size-x,w)*d;
    for (let i=0; i<w && y+i<size; i++) {
      const src = ((y+i)*size+x)*d;
      const dst = (b*w+i)*w*d;
      if (scatter) grid.set(windows.subarray(dst,dst+width),src);
      else windows.set(grid.subarray(src,src+width),dst);
    }
  }
}

function pool2(src, w, d) {
  const dst = new Float32Array(src.length/4);
  const pitch = w*d;
  let p = 0;
  for (let row=0; row<src.length; row+=2*pitch) {
    for (let x=row; x<row+pitch; x+=2*d) {
      for (let i=x; i<x+d; i++)
        dst[p++] = Math.max(src[i],src[i+d],src[i+pitch],src[i+pitch+d]);
    }
  }
  return dst;
}

export function hieraBlock(ops, pair, x, size, d, w, stride) {
  const D = d*stride, r = size/stride, s = w/stride;
  const [ln1,b1] = params(pair,'layer_norm1',d);
  const norm = mapRows(x,d,d,(a,m)=>ops.layerNorm(a,ln1,b1,m,d,1e-6));
  const [qkv,bias] = params(pair,'attn.qkv',3*D,d);
  const proj = params(pair,'attn.proj',D,D);
  const skip = stride===2 ? params(pair,'proj',D,d) : null;
  const output = new Float32Array(r*r*D);
  // Whole local windows only. A 64x64 global block is a single window.
  // Keep the projections separate to avoid a second full QKV for splitting.
  const groups = Math.ceil(size/w)**2;
  const chunk = Math.min(32,Math.max(1,Math.floor(ROWS/(w*w))));
  for (let first=0; first<groups; first+=chunk) {
    const B = Math.min(chunk,groups-first);
    const rows = B*w*w;
    const a = w===size ? norm : new Float32Array(rows*d);
    if (w!==size) copyWindows(norm,a,size,w,d,first,B,false);
    const project = i => ops.linear(a,qkv.subarray(i*D*d,(i+1)*D*d),
      bias.subarray(i*D,(i+1)*D),rows,d,D);
    const q = skip ? pool2(project(0),w,D) : project(0);
    const av = ops.samAttention(q,project(1),project(2),B,s*s,w*w,D/96,96,1/Math.sqrt(96));
    const y = ops.linear(av,...proj,B*s*s,D,D);
    // For downsampling the skip projects LN(x) before max pooling.
    // The full-resolution skip bypasses LN entirely.
    if (skip) add(y,pool2(ops.linear(a,...skip,rows,d,D),w,D));
    copyWindows(output,y,r,s,D,first,B,true);
  }
  if (!skip) add(output,x);
  const ln2 = params(pair,'layer_norm2',D);
  const up = params(pair,'mlp.proj_in',4*D,D);
  const down = params(pair,'mlp.proj_out',D,4*D);
  for (let i=0; i<r*r; i+=ROWS) {
    const m = Math.min(ROWS,r*r-i);
    const res = output.subarray(i*D,(i+m)*D);
    const h = ops.layerNorm(res,...ln2,m,D,1e-6);
    const ff = ops.linear(h,...up,m,D,4*D);
    for (let j=0; j<ff.length; j++) ff[j] = geluExact(ff[j]);
    add(res,ops.linear(ff,...down,m,4*D,D));
  }
  return output;
}

export function pyramidLevel(ops, pair, state, stage) {
  const d = 96 * 2**stage, n = [32,64,256,256][stage];
  let [w,b] = params(pair,'vision_encoder.neck.convs.'+(3-stage),256,d);
  if (stage<2) {
    // Match the W72 FP64 composition of adjacent biased 1x1 projections.
    const [q,t] = params(pair,'mask_decoder.conv_s'+stage,n,256);
    const weight = new Float64Array(n*d), bias = Float64Array.from(t);
    for (let j=0; j<n; j++) for (let k=0; k<256; k++) {
      const scale = q[j*256+k];
      bias[j] += scale*b[k];
      for (let i=0; i<d; i++) weight[j*d+i] += scale*w[k*d+i];
    }
    w = Float32Array.from(weight);
    b = Float32Array.from(bias);
  }
  return mapRows(state,d,n,(x,m)=>ops.linear(x,w,b,m,d,n));
}

export function addTop(neck, top) {
  for (let i=0; i<4096; i++) {
    const src = ((i>>7)*32+((i%64)>>1))*256;
    for (let c=0; c<256; c++) neck[i*256+c] += top[src+c];
  }
}

export function encodeSam21Wasm(ops, pair, position, image) {
  check(image,3*1024*1024,'image');
  check(position,256*256*96,'position');
  let state = stem(ops,pair,position,image);
  let size = 256, d = 96;
  const levels = [];
  for (let i=0; i<WINDOWS.length; i++) {
    const stride = [1,3,10].includes(i) ? 2 : 1;
    const paramsForBlock = name => pair(BACKBONE+'blocks.'+i+'.'+name);
    state = hieraBlock(ops,paramsForBlock,state,size,d,WINDOWS[i],stride);
    size /= stride;
    d *= stride;
    const stage = LEVELS.indexOf(i);
    if (stage>=0) levels.push(pyramidLevel(ops,pair,state,stage));
  }
  const [s0,s1,neck,top] = levels;
  addTop(neck,top);
  return [s0,s1,neck];
}

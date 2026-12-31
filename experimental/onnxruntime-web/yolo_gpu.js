// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { encoder } from './gpu_encoder.js';
import { point } from './gpu_matrix.js';
import { convolutionPlan } from './vision_gpu.js';
import { lower, attentionLayout } from './yolo.js';

function neighborhood(dst, filter) {
  const c = dst.channels / 4,
    side = dst.side,
    radius = filter ? 1 : 2,
    k = 2 * radius + 1;
  return `
    let p=i/${c}u;
    let j=i%${c}u;
    var value=${filter ? 'bias[j]' : 'vec4f(-3.4e38)'};
    for(var t=0u;t<${k * k}u;t++){
      let row=p/${side}u+t/${k}u-${radius}u;
      let col=p%${side}u+t%${k}u-${radius}u;
      if(row<${side}u && col<${side}u){
        let v=x[(row*${side}u+col)*${c}u+j];
        ${filter ? 'value+=v*w[t*' + c + 'u+j];' : 'value=max(value,v);'}
      }
    }
    y[i]=value;`;
}

function join(xs, dst) {
  const n = dst.channels / 4,
    side = dst.side;
  let start = 0,
    body = `let p=i/${n}u;let j=i%${n}u;`;
  for (const [i, x] of xs.entries()) {
    const width = x.channels / 4;
    const pos = x.side === side ? 'p' : `(p/${2 * side}u*${x.side}u+p%${side}u/2u)`;
    body += `if(j<${start + width}u){y[i]=x${i}[${pos}*${width}u+j-${start}u];return;}`;
    start += width;
  }
  return body;
}

function distances(side, base, stride) {
  return `
    let p=i/80u;
    let j=i%80u;
    let d=p+${base}u;
    y[(4u+j)*8400u+d]=1./(1.+exp(-scores[i]));
    if(j>=2u){return;}
    let start=p*64u+j*16u;
    var hi=vec2f(-3.4e38);
    for(var q=0u;q<16u;q++){
      hi=max(hi,vec2f(boxes[start+q],boxes[start+q+32u]));
    }
    var num=vec2f();
    var den=vec2f();
    for(var q=0u;q<16u;q++){
      let w=exp(vec2f(boxes[start+q],boxes[start+q+32u])-hi);
      num+=f32(q)*w;den+=w;
    }
    let distance=num/den;
    let center=f32(select(p/${side}u,p%${side}u,j==0u))+.5;
    let left=center-distance.x;
    let right=center+distance.y;
    y[j*8400u+d]=(left+right)*${stride / 2}.0;
    y[(j+2u)*8400u+d]=(right-left)*${stride}.0;`;
}

function builder(ctx) {
  const { allocate, dispatch } = ctx;
  const { attention } = encoder(ctx, attentionLayout);
  function emit(dst, inputs, body) {
    const count = dst.count / 4;
    const code = point(Object.keys(inputs), count, body, true);
    dispatch(code, [...Object.values(inputs), dst.handle], Math.ceil(count / 64), 1);
  }
  return {
    allocate,
    attention,
    conv(x, dst, args) {
      const [code, gx, gy] = convolutionPlan(x, dst, args);
      dispatch(code, [x.handle, ...args, dst.handle], gx, gy);
    },
    depth(x, dst, [weights, bias]) {
      const w = Float32Array.from(
        weights,
        (_, i) => weights[(i % dst.channels) * 9 + Math.floor(i / dst.channels)],
      );
      emit(dst, { x: x.handle, w, bias }, neighborhood(dst, true));
    },
    pool(x, dst) {
      emit(dst, { x: x.handle }, neighborhood(dst, false));
    },
    concat(xs, dst) {
      const inputs = Object.fromEntries(xs.map((x, i) => ['x' + i, x.handle]));
      emit(dst, inputs, join(xs, dst));
    },
    split(x, dst, start) {
      const n = dst.channels / 4;
      emit(dst, { x: x.handle }, `y[i]=x[i/${n}u*${2 * n}u+i%${n}u+${start / 4}u];`);
    },
    heads(x, dst, offset) {
      const from = `x[i/16u*32u+i%16u+${offset / 4}u]`;
      const scale = offset === 0 ? '1.4142135623730951' : '1.0';
      const value = offset === 64 ? from : `select(vec4f(),${from}*${scale},i%16u<8u)`;
      emit(dst, { x: x.handle }, `y[i]=${value};`);
    },
    add(a, b, dst) {
      emit(dst, { a: a.handle, b: b.handle }, 'y[i]=a[i]+b[i];');
    },
    silu(dst) {
      emit(dst, {}, 'y[i]=y[i]/(vec4f(1.)+exp(-y[i]));');
    },
    decode(boxes, scores, out, base, stride) {
      const code = point(['boxes', 'scores'], scores.count, distances(boxes.side, base, stride));
      dispatch(code, [boxes.handle, scores.handle, out], Math.ceil(scores.count / 64), 1);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}

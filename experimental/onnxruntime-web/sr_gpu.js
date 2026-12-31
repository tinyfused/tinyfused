// SPDX-License-Identifier: MIT
import { graph } from './gpu_graph.js';
import { convolutionPlan } from './vision_gpu.js';
import { lower } from './sr.js';

function point(dispatch, dst, inputs, body, scalar = false) {
  const type = scalar ? 'f32' : 'vec4f';
  const n = scalar ? dst.count : dst.count / 4;
  const code = `
    @group(0) @binding(0) var<storage,read> x:array<${type}>;
    ${inputs.length === 2 ? '@group(0) @binding(1) var<storage,read> y:array<vec4f>;' : ''}
    @group(0) @binding(${inputs.length}) var<storage,read_write> out:array<${type}>;
    @compute @workgroup_size(128)
    fn main(@builtin(global_invocation_id) id:vec3u){
      let i=id.x;
      if(i>=${n}u){return;}
      ${body}
    }`;
  dispatch(code, [...inputs.map((t) => t.handle), dst.handle], Math.ceil(n / 128), 1);
}

export function builder({ allocate, dispatch }) {
  return {
    allocate,
    conv(dst, src, args) {
      const [code, x, y] = convolutionPlan(src, dst, args);
      dispatch(code, [src.handle, ...args, dst.handle], x, y);
    },
    append(dst, x, y) {
      const c = x.channels / 4,
        width = dst.channels / 4;
      point(
        dispatch,
        dst,
        [x, y],
        `
        let p=i/${width}u;
        let j=i%${width}u;
        if(j<${c}u){out[i]=x[p*${c}u+j];}
        else{out[i]=y[p*${y.channels / 4}u+j-${c}u];}`,
      );
    },
    up(dst, src) {
      const c = src.channels / 4;
      point(
        dispatch,
        dst,
        [src],
        `
        let p=i/${c}u;
        let row=(p/${dst.side}u)/2u;
        let col=(p%${dst.side}u)/2u;
        out[i]=x[(row*${src.side}u+col)*${c}u+i%${c}u];`,
      );
    },
    add(dst, x, y, { scale }) {
      point(dispatch, dst, [x, y], `out[i]=x[i]+y[i]*${scale.toFixed(1)};`);
    },
    rgb(dst, src) {
      const area = dst.side ** 2;
      point(dispatch, dst, [src], `out[i]=x[i%${area}u*${src.channels}u+i/${area}u];`, true);
    },
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}

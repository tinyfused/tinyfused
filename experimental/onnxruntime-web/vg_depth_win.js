// SPDX-License-Identifier: MIT
// Winograd F(2x2, 3x3) transforms from the Pareto 40 web/e2e/vggt experiment.
import { product } from './gpu_matrix.js';

const inputTransform = ([a, b, c, d]) => [a + '-' + c, b + '+' + c, c + '-' + b, b + '-' + d];
const outputTransform = ([a, b, c, d]) => [a + '+' + b + '+' + c, b + '-' + c + '-' + d];

function transform(op, load, store) {
  const lines = [], axes = [0, 1, 2, 3];
  for (const i of axes) {
    op(axes.map((j) => load(i, j))).forEach((value, j) => lines.push(`let a${i}${j}=${value};`));
  }
  for (let j = 0; j < (op === inputTransform ? 4 : 2); j++) {
    op(axes.map((i) => `a${i}${j}`)).forEach((value, i) => lines.push(store(i, j, value)));
  }
  return lines.join('\n');
}

// Process one view at a time. Each of the 16 transform coordinates is
// an independent matrix multiply with the tile index as its row.
export function convolve(dispatch, constant, tx, ty) {
  return (x, y, weights, bias, act, skip) => {
    const { w, h, c } = x, n = y.c;
    const W = constant(weights), B = constant(bias);
    const cols = Math.ceil(w / 2), tiles = Math.ceil(h / 2) * cols;
    const rows = Math.ceil(tiles / 16) * 16;
    if (rows * 16 * c * 4 > tx.size || rows * 16 * n * 4 > ty.size)
      throw Error('DPT convolution workspace');
    const input = `
      @group(0) @binding(0) var<storage,read> x:array<vec4f>;
      @group(0) @binding(1) var<storage,read_write> y:array<vec4f>;
      fn fetch(p:u32,q:u32,b:u32)->vec4f{
        if(p==0u||q==0u||p>${w}u||q>${h}u){return vec4f();}
        let v=x[b+((q-1u)*${w}u+p-1u)*${c / 4}u];
        return ${act ? 'max(v,vec4f())' : 'v'};
      }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let tile=id.x/${c / 4}u;
        if(tile>=${tiles}u){return;}
        let d=id.x%${c / 4}u;let base=d+VIEW*${w * h * c / 4}u;
        let u=tile%${cols}u*2u;let v=tile/${cols}u*2u;
        ${transform(inputTransform,
          (i, j) => `fetch(u+${j}u,v+${i}u,base)`,
          (i, j, value) => `y[id.x+${(i * 4 + j) * rows * c / 4}u]=${value};`)}
      }`;
    // Upstream uses in-place ReLU, so the skip reads the clamped input.
    const output = `
      @group(0) @binding(0) var<storage,read> x:array<vec4f>;
      @group(0) @binding(1) var<storage,read> bias:array<vec4f>;
      @group(0) @binding(2) var<storage,read_write> y:array<vec4f>;
      ${skip ? '@group(0) @binding(3) var<storage,read> residual:array<vec4f>;' : ''}
      fn writePixel(p:u32,q:u32,d:u32,t:vec4f){
        if(p>=${w}u||q>=${h}u){return;}
        let i=(VIEW*${h * w}u+q*${w}u+p)*${n / 4}u+d;
        y[i]=t+bias[d]${skip ? '+max(residual[i],vec4f())' : ''};
      }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let tile=id.x/${n / 4}u;
        if(tile>=${tiles}u){return;}
        let d=id.x%${n / 4}u;
        let u=tile%${cols}u*2u;let v=tile/${cols}u*2u;
        ${transform(outputTransform,
          (i, j) => `x[id.x+${(i * 4 + j) * rows * n / 4}u]`,
          (i, j, value) => `writePixel(u+${j}u,v+${i}u,d,${value});`)}
      }`;
    const multiply = product(c, n, null, { mode: 'batched', inputRows: rows });
    for (const view of ['0u', '1u']) {
      dispatch(input.replaceAll('VIEW', view), [x.p, tx], Math.ceil(tiles * c / 256), 1);
      dispatch(multiply, [tx, W, ty], n / 16, rows / 16, 16);
      dispatch(output.replaceAll('VIEW', view), [ty, B, y.p, ...(skip ? [skip.p] : [])],
        Math.ceil(tiles * n / 256), 1);
    }
  };
}

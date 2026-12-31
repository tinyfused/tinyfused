// SPDX-License-Identifier: MIT
import { encoder } from './gpu_encoder.js';
import { graph } from './gpu_graph.js';
import { point } from './gpu_matrix.js';
import { layout, lower } from './pose.js';

const patches = point(
  ['x'],
  192 * 768,
  `
  let j=i/768u;
  let row=j/12u*16u+i%768u/48u-2u;
  let col=j%12u*16u+i%48u/3u-2u;
  if(row>=256u||col>=192u){y[i]=0.0;return;}
  y[i]=x[(row*192u+col)*3u+i%3u];`,
);

function scatter(h, w) {
  return point(
    ['taps', 'bias'],
    4 * h * w * 256,
    `
    let d=i%256u;
    let row=i/256u/${2 * w}u;
    let col=i/256u%${2 * w}u;
    var total=bias[d];
    for(var dy=(row+1u)%2u;dy<4u;dy+=2u){
      for(var dx=(col+1u)%2u;dx<4u;dx+=2u){
        let ry=(row+1u-dy)/2u;
        let rx=(col+1u-dx)/2u;
        if(ry<${h}u&&rx<${w}u){
          total+=taps[((ry*${w}u+rx)*16u+dy*4u+dx)*256u+d];
        }
      }
    }
    y[i]=max(total,0.0);`,
  );
}

const heatmaps = point(['x'], 3072 * 17, 'y[i]=x[i/17u*32u+i%17u];');

export function builder(context) {
  const ops = encoder(context, layout);
  const { emit } = ops;
  return {
    ...ops,
    patches: (x) => emit(192 * 768, patches, [x]),
    scatter: (x, b, h, w) => emit(4 * h * w * 256, scatter(h, w), [x, b]),
    heatmaps: (x) => emit(3072 * 17, heatmaps, [x]),
  };
}

export function compile(bytes, device) {
  return graph(device, (ctx) => lower(bytes, builder(ctx)));
}

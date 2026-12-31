// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { partition } from './partition.js';
import { floats } from './onnx.js';
import { matrices } from './kokoro_tiles.js';

const generator = '/decoder/decoder/generator/';
export const output = (key) => generator + key + '_output_0';
export const noise = [output('noise_convs.0/Conv'), output('noise_res.1/Add_8')];
export const upsample = [output('ups.0/ConvTranspose'), output('reflection_pad/Pad')];
export const mix = [output('Div_2'), output('Div_4')];

function layers(graph) {
  const nodes = new Map(graph.node.map((node) => [node.name, node]));
  const values = new Map(graph.initializer.map((x) => [x.name, x]));
  const get = (name) => floats(values.get(name));
  function layer(block, j) {
    const tag = (j % 2) + 1 + '.' + Math.floor(j / 2);
    const conv = nodes.get(generator + block + '/convs' + tag + '/Conv');
    const [channels, , width] = values.get(conv.input[1]).dims.map(Number);
    const dilation = Number(conv.attribute.find((x) => x.name === 'dilations').ints[0]);
    const tiles = (
      width === 11
        ? [
            [0, 7],
            [7, 4],
          ]
        : [[0, width]]
    ).map(([offset, r]) => ({ offset, r }));
    const fc = output(block + '/adain' + tag + '/fc/Gemm');
    return {
      channels,
      width,
      dilation,
      tiles,
      fc,
      load: () => ({
        kernel: get(conv.input[1]),
        bias: get(conv.input[2]),
        alpha: get('decoder.decoder.generator.' + block + '.alpha' + tag),
      }),
    };
  }
  // The second noise branch is evaluated exactly inside the original graph.
  return ['noise_res.0', ...Array.from({ length: 6 }, (_, i) => 'resblocks.' + i)].map((name) =>
    Array.from({ length: 6 }, (_, j) => layer(name, j)),
  );
}

export function pack(memory, blocks) {
  const layers = blocks.flat();
  let end = 0;
  for (const layer of layers) {
    const c = layer.channels;
    layer.offset = end;
    end += 4 * c;
    for (const tile of layer.tiles) {
      tile.base = end;
      end += (tile.r + 5) * c * c;
    }
  }
  memory.grow(Math.ceil(end / 16384) - 1);
  const m = new Float32Array(memory.buffer);
  for (const layer of layers) {
    const { channels: c, width, offset, tiles } = layer;
    const { alpha, kernel, bias } = layer.load();
    delete layer.load;
    m.set(alpha, offset);
    m.fill(1, offset + c, offset + 2 * c);
    m.set(bias, offset + 3 * c);
    for (const tile of tiles) {
      let dst = tile.base;
      for (const row of matrices(tile.r)[1]) {
        for (let i = 0; i < c * c; i++) {
          const src = i * width + tile.offset;
          let dot = 0;
          for (let j = 0; j < row.length; j++) dot += kernel[src + j] * row[j];
          m[dst++] = dot;
        }
      }
    }
  }
  return end;
}

export function prepare(bytes, memory) {
  const model = proto.onnx.ModelProto.decode(bytes);
  const blocks = layers(model.graph);
  const base = pack(memory, blocks);
  const activations = blocks.flat().map((layer) => layer.fc);
  return {
    base,
    blocks,
    part(name) {
      if (name === 'front')
        return partition(
          model,
          name,
          ['input_ids', 'style', 'speed'],
          [...noise, upsample[0], ...activations],
        );
      if (name === 'up') return partition(model, name, [mix[0]], [upsample[1]]);
      return partition(model, name, [mix[1]], ['waveform']);
    },
  };
}

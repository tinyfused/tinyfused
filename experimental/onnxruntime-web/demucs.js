// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { projectFrames } from './project_frames.js';

const samples = 2 * 343980;

export function accepts(x) {
  // Normalized stereo PCM precedes the unnormalized complex spectrum.
  return x.subarray(0, samples).every(v => Math.abs(v) <= 1) &&
    // Bound each component by sum(Hann(4096)) / sqrt(4096).
    x.subarray(samples).every(v => Math.abs(v) <= 32);
}

export function rewrite(graph) {
  const channels = [384, 192, 96, 48, 8];
  for (let i = 0; i < channels.length - 1; i++) {
    const name = '/net/tdecoder.' + i + '/conv_tr/ConvTranspose';
    const layer = graph.node.find(op => op.name === name);
    projectFrames(graph, layer, [channels[i], channels[i + 1], 4], 'demucs');
  }
}

export const { compile } = fixedGraph({
  model: 'HTDemucs',
  shape: [1, 3440472],
  resultShape: [1, 13761888],
  accepts,
  rewrite,
});

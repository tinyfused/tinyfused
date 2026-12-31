// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { latent } from './plans.js';
import { projectFrames } from './project_frames.js';

function check(ok) {
  if (!ok) throw Error('Unsupported Phonon Mimi upsampling layout');
}

export function rewriteLayer(graph, op, dims) {
  projectFrames(graph, op, dims, 'phonon');
}

function rewrite(graph) {
  for (const dims of [
    [512, 256, 6],
    [256, 128, 5],
    [128, 64, 4],
  ]) {
    const ops = graph.node.filter(
      (n) =>
        n.opType === 'ConvTranspose' &&
        n.attribute.some((a) => a.name === 'strides' && a.ints.join() === String(dims[2])),
    );
    check(ops.length === 1);
    rewriteLayer(graph, ops[0], dims);
  }
}

export function compile(bytes, session, backend) {
  const n = session.inputMetadata[0].shape[1];
  check([19, 20].includes(n));
  return fixedGraph({
    model: 'Phonon Mimi',
    input: 'latents',
    output: 'pcm',
    shape: [1, n, 32],
    resultShape: [1, 1, n * 1920],
    accepts: latent,
    rewrite,
  }).compile(bytes, session, backend);
}

// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { rewriteMask } from './biref_filter.js';
import { imageNetCrop } from './plans.js';
import * as ort from 'onnxruntime-web';
import { separateHeap } from './biref_wasm.js';

const mask = {
  model: 'BiRefNet General',
  input: 'input_image',
  output: 'output_image',
  shape: [1, 3, 1024, 1024],
  resultShape: [1, 1, 1024, 1024],
  accepts: imageNetCrop,
  rewrite: rewriteMask,
};

const isolated = separateHeap(ort, () => import('onnxruntime-web/wasm'));

export function compile(bytes, session, backend) {
  const open = sdk => fixedGraph(mask, sdk).compile(bytes, session, backend);
  return backend === 'wasm' ? isolated(open) : open(ort);
}

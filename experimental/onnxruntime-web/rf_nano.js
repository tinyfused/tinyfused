// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { imageNetCrop } from './plans.js';

function check(value) {
  if (!value) throw Error('Unexpected RF-DETR proposal layout');
}

function locate(graph) {
  const nodes = new Map(graph.node.map((node) => [node.name, node]));
  return (key, type) => {
    const node = nodes.get('/net/model/' + key);
    check(node?.opType === type);
    return node;
  };
}

function gather(graph, ids, value, width) {
  const key = 'rf.' + width;
  graph.initializer.push({ name: key, dataType: 7, dims: [2], int64Data: [576, width] });
  return [
    { opType: 'Reshape', input: [value, key], output: [key + '.flat'] },
    { opType: 'Gather', input: [key + '.flat', ids], output: [key + '.picked'] },
  ];
}

function boxSelection(graph, proposals, rank) {
  const selection = graph.node.find((n) => n.output.includes('/net/model/GatherElements_output_0'));
  check(rank.output.length === 2);
  if (selection?.opType === 'GatherElements') {
    check(selection.input[0] === proposals.output[0]);
  } else {
    check(selection?.opType === 'Gather' && selection.input[1] === rank.output[1]);
    const reshape = graph.node.find((n) => n.output.includes(selection.input[0]));
    check(reshape?.opType === 'Reshape' && reshape.input[0] === proposals.output[0]);
  }
  return selection;
}

// Per-row box regression and prior refinement commute with TopK selection.
// Keep ranking over the entire map and cross attention over all 576 rows.
export function selectProposals(graph) {
  const get = locate(graph);
  const rank = get('TopK', 'TopK');
  const end = get('Concat_6', 'Concat');
  const previous = boxSelection(graph, end, rank);
  const norm = get('enc_output_norm.0/LayerNormalization', 'LayerNormalization').output[0];
  const box = get('enc_out_bbox_embed.0/layers.0/MatMul', 'MatMul');
  check(box.input[0] === norm && get('enc_out_class_embed.0/MatMul', 'MatMul').input[0] === norm);
  const prior = get('Cast_14', 'Cast').output[0];
  const slices = [get('Slice_3', 'Slice'), get('Slice_4', 'Slice')];
  check(slices.every((op) => op.input[0] === prior));
  const features = gather(graph, rank.output[1], norm, 256);
  const priors = gather(graph, rank.output[1], prior, 4);
  box.input[0] = features[1].output[0];
  for (const op of slices) op.input[0] = priors[1].output[0];
  end.output[0] = previous.output[0];
  const nodes = graph.node;
  const first = nodes.indexOf(box);
  const anchor = nodes.indexOf(get('Cast_14', 'Cast'));
  const boxEnd = nodes.indexOf(end) + 1;
  const rankEnd = nodes.indexOf(rank) + 1;
  const rest = nodes.indexOf(previous) + 1;
  const branch = nodes.slice(first, anchor);
  const layers = branch.filter(n => n.name.startsWith('/net/model/enc_out_bbox_embed.'));
  const scores = branch.filter(n => !layers.includes(n));
  graph.node = [
    ...nodes.slice(0, first), ...scores, nodes[anchor], ...nodes.slice(boxEnd, rankEnd),
    ...features, ...priors, ...layers, ...nodes.slice(anchor + 1, boxEnd), ...nodes.slice(rest),
  ];
  graph.initializer = graph.initializer.filter(t => t.name !== 'proposals_shape');
}

export const { compile } = fixedGraph({
  model: 'RF-DETR Nano', shape: [1, 3, 384, 384], resultShape: [1, 300, 95],
  accepts: imageNetCrop, rewrite: selectProposals,
});

// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { LEAVES, TREES } from './forest_tables.js';

const text = new TextDecoder();

function requireLayout(condition) {
  if (!condition) throw new RangeError('Unsupported regression forest');
}

// Only additive, single-target tree graphs with the default identity transform.
function attributes(node) {
  const values = new Map(node.attribute.map((a) => [a.name, a]));
  requireLayout(values.size === node.attribute.length);
  function take(name, type) {
    const attr = values.get(name);
    requireLayout(attr?.type === type);
    values.delete(name);
    return attr;
  }
  const integers = (name) => take(name, 7).ints.map(Number);
  const floats = (name) => take(name, 6).floats;
  const modes = take('nodes_modes', 8).strings.map((s) => text.decode(s));
  const bias = floats('base_values');
  requireLayout(bias.length === 1 && Number.isFinite(bias[0]));
  requireLayout(Number(take('n_targets', 2).i) === 1);
  const nodes = {
    tree: integers('nodes_treeids'),
    id: integers('nodes_nodeids'),
    modes,
    left: integers('nodes_truenodeids'),
    right: integers('nodes_falsenodeids'),
    column: integers('nodes_featureids'),
    cut: floats('nodes_values'),
    missing: integers('nodes_missing_value_tracks_true'),
  };
  const labels = {
    tree: integers('target_treeids'),
    id: integers('target_nodeids'),
    target: integers('target_ids'),
    weight: floats('target_weights'),
  };
  if (values.has('post_transform')) requireLayout(text.decode(take('post_transform', 3).s) === 'NONE');
  if (values.has('aggregate_function'))
    requireLayout(text.decode(take('aggregate_function', 3).s) === 'SUM');
  if (values.has('nodes_hitrates')) requireLayout(floats('nodes_hitrates').length === modes.length);
  requireLayout(values.size === 0);
  requireLayout(Object.values(nodes).every((a) => a.length === modes.length));
  requireLayout(Object.values(labels).every((a) => a.length === labels.weight.length));
  return { nodes, labels, bias: bias[0] };
}

function leaves(labels) {
  const remaining = Array.from({ length: TREES }, () => new Map());
  labels.weight.forEach((value, i) => {
    const tree = remaining[labels.tree[i]];
    requireLayout(tree && !tree.has(labels.id[i]) && labels.target[i] === 0);
    requireLayout(Number.isFinite(value));
    tree.set(labels.id[i], value);
  });
  return remaining;
}

// Each record holds the split at slot j and the final score at slot 64+j.
// Duplicating shallow leaves lets the kernel traverse exactly six levels.
function pack({ nodes, labels }) {
  const scores = leaves(labels);
  const words = new Uint32Array(TREES * LEAVES * 4);
  const floats = new Float32Array(words.buffer);
  let index = 0;
  for (let tree = 0; tree < TREES; tree++) {
    const start = index;
    const base = tree * LEAVES * 4;
    function visit(id, slot, span) {
      const i = index++;
      requireLayout(nodes.tree[i] === tree && nodes.id[i] === id && id === i - start);
      if (nodes.modes[i] === 'LEAF') {
        requireLayout(scores[tree].has(id));
        const first = slot * span - LEAVES;
        for (let k = first; k < first + span; k++) floats[base + 4 * k + 2] = scores[tree].get(id);
        scores[tree].delete(id);
        return;
      }
      requireLayout(span > 1 && nodes.modes[i] === 'BRANCH_LEQ');
      const feature = nodes.column[i];
      requireLayout(feature >= 0 && feature < 32 && !Number.isNaN(nodes.cut[i]));
      requireLayout(nodes.missing[i] === 0 || nodes.missing[i] === 1);
      const offset = base + 4 * slot;
      words[offset] = feature | ((1 - nodes.missing[i]) << 5);
      floats[offset + 1] = nodes.cut[i];
      visit(nodes.left[i], slot * 2, span / 2);
      visit(nodes.right[i], slot * 2 + 1, span / 2);
    }
    visit(0, 1, LEAVES);
    requireLayout(scores[tree].size === 0);
  }
  requireLayout(index === nodes.tree.length);
  return words;
}

function shape(metadata, columns) {
  if (metadata.length !== 1) return;
  const [value] = metadata;
  if (!value.isTensor || value.type !== 'float32' || value.shape.length !== 2) return;
  if (value.shape[1] !== columns) return;
  return value.shape[0];
}

export function forest(bytes, session) {
  const rows = shape(session.inputMetadata, 32);
  if (!Number.isInteger(rows) || rows < 1 || rows > 4096 || shape(session.outputMetadata, 1) !== rows)
    return;
  const { graph, opsetImport } = proto.onnx.ModelProto.decode(bytes);
  if (graph.node.length !== 1 || graph.initializer.length || graph.sparseInitializer.length) return;
  const [node] = graph.node;
  if (node.domain !== 'ai.onnx.ml' || node.opType !== 'TreeEnsembleRegressor') return;
  if (Number(opsetImport.find((o) => o.domain === node.domain)?.version) !== 3) return;
  const [input] = session.inputNames;
  const [output] = session.outputNames;
  if (
    node.input.length !== 1 ||
    node.input[0] !== input ||
    node.output.length !== 1 ||
    node.output[0] !== output
  )
    return;
  const layout = attributes(node);
  return { input, output, rows, bias: layout.bias, nodes: pack(layout) };
}

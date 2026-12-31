// SPDX-License-Identifier: MIT
// Recognising a refusal must not load the optional graph parser.
export class Unsupported extends Error {}

export async function sha256(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(hash, (v) => v.toString(16).padStart(2, '0')).join('');
}

export async function matchesDigest(bytes, digest) {
  return (await sha256(bytes)) === digest;
}

export function transpose(w, rows, cols) {
  const values = new Float32Array(w.length);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) values[j * rows + i] = w[i * cols + j];
  return values;
}

export function floats(tensor) {
  if (tensor.floatData.length) return Float32Array.from(tensor.floatData);
  // Protobuf bytes are not guaranteed to start at a float boundary.
  return new Float32Array(Uint8Array.from(tensor.rawData).buffer);
}

// Pinned linear projections use Add(MatMul(x, W), b) or its commuted form.
// Smart Turn also has bias-free keys that need the product-to-weight map.
export function linearWeights(nodes) {
  const sources = new Map(
    nodes.filter((n) => n.opType === 'MatMul').map((n) => [n.output[0], n.input[1]]),
  );
  const weights = new Map();
  for (const { opType, input } of nodes) {
    if (opType !== 'Add') continue;
    const [left, right] = input;
    if (sources.has(left)) weights.set(right, sources.get(left));
    else if (sources.has(right)) weights.set(left, sources.get(right));
  }
  return { sources, weights };
}

export function batchNorm(get, prefix) {
  const scale = get(prefix + 'weight');
  const shift = get(prefix + 'bias');
  const variance = get(prefix + 'running_var');
  const mean = get(prefix + 'running_mean');
  for (let i = 0; i < scale.length; i++) {
    scale[i] /= Math.sqrt(variance[i] + 1e-5);
    shift[i] -= mean[i] * scale[i];
  }
  return { scale, shift };
}

export function prune(graph) {
  const needed = new Set(graph.output.map((out) => out.name));
  const live = [];
  for (let i = graph.node.length - 1; i >= 0; --i) {
    const node = graph.node[i];
    if (!node.output.some((name) => needed.has(name))) continue;
    live.push(node);
    for (const name of node.input) needed.add(name);
  }
  graph.node = live.reverse();
  const used = (t) => needed.has(t.name);
  graph.initializer = graph.initializer.filter(used);
  if (graph.input) graph.input = graph.input.filter(used);
}

// Exporters may store fixed tables, such as rotary angles, as Constant nodes.
export function withConstants({ node, initializer }) {
  const tables = node.filter((n) => n.opType === 'Constant')
    .map((n) => ({ ...n.attribute[0].t, name: n.output[0] }));
  return { node, initializer: [...initializer, ...tables] };
}

export function reader(graph) {
  const inits = new Map(graph.initializer.map((t) => [t.name, t]));
  return (key, ...dims) => {
    const t = inits.get(key);
    if (t?.dataType !== 1 || t.dims.map(Number).join() !== dims.join())
      throw Error('ONNX parameter ' + key);
    const data = floats(t);
    if (data.length !== dims.reduce((a, b) => a * b)) throw Error('ONNX length ' + key);
    return data;
  };
}

// SPDX-License-Identifier: MIT
// Describes an ONNX graph without its names and without the values of its
// weights. Two models with the same text compute the same function of their
// inputs and weights. Nothing is left out silently: whatever this file does not
// know goes into the text as it is, or the model is refused.
import proto from 'onnx-proto';
import { sha256, Unsupported } from './onnx.js';
export { Unsupported };

const FLOAT = 1, INT32 = 6, INT64 = 7;
const words = { [FLOAT]: Float32Array, [INT32]: Int32Array, [INT64]: BigInt64Array };
const typed = { [FLOAT]: 'floatData', [INT32]: 'int32Data', [INT64]: 'int64Data' };

function refuse(why) {
  throw new Unsupported(why);
}

// The only place where different spellings become equal, so every entry needs a
// look at the operator's changelog. `since` lists the opsets that changed what
// the operator computes for FP32 and INT64. `defaults` are the values that ONNX
// gives to missing attributes. Without an entry, the text names the exact opset.
const newest = 29;
const operators = {
  Add: { since: [7] },
  Concat: { since: [4] },
  Conv: { since: [1], defaults: { auto_pad: 'NOTSET', group: 1 } },
  Div: { since: [7] },
  Gather: { since: [1], defaults: { axis: 0 } },
  MatMul: { since: [1] },
  MaxPool: { since: [12, 22], defaults: { auto_pad: 'NOTSET', ceil_mode: 0, storage_order: 0 } },
  Mul: { since: [7] },
  Reshape: { since: [5], defaults: { allowzero: 0 } },
  Resize: { since: [11] },
  Shape: { since: [1], defaults: { start: 0 } },
  Sigmoid: { since: [6] },
  Slice: { since: [10] },
  Softmax: { since: [1, 13] },
  Split: { since: [2, 13] },
  Sub: { since: [7] },
  Transpose: { since: [1] },
};

export function defaultOpset({ functions, opsetImport }) {
  if (functions.length) refuse('it defines its own functions');
  const own = opsetImport.filter(({ domain }) => domain === '' || domain === 'ai.onnx');
  if (own.length !== 1) refuse('it names no single ONNX opset');
  const version = Number(own[0].version);
  if (version > newest) refuse(`its opset ${version} is newer than ${newest}`);
  return version;
}

const elements = (dims) => dims.reduce((a, b) => a * b, 1);
const hex = (bytes) => Array.from(bytes, (v) => v.toString(16).padStart(2, '0')).join('');

// The little-endian bytes of a tensor, wherever its producer stored them.
export function tensorBytes(tensor) {
  const { dataType, rawData, dims, name } = tensor;
  const Type = words[dataType];
  if (tensor.dataLocation || tensor.externalData.length) refuse(`the weight ${name} is in another file`);
  if (!Type || tensor.segment) refuse(`the tensor ${name} has the data type ${dataType}`);
  const values = tensor[typed[dataType]];
  if (values.length && rawData.length) refuse(`the tensor ${name} has two values`);
  const items = dataType === INT64 ? values.map((v) => BigInt(v.toString())) : values;
  const bytes = values.length ? new Uint8Array(Type.from(items).buffer) : rawData;
  if (bytes.length !== elements(dims.map(Number)) * Type.BYTES_PER_ELEMENT)
    refuse(`the tensor ${name} has the wrong length`);
  return bytes;
}

const shaped = ({ dataType, dims }) => `${dataType}[${dims}]`;

function attributeText({ name, type, refAttrName, f, i, s, floats, ints, strings, ...rest }) {
  // Subgraphs, sparse tensors and types have no text here.
  const forms = {
    1: () => f, 2: () => i, 3: () => JSON.stringify(new TextDecoder().decode(s)),
    4: () => shaped(rest.t) + hex(tensorBytes(rest.t)),
    6: () => floats, 7: () => ints, 8: () => strings.map(hex),
  };
  if (refAttrName || !forms[type]) refuse(`the attribute ${name} has the type ${type}`);
  return `${name}:${type}=${forms[type]()}`;
}

function defaultText([name, value]) {
  return typeof value === 'number' ? `${name}:2=${value}` : `${name}:3=${JSON.stringify(value)}`;
}

function operatorText(node, opset) {
  const { domain, opType, attribute } = node;
  if (domain && domain !== 'ai.onnx') refuse(`${node.name || opType} is an operator of ${domain}`);
  const { since = [opset], defaults = {} } = Object.hasOwn(operators, opType) ? operators[opType] : {};
  const version = since.findLast((v) => v <= opset) ?? opset;
  const names = new Set(attribute.map(({ name }) => name));
  if (names.size !== attribute.length) refuse(`${node.name || opType} repeats an attribute`);
  const missing = Object.entries(defaults).filter(([name]) => !names.has(name)).map(defaultText);
  const attributes = [...attribute.map(attributeText), ...missing].sort();
  return `${opType}@${version}{${attributes.join(';')}}`;
}

function inputText({ name, type }) {
  const tensor = type?.tensorType;
  if (!tensor?.shape) refuse(`the input ${name} has no known rank`);
  const size = (dim) => (Object.hasOwn(dim, 'dimValue') ? String(dim.dimValue) : '?');
  return `input ${tensor.elemType}[${tensor.shape.dim.map(size)}]`;
}

// Without trailing absent names. ONNX allows both spellings.
function present(names) {
  return names.slice(0, names.findLastIndex((name) => name !== '') + 1);
}

// Every value of the graph and where it comes from.
export function sources({ input, initializer, sparseInitializer, node }) {
  const found = new Map();
  function define(name, source) {
    if (found.has(name)) refuse(`the value ${name} has two sources`);
    found.set(name, source);
  }
  if (sparseInitializer.length) refuse('it has sparse weights');
  // An initializer that is also an input can be replaced in every call.
  input.forEach(({ name }, index) => define(name, { text: 'i' + index }));
  for (const tensor of initializer) define(tensor.name, { tensor });
  for (const op of node) {
    const [value] = op.attribute;
    if (op.opType === 'Constant' && !op.domain && op.attribute.length === 1 && value.name === 'value')
      define(op.output[0], { tensor: value.t });
    else present(op.output).forEach((name, index) => name && define(name, { op, index }));
  }
  return found;
}

// Writes each node after its inputs, starting from the outputs. The order in
// the file, which exporters choose freely, has no influence.
function writer(values, opset) {
  const lines = [], weights = [], numbers = new Map(), slots = new Map();

  function constant(tensor) {
    const bytes = tensorBytes(tensor);
    // A scalar or an integer decides what is computed.
    if (tensor.dataType !== FLOAT || bytes.length <= 4) return shaped(tensor) + hex(bytes);
    if (!slots.has(tensor)) {
      slots.set(tensor, weights.push(tensor) - 1);
      lines.push(`w${slots.get(tensor)} ${shaped(tensor)}`);
    }
    return 'w' + slots.get(tensor);
  }

  function reference(name) {
    if (name === '') return '-';
    const { text, tensor, op, index } = values.get(name) ?? refuse(`the value ${name} has no source`);
    return text ?? (tensor ? constant(tensor) : `n${numbers.get(op)}.${index}`);
  }

  function finish(op) {
    const inputs = present(op.input).map(reference);
    const outputs = present(op.output).map((name) => (name ? '1' : '0'));
    lines.push(`${operatorText(op, opset)}(${inputs})${outputs.join('')}`);
    numbers.set(op, numbers.size);
  }

  function visit(root) {
    const stack = [values.get(root)?.op], open = new Set();
    while (stack.length) {
      const op = stack.at(-1);
      const next = op && !numbers.has(op) &&
        op.input.map((name) => values.get(name)?.op).find((source) => source && !numbers.has(source));
      if (next && open.has(next)) refuse('its graph has a cycle');
      if (next) {
        open.add(op);
        stack.push(next);
        continue;
      }
      if (op && !numbers.has(op)) finish(op);
      stack.pop();
    }
    lines.push('output ' + reference(root));
  }
  return { lines, weights, visit };
}

// `weights` lists the FP32 tensors with more than one element. Their values are
// not in the text: whoever uses it must read or compare every one of them.
export function describe(model) {
  const { graph } = model;
  const opset = defaultOpset(model);
  const { lines, weights, visit } = writer(sources(graph), opset);
  graph.output.forEach(({ name }) => visit(name));
  return {
    text: [...graph.input.map(inputText), ...lines].join('\n'),
    weights,
    input: graph.input.map(({ name }) => name),
    output: graph.output.map(({ name }) => name),
  };
}

export const decode = (bytes) => proto.onnx.ModelProto.decode(bytes);
export const encode = (model) => proto.onnx.ModelProto.encode(model).finish();
export const fingerprint = ({ text }) => sha256(new TextEncoder().encode(text));

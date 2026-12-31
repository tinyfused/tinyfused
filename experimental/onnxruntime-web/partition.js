// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';

export function partition(model, name, inputs, outputs) {
  const { graph, irVersion, opsetImport } = model;
  const info = new Map(
    [...graph.input, ...graph.output, ...graph.valueInfo].map((v) => [v.name, v]),
  );
  const needed = new Set(outputs);
  const node = [];
  for (let i = graph.node.length - 1; i >= 0; i--) {
    const op = graph.node[i];
    if (!op.output.some((x) => needed.has(x) && !inputs.includes(x))) continue;
    node.push(op);
    for (const x of op.input) needed.add(x);
  }
  const boundary = new Set([...inputs, ...outputs]);
  const part = {
    name,
    node: node.reverse(),
    input: inputs.map((x) => info.get(x)),
    output: outputs.map((x) => info.get(x)),
    valueInfo: graph.valueInfo.filter((x) => needed.has(x.name) && !boundary.has(x.name)),
    initializer: graph.initializer.filter((x) => needed.has(x.name)),
  };
  return proto.onnx.ModelProto.encode({ graph: part, irVersion, opsetImport }).finish();
}

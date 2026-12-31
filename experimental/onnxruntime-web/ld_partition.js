// SPDX-License-Identifier: MIT
import { partition } from './partition.js';

const samples = 510 * 480;

function check(valid) {
  if (!valid) throw Error('Unexpected Loudr-1 vocoder layout');
}

function output(node, type) {
  check(node?.opType === type && node.output.length === 1 && node.output[0]);
  return node.output[0];
}

function boundary(name, channels) {
  const dim = [1, channels, samples].map(dimValue => ({ dimValue }));
  return { name, type: { tensorType: { elemType: 1, shape: { dim } } } };
}

// The GPU scan replaces CumSum alone. Its input is the oscillator's phase
// increment. The tail still needs the original phase, noise and mel inputs.
export function split(model) {
  const { graph } = model;
  const inputs = graph.input.map(v => v.name);
  check(inputs.join() === 'mel,phase,noise');
  check(Number(graph.input[0].type.tensorType.shape.dim.at(-1).dimValue) === 510);
  check(Number(graph.input[2].type.tensorType.shape.dim.at(-1).dimValue) === samples);
  const frequency = output(graph.node[87], 'Resize');
  const delta = output(graph.node[91], 'Div');
  const scan = graph.node[93];
  const phase = output(scan, 'CumSum');
  check(scan.input[0] === delta && scan.attribute.every(a => Number(a.i) === 0));

  const valueInfo = [boundary(frequency, 1), boundary(delta, 9), boundary(phase, 9)];
  const source = { ...model, graph: { ...graph, valueInfo } };
  const osc = partition(source, 'osc', ['mel'], [frequency, delta]);
  const outputs = graph.output.map(v => v.name);
  const tail = partition(source, 'tail', [...inputs, frequency, phase], outputs);
  return { osc, tail, frequency, delta, phase };
}

// ref.js (tiny build) — the weight map only, copied verbatim from the lab's Moonshine ref.js (MIT) (weightMap; the
// plain-JS reference forward is not needed here: the tiny gate compares against stock ORT fp32, E436 / E437).
// Weights are located by GRAPH STRUCTURE (MatMul node name → its initializer; the Add after it → bias).
// SPDX-License-Identifier: MIT
import { listGraph, readInitializers } from './moont_onnx_tap.js';

export function weightMap(buf, prefix = '') {
  const g = listGraph(buf), initNames = new Set(g.inits.map((i) => i.name)), byOut = {}, mm = {};
  for (const n of g.nodes) for (const o of n.out) byOut[o] = n;
  const consumers = {}; for (const n of g.nodes) for (const i of n.in) (consumers[i] = consumers[i] || []).push(n);
  for (const n of g.nodes) {
    if (n.op !== 'MatMul' || !initNames.has(n.in[1])) continue;
    const key = n.name.replace(/^\//, '').replace(/^model\/decoder\//, '').replace(/\/MatMul$/, '');
    let bias = null; for (const c of consumers[n.out[0]] || []) if (c.op === 'Add') { const b = c.in.find((x) => x !== n.out[0] && initNames.has(x)); if (b) bias = b; }
    mm[key] = { w: n.in[1], b: bias };
  }
  const I = readInitializers(buf);
  const get = (name) => { const t = I[name]; if (!t) throw new Error('missing init ' + name); return t.data; };
  return { mm, I, get, inits: g.inits, inputs: g.inputs, outputs: g.outputs, nodes: g.nodes };
}

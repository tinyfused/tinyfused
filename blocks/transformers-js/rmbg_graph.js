// SPDX-License-Identifier: MIT
// rmbg_graph.js — the background-removal network of briaai/RMBG-1.4's ONNX export (an IS-Net: nested RSU U-Net
// blocks) as a program of tensor ops (tinyfused, MIT), compiled from the graph itself rather than from a fixed layout:
// every node on the path to the graph output is one of Conv 3 × 3 (group 1, stride 1 with padding = dilation, or the
// stride-2 stem), Relu, MaxPool 2 × 2 / 2 (end padding 1, floor), Concat (channels), Resize (linear, half_pixel, to
// the size of another tensor — its Shape → Gather → … plumbing is evaluated on the host), Add, Sigmoid; anything else
// throws, so the caller falls back to the original. Shapes are inferred on the host for one input size (batch 1).
// rmbg_ref.js interprets the program on the CPU (development only, not shipped).
import { f32Of, intsOf } from './onnx_graph.js';
import { withoutFloatCasts } from './vit_weights.js';

const bad = (what) => { throw new Error(`onnx: unexpected graph: ${what}`); };

/** ONNX graph → { input, output, nodes (those the output needs, in order), tensors (weights / constants) }. */
export function compileRmbg(graph) {
  const g = withoutFloatCasts(graph);
  if (g.inputs.length !== 1 || g.outputs.length < 1) bad(`inputs ${g.inputs} / outputs ${g.outputs}`);
  // the original returns every graph output: an export that declares side outputs (d2 … d6) → the original
  if (g.outputs.length > 1) bad(`${g.outputs.length} graph outputs (${g.outputs.join(', ')}): the accelerated model computes one`);
  const output = g.outputs[0], byOut = new Map();
  for (const n of g.nodes) for (const o of n.out) byOut.set(o, n);
  const consts = new Map([...g.inits, ...g.consts]);
  // the nodes the output needs
  const need = new Set(), stack = [output];
  while (stack.length) {
    const v = stack.pop(), n = byOut.get(v);
    if (!n || need.has(n)) continue;
    need.add(n); for (const i of n.in) if (i) stack.push(i);
  }
  const nodes = g.nodes.filter((n) => need.has(n) && n.op !== 'Constant');
  const OPS = new Set(['Conv', 'Relu', 'MaxPool', 'Concat', 'Resize', 'Add', 'Sigmoid', 'Shape', 'Gather', 'Unsqueeze', 'Slice', 'Cast', 'Squeeze', 'Identity']);
  for (const n of nodes) if (!OPS.has(n.op)) bad(`op ${n.op} (${n.name})`);
  return { input: g.inputs[0], output, outputs: [output], nodes, consts, convs: nodes.filter((n) => n.op === 'Conv').length };
}

const ints = (t) => (t.dtype === 7 || t.dtype === 6 ? intsOf(t) : Array.from(f32Of(t)));

/**
 * The tensor program for an H × W input (batch 1): { ops, shapes, flops }. Values are { C, H, W } tensors or int arrays
 * (the shape plumbing). Ops: conv { x, y, w, b, Cin, Cout, stride, dil, relu }, maxpool, concat { xs }, resize, add,
 * sigmoid — each { y } with its shape in `shapes`. A Relu that is its Conv's only reader is fused into it.
 */
export function rmbgProgram(R, H, W) {
  const shapes = new Map([[R.input, { C: 3, H, W }]]), intv = new Map(), ops = [];
  const readers = new Map();
  for (const n of R.nodes) for (const i of n.in) readers.set(i, (readers.get(i) ?? 0) + 1);
  const shapeOf = (v) => { const s = shapes.get(v); if (!s) bad(`${v} is not a computed tensor`); return s; };
  const intsOfV = (v) => { if (intv.has(v)) return intv.get(v); const t = R.consts.get(v); if (!t) bad(`${v} is not an integer value`); const a = ints(t); intv.set(v, a); return a; };
  const weight = (v) => { const t = R.consts.get(v); if (!t) bad(`${v} is not a weight`); return t; };
  let flops = 0;
  const fused = new Set();
  for (const n of R.nodes) {
    const a = n.attrs ?? {}, y = n.out[0];
    switch (n.op) {
      case 'Conv': {
        const x = shapeOf(n.in[0]), w = weight(n.in[1]), [Cout, Cin, kh, kw] = w.dims;
        const dil = (a.dilations ?? [1, 1]), st = (a.strides ?? [1, 1]), pads = a.pads ?? [0, 0, 0, 0];
        if (kh !== 3 || kw !== 3 || (a.group ?? 1) !== 1 || Cin !== x.C) bad(`${n.name}: kernel ${kh}×${kw}, group ${a.group}, Cin ${Cin} vs ${x.C}`);
        if (dil[0] !== dil[1] || st[0] !== st[1] || pads.some((p) => p !== pads[0]) || pads[0] !== dil[0] || (st[0] !== 1 && !(st[0] === 2 && dil[0] === 1))) bad(`${n.name}: dilations ${dil} strides ${st} pads ${pads}`);
        if (a.auto_pad && a.auto_pad !== 'NOTSET') bad(`${n.name}: auto_pad ${a.auto_pad}`);
        const s = st[0], d = dil[0], Ho = Math.floor((x.H + 2 * d - 2 * d - 1) / s) + 1, Wo = Math.floor((x.W + 2 * d - 2 * d - 1) / s) + 1;
        const relu = readers.get(y) === 1 && R.nodes.find((m) => m.op === 'Relu' && m.in[0] === y);
        const out = relu ? relu.out[0] : y;
        if (relu) fused.add(relu);
        const b = n.in[2] ? f32Of(weight(n.in[2])) : new Float32Array(Cout);
        ops.push({ op: 'conv', name: n.name, x: n.in[0], y: out, w, b, Cin, Cout, stride: s, dil: d, relu: !!relu });
        shapes.set(out, { C: Cout, H: Ho, W: Wo }); flops += 2 * Cout * Cin * 9 * Ho * Wo;
        break;
      }
      case 'Relu': {
        if (fused.has(n)) break;
        shapes.set(y, { ...shapeOf(n.in[0]) }); ops.push({ op: 'relu', x: n.in[0], y });
        break;
      }
      case 'MaxPool': {
        const x = shapeOf(n.in[0]), k = a.kernel_shape, st = a.strides, p = a.pads ?? [0, 0, 0, 0];
        if (String(k) !== '2,2' || String(st) !== '2,2' || (a.ceil_mode ?? 0) !== 0 || p[0] !== 0 || p[1] !== 0 || p[2] > 1 || p[3] > 1 || (a.dilations && String(a.dilations) !== '1,1')) bad(`${n.name}: MaxPool ${JSON.stringify(a)}`);
        const Ho = Math.floor((x.H + p[2] - 2) / 2) + 1, Wo = Math.floor((x.W + p[3] - 2) / 2) + 1;
        shapes.set(y, { C: x.C, H: Ho, W: Wo }); ops.push({ op: 'maxpool', x: n.in[0], y });
        break;
      }
      case 'Concat': {
        if (n.in.every((v) => shapes.has(v))) {
          if (a.axis !== 1) bad(`${n.name}: tensor Concat on axis ${a.axis}`);
          const ss = n.in.map(shapeOf);
          if (ss.some((s) => s.H !== ss[0].H || s.W !== ss[0].W)) bad(`${n.name}: Concat of ${ss.map((s) => `${s.H}×${s.W}`)}`);
          shapes.set(y, { C: ss.reduce((c, s) => c + s.C, 0), H: ss[0].H, W: ss[0].W }); ops.push({ op: 'concat', xs: [...n.in], y });
        } else intv.set(y, n.in.flatMap(intsOfV));
        break;
      }
      case 'Resize': {
        const x = shapeOf(n.in[0]);
        if ((a.mode ?? 'nearest') !== 'linear' || (a.coordinate_transformation_mode ?? 'half_pixel') !== 'half_pixel' || (a.antialias ?? 0) !== 0 || (a.exclude_outside ?? 0) !== 0) bad(`${n.name}: Resize ${JSON.stringify(a)}`);
        const sizes = n.in[3] ? intsOfV(n.in[3]) : null;
        if (!sizes || sizes.length !== 4 || sizes[0] !== 1 || sizes[1] !== x.C) bad(`${n.name}: sizes ${sizes}`);
        shapes.set(y, { C: x.C, H: sizes[2], W: sizes[3] }); ops.push({ op: 'resize', x: n.in[0], y });
        break;
      }
      case 'Add': {
        const s0 = shapeOf(n.in[0]), s1 = shapeOf(n.in[1]);
        if (s0.C !== s1.C || s0.H !== s1.H || s0.W !== s1.W) bad(`${n.name}: Add of different shapes`);
        shapes.set(y, { ...s0 }); ops.push({ op: 'add', a: n.in[0], b: n.in[1], y });
        break;
      }
      case 'Sigmoid': shapes.set(y, { ...shapeOf(n.in[0]) }); ops.push({ op: 'sigmoid', x: n.in[0], y }); break;
      case 'Identity': if (shapes.has(n.in[0])) bad(`${n.name}: Identity on a tensor`); intv.set(y, intsOfV(n.in[0])); break;
      // shape plumbing (integers, evaluated here)
      case 'Shape': { const s = shapeOf(n.in[0]); let v = [1, s.C, s.H, s.W]; if (a.start !== undefined || a.end !== undefined) v = v.slice(a.start ?? 0, a.end ?? 4); intv.set(y, v); break; }
      case 'Gather': {
        const d = intsOfV(n.in[0]), idx = intsOfV(n.in[1]), t = R.consts.get(n.in[1]);
        if ((a.axis ?? 0) !== 0) bad(`${n.name}: Gather axis ${a.axis}`);
        intv.set(y, idx.map((i) => d[i < 0 ? i + d.length : i])); if (t && t.dims.length === 0) intv.get(y).scalar = true;
        break;
      }
      case 'Unsqueeze': case 'Squeeze': case 'Cast': intv.set(y, [...intsOfV(n.in[0])]); break;
      case 'Slice': {
        const d = intsOfV(n.in[0]), st = intsOfV(n.in[1])[0], en = intsOfV(n.in[2])[0];
        const ax = n.in[3] ? intsOfV(n.in[3])[0] : 0, step = n.in[4] ? intsOfV(n.in[4])[0] : 1;
        if (ax !== 0 || step !== 1) bad(`${n.name}: Slice axis ${ax} step ${step}`);
        const L = d.length, cl = (v) => Math.max(0, Math.min(L, v < 0 ? v + L : v));
        intv.set(y, d.slice(cl(st), cl(en)));
        break;
      }
      default: bad(`op ${n.op}`);
    }
  }
  if (!shapes.has(R.output)) bad(`output ${R.output} not computed`);
  return { ops, shapes, flops, output: R.output, input: R.input };
}

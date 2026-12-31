// SPDX-License-Identifier: MIT
// dpt_weights.js — the DPT depth head of a Depth Anything (V1 / V2) ONNX export as plain arrays (tinyfused, MIT):
// reassemble (1×1 projections, ConvTranspose ×4 / ×2, identity, 3×3 stride-2 conv), the four 3×3 layerN_rn convs,
// the four fusion blocks (residual conv units, align_corners bilinear upsampling, 1×1 out_conv) and the output head
// (3×3 conv, upsampling to the patch-grid size × patch, 3×3 conv + ReLU, 1×1 conv + ReLU). Every node the recipe relies
// on is checked (op, kernel, stride, padding, groups, resize mode); a metric-depth head (Sigmoid · max_depth) or any
// other layout throws, so the caller falls back to the original pipeline.
// Layouts: conv weights [Cout, Cin, K, K] and ConvTranspose weights [Cin, Cout, s, s] exactly as stored in the graph.
import { intsOf } from './onnx_graph.js';
import { Graph, expect, withoutFloatCasts } from './vit_weights.js';

const ints = (a) => (a ? Array.from(a, Number) : a);
function conv(G, name, { k, stride = 1, pad = (k - 1) >> 1, bias = true, op = 'Conv' }) {
  const n = G.node(name, op), a = n.attrs ?? {};
  const w = G.tensor(n.in[1]), dims = ints(w.dims);
  expect(dims.length === 4 && dims[2] === k && dims[3] === k, `${name}: kernel ${dims} is not ${k}×${k}`);
  expect((a.group ?? 1) === 1 || Number(a.group) === 1, `${name}: grouped`);
  expect(!a.dilations || ints(a.dilations).every((d) => d === 1), `${name}: dilated`);
  expect(ints(a.strides ?? [1, 1]).every((s) => s === stride), `${name}: strides ${ints(a.strides)} ≠ ${stride}`);
  expect(ints(a.pads ?? [0, 0, 0, 0]).every((p) => p === pad), `${name}: pads ${ints(a.pads)} ≠ ${pad}`);
  expect(!a.auto_pad || a.auto_pad === 'NOTSET', `${name}: auto_pad ${a.auto_pad}`);
  expect(!a.output_padding || ints(a.output_padding).every((p) => p === 0), `${name}: output_padding`);
  expect(bias ? n.in.length === 3 && n.in[2] : n.in.length === 2 || !n.in[2], `${name}: bias ${bias ? 'missing' : 'unexpected'}`);
  const [co, ci] = op === 'ConvTranspose' ? [dims[1], dims[0]] : [dims[0], dims[1]];
  return { w: G.f32(n.in[1]), b: bias ? G.f32(n.in[2]) : null, co, ci, k, stride, pad, input: n.in[0] };
}
function upsample(G, name) {
  const n = G.node(name, 'Resize'), a = n.attrs ?? {};
  expect(a.mode === 'linear' && a.coordinate_transformation_mode === 'align_corners', `${name}: ${a.mode}/${a.coordinate_transformation_mode}, expected linear/align_corners`);
  const scales = n.in[2] && G.isConst(n.in[2]) ? Array.from(G.f32(n.in[2])) : null;
  return { scales: scales && scales.length ? scales : null };
}
const relu = (G, name, input) => { const n = G.node(name, 'Relu'); expect(n.in[0] === input, `${name} does not read ${input}`); return n.out[0]; };
const add = (G, name, a, b) => { const n = G.node(name, 'Add'); expect(n.in.length === 2 && n.in.includes(a) && n.in.includes(b), `${name} is not ${a} + ${b}`); return n.out[0]; };
function unit(G, p, input) {   // x + conv2(relu(conv1(relu(x))))
  const r0 = relu(G, `${p}/activation/Relu`, input);
  const conv1 = conv(G, `${p}/conv1/Conv`, { k: 3 });
  expect(conv1.input === r0, `${p}/conv1 input`);
  const r1 = relu(G, `${p}/activation_1/Relu`, G.node(`${p}/conv1/Conv`).out[0]);
  const conv2 = conv(G, `${p}/conv2/Conv`, { k: 3 });
  expect(conv2.input === r1, `${p}/conv2 input`);
  return { conv1, conv2, out: add(G, `${p}/Add`, G.node(`${p}/conv2/Conv`).out[0], input) };
}

/** extractDpt(graph, vit) → the head for extractVit()'s taps, or throws. `vit` gives E and the patch size. */
export function extractDpt(graph, vit) {
  const G = graph instanceof Graph ? graph : new Graph(withoutFloatCasts(graph));
  const p = '/depth_head';
  expect(vit.taps && vit.taps.length === 4, 'the encoder has no four taps');
  const norms = ['/norm', '/norm_1', '/norm_2', '/norm_3'];
  // each tap: Slice(norm output, start 1) (class token dropped) → Transpose → Reshape → projects.i
  for (let i = 0; i < 4; i++) {
    const sl = G.node(`/Slice_${i + 1}`, 'Slice');
    expect(sl.in[0] === G.node(`${norms[i]}/Add_1`).out[0], `/Slice_${i + 1} does not read ${norms[i]}`);
    const starts = intsOf(G.tensor(sl.in[1])), axes = intsOf(G.tensor(sl.in[3])), steps = sl.in[4] ? intsOf(G.tensor(sl.in[4])) : [1];
    expect(starts.join() === '1' && axes.join() === '1' && steps.join() === '1' && intsOf(G.tensor(sl.in[2]))[0] >= 2 ** 31 - 1, `/Slice_${i + 1} does not drop exactly the class token`);
  }
  const projects = [0, 1, 2, 3].map((i) => conv(G, `${p}/projects.${i}/Conv`, { k: 1, pad: 0 }));
  projects.forEach((c) => expect(c.ci === vit.E, `projects width ${c.ci} ≠ encoder width ${vit.E}`));
  const r0 = conv(G, `${p}/resize_layers.0/ConvTranspose`, { k: 4, stride: 4, pad: 0, op: 'ConvTranspose' });
  const r1 = conv(G, `${p}/resize_layers.1/ConvTranspose`, { k: 2, stride: 2, pad: 0, op: 'ConvTranspose' });
  const r3 = conv(G, `${p}/resize_layers.3/Conv`, { k: 3, stride: 2, pad: 1 });
  expect(!G.has(`${p}/resize_layers.2/Conv`) && !G.has(`${p}/resize_layers.2/ConvTranspose`), 'resize_layers.2 is not the identity');
  const resize = [{ kind: 'deconv', s: 4, ...r0 }, { kind: 'deconv', s: 2, ...r1 }, { kind: 'identity' }, { kind: 'down', ...r3 }];
  const rn = [1, 2, 3, 4].map((i) => conv(G, `${p}/layer${i}_rn/Conv`, { k: 3, bias: false }));
  const F = rn[0].co;
  expect(rn.every((c) => c.co === F), 'layerN_rn widths differ');
  // fusion: refinenet4 = unit2 only; refinenet3..1 = prev + unit1(layer), unit2, upsample, out_conv
  const fusion = [];
  for (let i = 1; i <= 4; i++) {
    const q = `${p}/refinenet${i}`, layer = G.node(`${p}/layer${i}_rn/Conv`).out[0];
    let unit1 = null, x = layer;
    if (i < 4) {
      unit1 = unit(G, `${q}/resConfUnit1`, layer);
      x = add(G, `${q}/Add`, G.node(`${p}/refinenet${i + 1}/out_conv/Conv`).out[0], unit1.out);
    }
    const unit2 = unit(G, `${q}/resConfUnit2`, x);
    const up = upsample(G, `${q}/Resize`);
    expect(G.node(`${q}/Resize`).in[0] === unit2.out, `${q}/Resize input`);
    expect(i === 1 ? up.scales && up.scales.join() === '1,1,2,2' : !up.scales, `${q}/Resize: ${i === 1 ? 'scale 2' : 'resize to the next level'} expected`);
    const out = conv(G, `${q}/out_conv/Conv`, { k: 1, pad: 0 });
    expect(out.input === G.node(`${q}/Resize`).out[0], `${q}/out_conv input`);
    fusion.push({ unit1, unit2, out });
  }
  const conv1 = conv(G, `${p}/output_conv1/Conv`, { k: 3 });
  expect(conv1.input === G.node(`${p}/refinenet1/out_conv/Conv`).out[0], 'output_conv1 input');
  upsample(G, `${p}/Resize`);
  // the head upsamples to the grid × patch size: /depth_head/Mul(_1) multiply the grid by a constant = the patch
  for (const m of [`${p}/Mul`, `${p}/Mul_1`]) expect(intsOf(G.tensor(G.split(G.node(m, 'Mul')).c)).join() === String(vit.patch.P), `${m} is not grid × patch ${vit.patch.P}`);
  const conv2 = conv(G, `${p}/output_conv2/output_conv2.0/Conv`, { k: 3 });
  relu(G, `${p}/output_conv2/output_conv2.1/Relu`, G.node(`${p}/output_conv2/output_conv2.0/Conv`).out[0]);
  const conv3 = conv(G, `${p}/output_conv2/output_conv2.2/Conv`, { k: 1, pad: 0 });
  const r = relu(G, `${p}/output_conv2/output_conv2.3/Relu`, G.node(`${p}/output_conv2/output_conv2.2/Conv`).out[0]);
  expect(conv3.co === 1, 'depth head has more than one output channel');
  // relative depth: ReLU (twice) then Squeeze straight into predicted_depth; a metric head (Sigmoid · max) differs
  const last = G.byOut.get('predicted_depth');
  expect(last && last.op === 'Squeeze', 'predicted_depth is not a Squeeze');
  const pre = G.byOut.get(last.in[0]);
  expect(pre && (pre.in[0] === r ? pre.op === 'Relu' : last.in[0] === r), 'predicted_depth is not ReLU(output_conv2)');
  expect(G.g.outputs.length === 1, `outputs ${G.g.outputs.map((o) => o.name ?? o)}`);
  return { E: vit.E, P: vit.patch.P, features: F, outCh: projects.map((c) => c.co), projects, resize, rn, fusion, head: { conv1, conv2, conv3 } };
}

/** Spatial sizes of every level for a gh × gw grid (what the graph's shape arithmetic produces). */
export function dptSizes(D, gh, gw) {
  const down = (n) => Math.floor((n + 2 - 3) / 2) + 1;
  const lv = [[4 * gh, 4 * gw], [2 * gh, 2 * gw], [gh, gw], [down(gh), down(gw)]];
  return { levels: lv, fused: [2 * lv[0][0], 2 * lv[0][1]], out: [D.P * gh, D.P * gw] };
}

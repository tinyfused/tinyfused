// SPDX-License-Identifier: MIT
// vit_weights.js — the ViT encoder of an ONNX export as plain arrays (tinyfused, MIT): patch embedding, class token,
// position table and how the graph resizes it, every block's weights, the final norm, and (Depth Anything) the block
// outputs the DPT head taps. Two export layouts, recognised by node names; every node a recipe relies on is checked
// (op type, constant values, the exact GELU), and anything unexpected throws, so the caller falls back to the original.
//   'hf'  transformers' Dinov2Model export (Xenova/dinov2-*): /encoder/layer.N/…, separate q / k / v MatMuls,
//         layer_scale1 / layer_scale2, final /layernorm.
//   'dav2' the Depth Anything V2 export (onnx-community/depth-anything-v2-*): /blocks.N/…, fused qkv MatMul, ls1 / ls2,
//         /norm … /norm_3 on the four tapped block outputs.
// Layouts returned: MatMul B matrices [K, N] row-major (the graph's own), q | k | v concatenated by columns; LayerScale
// folded into the output projection and fc2 (W · diag(λ), b · λ, exact in f32 up to one rounding).
import { f32Of } from './onnx_graph.js';

/** fp16 exports (keep-io-types conversion) wrap the graph inputs and outputs, and ops kept in f32 (the position-table
 *  Resize), in Cast nodes between f32 and f16. Those casts only change the storage precision, which the engine sets
 *  itself, so they are dropped and their two value names joined (onto the graph output's name where a cast produces
 *  one). Any other Cast (to an integer type …) stays, and a recipe that meets it fails as before. */
export function withoutFloatCasts(g) {
  const casts = g.nodes.filter((n) => n.op === 'Cast' && (n.attrs.to === 1 || n.attrs.to === 10));
  if (!casts.length) return g;
  const outs = new Set(g.outputs), alias = new Map();
  for (const c of casts) {
    if (outs.has(c.out[0])) alias.set(c.in[0], c.out[0]); else alias.set(c.out[0], c.in[0]);
  }
  const name = (v) => { for (let i = 0; i < 8 && alias.has(v); i++) v = alias.get(v); return v; };
  const nodes = g.nodes.filter((n) => !casts.includes(n)).map((n) => ({ ...n, in: n.in.map(name), out: n.out.map(name) }));
  return { ...g, nodes };
}
export class Graph {
  constructor(g) {
    this.g = g;
    this.byName = new Map(g.nodes.map((n) => [n.name, n]));
    this.byOut = new Map();
    for (const n of g.nodes) for (const o of n.out) this.byOut.set(o, n);
  }
  node(name, op) {
    const n = this.byName.get(name);
    if (!n) throw new Error(`onnx: node ${name} not found`);
    if (op && n.op !== op) throw new Error(`onnx: node ${name} is ${n.op}, expected ${op}`);
    return n;
  }
  has(name) { return this.byName.has(name); }
  /** The tensor behind a value name: an initializer, a Constant, or either through Identity nodes. */
  tensor(name) {
    for (let i = 0; i < 8; i++) {
      if (this.g.inits.has(name)) return this.g.inits.get(name);
      if (this.g.consts.has(name)) return this.g.consts.get(name);
      const n = this.byOut.get(name);
      if (!n || n.op !== 'Identity') break;
      name = n.in[0];
    }
    throw new Error(`onnx: ${name} is not a constant`);
  }
  isConst(name) { try { this.tensor(name); return true; } catch (_) { return false; } }
  f32(name) { return f32Of(this.tensor(name)); }
  /** The one constant input of a binary node (Add / Mul / Div …) and the other, computed input. */
  split(n) {
    const c = n.in.filter((x) => this.isConst(x));
    if (c.length !== 1) throw new Error(`onnx: node ${n.name} has ${c.length} constant inputs, expected 1`);
    return { c: c[0], x: n.in.find((x) => x !== c[0]) };
  }
  scalar(name) { const v = this.f32(name); if (v.length !== 1) throw new Error(`onnx: ${name} is not a scalar`); return v[0]; }
}

export const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
export function expect(cond, what) { if (!cond) throw new Error(`onnx: unexpected graph: ${what}`); }

/** A decomposed LayerNorm with prefix p (…/ReduceMean, /Sub, /Pow 2, /ReduceMean_1, /Add eps, /Sqrt, /Div, /Mul γ,
 *  /Add_1 β): { g, b, eps, input }. A norm whose statistics the exporter shares with another one reads `Div` from it. */
export function layerNorm(G, p) {
  const mul = G.node(`${p}/Mul`, 'Mul'), add1 = G.node(`${p}/Add_1`, 'Add');
  const { c: gName, x: divOut } = G.split(mul);
  const { c: bName } = G.split(add1);
  const div = G.byOut.get(divOut);
  expect(div && div.op === 'Div', `${p}/Mul does not follow a Div`);
  const sub = G.byOut.get(div.in[0]), sqrt = G.byOut.get(div.in[1]);
  expect(sub && sub.op === 'Sub' && sqrt && sqrt.op === 'Sqrt', `${p}: Div(Sub, Sqrt)`);
  const addEps = G.byOut.get(sqrt.in[0]);
  expect(addEps && addEps.op === 'Add', `${p}: Sqrt(Add(eps))`);
  const eps = G.scalar(G.split(addEps).c);
  const pow = G.byOut.get(G.byOut.get(G.split(addEps).x).in[0]);
  expect(pow && pow.op === 'Pow' && near(G.scalar(G.split(pow).c), 2), `${p}: variance is not Pow 2`);
  return { g: G.f32(gName), b: G.f32(bName), eps, input: sub.in[0] };
}
/** MatMul (x · W) followed by Add (bias): { w [K, N], b, K, N, input }. */
export function linear(G, mm, add) {
  const m = G.node(mm, 'MatMul'), a = G.node(add, 'Add');
  const wT = G.tensor(m.in[1]);
  expect(wT.dims.length === 2, `${mm} weight is ${wT.dims.length}-D`);
  expect(a.in.includes(m.out[0]), `${add} does not add to ${mm}`);
  const b = G.f32(G.split(a).c);
  expect(b.length === wT.dims[1], `${add} bias length`);
  return { w: f32Of(wT), b, K: wT.dims[0], N: wT.dims[1], input: m.in[0], output: a.out[0] };
}
/** The exact-erf GELU of a block (x · 0.5 · (1 + erf(x / √2))), checked node by node. */
export function checkGelu(G, p) {
  const div = G.node(`${p}/Div`, 'Div'), erf = G.node(`${p}/Erf`, 'Erf'), add = G.node(`${p}/Add`, 'Add');
  const mul = G.node(`${p}/Mul`, 'Mul'), mul1 = G.node(`${p}/Mul_1`, 'Mul');
  // fp16 exports store √2 as the nearest half, 1.4140625 (|Δ| 2^-12 relative, below the f16 math it feeds)
  const sqrt2 = G.scalar(G.split(div).c);
  expect(near(sqrt2, Math.SQRT2, 1e-6) || sqrt2 === 1.4140625, `${p}: GELU divides by √2`);
  expect(erf.in[0] === div.out[0] && near(G.scalar(G.split(add).c), 1), `${p}: 1 + erf`);
  expect(mul.in.includes(add.out[0]) && near(G.scalar(G.split(mul1).c), 0.5), `${p}: 0.5 · x · (1 + erf)`);
  return { input: div.in[0], output: mul1.out[0] };
}
function fold(lin, lambda) {
  const { w, b, K, N } = lin;
  expect(lambda.length === N, 'LayerScale length');
  const w2 = new Float32Array(w.length), b2 = new Float32Array(N);
  for (let k = 0; k < K; k++) for (let n = 0; n < N; n++) w2[k * N + n] = w[k * N + n] * lambda[n];
  for (let n = 0; n < N; n++) b2[n] = b[n] * lambda[n];
  return { w: w2, b: b2 };
}
/** Resize attributes the engines implement: linear / cubic (a = −0.75), half_pixel or align_corners. */
function resizeSpec(G, n) {
  const mode = n.attrs.mode ?? 'nearest', ctm = n.attrs.coordinate_transformation_mode ?? 'half_pixel';
  const a = n.attrs.cubic_coeff_a ?? -0.75, excl = n.attrs.exclude_outside ?? 0, aa = n.attrs.antialias ?? 0;
  expect(mode === 'linear' || mode === 'cubic', `${n.name} mode ${mode}`);
  expect(ctm === 'half_pixel' || ctm === 'align_corners', `${n.name} coordinate_transformation_mode ${ctm}`);
  expect(excl === 0 && aa === 0 && (mode !== 'cubic' || near(a, -0.75)), `${n.name} cubic options`);
  const scales = n.in[2] && G.isConst(n.in[2]) ? Array.from(G.f32(n.in[2])) : null;
  const sizes = n.in[3] && G.isConst(n.in[3]) ? Array.from(G.tensor(n.in[3]).data, Number) : null;
  return { mode, ctm, scales: scales && scales.length ? scales : null, sizes: sizes && sizes.length ? sizes : null };
}

function block(G, i, names) {
  const L = names(i);
  const ln1 = layerNorm(G, L.norm1), ln2 = layerNorm(G, L.norm2);
  let qkv;
  if (L.qkv) qkv = linear(G, `${L.qkv}/MatMul`, `${L.qkv}/Add`);
  else {
    const q = linear(G, `${L.q}/MatMul`, `${L.q}/Add`), k = linear(G, `${L.k}/MatMul`, `${L.k}/Add`), v = linear(G, `${L.v}/MatMul`, `${L.v}/Add`);
    expect(q.input === k.input && k.input === v.input, `block ${i}: q / k / v read different inputs`);
    const E = q.K, w = new Float32Array(E * 3 * E);
    for (let r = 0; r < E; r++) { w.set(q.w.subarray(r * E, r * E + E), r * 3 * E); w.set(k.w.subarray(r * E, r * E + E), r * 3 * E + E); w.set(v.w.subarray(r * E, r * E + E), r * 3 * E + 2 * E); }
    const b = new Float32Array(3 * E); b.set(q.b, 0); b.set(k.b, E); b.set(v.b, 2 * E);
    qkv = { w, b, K: E, N: 3 * E, input: q.input };
  }
  expect(qkv.input === `${L.norm1}/Add_1_output_0`, `block ${i}: qkv does not read norm1`);
  const o = linear(G, `${L.o}/MatMul`, `${L.o}/Add`), fc1 = linear(G, `${L.fc1}/MatMul`, `${L.fc1}/Add`), fc2 = linear(G, `${L.fc2}/MatMul`, `${L.fc2}/Add`);
  const gelu = checkGelu(G, L.act);
  expect(gelu.input === fc1.output && fc2.input === gelu.output, `block ${i}: fc1 → GELU → fc2`);
  const ls1 = G.node(`${L.ls1}/Mul`, 'Mul'), ls2 = G.node(`${L.ls2}/Mul`, 'Mul');
  expect(ls1.in.includes(o.output) && ls2.in.includes(fc2.output), `block ${i}: LayerScale follows the projections`);
  const sm = G.node(`${L.attn}/Softmax`, 'Softmax');
  expect([-1, 3].includes(sm.attrs.axis ?? -1), `block ${i}: softmax axis ${sm.attrs.axis} (the key axis of [B, H, S, S] is -1 or 3)`);
  const E = qkv.K;
  expect(qkv.N === 3 * E && o.K === E && o.N === E && fc1.K === E && fc2.N === E && fc2.K === fc1.N, `block ${i}: shapes`);
  return { ln1, ln2, qkv, o: fold(o, G.f32(G.split(ls1).c)), fc1, fc2: fold(fc2, G.f32(G.split(ls2).c)), ffn: fc1.N, eps: ln1.eps };
}

/** The attention scale of block 0 (both recipes check every block's Softmax; the scale is read from block 0). */
function attnScale(G, recipe, E, heads) {
  if (recipe === 'hf') {
    const div = G.node('/encoder/layer.0/attention/attention/Div', 'Div');
    return 1 / G.scalar(G.split(div).c);
  }
  const mul = G.node('/blocks.0/attn/Mul', 'Mul');
  return G.scalar(G.split(mul).c);
}

/**
 * @param graph readModel() of the export
 * @param {{ heads?: number }} cfg heads from config.json when the graph cannot say (hf: num_attention_heads)
 */
export function extractVit(graph, cfg = {}) {
  graph = withoutFloatCasts(graph);
  const G = new Graph(graph);
  const recipe = G.has('/blocks.0/attn/qkv/MatMul') ? 'dav2' : G.has('/encoder/layer.0/attention/attention/query/MatMul') ? 'hf' : null;
  if (!recipe) throw new Error('onnx: not a known ViT export (no /blocks.0/attn/qkv or /encoder/layer.0/attention)');
  const names = recipe === 'hf'
    ? (i) => { const p = `/encoder/layer.${i}`; return { norm1: `${p}/norm1`, norm2: `${p}/norm2`, q: `${p}/attention/attention/query`, k: `${p}/attention/attention/key`, v: `${p}/attention/attention/value`, o: `${p}/attention/output/dense`, fc1: `${p}/mlp/fc1`, fc2: `${p}/mlp/fc2`, act: `${p}/mlp/activation`, ls1: `${p}/layer_scale1`, ls2: `${p}/layer_scale2`, attn: `${p}/attention/attention` }; }
    : (i) => { const p = `/blocks.${i}`; return { norm1: `${p}/norm1`, norm2: `${p}/norm2`, qkv: `${p}/attn/qkv`, o: `${p}/attn/proj`, fc1: `${p}/mlp/fc1`, fc2: `${p}/mlp/fc2`, act: `${p}/mlp/act`, ls1: `${p}/ls1`, ls2: `${p}/ls2`, attn: `${p}/attn` }; };
  let depth = 0;
  while (G.has(`${names(depth).fc2}/MatMul`)) depth++;
  expect(depth > 0, 'no blocks');
  const blocks = [];
  for (let i = 0; i < depth; i++) blocks.push(block(G, i, names));
  const E = blocks[0].qkv.K;
  // patch embedding: the graph's only 4-D-weight Conv reading pixel_values
  const conv = graph.nodes.find((n) => n.op === 'Conv' && n.in[0] === 'pixel_values');
  expect(conv, 'patch embedding Conv on pixel_values');
  const pw = G.tensor(conv.in[1]), P = pw.dims[2];
  expect(pw.dims.length === 4 && pw.dims[0] === E && pw.dims[3] === P && (conv.attrs.strides ?? []).every((s) => s === P), 'patch Conv is P×P stride P');
  expect(!(conv.attrs.pads ?? []).some(Boolean) && (conv.attrs.group ?? 1) === 1, 'patch Conv has no padding / groups');
  const patch = { w: f32Of(pw), b: G.f32(conv.in[2]), P, C: pw.dims[1] };
  // class token + position embedding: Add(Concat(cls, patches), Concat(posCls, resized patch table))
  const resize = G.node(recipe === 'hf' ? '/embeddings/Resize' : '/Resize', 'Resize');
  expect(resize, 'position-embedding Resize');
  const rs = resizeSpec(G, resize);
  let table, n0, posCls, cls;
  if (recipe === 'hf') {
    const t = G.tensor(G.node('/embeddings/Reshape_1', 'Reshape').in[0]);
    n0 = Math.round(Math.sqrt(t.dims[1])); expect(n0 * n0 === t.dims[1] && t.dims[2] === E, 'hf position table [1, n0², E]');
    const src = f32Of(t); table = new Float32Array(E * n0 * n0);   // [n0², E] → [E, n0, n0] (the Resize input layout)
    for (let p = 0; p < n0 * n0; p++) for (let e = 0; e < E; e++) table[e * n0 * n0 + p] = src[p * E + e];
    const cat4 = G.node('/embeddings/Concat_4', 'Concat');
    posCls = G.f32(cat4.in[0]);
    cls = G.f32('embeddings.cls_token');
  } else {
    const t = G.tensor(resize.in[0]);
    expect(t.dims.length === 4 && t.dims[1] === E && t.dims[2] === t.dims[3], 'dav2 position table [1, E, n0, n0]');
    n0 = t.dims[2]; table = f32Of(t);
    posCls = G.f32(G.node('/Concat_6', 'Concat').in[0]);
    cls = G.f32(G.node('/Expand', 'Expand').in[0]);
  }
  expect(posCls.length === E && cls.length === E, 'class token / class position length');
  // final norm (hf: /layernorm on the last block; dav2: /norm … /norm_3 on the tapped blocks, one γ / β)
  let norm, taps = null;
  if (recipe === 'hf') norm = layerNorm(G, '/layernorm');
  else {
    taps = [];
    for (const p of ['/norm', '/norm_1', '/norm_2', '/norm_3']) {
      const ln = layerNorm(G, p);
      const m = /^\/blocks\.(\d+)\/Add_1_output_0$/.exec(ln.input);
      expect(m, `${p} reads ${ln.input}, not a block output`);
      taps.push(Number(m[1]));
      norm = norm ?? ln;
      expect(ln.g.every((v, i) => v === norm.g[i]) && ln.b.every((v, i) => v === norm.b[i]), `${p} shares the first norm's γ / β`);
    }
  }
  const heads = cfg.heads ?? E / 64;
  expect(Number.isInteger(heads) && E % heads === 0 && [32, 48, 64, 80, 96, 128].includes(E / heads), `heads ${heads} for width ${E}`);
  return {
    recipe, E, heads, headDim: E / heads, depth, ffn: blocks[0].ffn, eps: blocks[0].eps, scale: attnScale(G, recipe, E, heads),
    patch, cls, pos: { cls: posCls, table, n0, resize: rs }, blocks, norm: { g: norm.g, b: norm.b, eps: norm.eps }, taps,
  };
}

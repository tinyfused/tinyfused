// SPDX-License-Identifier: MIT
// clip_weights.js — the CLIP and SigLIP vision towers of transformers.js's ONNX exports as plain arrays (tinyfused,
// MIT), in the layout extractVit() returns (vit_gpu.js / vit_ref.js run both), plus what the two families add:
//   'clip'   (Xenova/clip-vit-*, onnx/vision_model*.onnx): class token, a FIXED position table (Gather of
//            position_ids, no Resize: one input size), pre_layrnorm, pre-norm blocks with the activation the graph
//            spells (quick_gelu x·σ(1.702x), exact-erf GELU or tanh GELU, detected node by node), post_layernorm on
//            the class row, visual_projection (no bias) → image_embeds.
//   'siglip' (Xenova/siglip-base-patch16-*, onnx/vision_model*.onnx): no class token, fixed position table, tanh-GELU
//            blocks, post_layernorm on every token (last_hidden_state) and the multi-head attention-pooling head
//            (probe query, nn.MultiheadAttention in_proj / out_proj, LayerNorm, MLP, residual) → pooler_output.
// Every node a recipe relies on is checked (op, constants, wiring) and the graph's own outputs are mapped to what
// produces them; anything unexpected throws, so the caller falls back to the original.
import { f32Of, intsOf } from './onnx_graph.js';
import { Graph, checkGelu, expect, layerNorm, linear, near, withoutFloatCasts } from './vit_weights.js';
import { f16round } from './webgpu_core/common.mjs';

/** A constant as the f32 export stores it, or (fp16 exports) its nearest half: the kernels use the f32 value. */
const isConst = (v, ref) => near(v, ref, 1e-6) || v === f16round(ref);

const V = '/vision_model';

/** The block activation at prefix p (…/mlp/activation_fn): { act, input, output }. */
export function blockActivation(G, p) {
  if (G.has(`${p}/Sigmoid`)) {   // quick_gelu: Mul(x, 1.702) → Sigmoid → Mul_1(x, σ)
    const m = G.node(`${p}/Mul`, 'Mul'), sg = G.node(`${p}/Sigmoid`, 'Sigmoid'), m1 = G.node(`${p}/Mul_1`, 'Mul');
    const { c, x } = G.split(m);
    expect(isConst(G.scalar(c), 1.702), `${p}: quick_gelu factor ${G.scalar(c)}`);
    expect(sg.in[0] === m.out[0] && m1.in.includes(x) && m1.in.includes(sg.out[0]), `${p}: x · sigmoid(1.702 x)`);
    return { act: 'quick_gelu', input: x, output: m1.out[0] };
  }
  if (G.has(`${p}/Tanh`)) {   // tanh GELU: 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))
    const mul = G.node(`${p}/Mul`, 'Mul'), m1 = G.node(`${p}/Mul_1`, 'Mul'), m2 = G.node(`${p}/Mul_2`, 'Mul'), add = G.node(`${p}/Add`, 'Add');
    const m3 = G.node(`${p}/Mul_3`, 'Mul'), th = G.node(`${p}/Tanh`, 'Tanh'), a1 = G.node(`${p}/Add_1`, 'Add'), m4 = G.node(`${p}/Mul_4`, 'Mul'), m5 = G.node(`${p}/Mul_5`, 'Mul');
    const x = mul.in[0];
    expect(mul.in[1] === x && m1.in.includes(x) && m1.in.includes(mul.out[0]), `${p}: x³`);
    expect(m2.in.includes(m1.out[0]) && isConst(G.scalar(G.split(m2).c), 0.044715), `${p}: 0.044715 x³`);
    expect(add.in.includes(x) && add.in.includes(m2.out[0]), `${p}: x + 0.044715 x³`);
    expect(m3.in.includes(add.out[0]) && isConst(G.scalar(G.split(m3).c), Math.sqrt(2 / Math.PI)), `${p}: √(2/π)`);
    expect(th.in[0] === m3.out[0] && a1.in.includes(th.out[0]) && near(G.scalar(G.split(a1).c), 1), `${p}: 1 + tanh`);
    expect(m4.in.includes(x) && m4.in.includes(a1.out[0]) && m5.in.includes(m4.out[0]) && near(G.scalar(G.split(m5).c), 0.5), `${p}: 0.5 · x · (1 + tanh)`);
    return { act: 'gelu_tanh', input: x, output: m5.out[0] };
  }
  if (G.has(`${p}/Erf`)) { const r = checkGelu(G, p); return { act: 'gelu', ...r }; }
  throw new Error(`onnx: unexpected graph: ${p} is not quick_gelu, tanh GELU or erf GELU`);
}

/** The scale an attention block applies (CLIP: to q after q_proj; SigLIP: to the scores) — one constant Mul. */
function attnScale(G, p, arch, q) {
  const mul = G.node(`${p}/Mul`, 'Mul');
  const { c, x } = G.split(mul);
  if (arch === 'clip') expect(x === q.output, `${p}/Mul scales q`);
  else expect(G.byOut.get(x)?.op === 'MatMul', `${p}/Mul scales q · kᵀ`);
  return G.scalar(c);
}

function block(G, i, arch) {
  const p = `${V}/encoder/layers.${i}`;
  const ln1 = layerNorm(G, `${p}/layer_norm1`), ln2 = layerNorm(G, `${p}/layer_norm2`);
  const q = linear(G, `${p}/self_attn/q_proj/MatMul`, `${p}/self_attn/q_proj/Add`), k = linear(G, `${p}/self_attn/k_proj/MatMul`, `${p}/self_attn/k_proj/Add`), v = linear(G, `${p}/self_attn/v_proj/MatMul`, `${p}/self_attn/v_proj/Add`);
  expect(q.input === `${p}/layer_norm1/Add_1_output_0` && k.input === q.input && v.input === q.input, `block ${i}: q / k / v read layer_norm1`);
  const E = q.K, w = new Float32Array(E * 3 * E);
  for (let r = 0; r < E; r++) { w.set(q.w.subarray(r * E, r * E + E), r * 3 * E); w.set(k.w.subarray(r * E, r * E + E), r * 3 * E + E); w.set(v.w.subarray(r * E, r * E + E), r * 3 * E + 2 * E); }
  const b = new Float32Array(3 * E); b.set(q.b, 0); b.set(k.b, E); b.set(v.b, 2 * E);
  const o = linear(G, `${p}/self_attn/out_proj/MatMul`, `${p}/self_attn/out_proj/Add`);
  const fc1 = linear(G, `${p}/mlp/fc1/MatMul`, `${p}/mlp/fc1/Add`), fc2 = linear(G, `${p}/mlp/fc2/MatMul`, `${p}/mlp/fc2/Add`);
  const act = blockActivation(G, `${p}/mlp/activation_fn`);
  expect(act.input === fc1.output && fc2.input === act.output, `block ${i}: fc1 → activation → fc2`);
  const add = G.node(`${p}/Add`, 'Add'), add1 = G.node(`${p}/Add_1`, 'Add');
  expect(add.in.includes(o.output) && ln2.input === add.out[0] && add1.in.includes(add.out[0]) && add1.in.includes(fc2.output), `block ${i}: residuals`);
  const sm = G.node(`${p}/self_attn/Softmax`, 'Softmax');
  expect([-1, 2, 3].includes(sm.attrs.axis ?? -1), `block ${i}: softmax axis ${sm.attrs.axis}`);
  expect(o.K === E && o.N === E && fc1.K === E && fc2.N === E && fc2.K === fc1.N, `block ${i}: shapes`);
  return { ln1, ln2, qkv: { w, b, K: E, N: 3 * E, input: q.input }, o, fc1, fc2, ffn: fc1.N, eps: ln1.eps, act: act.act, scale: attnScale(G, `${p}/self_attn`, G.arch, q), input: ln1.input, output: add1.out[0] };
}

/** The fixed position table: Gather(table, position_ids = 0 … n − 1) → [n, E]. */
function positions(G, E) {
  const ga = G.node(`${V}/embeddings/position_embedding/Gather`, 'Gather');
  const t = G.tensor(ga.in[0]);
  expect(t.dims.length === 2 && t.dims[1] === E, `position table dims [${t.dims}]`);
  const ids = intsOf(G.tensor(ga.in[1]));
  expect(ids.length === t.dims[0] && ids.every((v, i) => v === i), 'position_ids are 0 … n − 1');
  return { rows: t.dims[0], table: f32Of(t) };
}
const transpose = (w, R, C) => { const o = new Float32Array(R * C); for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) o[c * R + r] = w[r * C + c]; return o; };

/** The SigLIP attention-pooling head: probe, in_proj (q | k | v rows of [3E, E]), out_proj (Gemm transB), LN, MLP. */
function mapHead(G, E, last) {
  const H = `${V}/head`;
  const probe = G.f32(G.node(`${H}/Expand`, 'Expand').in[0]);
  expect(probe.length === E, 'head probe [1, 1, E]');
  const wName = G.node(`${H}/attention/Slice_1`, 'Slice').in[0], bName = G.node(`${H}/attention/Slice_3`, 'Slice').in[0];
  expect(G.node(`${H}/attention/Slice_2`, 'Slice').in[0] === wName && G.node(`${H}/attention/Slice_4`, 'Slice').in[0] === bName, 'q / k / v slice one in_proj');
  const inW = G.tensor(wName), inB = G.f32(bName);
  expect(inW.dims[0] === 3 * E && inW.dims[1] === E && inB.length === 3 * E, 'in_proj [3E, E]');
  const gemm = G.node(`${H}/attention/Gemm`, 'Gemm');
  expect((gemm.attrs.transB ?? 0) === 1 && (gemm.attrs.transA ?? 0) === 0 && near(gemm.attrs.alpha ?? 1, 1) && near(gemm.attrs.beta ?? 1, 1), 'out_proj Gemm (transB)');
  const ow = G.tensor(gemm.in[1]);
  expect(ow.dims[0] === E && ow.dims[1] === E, 'out_proj [E, E]');
  // attention scale: q / √d (Div) before q · kᵀ; the head reads the post-layernorm tokens
  const div = G.node(`${H}/attention/Div_1`, 'Div');
  const scale = 1 / G.scalar(G.split(div).c);
  expect(G.node(`${H}/attention/Softmax`, 'Softmax'), 'head softmax');
  const ln = layerNorm(G, `${H}/layernorm`);
  const fc1 = linear(G, `${H}/mlp/fc1/MatMul`, `${H}/mlp/fc1/Add`), fc2 = linear(G, `${H}/mlp/fc2/MatMul`, `${H}/mlp/fc2/Add`);
  const act = blockActivation(G, `${H}/mlp/activation_fn`);
  expect(act.input === fc1.output && fc2.input === act.output && fc1.input === `${H}/layernorm/Add_1_output_0`, 'head: layernorm → fc1 → act → fc2');
  const add = G.node(`${H}/Add`, 'Add');
  expect(add.in.includes(fc2.output) && add.in.includes(ln.input), 'head: residual = attention + mlp');
  // keys / values are projected from the post-layernorm tokens
  const postOut = G.node(`${V}/post_layernorm/Add_1`, 'Add').out[0];
  expect(G.g.nodes.some((n) => n.op === 'MatMul' && n.name.startsWith(`${H}/attention/`) && G.byOut.get(n.in[0])?.op === 'Transpose' && G.byOut.get(G.byOut.get(n.in[0]).in[0])?.in?.includes(postOut)) || G.g.nodes.some((n) => n.name.startsWith(`${H}/attention/`) && n.in.includes(postOut)), 'head reads post_layernorm');
  const take = G.node(`${H}/Gather_1`, 'Gather');
  expect(take.in[0] === add.out[0] && (take.attrs.axis ?? 0) === 1 && intsOf(G.tensor(take.in[1]))[0] === 0, 'head: token 0');
  expect(G.node(`${H}/attention/MatMul`, 'MatMul').in.some((x) => G.byOut.get(x)?.op === 'Transpose'), 'head k projection');
  void last;
  const w = f32Of(inW);   // [3E, E] rows = outputs → [K = E, N] column blocks
  const wq = transpose(w.subarray(0, E * E), E, E), wkv = new Float32Array(E * 2 * E);
  const wk = transpose(w.subarray(E * E, 2 * E * E), E, E), wv = transpose(w.subarray(2 * E * E), E, E);
  for (let r = 0; r < E; r++) { wkv.set(wk.subarray(r * E, r * E + E), r * 2 * E); wkv.set(wv.subarray(r * E, r * E + E), r * 2 * E + E); }
  // the query is the same for every image: probe · Wq + bq, once (f64)
  const q = new Float32Array(E);
  for (let n = 0; n < E; n++) { let s = inB[n]; for (let kk = 0; kk < E; kk++) s += probe[kk] * wq[kk * E + n]; q[n] = s; }
  return { kind: 'map', q, wkv, bkv: inB.slice(E), wo: transpose(f32Of(ow), E, E), bo: G.f32(gemm.in[2]), scale, ln: { g: ln.g, b: ln.b, eps: ln.eps }, fc1, fc2, act: act.act, ffn: fc1.N, output: take.out[0] };
}

/**
 * @param graph readModel() of onnx/vision_model[_fp16].onnx
 * @param {{ heads?: number }} cfg vision_config.num_attention_heads (checked against the attention scale)
 */
export function extractClipVision(graph, cfg = {}) {
  graph = withoutFloatCasts(graph);
  const G = new Graph(graph);
  if (!G.has(`${V}/encoder/layers.0/self_attn/q_proj/MatMul`)) throw new Error('onnx: not a CLIP / SigLIP vision export (no /vision_model/encoder/layers.0/self_attn)');
  const arch = G.has(`${V}/head/attention/Gemm`) ? 'siglip' : G.has(`${V}/pre_layrnorm/Add_1`) ? 'clip' : null;
  if (!arch) throw new Error('onnx: neither a CLIP (pre_layrnorm) nor a SigLIP (attention-pooling head) vision tower');
  G.arch = arch;
  let depth = 0;
  while (G.has(`${V}/encoder/layers.${depth}/mlp/fc2/MatMul`)) depth++;
  expect(depth > 0, 'no blocks');
  const blocks = [];
  for (let i = 0; i < depth; i++) blocks.push(block(G, i, arch));
  for (let i = 1; i < depth; i++) expect(blocks[i].input === blocks[i - 1].output, `block ${i} reads block ${i - 1}`);
  const E = blocks[0].qkv.K, act = blocks[0].act, scale = blocks[0].scale;
  expect(blocks.every((b) => b.act === act && b.ffn === blocks[0].ffn && near(b.scale, scale)), 'one activation, width and scale for every block');
  // patch embedding: the Conv on pixel_values, P × P stride P, no padding (CLIP: no bias)
  const conv = graph.nodes.find((n) => n.op === 'Conv' && n.in[0] === 'pixel_values');
  expect(conv, 'patch embedding Conv on pixel_values');
  const pw = G.tensor(conv.in[1]), P = pw.dims[2];
  expect(pw.dims.length === 4 && pw.dims[0] === E && pw.dims[3] === P && (conv.attrs.strides ?? []).every((s) => s === P), 'patch Conv is P×P stride P');
  expect(!(conv.attrs.pads ?? []).some(Boolean) && (conv.attrs.group ?? 1) === 1 && ['NOTSET', 'VALID', undefined].includes(conv.attrs.auto_pad), 'patch Conv has no padding / groups');
  const patch = { w: f32Of(pw), b: conv.in[2] ? G.f32(conv.in[2]) : new Float32Array(E), P, C: pw.dims[1] };
  const pos = positions(G, E);
  let cls = null, posCls = null, n;
  if (arch === 'clip') {
    cls = G.f32(G.node(`${V}/embeddings/Expand`, 'Expand').in[0]);
    expect(cls.length === E, 'class_embedding [E]');
    posCls = pos.table.slice(0, E); n = pos.rows - 1;
  } else n = pos.rows;
  const n0 = Math.round(Math.sqrt(n));
  expect(n0 * n0 === n, `position table of ${pos.rows} rows is not ${arch === 'clip' ? '1 + ' : ''}a square grid`);
  const table = new Float32Array(E * n);   // [n, E] → planes [E, n0, n0] (the layout positionTable reads)
  const off = arch === 'clip' ? E : 0;
  for (let p = 0; p < n; p++) for (let e = 0; e < E; e++) table[e * n + p] = pos.table[off + p * E + e];
  const embAdd = G.node(`${V}/embeddings/Add`, 'Add');
  let preNorm = null, norm = null, head = null;
  const outputs = [], last = blocks[depth - 1].output;
  if (arch === 'clip') {
    const pre = layerNorm(G, `${V}/pre_layrnorm`);
    expect(pre.input === embAdd.out[0] && blocks[0].input === `${V}/pre_layrnorm/Add_1_output_0`, 'embeddings → pre_layrnorm → block 0');
    preNorm = { g: pre.g, b: pre.b, eps: pre.eps };
    const post = layerNorm(G, `${V}/post_layernorm`);
    const take = G.byOut.get(post.input);
    expect(take && take.op === 'Gather' && take.in[0] === last && (take.attrs.axis ?? 0) === 1 && intsOf(G.tensor(take.in[1]))[0] === 0, 'post_layernorm reads the class row of the last block');
    norm = { g: post.g, b: post.b, eps: post.eps };
    const proj = G.has('/visual_projection/MatMul') ? G.node('/visual_projection/MatMul', 'MatMul') : null;
    if (proj) expect(proj.in[0] === G.node(`${V}/post_layernorm/Add_1`, 'Add').out[0], 'visual_projection reads post_layernorm');
    const pt = proj ? G.tensor(proj.in[1]) : null;
    head = { kind: 'clip', proj: pt ? { w: f32Of(pt), K: pt.dims[0], N: pt.dims[1] } : null };
    for (const o of graph.outputs) {
      const src = G.byOut.get(o);
      if (proj && src === proj) outputs.push({ name: o, kind: 'image_embeds' });
      else if (src && src === G.byOut.get(last)) outputs.push({ name: o, kind: 'last_hidden_state_raw' });
      else if (src && src.name === `${V}/post_layernorm/Add_1`) outputs.push({ name: o, kind: 'pooler_output' });
      else throw new Error(`onnx: unexpected graph: output ${o} (produced by ${src?.name ?? 'nothing'})`);
    }
  } else {
    expect(blocks[0].input === embAdd.out[0], 'embeddings → block 0');
    const post = layerNorm(G, `${V}/post_layernorm`);
    expect(post.input === last, 'post_layernorm reads the last block');
    norm = { g: post.g, b: post.b, eps: post.eps };
    head = mapHead(G, E, last);
    for (const o of graph.outputs) {
      const src = G.byOut.get(o);
      if (src && src.name === `${V}/post_layernorm/Add_1`) outputs.push({ name: o, kind: 'last_hidden_state' });
      else if (src && src.name === `${V}/head/Gather_1`) outputs.push({ name: o, kind: 'pooler_output' });
      else throw new Error(`onnx: unexpected graph: output ${o} (produced by ${src?.name ?? 'nothing'})`);
    }
  }
  expect(outputs.length > 0, 'no graph outputs');
  const heads = cfg.heads ?? Math.round(E / Math.round(1 / (scale * scale)));
  const headDim = E / heads;
  expect(Number.isInteger(heads) && E % heads === 0 && [32, 48, 64, 80, 96, 128].includes(headDim), `heads ${heads} for width ${E}`);
  expect(near(scale, 1 / Math.sqrt(headDim), 1e-5), `attention scale ${scale} is 1/√${headDim}`);
  if (head.kind === 'map') expect(near(head.scale, scale, 1e-5), 'head attention scale');
  return {
    recipe: arch, arch, E, heads, headDim, depth, ffn: blocks[0].ffn, eps: blocks[0].eps, scale, act,
    patch, cls, pos: { cls: posCls, table, n0, resize: { fixed: true, mode: 'fixed', ctm: 'fixed', scales: null, sizes: null } },
    blocks: blocks.map(({ ln1, ln2, qkv, o, fc1, fc2, ffn, eps }) => ({ ln1, ln2, qkv, o, fc1, fc2, ffn, eps })),
    preNorm, norm, head, outputs, taps: null,
  };
}

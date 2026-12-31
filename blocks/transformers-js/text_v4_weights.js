// SPDX-License-Identifier: MIT
// text_v4_weights.js — the post-norm text encoders of transformers.js's ONNX exports as plain arrays (tinyfused, MIT),
// one layout for three families (text_v4_gpu.js / text_v4_ref.js run all of them):
//   'xlmr'  (Xenova/bge-m3, Snowflake/snowflake-arctic-embed-l-v2.0, onnx-community/bge-reranker-v2-m3-ONNX):
//           word + position (ids from cumsum(input_ids ≠ pad) · (input_ids ≠ pad) + pad) + token-type row 0,
//           LayerNorm; BERT blocks (q / k / v / o with biases, exact-erf GELU); the reranker's classifier head
//           (CLS row → dense → tanh → out_proj) → logits.
//   'mpnet' (Xenova/all-mpnet-base-v2): word + position (same id rule), LayerNorm; BERT blocks whose scores add the
//           shared relative-position bucket bias (32 buckets, max distance 128, one table for every layer).
//   'nomic' (nomic-ai/nomic-embed-text-v1.5): word + token-type row 0, LayerNorm; packed Wqkv (no biases), rotary
//           (rotate_half, inv_freq read from the graph), SwiGLU MLP fc11 · silu(fc12), no biases anywhere.
//   'gte'   (Snowflake/snowflake-arctic-embed-m-v2.0): word + token-type row 0, LayerNorm; packed qkv_proj + bias →
//           Split, rotary from the export's baked cos / sin tables (sliced to S, gathered by arange, rotate_half over
//           the whole head), o_proj + bias; GEGLU MLP: up_gate_proj → Split (output 0 up, output 1 gate) →
//           exact-erf GELU(gate) · up → down_proj + bias.
// The encoder's node prefix is found, not assumed ('' for the Xenova exports, '/roberta' for the reranker,
// '/0/auto_model' for the sentence-transformers exports of arctic-embed v2, whose second output sentence_embedding —
// the CLS row L2-normalised with Clip(eps) — is computed on the host from the read-back rows).
// Big matrices keep the file's element type (f16 bits as Uint16Array, or Float32Array): the f16 kernels upload f16
// bits as they are, the f32 ones widen per tensor; the word table is gathered on the host row by row, never widened
// whole (bge-m3's is 250002 × 1024). Every node a recipe relies on is checked (op, constants, wiring) and the graph
// outputs are mapped to what produces them; anything unexpected throws, so the caller falls back to the original.
import { f32Of, intsOf } from './onnx_graph.js';
import { Graph, checkGelu, expect, layerNorm, near, withoutFloatCasts } from './vit_weights.js';

/** A MatMul weight [K, N] in the file's element type: { data, f16, K, N, input, output }. */
function mat(G, name) {
  const m = G.node(name, 'MatMul'), t = G.tensor(m.in[1]);
  expect(t.dims.length === 2, `${name} weight is ${t.dims.length}-D`);
  expect(t.dtype === 1 || t.dtype === 10, `${name} weight dtype ${t.dtype}`);
  return { data: t.data, f16: t.dtype === 10, K: t.dims[0], N: t.dims[1], input: m.in[0], output: m.out[0] };
}
/** MatMul + Add(bias): mat() plus { b: Float32Array, output } (the Add's). */
function dense(G, mm, add) {
  const m = mat(G, mm), a = G.node(add, 'Add');
  expect(a.in.includes(m.output), `${add} does not add to ${mm}`);
  const b = G.f32(G.split(a).c);
  expect(b.length === m.N, `${add} bias length`);
  return { ...m, b, output: a.out[0] };
}
/** Columns of row-major [K, N_i] matrices side by side → [K, ΣN_i], same element type. */
export function concatCols(parts) {
  const K = parts[0].K, N = parts.reduce((s, p) => s + p.N, 0);
  expect(parts.every((p) => p.K === K && p.f16 === parts[0].f16), 'concatenated matrices differ in K or type');
  const out = new parts[0].data.constructor(K * N);
  let c0 = 0;
  for (const p of parts) { for (let r = 0; r < K; r++) out.set(p.data.subarray(r * p.N, r * p.N + p.N), r * N + c0); c0 += p.N; }
  return { data: out, f16: parts[0].f16, K, N };
}
/** Columns [c0, c0 + n) of a row-major [K, N] matrix, same element type. */
function colSlice(m, c0, n) {
  const out = new m.data.constructor(m.K * n);
  for (let r = 0; r < m.K; r++) out.set(m.data.subarray(r * m.N + c0, r * m.N + c0 + n), r * n);
  return { data: out, f16: m.f16, K: m.K, N: n };
}
const catBias = (bs) => { const o = new Float32Array(bs.reduce((s, b) => s + b.length, 0)); let i = 0; for (const b of bs) { o.set(b, i); i += b.length; } return o; };
/** A Gemm (transB = 1, the classifier's) as a [K, N] MatMul weight + bias. */
function gemmT(G, name) {
  const n = G.node(name, 'Gemm');
  expect((n.attrs.transB ?? 0) === 1 && (n.attrs.transA ?? 0) === 0 && near(n.attrs.alpha ?? 1, 1) && near(n.attrs.beta ?? 1, 1), `${name}: Gemm(x, Wᵀ, b)`);
  const w = f32Of(G.tensor(n.in[1])), [N, K] = G.tensor(n.in[1]).dims, b = G.f32(n.in[2]);
  const t = new Float32Array(K * N);
  for (let r = 0; r < N; r++) for (let k = 0; k < K; k++) t[k * N + r] = w[r * K + k];
  return { data: t, f16: false, K, N, b, input: n.in[0], output: n.out[0] };
}
/** A table [rows, E] read by a Gather: { data, f16, rows, E, ids } (ids = the Gather's index input). */
function table(G, name) {
  const n = G.node(name, 'Gather');
  expect((n.attrs.axis ?? 0) === 0, `${name} gathers axis ${n.attrs.axis}`);
  const t = G.tensor(n.in[0]);
  expect(t.dims.length === 2 && (t.dtype === 1 || t.dtype === 10), `${name} table`);
  return { data: t.data, f16: t.dtype === 10, rows: t.dims[0], E: t.dims[1], ids: n.in[1], output: n.out[0] };
}
/** The output value of a decomposed LayerNorm (its Add_1; the graph output's own name when it is one). */
const out = (G, ln) => G.node(`${ln}/Add_1`, 'Add').out[0];
const intConst = (G, name) => { const v = intsOf(G.tensor(name)); expect(v.length === 1, `${name} is not a scalar`); return v[0]; };

/** RoBERTa / MPNet position ids: Add(Cast(CumSum(Cast(Not(Equal(input_ids, pad)))) · mask), pad) → pad. */
function padPositions(G, P, posIds) {
  const add = G.node(`${P}/embeddings/Add`, 'Add');
  expect(add.out[0] === posIds, `${P}/embeddings/Add feeds the position Gather`);
  const eq = G.node(`${P}/embeddings/Equal`, 'Equal');
  expect(eq.in[0] === 'input_ids', 'position ids read input_ids');
  const pad = intConst(G, eq.in[1]), off = intConst(G, G.split(add).c);
  expect(pad === off, `position offset ${off} ≠ padding id ${pad}`);
  G.node(`${P}/embeddings/CumSum`, 'CumSum'); G.node(`${P}/embeddings/Not`, 'Not');
  return pad;
}

/** The score scale of an attention block: a Div of q·kᵀ by a constant (√D) → 1 / c; or (the SDPA export of the
 *  reranker) q and kᵀ each multiplied by one constant s (D^-¼, folded) before their product → s². */
function scoreDiv(G, name, { mul = 'Mul', mul1 = 'Mul_1' } = {}) {
  if (!G.has(name)) {
    const p = name.slice(0, name.lastIndexOf('/'));
    const m = G.node(`${p}/${mul}`, 'Mul'), m1 = G.node(`${p}/${mul1}`, 'Mul'), mm = G.node(`${p}/MatMul`, 'MatMul');
    const f = G.split(m).c;
    expect(G.split(m1).c === f && mm.in[0] === m.out[0] && mm.in[1] === m1.out[0], `${p}: (q · s) · (kᵀ · s)`);
    return G.scalar(f) ** 2;
  }
  const d = G.node(name, 'Div');
  expect(G.byOut.get(G.split(d).x)?.op === 'MatMul', `${name} divides q · kᵀ`);
  return 1 / G.scalar(G.split(d).c);
}

function bertBlock(G, P, i, { qkvName, oName, attnLn, scoreName, resid }) {
  const p = `${P}/encoder/layer.${i}`;
  const [q, k, v] = qkvName.map((n) => dense(G, `${p}/${n}/MatMul`, `${p}/${n}/Add`));
  expect(k.input === q.input && v.input === q.input, `${p}: q / k / v read one input`);
  const o = dense(G, `${p}/${oName}/MatMul`, `${p}/${oName}/Add`);
  const r1 = G.node(`${p}/${resid}`, 'Add');
  expect(r1.in.includes(o.output) && r1.in.includes(q.input), `${p}: attention residual`);
  const ln1 = layerNorm(G, `${p}/${attnLn}`);
  expect(ln1.input === r1.out[0], `${p}: LayerNorm after the attention residual`);
  const fc1 = dense(G, `${p}/intermediate/dense/MatMul`, `${p}/intermediate/dense/Add`);
  const gelu = checkGelu(G, `${p}/intermediate/intermediate_act_fn`);
  expect(fc1.input === out(G, `${p}/${attnLn}`) && gelu.input === fc1.output, `${p}: intermediate reads the LayerNorm`);
  const fc2 = dense(G, `${p}/output/dense/MatMul`, `${p}/output/dense/Add`);
  expect(fc2.input === gelu.output, `${p}: output reads the GELU`);
  const r2 = G.node(`${p}/output/Add`, 'Add');
  expect(r2.in.includes(fc2.output) && r2.in.includes(fc1.input), `${p}: MLP residual`);
  const ln2 = layerNorm(G, `${p}/output/LayerNorm`);
  expect(ln2.input === r2.out[0], `${p}: LayerNorm after the MLP residual`);
  return { input: q.input, output: out(G, `${p}/output/LayerNorm`), scale: scoreDiv(G, `${p}/${scoreName}`),
    qkv: { ...concatCols([q, k, v]), b: catBias([q.b, k.b, v.b]) }, o: { ...o }, ln1, fc1, fc2, ln2 };
}

function nomicBlock(G, P, i) {
  const p = `${P}/encoder/layers.${i}`;
  const qkv = mat(G, `${p}/attn/Wqkv/MatMul`);
  const o = mat(G, `${p}/attn/out_proj/MatMul`);
  const r1 = G.node(`${p}/Add`, 'Add');
  expect(r1.in.includes(o.output) && r1.in.includes(qkv.input), `${p}: attention residual`);
  const ln1 = layerNorm(G, `${p}/norm1`);
  expect(ln1.input === r1.out[0], `${p}: norm1 after the attention residual`);
  const up = mat(G, `${p}/mlp/fc11/MatMul`), gate = mat(G, `${p}/mlp/fc12/MatMul`);
  const sg = G.node(`${p}/mlp/Sigmoid`, 'Sigmoid'), m = G.node(`${p}/mlp/Mul`, 'Mul'), m1 = G.node(`${p}/mlp/Mul_1`, 'Mul');
  const lnOut = out(G, `${p}/norm1`);
  expect(up.input === lnOut && gate.input === lnOut, `${p}: fc11 / fc12 read norm1`);
  expect(sg.in[0] === gate.output && m.in.includes(gate.output) && m.in.includes(sg.out[0]) && m1.in.includes(up.output) && m1.in.includes(m.out[0]), `${p}: fc11 · silu(fc12)`);
  const fc2 = mat(G, `${p}/mlp/fc2/MatMul`);
  expect(fc2.input === m1.out[0], `${p}: fc2 reads the SwiGLU`);
  const r2 = G.node(`${p}/Add_1`, 'Add');
  expect(r2.in.includes(fc2.output) && r2.in.includes(lnOut), `${p}: MLP residual`);
  const ln2 = layerNorm(G, `${p}/norm2`);
  expect(ln2.input === r2.out[0], `${p}: norm2 after the MLP residual`);
  // rotary: inv_freq of the Einsum(positions, inv_freq); rotate_half (Neg of the second half, Concat)
  const ein = G.node(`${p}/attn/rotary_emb/Einsum`, 'Einsum');
  expect(String(ein.attrs.equation).replace(/\s/g, '') === 'i,j->ij', `${p}: rotary Einsum ${ein.attrs.equation}`);
  const invFreq = G.f32(ein.in[1]);
  G.node(`${p}/attn/rotary_emb/Neg`, 'Neg'); G.node(`${p}/attn/rotary_emb/Cos`, 'Cos'); G.node(`${p}/attn/rotary_emb/Sin`, 'Sin');
  const zeros = (n) => new Float32Array(n);
  // SwiGLU as one GEMM: [gate | up] columns, the swiglu 'concat' layout (gate = the first F of each row)
  return { input: qkv.input, output: out(G, `${p}/norm2`), scale: scoreDiv(G, `${p}/attn/Div_1`), invFreq,
    qkv: { ...qkv, b: zeros(qkv.N) }, o: { ...o, b: zeros(o.N) }, ln1, fc1: { ...concatCols([gate, up]), b: zeros(2 * gate.N) }, fc2: { ...fc2, b: zeros(fc2.N) }, ln2 };
}

/** rotate_half of one head tensor t [B, S, H, D] by the export's node names: Add(Mul(t, cos), Mul(Concat(Neg(t[h:]),
 *  t[:h]), sin)) on the last axis → { cos, sin (value names), half, out }. */
function rotateHalf(G, a, t, [m0, s0, s1, ng, ct, m1, ad], what) {
  const [M0, S0, S1, NG, CT, M1, AD] = [[m0, 'Mul'], [s0, 'Slice'], [s1, 'Slice'], [ng, 'Neg'], [ct, 'Concat'], [m1, 'Mul'], [ad, 'Add']].map(([n, op]) => G.node(`${a}/${n}`, op));
  expect(M0.in[0] === t && S0.in[0] === t && S1.in[0] === t && NG.in[0] === S1.out[0] && CT.in[0] === NG.out[0] && CT.in[1] === S0.out[0]
    && M1.in[0] === CT.out[0] && AD.in.includes(M0.out[0]) && AD.in.includes(M1.out[0]), `${a}: ${what} rotary (rotate_half)`);
  const half = intConst(G, S0.in[2]), lastAxis = (n) => [3, -1].includes(intConst(G, n.in[3]));
  expect(intConst(G, S0.in[1]) === 0 && intConst(G, S1.in[1]) === half && intConst(G, S1.in[2]) >= 2 * half && lastAxis(S0) && lastAxis(S1), `${a}: ${what} rotary halves`);
  return { cos: M0.in[1], sin: M1.in[1], half, out: AD.out[0] };
}

function gteBlock(G, P, i) {
  const p = `${P}/encoder/layer.${i}`, a = `${p}/attention`;
  const qkv = dense(G, `${a}/qkv_proj/MatMul`, `${a}/qkv_proj/Add`), E = qkv.N / 3;
  const sp = G.node(`${a}/Split`, 'Split'), sizes = intsOf(G.tensor(sp.in[1]));
  expect(sp.in[0] === qkv.output && sp.out.length === 3 && sizes.length === 3 && sizes.every((v) => v === E), `${p}: qkv Split [${sizes}]`);
  const [q, k, v] = ['Reshape', 'Reshape_1', 'Reshape_2'].map((n, j) => { const r = G.node(`${a}/${n}`, 'Reshape'); expect(r.in[0] === sp.out[j], `${p}: ${n} of Split output ${j}`); return r.out[0]; });
  const rq = rotateHalf(G, a, q, ['Mul', 'Slice', 'Slice_1', 'Neg', 'Concat_3', 'Mul_1', 'Add'], 'q');
  const rk = rotateHalf(G, a, k, ['Mul_2', 'Slice_2', 'Slice_3', 'Neg_1', 'Concat_4', 'Mul_3', 'Add_1'], 'k');
  expect(rk.cos === rq.cos && rk.sin === rq.sin && rk.half === rq.half, `${p}: k rotary uses q's tables`);
  // scores: (rope(q)ᵀ · s) · (rope(k)ᵀ · s); the context reads v
  const tq = G.node(`${a}/Transpose`, 'Transpose'), tk = G.node(`${a}/Transpose_2`, 'Transpose'), tv = G.node(`${a}/Transpose_1`, 'Transpose');
  const m4 = G.node(`${a}/Mul_4`, 'Mul'), m5 = G.node(`${a}/Mul_5`, 'Mul');
  expect(tq.in[0] === rq.out && tk.in[0] === rk.out && tv.in[0] === v && m4.in.includes(tq.out[0]) && m5.in.includes(tk.out[0]), `${p}: scores read the rotated q / k`);
  const o = dense(G, `${a}/o_proj/MatMul`, `${a}/o_proj/Add`);
  const r1 = G.node(`${p}/Add`, 'Add');
  expect(r1.in.includes(o.output) && r1.in.includes(qkv.input), `${p}: attention residual`);
  const ln1 = layerNorm(G, `${p}/attn_ln`), lnOut = out(G, `${p}/attn_ln`);
  expect(ln1.input === r1.out[0], `${p}: attn_ln after the attention residual`);
  // GEGLU: up_gate_proj → Split (output 0 up, output 1 gate) → GELU(gate) · up
  const ug = mat(G, `${p}/mlp/up_gate_proj/MatMul`), ms = G.node(`${p}/mlp/Split`, 'Split'), F = ug.N / 2, mf = intsOf(G.tensor(ms.in[1]));
  expect(ug.input === lnOut && ms.in[0] === ug.output && ms.out.length === 2 && mf.length === 2 && mf.every((x) => x === F), `${p}: mlp Split [${mf}]`);
  const gelu = checkGelu(G, `${p}/mlp/act_fn`), mul = G.node(`${p}/mlp/Mul`, 'Mul');
  expect(gelu.input === ms.out[1] && mul.in.includes(gelu.output) && mul.in.includes(ms.out[0]), `${p}: GELU(Split output 1 = gate) · Split output 0 = up`);
  const fc2 = dense(G, `${p}/mlp/down_proj/MatMul`, `${p}/mlp/down_proj/Add`);
  expect(fc2.input === mul.out[0], `${p}: down_proj reads the GEGLU`);
  const r2 = G.node(`${p}/Add_1`, 'Add');
  expect(r2.in.includes(fc2.output) && r2.in.includes(lnOut), `${p}: MLP residual`);
  const ln2 = layerNorm(G, `${p}/mlp_ln`);
  expect(ln2.input === r2.out[0], `${p}: mlp_ln after the MLP residual`);
  // the kernels' GEGLU 'concat' layout: [gate | up] (gate = the first F of each row)
  return { input: qkv.input, output: out(G, `${p}/mlp_ln`), scale: scoreDiv(G, `${a}/Div`, { mul: 'Mul_4', mul1: 'Mul_5' }), ropeV: rq,
    qkv: { ...qkv }, o: { ...o }, ln1, fc1: { ...concatCols([colSlice(ug, F, F), colSlice(ug, 0, F)]), b: new Float32Array(2 * F) }, fc2, ln2 };
}

/** GTE's baked rotary tables: value → Unsqueeze ← Gather(axis 0, arange positions) ← Slice [0, S) ← constant
 *  [rows, 2h] whose two halves are equal (cat(freqs, freqs)) → the first half, [rows, h]. */
function bakedTable(G, v, half) {
  const u = G.byOut.get(v), g = u && G.byOut.get(u.in[0]), sl = g && G.byOut.get(g.in[0]);
  expect(u?.op === 'Unsqueeze' && g?.op === 'Gather' && (g.attrs.axis ?? 0) === 0 && sl?.op === 'Slice' && intConst(G, sl.in[1]) === 0 && intConst(G, sl.in[3]) === 0, `rotary table ${v}: Unsqueeze(Gather(Slice(table)))`);
  const ex = G.byOut.get(g.in[1]), ar = ex && G.byOut.get(ex.in[0]);
  expect(ex?.op === 'Expand' && ar?.op === 'Slice' && intConst(G, ar.in[1]) === 0, 'rotary positions: Expand(Slice(arange))');
  const pos = intsOf(G.tensor(ar.in[0]));
  expect(pos.every((x, i) => x === i), 'rotary positions are not arange');
  const t = G.tensor(sl.in[0]), d = f32Of(t), [rows, w] = t.dims, h = half;
  expect(t.dims.length === 2 && w === 2 * h, `rotary table ${sl.in[0]} [${t.dims}] for half ${h}`);
  const first = new Float32Array(rows * h);
  for (let p = 0; p < rows; p++) for (let j = 0; j < h; j++) {
    expect(d[p * w + j] === d[p * w + j + h], `rotary table ${sl.in[0]}: halves differ`);
    first[p * h + j] = d[p * w + j];
  }
  return { data: first, rows };
}

/** sentence-transformers pooling, graph output `name`: Div(x, Expand(Clip(ReduceL2(x, axis 1), eps))) with x the CLS
 *  row of `last` (Gather axis 1, index 0) → { kind: 'cls_l2', eps }. */
function sentencePool(G, last, name) {
  const div = G.byOut.get(name);
  expect(div?.op === 'Div', `${name}: produced by a Div`);
  const [x, den] = div.in, gat = G.byOut.get(x), ex = G.byOut.get(den), clip = ex && G.byOut.get(ex.in[0]), red = clip && G.byOut.get(clip.in[0]);
  expect(gat?.op === 'Gather' && gat.in[0] === last && gat.attrs.axis === 1 && intConst(G, gat.in[1]) === 0, `${name}: the CLS row (Gather axis 1, index 0) of the last hidden state`);
  const axes = red?.attrs.axes ?? (red?.in[1] ? intsOf(G.tensor(red.in[1])) : null);
  expect(ex?.op === 'Expand' && clip?.op === 'Clip' && !clip.in[2] && red?.op === 'ReduceL2' && red.in[0] === x && String(axes) === '1' && (red.attrs.keepdims ?? 1) === 1, `${name}: ReduceL2 over axis 1 of the CLS row, Clip(min = eps), Div`);
  return { kind: 'cls_l2', eps: clip.in[1] ? G.scalar(clip.in[1]) : clip.attrs.min };
}

/** MPNet's relative-position bucket bias: the shared table [32, H] and the bucket rule's constants, checked. */
function mpnetBias(G, P) {
  const g = G.node(`${P}/encoder/relative_attention_bias/Gather`, 'Gather');
  const t = G.tensor(g.in[0]);
  expect(t.dims.length === 2, 'relative_attention_bias table');
  const half = intConst(G, G.split(G.node(`${P}/encoder/Mul`, 'Mul')).c);          // num_buckets / 2
  const exact = intConst(G, G.split(G.node(`${P}/encoder/Less_1`, 'Less')).c);     // max_exact = half / 2
  const logR = G.scalar(G.split(G.node(`${P}/encoder/Div_1`, 'Div')).c);          // log(max_distance / max_exact)
  expect(t.dims[0] === 2 * half && exact === half / 2, `bucket constants ${t.dims[0]} / ${half} / ${exact}`);
  const maxDist = Math.round(exact * Math.exp(logR));
  expect(near(Math.fround(Math.log(maxDist / exact)), logR), `log(max_distance / max_exact) ${logR}`);
  return { table: f32Of(t), buckets: t.dims[0], H: t.dims[1], maxDist, logR };
}

/** The graph outputs → kinds, by what produces them. */
function outputs(G, map) {
  return G.g.outputs.map((name) => {
    const n = G.byOut.get(name);
    const kind = map.find(([node]) => n && n.name === node)?.[1];
    expect(kind, `output ${name} (produced by ${n?.name ?? 'an input'})`);
    return { name, kind };
  });
}

/** The node-name families: the first block's marker MatMul → family. */
const FAMILY = [['xlmr', (P, i) => `${P}/encoder/layer.${i}/attention/self/query/MatMul`], ['mpnet', (P, i) => `${P}/encoder/layer.${i}/attention/attn/q/MatMul`],
  ['nomic', (P, i) => `${P}/encoder/layers.${i}/attn/Wqkv/MatMul`], ['gte', (P, i) => `${P}/encoder/layer.${i}/attention/qkv_proj/MatMul`]];

/** ONNX graph (onnx_graph.readModel) → the encoder description. cfg.heads: config num_attention_heads. */
export function extractTextV4(graph, cfg = {}) {
  graph = withoutFloatCasts(graph);
  const G = new Graph(graph);
  // the encoder's prefix: the one node named …/embeddings/word_embeddings/Gather
  const WORD = '/embeddings/word_embeddings/Gather', words = graph.nodes.filter((n) => n.name.endsWith(WORD));
  if (words.length > 1) throw new Error(`onnx: unexpected graph: ${words.length} word-embedding Gathers (${words.map((n) => n.name).join(', ')})`);
  const P = words.length ? words[0].name.slice(0, -WORD.length) : '';
  const fam = FAMILY.find(([, at]) => G.has(at(P, 0)));
  if (!fam) throw new Error('onnx: not an XLM-R, MPNet, Nomic-BERT or GTE text encoder');
  const [family, at] = fam;
  expect(graph.inputs.includes('input_ids') && graph.inputs.includes('attention_mask'), `inputs ${graph.inputs}`);
  const word = table(G, `${P}${WORD}`);
  expect(word.ids === 'input_ids', 'word embeddings read input_ids');
  const E = word.E, rotary = family === 'nomic' || family === 'gte';
  let pos = null, padId = null, type0 = null;
  if (!rotary) { pos = table(G, `${P}/embeddings/position_embeddings/Gather`); padId = padPositions(G, P, pos.ids); }
  if (family !== 'mpnet') {
    const tt = table(G, `${P}/embeddings/token_type_embeddings/Gather`);
    // token_type_ids: an input (nomic; ours are all zero → row 0) or the exporter's constant zeros (XLM-R, GTE)
    expect(tt.ids === 'token_type_ids' || !graph.inputs.includes('token_type_ids'), 'token types');
    type0 = f32Of({ dtype: tt.f16 ? 10 : 1, data: tt.data.subarray(0, E), name: 'type0' });
  }
  const embLnName = family === 'nomic' ? `${P}/emb_ln` : `${P}/embeddings/LayerNorm`;
  const embLn = layerNorm(G, embLnName);
  let depth = 0;
  while (G.has(at(P, depth))) depth++;
  const blocks = [];
  for (let i = 0; i < depth; i++) {
    blocks.push(family === 'nomic' ? nomicBlock(G, P, i) : family === 'gte' ? gteBlock(G, P, i)
      : family === 'mpnet' ? bertBlock(G, P, i, { qkvName: ['attention/attn/q', 'attention/attn/k', 'attention/attn/v'], oName: 'attention/attn/o', attnLn: 'attention/LayerNorm', scoreName: 'attention/attn/Div', resid: 'attention/Add' })
        : bertBlock(G, P, i, { qkvName: ['attention/self/query', 'attention/self/key', 'attention/self/value'], oName: 'attention/output/dense', attnLn: 'attention/output/LayerNorm', scoreName: 'attention/self/Div', resid: 'attention/output/Add' }));
  }
  expect(depth > 0, 'no blocks');
  expect(blocks[0].input === out(G, embLnName), 'block 0 reads the embedding LayerNorm');
  for (let i = 1; i < depth; i++) expect(blocks[i].input === blocks[i - 1].output, `block ${i} reads block ${i - 1}`);
  const ffn = blocks[0].fc2.K, scale = blocks[0].scale;
  for (const b of blocks) expect(b.scale === scale && b.fc2.K === ffn && b.qkv.N === 3 * E, 'blocks differ in shape or scale');
  const heads = cfg.heads ?? E / Math.round(1 / (scale * scale));
  const headDim = E / heads;
  expect(Number.isInteger(headDim) && near(scale, 1 / Math.sqrt(headDim), 1e-3), `scale ${scale} for ${heads} heads of ${headDim}`);
  let rope = null;
  if (family === 'nomic') {
    const inv = blocks[0].invFreq, rotDim = 2 * inv.length;
    expect(rotDim <= headDim && blocks.every((b) => b.invFreq.every((v, j) => v === inv[j])), 'rotary tables');
    rope = { invFreq: inv, rotDim, theta: Math.round(1 / inv[1] ** (rotDim / 2)) };
  }
  if (family === 'gte') {
    const r0 = blocks[0].ropeV;
    expect(2 * r0.half === headDim && blocks.every((b) => b.ropeV.cos === r0.cos && b.ropeV.sin === r0.sin && b.ropeV.half === r0.half), `rotary: half ${r0.half} for head ${headDim}, one table for every block`);
    const c = bakedTable(G, r0.cos, r0.half), s = bakedTable(G, r0.sin, r0.half);
    expect(c.rows === s.rows, 'rotary cos / sin rows');
    rope = { rotDim: headDim, tables: { cos: c.data, sin: s.data, rows: c.rows } };
  }
  const relBias = family === 'mpnet' ? mpnetBias(G, P) : null;
  if (relBias) expect(relBias.H === heads, `relative bias heads ${relBias.H}`);
  const last = blocks[depth - 1].output;
  const lastNode = G.byOut.get(last).name;
  let head = null, pool = null;
  const outMap = [[lastNode, 'last_hidden_state']];
  if (G.has('/classifier/out_proj/Gemm')) {   // XLMRobertaForSequenceClassification
    const gat = G.node('/classifier/Gather', 'Gather');
    expect(gat.in[0] === last && (gat.attrs.axis ?? 0) === 1 && intConst(G, gat.in[1]) === 0, 'classifier reads the CLS row');
    const d = gemmT(G, '/classifier/dense/Gemm'), th = G.node('/classifier/Tanh', 'Tanh'), op = gemmT(G, '/classifier/out_proj/Gemm');
    expect(d.input === gat.out[0] && th.in[0] === d.output && op.input === th.out[0], 'classifier dense → tanh → out_proj');
    head = { kind: 'classifier', dense: d, out: op, labels: op.N };
    outMap.push(['/classifier/out_proj/Gemm', 'logits']);
  }
  for (const name of graph.outputs) {   // sentence-transformers: sentence_embedding = the CLS row L2-normalised
    const n = G.byOut.get(name);
    if (n && n.op === 'Div' && n.name !== lastNode) { expect(!pool, 'two pooled outputs'); pool = sentencePool(G, last, name); outMap.push([n.name, 'sentence_embedding']); }
  }
  const outs = outputs(G, outMap);
  for (const b of blocks) { delete b.invFreq; delete b.ropeV; }
  return { recipe: family, family, E, heads, headDim, depth, ffn, scale, act: family === 'nomic' ? 'swiglu' : family === 'gte' ? 'geglu' : 'gelu',
    emb: { word, pos, padId, type0, ln: embLn }, blocks, rope, relBias, head, pool, outputs: outs, f16: word.f16 };
}

/** The pooled output on the host: each sequence's CLS row / max(‖row‖₂, eps) → [B, E] (the export's ReduceL2 →
 *  Clip → Div; f64 sum). */
export function poolHost(pool, last, B, S, E) {
  const out = new Float32Array(B * E);
  for (let b = 0; b < B; b++) {
    const r = last.subarray(b * S * E, b * S * E + E);
    let s = 0; for (let e = 0; e < E; e++) s += r[e] * r[e];
    const n = Math.max(Math.fround(Math.sqrt(s)), pool.eps);
    for (let e = 0; e < E; e++) out[b * E + e] = r[e] / n;
  }
  return out;
}

/** The embedding sum for a batch on the host (the GPU plan starts at the embedding LayerNorm): word + position +
 *  token-type row 0, f32 [B·S, E]. ids: Int32Array-like [B·S]. Throws on an id outside the table. */
export function embedSum(W, ids, B, S) {
  const { E } = W, { word, pos, padId, type0 } = W.emb, out = new Float32Array(B * S * E);
  const row = (t, r, o) => {
    if (!(r >= 0 && r < t.rows)) throw new Error(`id ${r} outside the ${t.rows}-row table`);
    const d = t.data, base = r * E;
    if (t.f16) for (let e = 0; e < E; e++) out[o + e] += h2f(d[base + e]);
    else for (let e = 0; e < E; e++) out[o + e] += d[base + e];
  };
  for (let b = 0; b < B; b++) {
    let run = 0;
    for (let s = 0; s < S; s++) {
      const t = b * S + s, o = t * E, id = Number(ids[t]);
      row(word, id, o);
      if (pos) { const keep = id !== padId; run += keep ? 1 : 0; row(pos, keep ? run + padId : padId, o); }
      if (type0) for (let e = 0; e < E; e++) out[o + e] += type0[e];
    }
  }
  return out;
}
const H2F = (() => { const t = new Float32Array(65536); for (let h = 0; h < 65536; h++) t[h] = f32Of({ dtype: 10, data: Uint16Array.of(h) })[0]; return t; })();
const h2f = (h) => H2F[h];
/** A matrix (mat()/concatCols() shape) as f32. */
export const matF32 = (m) => (m.f16 ? Float32Array.from(m.data, h2f) : m.data);

/** MPNet relative-position bucket of (query i, key j), as the export computes it in f32. */
export function mpnetBucket(rb, i, j) {
  const half = rb.buckets / 2, exact = half / 2, n = i - j;   // n = −(j − i)
  let ret = n < 0 ? half : 0;
  const a = Math.abs(n);
  if (a < exact) return ret + a;
  const f = Math.fround, v = f(f(f(Math.log(f(a / exact))) / f(rb.logR)) * (half - exact));
  return ret + Math.min(exact + Math.trunc(v), half - 1);
}
/** The bias [H, S, S] for a sequence length (shared by every layer and batch row). */
export function mpnetBiasTable(rb, S) {
  const out = new Float32Array(rb.H * S * S);
  for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) { const k = mpnetBucket(rb, i, j); for (let h = 0; h < rb.H; h++) out[(h * S + i) * S + j] = rb.table[k * rb.H + h]; }
  return out;
}
/** Rotary cos / sin [S, rotDim / 2] as the export computes them: f32(pos · inv_freq), then cos / sin; or (GTE) the
 *  export's baked tables' first S rows (positions past the table — only ever masked padding — are zero). */
export function ropeTables(rope, S) {
  const h = rope.rotDim / 2, cos = new Float32Array(S * h), sin = new Float32Array(S * h);
  if (rope.tables) {
    const n = Math.min(S, rope.tables.rows) * h;
    cos.set(rope.tables.cos.subarray(0, n)); sin.set(rope.tables.sin.subarray(0, n));
    return { cos, sin };
  }
  for (let s = 0; s < S; s++) for (let j = 0; j < h; j++) { const a = Math.fround(s * rope.invFreq[j]); cos[s * h + j] = Math.cos(a); sin[s * h + j] = Math.sin(a); }
  return { cos, sin };
}

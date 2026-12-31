// SPDX-License-Identifier: MIT
// vad_core.js — Silero VAD v5 on WASM with ordered scalar or fused SIMD projections.
// The export (onnx-community/silero-vad onnx/model.onnx): inputs input [B, N] f32, state [2, B, 128] f32, sr int64
// scalar; outputs output [B, 1], stateN [2, B, 128]. Its top level is If(sr == 16000) over two branches with their own
// weights (16 kHz and 8 kHz), each:
//   reflect-pad the right by P → STFT as a strided Conv (basis [2F, 1, K], stride S) → |X| = sqrt(re² + im²) [B, F, T]
//   → 4 × (Conv1d k3 p1 + ReLU) (strides from the graph) → squeeze the time axis (its length must be 1) → LSTM
//   (hidden 128, gates i o f c, initial h / c = state[0] / state[1]) → ReLU(h) → 1×1 Conv → Sigmoid → output; stateN =
//   [h; c].
// extractSilero() checks the supported branch layout and operator attributes.
// A failed check sends the model to the original loader.
// The ordered WASM projections vectorize across rows and preserve column order.
import { f32Of, intsOf } from './onnx_graph.js';

const fail = (what) => { throw new Error(`onnx: unexpected Silero graph: ${what}`); };
const ok = (c, what) => { if (!c) fail(what); };

function readBranch(g, parentInits) {
  const tensor = name => g.inits.get(name) ?? g.consts.get(name) ?? parentInits.get(name) ?? fail(`${name} is not a constant`);
  return {
    tensor,
    ints: name => intsOf(tensor(name)),
    ops: op => g.nodes.filter(n => n.op === op),
  };
}

function readPadding({ ops, ints }) {
  const pads = ops('Pad');
  ok(pads.length === 1 && pads[0].attrs?.mode === 'reflect' && pads[0].in[0] === 'input', 'one reflect Pad of input');
  const spec = ints(pads[0].in[1]);
  ok(spec.length === 4 && spec.slice(0, 3).every(x => x === 0) && spec[3] > 0, `pads ${spec}`);
  return spec[3];
}

function convolutionParams({ attrs: a = {}, name }) {
  ok(Number(a.group ?? 1) === 1, `${name} grouped`);
  ok(Array.from(a.dilations ?? [1], Number).join() === '1', `${name} dilated`);
  ok((a.auto_pad ?? 'NOTSET') === 'NOTSET', `${name} auto_pad`);
  const stride = Number(a.strides ?? 1), pads = (a.pads ?? [0, 0]).map(Number);
  ok(Number.isSafeInteger(stride) && stride > 0, `${name} invalid stride`);
  ok(pads.length === 2 && pads[0] === pads[1], `${name} asymmetric pads`);
  return { stride, pad: pads[0] };
}

function readConvolution(node, tensor) {
  const weights = tensor(node.in[1]);
  const [co, ci, k] = weights.dims.map(Number);
  const w = f32Of(weights), b = node.in[2] ? f32Of(tensor(node.in[2])) : null;
  ok(weights.dims.length === 3 && w.length === co * ci * k, 'conv weight shape');
  ok(!b || b.length === co, 'conv bias shape');
  return { ...convolutionParams(node), w, b, co, ci, k, input: node.in[0], output: node.out[0] };
}

function readSlice({ in: inputs }, ints) {
  const [, start, end, axis, step] = inputs;
  if (step) ok(ints(step)[0] === 1, 'slice step');
  return { start: ints(start)[0], end: ints(end)[0], axis: ints(axis)[0] };
}

function checkSlices({ ops, ints }, bins) {
  const slices = ops('Slice').map(n => readSlice(n, ints));
  const channels = slices.filter(s => s.axis === 1);
  const full = end => end >= 2 ** 31 - 1;
  ok(channels.length === 2, 'two channel slices');
  ok(channels.some(s => s.start === 0 && s.end === bins), 'real / imaginary slices');
  ok(channels.some(s => s.start === bins && full(s.end)), 'real / imaginary slices');
  ok(slices.every(s => s.axis === 1 || (s.start === 0 && full(s.end))), 'only the real / imaginary slices cut');
}

function readSpectrum(graph, stft) {
  ok(stft.ci === 1 && stft.pad === 0 && !stft.b && stft.co % 2 === 0, 'STFT conv');
  const F = stft.co / 2;
  checkSlices(graph, F);
  const powers = graph.ops('Pow');
  ok(powers.length === 2 && powers.every(n => f32Of(graph.tensor(n.in[1]))[0] === 2), 'Pow 2');
  ok(graph.ops('Sqrt').length === 1, 'Sqrt');
  return { w: stft.w, F, K: stft.k, S: stft.stride };
}

function checkEncoder({ ops }, layers, width) {
  let input = ops('Sqrt')[0].out[0];
  const relus = ops('Relu');
  for (const [i, layer] of layers.entries()) {
    ok(layer.input === input, `encoder ${i} input`);
    ok(layer.k === 3 && layer.pad === 1 && layer.b, `encoder ${i}: k ${layer.k} pad ${layer.pad}`);
    ok(layer.ci === width, `encoder ${i} width`);
    const relu = relus.find(n => n.in[0] === layer.output);
    ok(relu, `encoder ${i} is not followed by ReLU`);
    input = relu.out[0];
    width = layer.co;
  }
}

function checkRecurrentInputs(node, { ops, ints }) {
  const { hidden_size, direction = 'forward', input_forget = 0, layout = 0, ...rest } = node.attrs;
  ok(direction === 'forward' && !input_forget && !layout && !Object.keys(rest).length, 'LSTM attributes');
  ok(!node.in[4], 'LSTM sequence_lens');
  ok(!node.in[7], 'LSTM peephole');
  const gathers = ops('Gather').filter(n => n.in[0] === 'state');
  const idx = gathers.map(n => ints(n.in[1])[0]).sort();
  ok(idx.join() === '0,1', 'state gathers 0 and 1');
  return Number(hidden_size);
}

function readRecurrent(graph, I) {
  const nodes = graph.ops('LSTM');
  ok(nodes.length === 1, 'one LSTM');
  const node = nodes[0], H = checkRecurrentInputs(node, graph);
  const [w, r, b] = node.in.slice(1, 4).map(graph.tensor);
  ok(w.dims.join() === [1, 4 * H, I].join(), 'LSTM input weight shape');
  ok(r.dims.join() === [1, 4 * H, H].join(), 'LSTM recurrent weight shape');
  ok(b.dims.join() === [1, 8 * H].join(), 'LSTM bias shape');
  const values = f32Of(b), bias = new Float32Array(4 * H);
  for (let j = 0; j < bias.length; j++) bias[j] = values[j] + values[bias.length + j];
  return { W: f32Of(w), R: f32Of(r), bias, H, I };
}

function readDecoder({ ops }, conv, width) {
  ok(conv.k === 1 && conv.co === 1 && conv.ci === width && conv.b, 'decoder conv');
  ok(conv.pad === 0 && conv.stride === 1, 'decoder padding or stride');
  const sig = ops('Sigmoid');
  ok(sig.length === 1 && sig[0].in[0] === conv.output, 'decoder sigmoid');
  ok(ops('ReduceMean').length === 1, 'decoder mean');
  return { w: conv.w, b: conv.b[0] };
}

function branchModel(nodes, parentInits) {
  const graph = readBranch(nodes, parentInits);
  const padRight = readPadding(graph);
  const convs = graph.ops('Conv');
  ok(convs.length === 6, `${convs.length} Conv nodes, expected 6`);
  const layers = convs.map(n => readConvolution(n, graph.tensor));
  const stft = readSpectrum(graph, layers[0]);
  const enc = layers.slice(1, 5);
  checkEncoder(graph, enc, stft.F);
  const lstm = readRecurrent(graph, enc.at(-1).co);
  const dec = readDecoder(graph, layers[5], lstm.H);
  return { padRight, stft, enc, lstm, dec };
}

function rateSwitch(graph) {
  const eq = graph.nodes.find((n) => n.op === 'Equal'), iff = graph.nodes.find((n) => n.op === 'If');
  ok(eq && iff && iff.in[0] === eq.out[0] && eq.in.includes('sr'), 'If(sr == …)');
  const srConst = eq.in.find((x) => x !== 'sr');
  const sr = intsOf(graph.inits.get(srConst) ?? graph.consts.get(srConst) ?? fail('sr constant'))[0];
  ok(sr === 16000, `If(sr == ${sr})`);
  return iff;
}

/** extractSilero(graph) → { 16000: branch, 8000: branch } (only the branches that parse; at least one). */
export function extractSilero(graph) {
  ok(graph.inputs.join() === 'input,state,sr' && graph.outputs.join() === 'output,stateN', `I/O ${graph.inputs} → ${graph.outputs}`);
  const iff = rateSwitch(graph);
  const out = {};
  for (const [rate, br] of [[16000, iff.attrs.then_branch], [8000, iff.attrs.else_branch]]) {
    try { out[rate] = branchModel(br, graph.inits); } catch (e) { out[`${rate}_reason`] = String(e.message); }
  }
  ok(out[16000] || out[8000], `no branch parsed (${out['16000_reason']}; ${out['8000_reason']})`);
  return out;
}

/** Time steps after each stage for an N-sample chunk: STFT frames, then each encoder conv. */
export function sileroLengths(br, N) {
  const T = Math.floor((N + br.padRight - br.stft.K) / br.stft.S) + 1;
  const L = [T];
  for (const c of br.enc) L.push(Math.floor((L.at(-1) + 2 * c.pad - c.k) / c.stride) + 1);
  return L;
}
/** null, or why an [B, N] chunk at this rate is not one the graph runs as a single LSTM step. */
export function sileroReason(model, sr, B, N) {
  const br = model[sr];
  if (!br) return `sr ${sr} (accelerated: ${[16000, 8000].filter((r) => model[r]).join(', ')})`;
  if (N <= br.padRight) return `chunk of ${N} samples (reflect padding needs more than ${br.padRight})`;
  const L = sileroLengths(br, N);
  if (L[0] < 1) return `chunk of ${N} samples is shorter than one STFT frame`;
  if (L.at(-1) !== 1) return `chunk of ${N} samples gives ${L.at(-1)} encoder steps (the export runs exactly one)`;
  if (!(B >= 1 && B <= 64)) return `batch ${B} (accelerated: 1–64)`;
  return null;
}

// Match the float32 rational approximations used by ONNX Runtime MLAS.
// Coefficients from logistic.cpp and tanh.cpp, Microsoft Corporation, MIT.
// See ATTRIBUTION.md. Signed saturation matters for small VAD probabilities.
const round = Math.fround;
const sigmoidP = Float32Array.of(4.37031012579801e-11, 1.15627324459942e-7, 6.08574864600143e-5, 8.51377133304701e-3, 2.48287947061529e-1);
const sigmoidQ = Float32Array.of(6.10247389755681e-13, 5.76102136993427e-9, 6.29106785017040e-6, 1.70198817374094e-3, 1.16817656904453e-1, 9.93151921023180e-1);
const tanhP = Float32Array.of(-2.76076847742355e-16, 2.00018790482477e-13, -8.60467152213735e-11, 5.12229709037114e-8, 1.48572235717979e-5, 6.37261928875436e-4, 4.89352455891786e-3);
const tanhQ = Float32Array.of(1.19825839466702e-6, 1.18534705686654e-4, 2.26843463243900e-3, 4.89352518554385e-3);

export const activationCoefficients = { sigmoidP, sigmoidQ, tanhP, tanhQ };

function polynomial(coefficients, x, multiplyAdd) {
  let value = coefficients[0];
  for (let i = 1; i < coefficients.length; i++) value = multiplyAdd(value, x, coefficients[i]);
  return value;
}

function rational(value, limit, numerator, denominator, multiplyAdd) {
  const x = round(Math.min(limit, Math.max(-limit, value)));
  const square = round(x * x);
  return round(round(x * polynomial(numerator, square, multiplyAdd)) / polynomial(denominator, square, multiplyAdd));
}

function orderedScore(hidden, weights) {
  let score = 0;
  for (let i = 0; i < hidden.length; i++) {
    score = round(score + Math.max(0, hidden[i]) * weights[i]);
  }
  return score;
}

// The one-column MLAS WASM GEMV initializes from the first product,
// adds groups of four, then accumulates leftover products individually.
function webScore(hidden, weights) {
  const product = i => round(Math.max(0, hidden[i]) * weights[i]);
  let sum = product(0), i = 1;
  for (; i + 4 <= hidden.length; i += 4) {
    const pair = round(product(i) + product(i + 1));
    const group = round(round(pair + product(i + 2)) + product(i + 3));
    sum = round(sum + group);
  }
  for (; i < hidden.length; i++) sum = round(sum + product(i));
  return sum;
}

function arithmetic(split) {
  const multiplyAdd = split
    ? (a, b, c) => round(round(a * b) + c)
    : (a, b, c) => round(a * b + c);
  function sigmoid(value) {
    const centered = rational(value, 18, sigmoidP, sigmoidQ, multiplyAdd);
    return Math.max(0, Math.min(1, round(0.5 + centered)));
  }
  const tanh = value => rational(value, 9, tanhP, tanhQ, multiplyAdd);
  return { multiplyAdd, sigmoid, tanh, score: split ? webScore : orderedScore };
}

function spectrum(samples, branch, frames) {
  const { padRight, stft: { F, K, S }, transform } = branch;
  const n = samples.length, padded = new Float32Array(n + padRight);
  padded.set(samples);
  for (let j = 0; j < padRight; j++) padded[n + j] = samples[n - 2 - j];

  const magnitude = new Float32Array(F * frames);
  for (let t = 0; t < frames; t++) {
    const bins = transform(padded.subarray(t * S, t * S + K));
    for (let j = 0; j < F; j++) {
      const re = bins[j], im = bins[j + F];
      magnitude[j * frames + t] = Math.sqrt(round(round(re * re) + round(im * im)));
    }
  }
  return magnitude;
}

function convolve(x, layer, length, steps) {
  const { ci, co, k, stride, pad, project, b } = layer;
  const column = new Float32Array(ci * k), out = new Float32Array(co * steps);
  for (let step = 0; step < steps; step++) {
    for (let channel = 0; channel < ci; channel++) {
      for (let offset = 0; offset < k; offset++) {
        const t = step * stride - pad + offset;
        column[channel * k + offset] = t >= 0 && t < length ? x[channel * length + t] : 0;
      }
    }
    const values = project(column);
    for (let row = 0; row < co; row++) out[row * steps + step] = Math.max(0, values[row] + b[row]);
  }
  return out;
}

function decode(branch, features, previous, cell, next, nextCell) {
  // The graph adds separately rounded input and recurrent projections
  // before the combined bias. Concatenating the two inputs changes state.
  const { input, recurrent, lstm: { H, bias }, dec } = branch;
  const a = input(features), b = recurrent(previous);
  const gate = j => round(a[j] + b[j]) + bias[j];
  const { multiplyAdd, sigmoid, tanh, score } = branch.math;
  for (let j = 0; j < H; j++) {
    const update = round(sigmoid(gate(j)) * tanh(gate(3 * H + j)));
    nextCell[j] = multiplyAdd(sigmoid(gate(2 * H + j)), cell[j], update);
    next[j] = sigmoid(gate(H + j)) * tanh(nextCell[j]);
  }
  return sigmoid(score(next, dec.w) + dec.b);
}

function prepareBranch(branch, { prepare, split }) {
  const { stft, enc, lstm: { H, I, W, R } } = branch;
  return {
    ...branch, math: arithmetic(split),
    transform: prepare(stft.w, 2 * stft.F, stft.K),
    layers: enc.map(c => ({ ...c, project: prepare(c.w, c.co, c.ci * c.k) })),
    input: prepare(W, 4 * H, I),
    recurrent: prepare(R, 4 * H, H),
  };
}

/** Prepare the two sample rates once. Each call returns fresh output and state buffers. */
export function createSilero(model, core) {
  const branches = {};
  for (const rate of [16000, 8000]) {
    if (model[rate]) branches[rate] = prepareBranch(model[rate], core);
  }
  function run(input, state, sr, B, N) {
    const branch = branches[sr], H = branch.lstm.H;
    const lengths = sileroLengths(branch, N);
    const output = new Float32Array(B), stateN = new Float32Array(2 * B * H);
    const row = (array, index) => array.subarray(index * H, (index + 1) * H);
    for (let b = 0; b < B; b++) {
      let features = spectrum(input.subarray(b * N, (b + 1) * N), branch, lengths[0]);
      for (const [i, layer] of branch.layers.entries()) {
        features = convolve(features, layer, lengths[i], lengths[i + 1]);
      }
      output[b] = decode(branch, features, row(state, b), row(state, B + b), row(stateN, b), row(stateN, B + b));
    }
    return { output, stateN };
  }
  return { run, path: core.path };
}

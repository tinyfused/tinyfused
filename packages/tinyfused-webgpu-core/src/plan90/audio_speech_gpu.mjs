// SPDX-License-Identifier: MIT
import { checkAst, checkWhisper } from './audio_speech.mjs';

const fp32Ast = tfw => tfw.arch === 'ast' && tfw.manifest?.format === 'plan90_ast_fp32';
function matrix(g, tfw, name, count) {
  return fp32Ast(tfw) ? g.wF32(tfw, name, count) : g.wF16(tfw, name, count);
}

// Pre-norm, full self-attention and a GELU MLP. After the sole input upload,
// intermediate activations are written only by ordered dispatches. Once a
// residual is complete all other scratch can be reused by the next sublayer.
function encode(tfw, g, tokens, whisper, B = 1) {
  const c = tfw.config;
  const S = whisper ? c.enc_max_pos : c.max_pos;
  const M = B * S;
  const D = whisper ? c.enc_d : c.d_model;
  const H = whisper ? c.enc_heads : c.num_heads;
  const Dh = D / H;
  const Mlp = whisper ? c.enc_mlp_dim : c.mlp_dim;
  const layers = whisper ? c.enc_layers : c.num_layers;
  const attentionOptions = fp32Ast(tfw) ? { ast: true } : undefined;
  const norm = (x, p) => g.norm(x, g.wF32(tfw, p + '.w', D), g.wF32(tfw, p + '.b', D), M, D, false, c.ln_eps);
  const linear = (x, w, b, k, n, act = 0) =>
    g.linear(x, matrix(g, tfw, w, n * k), g.wF32(tfw, b, n), M, k, n, { act });

  const pos = g.wF32(tfw, whisper ? 'enc.pos' : 'pos_emb', S * D);
  // Treat the position table as one row of S*D columns broadcast across B.
  let x = B === 1 ? g.elem(1, M * D, tokens, pos, null) : g.elem(9, M * D, tokens, pos, null, B, S * D);
  g.pool.releaseAll(x);
  for (let l = 0; l < layers; l++) {
    const p = (whisper ? 'enc.L' : 'L') + l + '.';
    const a = norm(x, p + (whisper ? 'attn_ln' : 'ln1'));
    const qkv = linear(a, p + 'qkv.w', p + 'qkv.b', D, 3 * D);
    if (B > 1) g.pool.releaseAll(x, qkv);
    const [q, k, v] = g.splitQKV(qkv, M, D);
    if (B > 1) g.pool.releaseAll(x, q, k, v);
    const attn = g.attention(q, k, v, B, S, S, H, H, Dh, 1 / Math.sqrt(Dh), attentionOptions);
    if (B > 1) g.pool.releaseAll(x, attn);
    x = g.elem(1, M * D, x, linear(attn, p + 'out.w', p + 'out.b', D, D), null);
    g.pool.releaseAll(x);

    const m = norm(x, p + (whisper ? 'ff2_ln' : 'ln2'));
    const hidden = linear(m, p + (whisper ? 'ff2.w1' : 'fc1.w'), p + (whisper ? 'ff2.b1' : 'fc1.b'), D, Mlp, 3);
    if (B > 1) g.pool.releaseAll(x, hidden);
    const out = linear(hidden, p + (whisper ? 'ff2.w2' : 'fc2.w'), p + (whisper ? 'ff2.b2' : 'fc2.b'), Mlp, D);
    x = g.elem(1, M * D, x, out, null);
    g.pool.releaseAll(x);
  }
  return norm(x, whisper ? 'enc.ln' : 'fin_ln');
}

export async function runWhisperGpu(tfw, inputs, g, checkedGpuWork) {
  const plan = checkWhisper(tfw, inputs, g.device.limits ?? {});
  // Each submit needs its own error scopes. Awaiting a readback closes
  // the synchronous encoding phase for the previous command buffer.
  const submit = part => checkedGpuWork(g, () => whisperBlock(tfw, part, g));
  if (!plan) return submit(inputs);
  for (const chunk of plan.chunks) chunk.write(await submit(chunk.input));
  return plan.output;
}

function whisperBlock(tfw, inputs, g) {
  const { enc_d: D, n_mels: mels } = tfw.config;
  const { B } = inputs;
  if (B === 1) g.begin();
  else g.begin(`whisper:${B}`, { bestFit: true });
  const first = g.conv1d(g.upload(inputs.mel), g.wF32(tfw, 'stem1.w', D * mels * 3),
    g.wF32(tfw, 'stem1.b', D), B, mels, inputs.T, D, 3, { pad: 1, act: 3 });
  const second = g.conv1d(first.t, g.wF32(tfw, 'stem2.w', D * D * 3),
    g.wF32(tfw, 'stem2.b', D), B, D, first.T, D, 3, { stride: 2, pad: 1, act: 3 });
  const tokens = g.elem(11, B * second.T * D, second.t, null, null, D, second.T);
  return g.flushAndRead(encode(tfw, g, tokens, true, B));
}

export function runAstGpu(tfw, inputs, g) {
  checkAst(tfw, inputs);
  const c = tfw.config;
  const { d_model: D, max_pos: S, patch_h: kh, patch_w: kw } = c;
  const { B } = inputs;
  if (B === 1) g.begin();
  else g.begin(`ast:${B}:${S}:${D}:${c.mlp_dim}`, { bestFit: true });
  const patch = g.conv2d(g.upload(inputs.spec), matrix(g, tfw, 'patch.w', D * kh * kw),
    g.wF32(tfw, 'patch.b', D), B, inputs.H, inputs.W, 1, D, kh, kw, { sh: c.stride_h, sw: c.stride_w });
  const prefix = g.spatial(4, 2 * D, g.wF32(tfw, 'cls_tok', D), g.wF32(tfw, 'dist_tok', D), D, D);
  // A zero source stride repeats the two learned rows for each example.
  const prefixes = B === 1 ? prefix : g.spatial(0, B * 2 * D, prefix, null, 0, 0, 2 * D);
  const tokens = g.spatial(4, B * S * D, prefixes, patch.t, 2 * D, (S - 2) * D);
  const states = encode(tfw, g, tokens, false, B);
  // Gather CLS and distillation rows with a full sequence stride before pooling.
  const pairs = B === 1 ? states : g.spatial(0, B * 2 * D, states, null, S * D, 0, 2 * D);
  const avg = g.spatial(1, B * D, pairs, null, 2, D);
  const head = g.norm(avg, g.wF32(tfw, 'head_ln.w', D), g.wF32(tfw, 'head_ln.b', D), B, D, false, c.ln_eps);
  const logits = g.linear(head, matrix(g, tfw, 'head.w', c.num_classes_pad * D),
    g.wF32(tfw, 'head.b', c.num_classes), B, D, c.num_classes_pad, { outCols: c.num_classes });
  return g.flushAndRead(logits);
}

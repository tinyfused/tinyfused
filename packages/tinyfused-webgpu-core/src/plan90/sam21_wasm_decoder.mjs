// SPDX-License-Identifier: MIT
// SAM 2.1 Hiera Tiny. A single fixed positive point, no box, mask or memory.
const WIDTH = 256, PIXELS = 64 * 64, TOKENS = 8, HEADS = 8;
const FEATURE_LENGTHS = [256*256*32, 128*128*64, PIXELS*WIDTH];
const f32 = Math.fround, TAU = f32(2 * Math.PI);

function checked(x, length, name) {
  if (!(x instanceof Float32Array) || x.length !== length)
    throw Error('Invalid SAM 2.1 decoder '+name);
  for (let i=0; i<length; i++) {
    if (!Number.isFinite(x[i])) throw Error('Nonfinite SAM 2.1 decoder '+name);
  }
  return x;
}

// HF uses a shared [2,128] Fourier basis and concatenates sin, then cos.
// Keep both dot products and the angle in FP32 before evaluating the trig.
function fourier(out, offset, x, y, basis) {
  for (let j=0; j<128; j++) {
    const dot = f32(f32(x * basis[j]) + f32(y * basis[128+j]));
    const phase = f32(TAU * dot);
    out[offset+j] = Math.sin(phase);
    out[offset+128+j] = Math.cos(phase);
  }
}

function prompt(values, neck) {
  const param = (name, rows=1) => checked(values(name), rows*WIDTH, name);
  const memory = param('no_memory_embedding');
  const dense = param('prompt_encoder.no_mask_embed.weight');
  const basis = param('shared_image_embedding.positional_embedding');
  const shared = param('prompt_encoder.shared_embedding.positional_embedding');
  for (let j=0; j<128; j++) {
    const extent = (63/64) * (Math.abs(basis[j]) + Math.abs(basis[128+j]));
    if (basis[j] !== shared[j] || basis[128+j] !== shared[128+j] || !Number.isFinite(f32(TAU * extent)))
      throw Error('Invalid SAM 2.1 shared positional embeddings');
  }

  const tokens = new Float32Array(TOKENS*WIDTH);
  tokens.set(param('mask_decoder.obj_score_token.weight'));
  tokens.set(param('mask_decoder.iou_token.weight'), WIDTH);
  tokens.set(param('mask_decoder.mask_tokens.weight',4), 2*WIDTH);
  tokens.set(param('prompt_encoder.not_a_point_embed.weight'), 7*WIDTH);
  const point = param('prompt_encoder.point_embed.weight',4);
  fourier(tokens, 6*WIDTH, (480+0.5)/512-1, (270+0.5)/512-1, basis);
  for (let c=0; c<WIDTH; c++) tokens[6*WIDTH+c] += point[WIDTH+c];

  // Features already have contiguous NHWC rows. Preserve both FP32 additions
  // and leave all three encoder outputs untouched for the high-resolution head.
  const image = new Float32Array(neck.length), pe = new Float32Array(neck.length);
  for (let i=0; i<PIXELS; i++) {
    const start = i*WIDTH;
    for (let c=0; c<WIDTH; c++) {
      image[start+c] = f32(neck[start+c] + memory[c]) + dense[c];
      if (!Number.isFinite(image[start+c])) throw Error('Nonfinite SAM 2.1 decoder image');
    }
    fourier(pe, start, (i%64+0.5)/32-1, ((i>>6)+0.5)/32-1, basis);
  }
  return {tokens, image, pe};
}

function add(out, a, b) {
  for (let i=0; i<out.length; i++) out[i] = a[i] + b[i];
  return out;
}

// Resolve and check every parameter before the first decoder dispatch. The
// ops return owned arrays so residual additions may reuse projection outputs.
function transformer(ops, pair) {
  function params(name,k,n) {
    const p = pair('mask_decoder.transformer.'+name);
    if (!Array.isArray(p) || p.length !== 2) throw Error('Missing SAM 2.1 decoder '+name);
    checked(p[0], k*n, name+'.weight');
    checked(p[1], n, name+'.bias');
    return p;
  }
  function linear(name,k,n) {
    const [w,b] = params(name,k,n);
    return x => ops.linear(x,w,b,x.length/k,k,n);
  }
  function norm(name) {
    const [w,b] = params(name,1,WIDTH);
    return x => ops.layerNorm(x,w,b,x.length/WIDTH,WIDTH,1e-5);
  }
  function attention(name,dh) {
    const d = HEADS*dh;
    const q = linear(name+'.q_proj',WIDTH,d);
    const k = linear(name+'.k_proj',WIDTH,d);
    const v = linear(name+'.v_proj',WIDTH,d);
    const out = linear(name+'.o_proj',d,WIDTH);
    return (query,key,value,residual) => {
      const m = query.length/WIDTH, n = key.length/WIDTH;
      const context = ops.samAttention(q(query),k(key),v(value),1,m,n,HEADS,dh,1/Math.sqrt(dh));
      if (!(context instanceof Float32Array) || context.length !== m*d)
        throw Error('Invalid SAM 2.1 decoder attention '+name);
      const y = out(context);
      return residual ? add(y,y,residual) : y;
    };
  }
  const layers = [0,1].map(i => {
    const key = 'layers.'+i+'.';
    return {
      self: attention(key+'self_attn',32), norm1: norm(key+'layer_norm1'),
      toImage: attention(key+'cross_attn_token_to_image',16), norm2: norm(key+'layer_norm2'),
      up: linear(key+'mlp.proj_in',WIDTH,2048), down: linear(key+'mlp.proj_out',2048,WIDTH),
      norm3: norm(key+'layer_norm3'),
      toTokens: attention(key+'cross_attn_image_to_token',16), norm4: norm(key+'layer_norm4'),
    };
  });
  return {layers, last:attention('final_attn_token_to_image',16), finalNorm:norm('layer_norm_final_attn')};
}

export function decodeSam21Wasm(ops, pair, values, features) {
  if (typeof ops?.samAttention !== 'function' || typeof ops.linear !== 'function' ||
      typeof ops.layerNorm !== 'function' || !Array.isArray(features) || features.length !== 3 ||
      FEATURE_LENGTHS.some((n,i) => !(features[i] instanceof Float32Array) || features[i].length !== n))
    throw Error('Invalid SAM 2.1 WASM decoder inputs');
  const {layers,last,finalNorm} = transformer(ops,pair);
  const {tokens,image,pe} = prompt(values,features[2]);
  const positioned = new Float32Array(tokens.length), dense = new Float32Array(image.length);
  let queries = tokens, keys = image;
  for (let i=0; i<layers.length; i++) {
    const l = layers[i];
    // Layer zero omits both PE and the residual in self attention. Later
    // queries use the original prompt embeddings for position throughout.
    const self = i ? positioned : queries;
    queries = l.norm1(l.self(self,self,queries,i ? queries : null));
    add(positioned,queries,tokens);
    add(dense,keys,pe);
    queries = l.norm2(l.toImage(positioned,dense,keys,queries));
    const hidden = l.up(queries);
    for (let j=0; j<hidden.length; j++) hidden[j] = Math.max(0,hidden[j]);
    const residual = l.down(hidden);
    queries = l.norm3(add(residual,residual,queries));

    // Only the image rows change in reverse attention. Its positioned token
    // keys become the next self-attention Q/K or the final forward queries.
    add(positioned,queries,tokens);
    keys = l.norm4(l.toTokens(dense,positioned,queries,keys));
  }
  add(dense,keys,pe);
  queries = finalNorm(last(positioned,dense,keys,queries));
  checked(queries, TOKENS*WIDTH, 'queries');
  checked(keys, PIXELS*WIDTH, 'keys');
  return {queries,keys};
}

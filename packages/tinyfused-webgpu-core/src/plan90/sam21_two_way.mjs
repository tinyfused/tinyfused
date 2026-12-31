// SPDX-License-Identifier: MIT
// SAM 2.1 Hiera Tiny. One positive point plus its learned padding token,
// four masks, IoU and object score. All eight tokens participate in attention.
const TOKENS = 8, PIXELS = 4096, WIDTH = 256, HEADS = 8;
const attentionBindings = `
@group(0) @binding(0) var<storage,read> q: array<vec4f>;
@group(0) @binding(1) var<storage,read> k: array<vec4f>;
@group(0) @binding(2) var<storage,read> v: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y: array<vec4f>;
`;

// One invocation per query head. Both self attention (D=32) and reverse
// cross attention (D=16) have exactly eight keys. Never include GEMM padding.
function attendTokens(dim) {
  const d = dim / 4;
  return attentionBindings + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let base = id.x * ${d}u;
  let head = id.x % 8u;
  var scores: array<f32,8>;
  var hi = -3.4e38;
  for (var j=0u; j<8u; j++) {
    let src = (j * 8u + head) * ${d}u;
    var s = 0.0;
    for (var c=0u; c<${d}u; c++) { s += dot(q[base+c],k[src+c]); }
    scores[j] = s * ${1/Math.sqrt(dim)};
    hi = max(hi,scores[j]);
  }
  var total = 0.0;
  for (var j=0u; j<8u; j++) {
    scores[j] = exp(scores[j]-hi);
    total += scores[j];
  }
  var acc: array<vec4f,${d}>;
  for (var j=0u; j<8u; j++) {
    let src = (j * 8u + head) * ${d}u;
    let p = scores[j] / total;
    for (var c=0u; c<${d}u; c++) { acc[c] += p * v[src+c]; }
  }
  for (var c=0u; c<${d}u; c++) { y[base+c] = acc[c]; }
}`;
}

// One workgroup per (token,head). Each lane covers exactly 32 image keys.
// The FP32 max, denominator and weighted sum each use a balanced reduction.
// Distinct shared arrays keep all three stages race-free across subgroups.
const attendImage = attentionBindings + `
var<workgroup> highs: array<f32,128>;
var<workgroup> totals: array<f32,128>;
var<workgroup> parts: array<vec4f,512>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  let base = (g.x * 8u + g.y) * 4u;
  var scores: array<f32,32>;
  var hi = -3.4e38;
  for (var j=0u; j<32u; j++) {
    let src = ((128u*j+l)*8u + g.y) * 4u;
    var s = 0.0;
    for (var c=0u; c<4u; c++) { s += dot(q[base+c],k[src+c]); }
    scores[j] = s * 0.25;
    hi = max(hi,scores[j]);
  }
  highs[l] = hi;
  workgroupBarrier();
  for (var step=64u; step>0u; step/=2u) {
    if (l<step) { highs[l] = max(highs[l],highs[l+step]); }
    workgroupBarrier();
  }
  var total = 0.0;
  for (var j=0u; j<32u; j++) {
    scores[j] = exp(scores[j]-highs[0]);
    total += scores[j];
  }
  totals[l] = total;
  workgroupBarrier();
  for (var step=64u; step>0u; step/=2u) {
    if (l<step) { totals[l] += totals[l+step]; }
    workgroupBarrier();
  }
  var acc: array<vec4f,4>;
  for (var j=0u; j<32u; j++) {
    let p = scores[j] / totals[0];
    let src = ((128u*j+l)*8u + g.y) * 4u;
    for (var c=0u; c<4u; c++) { acc[c] += p * v[src+c]; }
  }
  for (var c=0u; c<4u; c++) { parts[c*128u+l] = acc[c]; }
  workgroupBarrier();
  for (var step=64u; step>0u; step/=2u) {
    if (l<step) {
      for (var c=0u; c<4u; c++) { parts[c*128u+l] += parts[c*128u+l+step]; }
    }
    workgroupBarrier();
  }
  if (l<4u) { y[base+l] = parts[l*128u]; }
}`;

// Unlike the vision encoder these are torch.nn.LayerNorm defaults, eps=1e-5.
// The enclosing SAM graph requires fixed 32-lane subgroups.
const normalize = `enable subgroups;
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read> b: array<f32>;
@group(0) @binding(3) var<storage,read_write> y: array<f32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(subgroup_invocation_id) l: u32) {
  let base = g.x * 256u;
  var a: array<f32,8>;
  var sum = 0.0;
  for (var j=0u; j<8u; j++) { a[j] = x[base+j*32u+l]; sum += a[j]; }
  let mean = subgroupAdd(sum) / 256.0;
  var sq = 0.0;
  for (var j=0u; j<8u; j++) { a[j] -= mean; sq += a[j]*a[j]; }
  let r = inverseSqrt(subgroupAdd(sq)/256.0 + 1e-5);
  for (var j=0u; j<8u; j++) {
    let c = j*32u+l;
    y[base+c] = a[j]*r*w[c]+b[c];
  }
}`;

export function sam21TwoWay(g, pair, inputs) {
  if (g?.gpu !== true) throw Error('SAM 2.1 requires WebGPU');
  const {tokens, image, pe} = inputs ?? {};
  if (tokens?.size !== TOKENS*WIDTH*4 || image?.size !== PIXELS*WIDTH*4 ||
      pe?.size !== PIXELS*WIDTH*4 || image === pe) throw Error('Invalid SAM two-way inputs');

  function params(name, k, n) {
    const p = pair('mask_decoder.transformer.' + name);
    if (!Array.isArray(p) || p.length !== 2 ||
        !(p[0] instanceof Float32Array) || p[0].length !== k*n ||
        !(p[1] instanceof Float32Array) || p[1].length !== n)
      throw Error('Invalid SAM two-way weight or bias '+name);
    for (const a of p) for (let i=0; i<a.length; ++i)
      if (!Number.isFinite(a[i])) throw Error('Nonfinite SAM parameter '+name);
    return p;
  }
  // GEMM can fetch a physical tile of 32 rows for the tokens. Expose only
  // eight logical rows throughout, and return a tightly sized final buffer.
  const source = (rows, width) => g.alloc(Math.max(32,rows)*width);
  const sparse = source(TOKENS,WIDTH);
  g.point([tokens,sparse],TOKENS*WIDTH/4,'b[i] = a[i];',['vec4f','vec4f']);

  // Dense scratch lifetimes: K,V for forward attention, then Q,context for
  // reverse attention. The positioned image expires at the reverse Q GEMM.
  const dense = g.alloc(PIXELS*WIDTH);
  const a = g.alloc(PIXELS*128), b = g.alloc(PIXELS*128);
  function add(x,pos,rows) {
    const y = rows === PIXELS ? dense : source(rows,WIDTH);
    g.point([x,pos,y],rows*WIDTH/4,'c[i] = a[i] + b[i];',['vec4f','vec4f','vec4f']);
    return y;
  }
  function linear(name,x,rows,k,n,res=null,dest=null) {
    return g.linear(x,...params(name,k,n),rows,k,n,res?'BIAS_RESIDUAL_ADD':'BIAS',res,dest);
  }
  function norm(name,x,rows,final=false) {
    const [w,bias] = params(name,1,WIDTH);
    const y = final ? g.alloc(rows*WIDTH) : source(rows,WIDTH);
    g.shader(normalize,[x,g.alloc(WIDTH,w),g.alloc(WIDTH,bias),y],[rows,1,1]);
    return y;
  }
  function attention(name,query,key,value,res,m,n) {
    const d = m===TOKENS && n===TOKENS ? WIDTH : 128;
    const q = linear(name+'.q_proj',query,m,WIDTH,d,null,m===PIXELS?a:null);
    const k = linear(name+'.k_proj',key,n,WIDTH,d,null,n===PIXELS?a:null);
    const v = linear(name+'.v_proj',value,n,WIDTH,d,null,n===PIXELS?b:null);
    const y = m===PIXELS ? b : source(m,d);
    const grid = n===PIXELS ? [m,HEADS,1] : [m*HEADS/64,1,1];
    g.shader(n===PIXELS ? attendImage : attendTokens(d/HEADS),[q,k,v,y],grid);
    return linear(name+'.o_proj',y,m,d,WIDTH,res,m===PIXELS?dense:null);
  }

  let queries = sparse, keys = image, positioned = null;
  for (let i=0; i<2; ++i) {
    const l = 'layers.'+i+'.';
    // The first self attention omits both residual and positional addition.
    const self = positioned ?? queries;
    queries = norm(l+'layer_norm1',attention(l+'self_attn',self,self,queries,i?queries:null,TOKENS,TOKENS),TOKENS);
    const q = add(queries,tokens,TOKENS), k = add(keys,pe,PIXELS);
    queries = norm(l+'layer_norm2',attention(l+'cross_attn_token_to_image',q,k,keys,queries,TOKENS,PIXELS),TOKENS);

    // Sam2FeedForward uses its own ReLU default independently of hidden_act.
    const ff = linear(l+'mlp.proj_in',queries,TOKENS,WIDTH,2048);
    const act = source(TOKENS,2048);
    g.point([ff,act],TOKENS*2048/4,'b[i] = max(a[i], vec4f());',['vec4f','vec4f']);
    queries = norm(l+'layer_norm3',linear(l+'mlp.proj_out',act,TOKENS,2048,WIDTH,queries),TOKENS);

    // Reverse attention updates only keys. Reuse this exact positioned
    // query for the next self attention or the final token-to-image step.
    positioned = add(queries,tokens,TOKENS);
    keys = norm(l+'layer_norm4',attention(l+'cross_attn_image_to_token',k,positioned,queries,keys,PIXELS,TOKENS),PIXELS);
  }
  const last = attention('final_attn_token_to_image',positioned,add(keys,pe,PIXELS),keys,queries,TOKENS,PIXELS);
  return {queries:norm('layer_norm_final_attn',last,TOKENS,true),keys};
}

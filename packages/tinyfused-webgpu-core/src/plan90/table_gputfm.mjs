// SPDX-License-Identifier: MIT
// One page of microsoft/table-transformer-detection. The all-ones pixel mask
// leaves all 25 x 20 spatial tokens visible to both attention stacks.
const WIDTH = 256, FFN = 2048, TOKENS = 500, QUERIES = 15, HEADS = 8;

// torch.nn.LayerNorm defaults, population variance. Separate reductions
// let all lanes finish reading the mean before any scratch can be reused.
const tableLayerNorm = `
@group(0) @binding(0) var<storage,read> x: array<vec4f>;
@group(0) @binding(1) var<storage,read> gain: array<vec4f>;
@group(0) @binding(2) var<storage,read> bias: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y: array<vec4f>;
var<workgroup> sums: array<f32,64>;
var<workgroup> squares: array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = wg.x * 64u + lane;
  let elem = x[index];
  sums[lane] = (elem.x + elem.y) + (elem.z + elem.w);
  workgroupBarrier();
  for (var step=32u; step>0u; step/=2u) {
    if (lane < step) { sums[lane] += sums[lane+step]; }
    workgroupBarrier();
  }
  let centered = elem - vec4f(sums[0] / 256.0);
  squares[lane] = dot(centered,centered);
  workgroupBarrier();
  for (var step=32u; step>0u; step/=2u) {
    if (lane < step) { squares[lane] += squares[lane+step]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(squares[0] / 256.0 + 1e-5);
  y[index] = centered * inv * gain[lane] + bias[lane];
}`;

// One workgroup per (query,head). Scale Q before its dot product, as in HF.
// Each lane owns up to eight keys. Exclude tail lanes from every reduction
// without making any workgroup barrier depend on the input or lane index.
function tableAttention(keys) {
  const lanes = keys === QUERIES ? 16 : 64;
  const count = Math.ceil(keys / lanes);
  return `
@group(0) @binding(0) var<storage,read> q: array<vec4f>;
@group(0) @binding(1) var<storage,read> k: array<vec4f>;
@group(0) @binding(2) var<storage,read> v: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y: array<vec4f>;
var<workgroup> highs: array<f32,${lanes}>;
var<workgroup> totals: array<f32,${lanes}>;
var<workgroup> parts: array<vec4f,${lanes*8}>;
@compute @workgroup_size(${lanes})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let base = wg.x * 64u + wg.y * 8u;
  var scores: array<f32,${count}>;
  var hi = -3.4e38;
  for (var j=0u; j<${count}u; j++) {
    let keyIndex = lane + ${lanes}u*j;
    if (keyIndex < ${keys}u) {
      let src = keyIndex * 64u + wg.y * 8u;
      var score = 0.0;
      for (var c=0u; c<8u; c++) {
        score += dot(q[base+c] * ${1/Math.sqrt(32)}, k[src+c]);
      }
      scores[j] = score;
      hi = max(hi,score);
    }
  }
  highs[lane] = hi;
  workgroupBarrier();
  for (var step=${lanes/2}u; step>0u; step/=2u) {
    if (lane < step) { highs[lane] = max(highs[lane],highs[lane+step]); }
    workgroupBarrier();
  }
  var total = 0.0;
  for (var j=0u; j<${count}u; j++) {
    let keyIndex = lane + ${lanes}u*j;
    if (keyIndex < ${keys}u) {
      scores[j] = exp(scores[j]-highs[0]);
      total += scores[j];
    }
  }
  totals[lane] = total;
  workgroupBarrier();
  for (var step=${lanes/2}u; step>0u; step/=2u) {
    if (lane < step) { totals[lane] += totals[lane+step]; }
    workgroupBarrier();
  }
  var acc: array<vec4f,8>;
  for (var j=0u; j<${count}u; j++) {
    let keyIndex = lane + ${lanes}u*j;
    if (keyIndex < ${keys}u) {
      let src = keyIndex * 64u + wg.y * 8u;
      let p = scores[j] / totals[0];
      for (var c=0u; c<8u; c++) { acc[c] += v[src+c]*p; }
    }
  }
  for (var c=0u; c<8u; c++) { parts[c*${lanes}u+lane] = acc[c]; }
  workgroupBarrier();
  for (var step=${lanes/2}u; step>0u; step/=2u) {
    if (lane < step) {
      for (var c=0u; c<8u; c++) {
        let slot = c*${lanes}u+lane;
        parts[slot] += parts[slot+step];
      }
    }
    workgroupBarrier();
  }
  if (lane < 8u) { y[base+lane] = parts[lane*${lanes}u]; }
}`;
}

// The two last matrices have only three and four rows. Write logits first
// and normalized center/size coordinates second, with no padded channels.
const tableHeads = `
if (i < 45u) {
  let row = i / 3u;
  let col = i % 3u;
  var s = 0.0;
  for (var j=0u; j<64u; j++) { s += dot(a[row*64u+j], b[col*64u+j]); }
  g[i] = s + c[col];
} else {
  let row = (i-45u) / 4u;
  let col = (i-45u) % 4u;
  var s = 0.0;
  for (var j=0u; j<64u; j++) { s += dot(d[row*64u+j], e[col*64u+j]); }
  g[i] = 1.0 / (1.0 + exp(-(s + f[col])));
}`;

export function tableGpuTransform(g, get, position, features) {
  if (!(position instanceof Float32Array) || position.length !== TOKENS*WIDTH)
    throw Error('Invalid Table Transformer position grid');
  if (features?.size !== TOKENS*WIDTH*4) throw Error('Invalid Table Transformer features');
  const upload = (key, shape) => {
    const data = get(key,shape);
    return g.alloc(data.length,data);
  };
  const page = g.alloc(position.length,position);
  const learned = upload('model.query_position_embeddings.weight',[QUERIES,WIDTH]);

  // Allocate scratch once for all twelve layers. The two residual buffers
  // alternate. The encoder memory stays live for all six cross-attentions.
  // Leave enough physical rows for aligned tile loads. Only 500 or 15 are live.
  const scratch = () => g.alloc(512*WIDTH);
  const left = scratch(), right = scratch(), normalized = scratch(), positioned = scratch();
  const q = scratch(), k = scratch(), v = scratch(), context = scratch();
  const memory = scratch(), memoryPos = scratch(), wide = g.alloc(512*FFN);
  const other = x => x === left ? right : left;

  function norm(x, name, rows, out=normalized) {
    const w = upload(name+'.weight',[WIDTH]), b = upload(name+'.bias',[WIDTH]);
    g.shader(tableLayerNorm,[x,w,b,out],[rows,1,1]);
    return out;
  }
  function linear(x, name, rows, dest, {inner=WIDTH, width=WIDTH, residual=null, relu=false}={}) {
    const w = get(name+'.weight',[width,inner]), b = get(name+'.bias',[width]);
    const ep = residual ? 'BIAS_RESIDUAL_ADD' : relu ? 'BIAS_RELU' : 'BIAS';
    return g.linear(x,w,b,rows,inner,width,ep,residual,dest);
  }
  function addPosition(x, pos, rows, out) {
    g.point([x,pos,out],rows*WIDTH/4,'c[i] = a[i] + b[i];',['vec4f','vec4f','vec4f']);
  }
  function attend(x, name, rows, pos, cross=false) {
    const keys = cross ? TOKENS : rows;
    norm(x,name+'_layer_norm',rows);
    addPosition(normalized,pos,rows,positioned);
    linear(positioned,name+'.q_proj',rows,q);
    linear(cross?memoryPos:positioned,name+'.k_proj',keys,k);
    linear(cross?memory:normalized,name+'.v_proj',keys,v);
    g.shader(tableAttention(keys),[q,k,v,context],[rows,HEADS,1]);
    return linear(context,name+'.out_proj',rows,other(x),{residual:x});
  }
  function feed(x, prefix, rows) {
    norm(x,prefix+'final_layer_norm',rows);
    linear(normalized,prefix+'fc1',rows,wide,{width:FFN,relu:true});
    return linear(wide,prefix+'fc2',rows,other(x),{inner:FFN,residual:x});
  }

  let x = features;
  for (let i=0; i<6; i++) {
    const p = 'model.encoder.layers.'+i+'.';
    x = attend(x,p+'self_attn',TOKENS,page);
    x = feed(x,p,TOKENS);
  }
  norm(x,'model.encoder.layernorm',TOKENS,memory);
  addPosition(memory,page,TOKENS,memoryPos);

  // The decoder starts from zeros on every page. Keep them immutable.
  x = g.alloc(QUERIES*WIDTH,new Float32Array(QUERIES*WIDTH));
  for (let i=0; i<6; i++) {
    const p = 'model.decoder.layers.'+i+'.';
    x = attend(x,p+'self_attn',QUERIES,learned);
    x = attend(x,p+'encoder_attn',QUERIES,learned,true);
    x = feed(x,p,QUERIES);
  }
  norm(x,'model.decoder.layernorm',QUERIES);
  linear(normalized,'bbox_predictor.layers.0',QUERIES,left,{relu:true});
  linear(left,'bbox_predictor.layers.1',QUERIES,right,{relu:true});
  const result = g.alloc(105);
  const head = (name,n) => [upload(name+'.weight',[n,WIDTH]),upload(name+'.bias',[n])];
  g.point([normalized,...head('class_labels_classifier',3),right,...head('bbox_predictor.layers.2',4),result],
    105,tableHeads,['vec4f','vec4f','f32','vec4f','vec4f','f32','f32']);
  return result;
}

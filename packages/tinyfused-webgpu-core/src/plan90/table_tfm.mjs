// SPDX-License-Identifier: MIT
// microsoft/table-transformer-detection, one unpadded page. The validated
// getter returns FP32 views in Hugging Face order (linear weights are [N,K]).
const WIDTH = 256, SITES = 500, QUERIES = 15, FFN = 2048;

function check(x, length, name) {
  if (!(x instanceof Float32Array) || x.length !== length)
    throw new RangeError('Invalid Table Transformer '+name);
  for (let i=0; i<length; i++) {
    if (!Number.isFinite(x[i])) throw new RangeError('Nonfinite Table Transformer '+name);
  }
  return x;
}

function linear(ops,get,name,x,n=WIDTH,k=WIDTH) {
  const w = get(name+'.weight',[n,k]), b = get(name+'.bias',[n]);
  return ops.linear(x,w,b,x.length/k,k,n);
}

function norm(ops,get,name,x) {
  const w = get(name+'.weight',[WIDTH]), b = get(name+'.bias',[WIDTH]);
  return ops.layerNorm(x,w,b,x.length/WIDTH,WIDTH,1e-5);
}

function add(a,b,out=new Float32Array(a.length)) {
  for (let i=0; i<a.length; i++) out[i] = a[i] + b[i];
  return out;
}

function relu(x) {
  for (let i=0; i<x.length; i++) x[i] = Math.max(0,x[i]);
  return x;
}

function attention(ops,get,name,x,position,memory) {
  const values = norm(ops,get,name+'_layer_norm',x);
  const positioned = add(values,position);
  // Only Q and K include positions. In cross attention, the encoder's
  // final norm has already produced the values for all six decoder layers.
  const q = linear(ops,get,name+'.q_proj',positioned);
  const k = linear(ops,get,name+'.k_proj',memory ? memory.key : positioned);
  const v = linear(ops,get,name+'.v_proj',memory ? memory.value : values);
  const context = ops.samAttention(q,k,v,1,q.length/WIDTH,k.length/WIDTH,8,32,1/Math.sqrt(32));
  const delta = linear(ops,get,name+'.out_proj',context);
  return add(x,delta,delta);
}

function stack(ops,get,name,x,position,memory) {
  for (let i=0; i<6; i++) {
    const layer = name+'.layers.'+i;
    x = attention(ops,get,layer+'.self_attn',x,position);
    if (memory) x = attention(ops,get,layer+'.encoder_attn',x,position,memory);
    const input = norm(ops,get,layer+'.final_layer_norm',x);
    const hidden = relu(linear(ops,get,layer+'.fc1',input,FFN));
    const delta = linear(ops,get,layer+'.fc2',hidden,WIDTH,FFN);
    x = add(x,delta,delta);
  }
  return norm(ops,get,name+'.layernorm',x);
}

// Internal test boundary. The decoder starts with zero content and learned positions.
export function tableQueries(ops,get,position,features) {
  check(position,SITES*WIDTH,'position');
  check(features,SITES*WIDTH,'features');
  const learned = get('model.query_position_embeddings.weight',[QUERIES,WIDTH]);
  const value = stack(ops,get,'model.encoder',features,position);
  const memory = {key:add(value,position),value};
  const empty = new Float32Array(QUERIES*WIDTH);
  const queries = stack(ops,get,'model.decoder',empty,learned,memory);
  return check(queries,QUERIES*WIDTH,'queries');
}

export function tableTransform(ops,get,position,features) {
  const queries = tableQueries(ops,get,position,features);
  const logits = linear(ops,get,'class_labels_classifier',queries,3);
  const hidden = relu(linear(ops,get,'bbox_predictor.layers.0',queries));
  const projected = relu(linear(ops,get,'bbox_predictor.layers.1',hidden));
  const boxes = linear(ops,get,'bbox_predictor.layers.2',projected,4);
  check(logits,QUERIES*3,'logits');
  check(boxes,QUERIES*4,'boxes');
  const out = new Float32Array(logits.length+boxes.length);
  out.set(logits);
  for (let i=0; i<boxes.length; i++) out[logits.length+i] = 1/(1+Math.exp(-boxes[i]));
  return out;
}

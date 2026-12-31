// SPDX-License-Identifier: MIT
// One installed suno/bark-small graph. The public runner owns graph pins,
// input validation, serialization and finite checks. No inputs or results
// are retained between calls. Scratch and immutable weights serve one row.
import { GpuWorkError } from '../gpu_work.mjs';
import { PAGE, embedding, norm, flash, attentionParams, pack, decode, vector, matrix } from './bark_gpu_kernels.mjs';
import {
  bindBuffers, checkGpuLimits, compileKernelMap, createDeviceChecker, createGpuSession,
} from './ssflow_session.mjs';

const D = 768, LIMIT = 1024, LAYERS = 12, STATES = 2 * LAYERS;

function checkBarkLimits(limits, semantic) {
  const err = () => new GpuWorkError('Bark GPU limits');
  const maxBytes = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
  if (!(maxBytes > 0)) throw err();
  checkGpuLimits(limits, [
    ['maxComputeWorkgroupsPerDimension', LIMIT],
    ['maxStorageBuffersPerShaderStage', semantic ? 7 : 4, 8],
    ['maxComputeWorkgroupStorageSize', 8704, 16384],
    ['maxComputeInvocationsPerWorkgroup', 256, 256],
  ], err);
  return maxBytes;
}

function createBarkAllocator(device, get, owned, maxBytes) {
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  function alloc(count, flags = storage, data = null) {
    if (!(count > 0 && count * 4 <= maxBytes)) throw new GpuWorkError('Bark buffer exceeds GPU limits');
    const buf = device.createBuffer({ size: count * 4, usage: flags });
    owned.add(buf);
    if (data) device.queue.writeBuffer(buf, 0, data);
    return buf;
  }
  function weights(name, ...dims) {
    const w = get(name, dims);
    if (!(w instanceof Float32Array) || w.length !== dims.reduce((a, b) => a * b))
      throw Error('Wrong Bark weight ' + name);
    return w;
  }
  return { alloc, weights, store: w => alloc(w.length, storage, w) };
}

const embedGrid = S => [3, S, 1];
const packGrid = (S, P) => [3, S + P, 1];
const decodeGrid = () => [12, 1, 1];
const normGrid = tail => S => [tail ? 1 : S, 1, 1];
const vecGrid = n => () => [n / 32, 1, 1];
const matGrid = n => S => [Math.ceil(n / 64), Math.ceil(S / 64), 1];
const attnGrid = fine => (S, P) => flash.dispatch(attentionParams(S, P, fine));

function barkNormOp(ctx, fine, name, last = false) {
  const gain = ctx.store(ctx.weights(name + '.weight', D));
  const shift = fine ? [ctx.store(ctx.weights(name + '.bias', D))] : [];
  const tail = last && !fine;
  ctx.add(ctx.op(last ? 'final_norm' : 'norm', () => norm(fine, tail),
    [ctx.dims, ctx.hidden, gain, ...shift, ctx.mid], normGrid(tail)));
}

function barkProjectOp(ctx, fine, kind, name, k, n, x, y) {
  const head = kind === 'head';
  const suffix = fine ? '.weight.T' : '.weight';
  const w = head && fine ? ctx.pages[0] : ctx.store(ctx.weights(name + suffix, k, n));
  const gemv = () => ctx.op(kind + '_vec', () => vector(k, n, kind), [x, w, y], vecGrid(n));
  if (head && !fine) { ctx.add(gemv()); return; }
  const gemm = ctx.op(kind, () => matrix(k, n, kind), [ctx.dims, x, w, y], matGrid(n));
  ctx.add(gemm, fine ? gemm : gemv());
}

function recordBarkLayers(ctx, fine) {
  const { alloc, dims, fa, hidden, mid, large, packed, previous, fresh, add, op } = ctx;
  const normalize = (name, last) => barkNormOp(ctx, fine, name, last);
  const project = (kind, name, k, n, x, y) => barkProjectOp(ctx, fine, kind, name, k, n, x, y);
  for (let i = 0; i < LAYERS; i++) {
    const prefix = 'layers.' + i + '.';
    normalize(prefix + 'layernorm_1');
    project('qkv', prefix + 'attn.att_proj', D, 3 * D, mid, large);
    if (!fine) {
      const past = alloc(2 * LIMIT * D);
      previous.push(past);
      const layer = alloc(4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, new Uint32Array([i, 0, 0, 0]));
      add(op('pack', () => pack, [dims, large, past, packed, fresh, layer], packGrid));
    }
    const kv = fine ? large : packed;
    const attention = op('attention', () => flash.code, [fa, large, kv, kv, mid], attnGrid(fine));
    add(attention, fine ? attention : op('decode', () => decode, [dims, large, packed, mid], decodeGrid));
    project('out', prefix + 'attn.out_proj', D, D, mid, hidden);
    normalize(prefix + 'layernorm_2');
    project('ff1', prefix + 'mlp.in_proj', D, 4 * D, mid, large);
    project('ff2', prefix + 'mlp.out_proj', 4 * D, D, large, hidden);
  }
  normalize('layernorm_final', true);
  project('head', 'lm_head', D, ctx.vocab, mid, ctx.logits);
}

function barkStageMeta(stage) {
  const fine = stage === 'fine', semantic = stage === 'semantic';
  const vocab = fine ? 1056 : semantic ? 10048 : 12096;
  return {
    fine, semantic, vocab,
    idMult: fine ? 8 : semantic ? 2 : 1,
    logitSize: fine ? LIMIT * vocab : vocab,
    freshSize: fine ? 0 : STATES * LIMIT * D,
  };
}

function loadBarkEmbeds(weights, store, fine, semantic) {
  const position = store(weights(fine ? 'position' : 'position_embeds_layer.weight', LIMIT, D));
  const table = fine ? weights('tables', 8, 1056, D)
    : weights('input_embeds_layer.weight', semantic ? 129600 : 12096, D);
  const pages = [];
  for (let at = 0; at < table.length; at += PAGE * D) pages.push(store(table.subarray(at, at + PAGE * D)));
  return { position, pages };
}

function record(device, get, stage, owned) {
  const { fine, semantic, vocab, idMult, logitSize, freshSize } = barkStageMeta(stage);
  const usage = GPUBufferUsage;
  const storage = usage.STORAGE | usage.COPY_DST, uniform = usage.UNIFORM | usage.COPY_DST;
  const maxBytes = checkBarkLimits(device.limits, semantic);
  const { alloc, weights, store } = createBarkAllocator(device, get, owned, maxBytes);
  const { position, pages } = loadBarkEmbeds(weights, store, fine, semantic);

  const dims = alloc(4, uniform), fa = alloc(16, uniform), ids = alloc(idMult * LIMIT);
  const hidden = alloc(LIMIT * D), mid = alloc(LIMIT * D), large = alloc(LIMIT * 4 * D);
  const packed = fine ? null : alloc(LIMIT * 2 * D), previous = [];
  const logits = alloc(logitSize, storage | usage.COPY_SRC);
  const fresh = fine ? null : alloc(freshSize, storage | usage.COPY_SRC);
  const staging = alloc(logitSize + freshSize, usage.MAP_READ | usage.COPY_DST);

  // Build two immutable command lists sharing the same resident weights.
  // Causal S=1 uses vector products and a single-query reduction per head.
  const programs = new Map(), sequence = [], single = [];
  const op = (key, source, buffers, grid) => {
    if (!programs.has(key)) programs.set(key, source());
    return { key, buffers, grid };
  };
  const add = (wide, narrow = wide) => {
    sequence.push(wide);
    if (!fine) single.push(narrow);
  };
  add(op('embed', () => embedding(stage), [dims, ids, ...pages, position, hidden], embedGrid));
  recordBarkLayers({
    alloc, weights, store, dims, fa, hidden, mid, large, packed, previous, fresh, pages, vocab, logits, add, op,
  }, fine);
  return { programs, sequence, single, dims, fa, ids, previous, fresh, logits, logitSize, staging, fine, semantic };
}

async function setup(device, get, stage, owned, checked) {
  const graph = await checked(() => record(device, get, stage, owned));
  const pipes = await checked(() => compileKernelMap(device, `p90_bark_${stage}_`, [...graph.programs]));
  return checked(() => {
    for (const step of new Set([...graph.sequence, ...graph.single])) {
      step.pipe = pipes.get(step.key);
      step.group = bindBuffers(device, step.key, step.pipe, step.buffers);
    }
    graph.programs.clear();
    return graph;
  });
}

function upload(queue,g,data,b,S,P){
  const width=g.fine?8*S:S;
  queue.writeBuffer(g.ids,0,data.ids.subarray(b*width,(b+1)*width));
  if(g.semantic)queue.writeBuffer(g.ids,4*S,data.history.subarray(b*S,(b+1)*S));
  if(P>0){
    const n=P*D;
    for(let i=0;i<STATES;i++)
      queue.writeBuffer(g.previous[i>>1],(i%2)*4*n,data.past[i].subarray(b*n,(b+1)*n));
  }
}

function submit(device,stage,g,work,S,P){
  const encoder=device.createCommandEncoder({label:'p90-bark-'+stage});
  const pass=encoder.beginComputePass();
  for(const step of S===1?g.single:g.sequence){
    pass.setPipeline(step.pipe);
    pass.setBindGroup(0,step.group);
    const grid=step.grid(S,P);
    work.dispatches++;
    pass.dispatchWorkgroups(...grid);
  }
  pass.end();
  const bytes=g.logitSize*4;
  const freshBytes=g.fine?0:STATES*S*D*4;
  encoder.copyBufferToBuffer(g.logits,0,g.staging,0,bytes);
  if(freshBytes)encoder.copyBufferToBuffer(g.fresh,0,g.staging,bytes,freshBytes);
  const command=encoder.finish();
  work.submits++;
  device.queue.submit([command]);
  return bytes+freshBytes;
}

// Only the new words are mapped. Past tensors are not aliases of present:
// each [B,12,T,64] output owns its storage, including the copied prefix.
function joinPresent(out,past,src,b,S,P){
  for(let j=0;j<STATES;j++){
    for(let h=0;h<12;h++){
      const row=b*12+h,base=row*(P+S)*64;
      if(P)out[j].set(past[j].subarray(row*P*64,(row+1)*P*64),base);
      const start=(j*12+h)*S*64;
      out[j].set(src.subarray(start,start+S*64),base+P*64);
    }
  }
}

async function read(g,bytes,b,S,P,data,out){
  await g.staging.mapAsync(GPUMapMode.READ,0,bytes);
  try{
    const range=g.staging.getMappedRange(0,bytes);
    if(range.byteLength!==bytes)throw Error('Truncated Bark GPU readback');
    const words=new Float32Array(range);
    out.logits.set(words.subarray(0,g.logitSize),b*g.logitSize);
    if(!g.fine)joinPresent(out.present,data.past,words.subarray(g.logitSize),b,S,P);
  }finally{g.staging.unmap();}
}

function checkPastList(past, expectedLen) {
  if (!Array.isArray(past) || past.length !== STATES) throw Error('Invalid Bark KV list');
  for (const a of past) {
    if (!(a instanceof Float32Array) || a.length !== expectedLen) throw Error('Invalid Bark KV length');
  }
}

function isInt32Len(a, n) {
  return a instanceof Int32Array && a.length === n;
}

// Refuse incomplete uploads before a short write can expose a previous
// row's data in fixed-size scratch. The public session checks value ranges.
function checkLengths(g, { ids, history, past, codebook }, B, S, P) {
  if (!isInt32Len(ids, B * S * (g.fine ? 8 : 1)) || (g.semantic && !isInt32Len(history, B * S)))
    throw Error('Invalid Bark input length');
  if (g.fine) {
    if (!Number.isInteger(codebook) || codebook < 1 || codebook > 7)
      throw Error('Invalid Bark codebook');
    return;
  }
  checkPastList(past, B * P * D);
}

function validateBarkInput(g, data) {
  const B = data.B, S = g.fine ? LIMIT : data.S, P = g.fine ? 0 : data.P;
  if (![1, 2, 4, 8, 16, 32].includes(B) || !Number.isInteger(S) || !Number.isInteger(P) ||
      S < 1 || P < 0 || S + P > LIMIT) throw Error('Invalid Bark GPU geometry');
  checkLengths(g, data, B, S, P);
}

async function runBarkBatch(device, stage, g, work, checked, data) {
  const B = data.B, S = g.fine ? LIMIT : data.S, P = g.fine ? 0 : data.P;
  const out = { logits: new Float32Array(B * g.logitSize) };
  if (!g.fine) out.present = Array.from({ length: STATES }, () => new Float32Array(B * (S + P) * D));
  for (let b = 0; b < B; b++) {
    await checked(() => {
      if (b === 0) {
        device.queue.writeBuffer(g.dims, 0, new Uint32Array([S, P, g.fine ? data.codebook : 0, 0]));
        if (S > 1) device.queue.writeBuffer(g.fa, 0, new Uint32Array(flash.pack(attentionParams(S, P, g.fine))));
      }
      upload(device.queue, g, data, b, S, P);
      const bytes = submit(device, stage, g, work, S, P);
      return read(g, bytes, b, S, P, data, out);
    });
  }
  return out;
}

export async function createBarkTransformerGpu(device, get, stage) {
  if (!['semantic', 'coarse', 'fine'].includes(stage)) throw Error('Invalid Bark transformer stage');
  const owned = new Set(), checked = createDeviceChecker(device, 'Bark GPU'), work = { dispatches: 0, submits: 0 };
  const session = createGpuSession({
    label: 'Bark GPU', owned,
    setup: () => setup(device, get, stage, owned, checked),
    validate: validateBarkInput,
    execute: (g, data) => runBarkBatch(device, stage, g, work, checked, data),
  });
  try { await session.init(); }
  finally { get = null; }
  return { run: session.run, close: session.close, work: () => ({ ...work }) };
}

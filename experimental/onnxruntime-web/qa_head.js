// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { matrixSession } from './gpu_session.js';
import { binary } from './gr_step_kernel.js';

const width = 1024;

function snapshot(input) {
  const x = input instanceof Float32Array && new Float32Array(input);
  if (!x || x.length !== width || !x.every(Number.isFinite)) throw Error('Vocabulary head input');
  return x;
}

// Capture plain views over the original bytes. TypedArray's own accessors
// ignore shadowed shape properties and preserve each shard's byte offset.
const fields = Object.getOwnPropertyDescriptors(Object.getPrototypeOf(Float32Array.prototype));

function capture(shards, columns, parts) {
  const list = Array.from(shards);
  if (list.length !== parts) throw Error('Expected ' + parts + ' vocabulary shards');
  const count = width * columns;
  return list.map(w => {
    if (fields[Symbol.toStringTag].get.call(w) !== 'Float32Array' || fields.length.get.call(w) !== count)
      throw Error('Vocabulary shard shape');
    return new Float32Array(fields.buffer.get.call(w), fields.byteOffset.get.call(w), count);
  });
}

// ASR splits a 32-column panel across adjacent shards. Qwen3.5 ends each
// shard on a panel boundary. Pack both by indexing the full vocabulary.
function pack(m, start, shards, columns) {
  for (const [part, w] of shards.entries()) {
    for (let col = 0; col < columns; col += 16) {
      const index = part * columns + col;
      let dst = start + (index & ~31) * width + (index & 31);
      for (let k = 0; k < width; k++, dst += 32) {
        const src = k * columns + col;
        for (let i = 0; i < 16; i++) m[dst + i] = w[src + i];
      }
    }
  }
}

function linear({ memory, mv }, shards, columns) {
  const alloc = arena(memory), count = shards.length * columns;
  const x = alloc(width), w = alloc(count * width), y = alloc(count);
  const m = new Float32Array(memory.buffer);
  pack(m, w, shards, columns);
  return {
    predict(input) {
      m.set(snapshot(input), x);
      mv(x * 4, w * 4, y * 4, width, count / 32);
      return m.slice(y, y + count);
    },
  };
}

// Read the original [1024, columns] weights in contiguous 16-logit groups.
// Each of the 32 lanes along Y accumulates a disjoint set of input channels.
function shader(columns) {
  return `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<vec4f>;
@group(0) @binding(2) var<storage,read> offset:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<vec4f>;
var<workgroup> partial:array<vec4f,128>;
@compute @workgroup_size(4,32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) id:vec3u){
  let col=g.x*4u+id.x;
  var acc=vec4f();
  for(var k=id.y;k<${width}u;k+=32u){
    acc+=x[k]*w[k*${columns / 4}u+col];
  }
  let i=id.y*4u+id.x;
  partial[i]=acc;
  workgroupBarrier();
  for(var step=16u;step>0u;step>>=1u){
    if(id.y<step){partial[i]+=partial[i+step*4u];}
    workgroupBarrier();
  }
  if(id.y==0u){y[u32(offset[0])+col]=partial[i];}
}`;
}

function build({ allocate, dispatch }, shards, columns) {
  const input = allocate(width), output = allocate(shards.length * columns);
  const code = shader(columns);
  for (const [i, w] of shards.entries()) {
    const offset = Float32Array.of(i * columns / 4);
    dispatch(code, [input, w, offset, output], columns / 16, 1);
  }
  return { input, output };
}

export function vocabulary(columns, parts = 8) {
  if (!Number.isInteger(columns) || columns <= 0 || columns % 16)
    throw Error('Vocabulary columns');
  if (!Number.isSafeInteger(parts) || parts <= 0 || parts % 2)
    throw Error('Vocabulary parts');
  return {
    async simd(shards) {
      const views = capture(shards, columns, parts);
      const { instance } = await WebAssembly.instantiate(binary);
      if (views.some(w => w.length !== width * columns)) throw Error('Detached vocabulary shard');
      return linear(instance.exports, views, columns);
    },
    async gpu(shards, device) {
      const session = matrixSession((ctx, views) => build(ctx, views, columns), snapshot);
      return session(capture(shards, columns, parts), device);
    },
  };
}

export const { simd, gpu } = vocabulary(18992);

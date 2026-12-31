// SPDX-License-Identifier: MIT
import { barkAssets } from './bark_assets.mjs';
import { createSerialSession } from './ssflow_session.mjs';

const typed=Object.getPrototypeOf(Int32Array.prototype);
const tag=Object.getOwnPropertyDescriptor(typed,Symbol.toStringTag).get;
const length=Object.getOwnPropertyDescriptor(typed,'length').get;
function check(array,type,n,key) {
  if(tag.call(array)!==type || length.call(array)!==n) throw TypeError('Invalid Bark '+key);
}
function range(x,min,max,key) {
  if(!Number.isInteger(x) || x<min || x>max) throw RangeError('Invalid Bark '+key);
}
function integers(x,n,min,max,key) {
  check(x,'Int32Array',n,key);
  const a=new Int32Array(x);
  for(let i=0;i<n;i++) if(a[i]<min || a[i]>max) throw RangeError('Invalid Bark '+key);
  return a;
}
function finite(x,n,key,copy=false) {
  check(x,'Float32Array',n,key);
  const a=copy?new Float32Array(x):x;
  for(let i=0;i<n;i++) if(!Number.isFinite(a[i])) throw Error('Nonfinite Bark '+key);
  return a;
}

function capture(stage,x) {
  const B=x?.B;
  if(![1,2,4,8,16,32].includes(B)) throw RangeError('Invalid Bark batch');
  if(stage==='codec') {
    const T=x.T;
    range(T,1,240,'T');
    return {B,T,codes:integers(x.codes,B*8*T,0,1023,'codes')};
  }
  if(stage==='fine') {
    const codebook=x.codebook;
    range(codebook,1,7,'codebook');
    return {B,codebook,ids:integers(x.ids,B*8192,0,1055,'ids')};
  }
  const {S,P,past}=x;
  range(P,0,1023,'past length');
  range(S,1,1024-P,'sequence length');
  const semantic=stage==='semantic';
  const data={B,S,P,ids:integers(x.ids,B*S,0,semantic?129599:12095,'ids')};
  if(semantic) data.history=integers(x.history,B*S,-1,129599,'history');
  if(!Array.isArray(past)||past.length!==24) throw TypeError('Invalid Bark past');
  data.past=Array.from({length:24},(_,i)=>finite(past[i],B*768*P,'past',true));
  return data;
}

function checkPastPrefix(past, present, B, P, S) {
  const from = P * 64, to = (P + S) * 64;
  for (let i = 0; i < 24; i++) {
    const current = finite(present[i], B * 12 * to, 'present');
    for (let h = 0; h < B * 12; h++) {
      for (let j = 0; j < from; j++) {
        if (!Object.is(past[i][h * from + j], current[h * to + j])) throw Error('Bark KV prefix mismatch');
      }
    }
  }
}

function validate(stage, { B, S, P, T, past }, result) {
  if (stage === 'codec') return { audio: finite(result?.audio, B * T * 320, 'audio') };
  const width = stage === 'fine' ? 1024 * 1056 : stage === 'semantic' ? 10048 : 12096;
  const logits = finite(result?.logits, B * width, 'logits');
  if (stage === 'fine') return { logits };
  const present = result.present;
  if (!Array.isArray(present) || present.length !== 24) throw Error('Invalid Bark present');
  checkPastPrefix(past, present, B, P, S);
  return { logits, present };
}

function dispatches(stage,gpu,{B,T,S}) {
  if(stage==='codec') return B*(22+2*T);
  const fine=stage==='fine';
  if(gpu) return B*(fine?87:99);
  const n=fine?1024:S;
  return B*(12*(4+2*n+24*Math.ceil(n/128))+(fine?n:1)+1);
}

export async function createSession(bytes,stage,gpu,transformer,codec) {
  const get=await barkAssets(bytes,stage);
  const engine=await (stage==='codec'?codec(get):transformer(get,stage));
  try { return barkSession(engine,stage,gpu); }
  catch(error) {
    try { await engine.close(); } catch { /* Preserve setup failure. */ }
    throw error;
  }
}

export function barkSession(engine, stage, gpu) {
  return createSerialSession({
    engine, name: 'Bark',
    capture: x => capture(stage, x),
    expectedWork: input => ({ dispatches: dispatches(stage, gpu, input), submits: gpu ? input.B : 0 }),
    validate: (input, output) => validate(stage, input, output),
  });
}

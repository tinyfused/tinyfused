// SPDX-License-Identifier: MIT
import { whisperAssets } from './whisper_assets.mjs';

const MEL=80*3000, HIDDEN=1500*384, VOCAB=51865;
const prefix=[50258,50259,50359,50363];
const typed=Object.getPrototypeOf(Float32Array.prototype);
const tag=Object.getOwnPropertyDescriptor(typed,Symbol.toStringTag).get;
const length=Object.getOwnPropertyDescriptor(typed,'length').get;

function check(x,type,n,name) {
  if (tag.call(x)!==type || length.call(x)!==n)
    throw new TypeError('Invalid Whisper '+name);
}
function finite(x,n,name) {
  for (let i=0;i<n;i++) if (!Number.isFinite(x[i])) throw Error('Nonfinite Whisper '+name);
  return x;
}
function snapshot(x,n,name) {
  check(x,'Float32Array',n,name);
  return finite(new Float32Array(x),n,name);
}

function capture(input,encoder) {
  const B=input?.B;
  if (![1,2,4,8,16,32].includes(B)) throw RangeError('Invalid Whisper batch');
  if (encoder) return {B,mel:snapshot(input.mel,B*MEL,'mel')};
  const {L,tokens,hidden}=input;
  if (!Number.isInteger(L) || L<4 || L>67) throw RangeError('Invalid Whisper prefix length');
  check(tokens,'Int32Array',B*L,'tokens');
  const ids=new Int32Array(tokens);
  for (let i=0;i<ids.length;i++) {
    const j=i%L;
    if (j<4 ? ids[i]!==prefix[j] : ids[i]<0 || ids[i]>50257)
      throw RangeError('Invalid Whisper token');
  }
  return {B,L,tokens:ids,hidden:snapshot(hidden,B*HIDDEN,'hidden')};
}

// Both arguments are private, zero-offset snapshots. Numeric equality
// would miss a sign-bit change between +0 and -0.
function cachePlan(previous,input,partial) {
  if (!previous || input.B!==previous.B || input.L!==previous.L+1) return;
  // Reject changed tokens before inspecting potentially large audio batches.
  function matchesPrefix(row) {
    for (let j=0;j<previous.L;j++)
      if (previous.tokens[row*previous.L+j]!==input.tokens[row*input.L+j]) return false;
    return true;
  }
  let restart;
  const mixed=partial && input.B===2;
  for (let row=0;row<input.B;row++) {
    if (matchesPrefix(row)) continue;
    if (!mixed || restart!==undefined) return;
    restart=row;
  }
  const a=new Uint32Array(previous.hidden.buffer), b=new Uint32Array(input.hidden.buffer);
  function matchesAudio(row) {
    for (let i=row*HIDDEN;i<(row+1)*HIDDEN;i++) if (a[i]!==b[i]) return false;
    return true;
  }
  for (let row=0;row<input.B;row++) {
    if (row===restart || matchesAudio(row)) continue;
    if (!mixed || restart!==undefined) return;
    restart=row;
  }
  return {restart};
}

export async function createSession(weights,stage,gpu,createEncoder,createDecoder) {
  if (stage!=='encoder' && stage!=='decoder') throw RangeError('Invalid Whisper stage');
  const create=stage==='encoder' ? createEncoder : createDecoder;
  const engine=await create(await whisperAssets(weights));
  try { return whisperSession(engine,stage,gpu); }
  catch (error) {
    try { await engine.close(); } catch { /* Preserve the original failure. */ }
    throw error;
  }
}

// Private runner for one W81 stage. No model outputs survive a completed call.
export function whisperSession(engine,stage,gpu) {
  const encoder=stage==='encoder';
  const work={dispatches:0,submits:0,rows:0,starts:0,steps:0};
  let cache, failed=false, closing, tail=Promise.resolve();
  let batchLimit=1, admitted=false, lastOnly=false, partial=false;

  function observe() {
    try {
      const current=engine.work();
      for (const key of ['dispatches','submits']) {
        const n=current[key];
        if (Number.isSafeInteger(n) && n>=work[key]) work[key]=n;
        else work.incomplete=true;
      }
      if (current.incomplete || work.incomplete) throw Error('Invalid Whisper work counters');
    } catch (error) {
      work.incomplete=true;
      throw error;
    }
  }
  observe();
  if (work.dispatches || work.submits) throw Error('Unexpected initial Whisper work');

  async function measured(expected,invoke,sends=Number(gpu && expected>0)) {
    const end=work.dispatches+expected, submits=work.submits+sends;
    const confirmed=()=>work.dispatches===end && work.submits===submits;
    let result;
    try { result=await invoke(); }
    catch (error) {
      try { observe(); } catch { /* Keep partial evidence without replacing the engine error. */ }
      // submit() can throw after handoff but before the stage records it.
      if (gpu && !confirmed()) work.incomplete=true;
      throw error;
    }
    observe();
    if (!confirmed()) {
      work.incomplete=true;
      throw Error('Whisper native work mismatch');
    }
    return result;
  }

  function start(hidden,row,batched) {
    const values=hidden.subarray(row*HIDDEN,(row+1)*HIDDEN);
    return measured(gpu?4:8,async()=>{
      if (batched) await engine.start(values,row);
      else await engine.start(values);
      work.starts++;
    });
  }

  function checkedLogits(logits) {
    check(logits,'Float32Array',VOCAB,'logits');
    return finite(logits,VOCAB,'logits');
  }

  async function prefill(ids,row) {
    // Count each attempted step where the engine issues it, including a
    // failed submission, never the unissued suffix of a rejected prefix.
    const expected=work.steps+ids.length;
    const logits=await measured(37*ids.length+2,()=>
      engine.prefill(ids,row,()=>{work.steps++;}),ids.length);
    if (work.steps!==expected) {
      work.incomplete=true;
      throw Error('Whisper prefix work mismatch');
    }
    return checkedLogits(logits);
  }

  async function decode({L,tokens},row,reuse,batched) {
    if (gpu && lastOnly && !reuse && typeof engine.prefill==='function')
      return prefill(tokens.subarray(row*L,(row+1)*L),batched?row:0);
    let logits;
    for (let j=reuse?L-1:0;j<L;j++) {
      // Earlier positions must still update every layer's KV state. The head
      // only contributes to the public result at the final position.
      const skip=lastOnly && j<L-1;
      const predict=!skip && j>=3, id=tokens[row*L+j];
      work.steps++;
      logits=await measured((gpu?37:140)+(predict?2:0),()=>{
        if (skip) return batched?engine.advance(id,row):engine.advance(id);
        return batched?engine.step(id,row):engine.step(id);
      });
      if (predict) checkedLogits(logits);
      else if (logits!==null) throw Error('Unexpected Whisper prefix logits');
    }
    return logits;
  }

  async function execute(input) {
    const eligible=!encoder && input.B<=batchLimit;
    const batched=eligible && input.B>1;
    const reuse=eligible && cachePlan(cache,input,partial);
    cache=null;
    const stride=encoder ? HIDDEN : VOCAB;
    const out=new Float32Array(input.B*stride);
    if (reuse && reuse.restart!==undefined) {
      const row=reuse.restart;
      const hidden=input.hidden.subarray(row*HIDDEN,(row+1)*HIDDEN);
      await measured(12,()=>engine.restart(hidden,row),3);
      work.starts++;
    } else if (batched && !reuse) {
      // Prepare every cross-attention cache before advancing any self-attention state.
      await measured(0,()=>engine.prepareBatch(input.B));
      for (let i=0;i<input.B;i++) await start(input.hidden,i,true);
    }
    for (let i=0;i<input.B;i++) {
      if (encoder) {
        const hidden=await measured(gpu?42:13766,()=>engine.run(input.mel.subarray(i*MEL,(i+1)*MEL)));
        check(hidden,'Float32Array',HIDDEN,'hidden');
        out.set(finite(hidden,HIDDEN,'hidden'),i*stride);
      } else {
        if (!batched && !reuse) await start(input.hidden,i,false);
        out.set(await decode(input,i,reuse && reuse.restart!==i,batched),i*stride);
      }
      work.rows++;
    }
    if (eligible) cache=input;
    return out;
  }

  // Bind the adapter's final check to exactly one private request. Don't
  // read hooks from user feeds or keep them alive if admission is aborted.
  const checks=new WeakMap();
  function checkBeforeStart(input,ready) {
    if (typeof ready!=='function' || checks.has(input)) throw Error('Invalid Whisper admission');
    checks.set(input,ready);
  }
  function run(input) {
    if (closing || failed) return Promise.reject(Error('Whisper session closed'));
    admitted=true;
    const ready=checks.get(input);
    checks.delete(input);
    // Copy before queueing. A malformed request invalidates the preceding
    // prefix in admission order but cannot poison an otherwise healthy stage.
    let copy, invalid;
    try { copy=capture(input,encoder); }
    catch (error) { invalid=error; }
    const result=tail.then(async()=>{
      if (failed) throw Error('Whisper session failed');
      if (!copy) { cache=null; throw invalid; }
      // A settings veto must leave the preceding KV and work counters intact.
      if (ready && ready()!==true) return;
      try { return await execute(copy); }
      catch (error) { cache=null; failed=true; throw error; }
    });
    tail=result.then(()=>{},()=>{});
    return result;
  }
  function close() {
    return closing ??= tail.then(()=>{
      cache=null;
      const owned=engine;
      engine=null;
      return owned.close();
    });
  }
  const runner={run,work:()=>({...work}),close};
  Object.defineProperty(runner,'checkBeforeStart',{value:checkBeforeStart});
  if (!encoder && typeof engine.advance==='function') {
    runner.enableLastLogits=()=>{
      if (closing) throw Error('Whisper session closed');
      if (admitted || lastOnly) throw Error('Enable last logits once before the first run');
      lastOnly=true;
      return true;
    };
  }
  const limit=gpu?2:32;
  if (!encoder && engine.kvBatchLimit===limit && typeof engine.prepareBatch==='function') {
    runner.enableBatchKV=()=>{
      if (closing) throw Error('Whisper session closed');
      if (admitted || batchLimit!==1) throw Error('Enable Whisper batch KV once before the first run');
      batchLimit=limit;
      return limit;
    };
  }
  // An older adapter still expects an all-or-nothing batch. Change the
  // schedule only after a new adapter has opted into all three features.
  if (gpu && runner.enableBatchKV && runner.enableLastLogits && typeof engine.restart==='function') {
    runner.enablePartialKV=()=>{
      if (closing) throw Error('Whisper session closed');
      if (admitted || partial || batchLimit!==2 || !lastOnly)
        throw Error('Enable partial KV once before the first run, after batch KV and last logits');
      partial=true;
      return true;
    };
  }
  return runner;
}

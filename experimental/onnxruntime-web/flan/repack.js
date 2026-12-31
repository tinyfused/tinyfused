// SPDX-License-Identifier: MIT
// Inputs are private, digest-checked graph bytes and a fresh private reservation.
// The caller owns validation of the resulting digest and activation of the reader.
const busy=new WeakSet();
const timerTurn = () => new Promise(resolve => setTimeout(resolve, 0));
function nextTurn() {
  if (typeof globalThis.setImmediate === 'function')
    return new Promise(resolve => globalThis.setImmediate(resolve));
  // Keep the 4 MiB slices without chaining dozens of nested browser timers.
  // A yield inside an aborted scheduler task can itself be rejected.
  try {
    const pause = globalThis.Scheduler?.prototype?.yield;
    if (typeof pause === 'function') return pause.call(globalThis.scheduler).catch(timerTurn);
  } catch {
    // A page may shadow the browser's scheduler.
  }
  return timerTurn();
}
function need(ok,reason){if(!ok)throw Error(reason)}

// Check the public WASM module without invoking its getters or constructors.
// The graph-only path needs a real reader base class and an ops constructor.
// Keep this independent of the large-graph layout, which loads on demand.
function own(object, key) {
  const field = Object.getOwnPropertyDescriptor(object, key);
  return field && Object.hasOwn(field, 'value') ? field.value : undefined;
}

function constructorExport(core, key) {
  const type = own(core, key);
  if (typeof type !== 'function') return false;
  const proto = own(type, 'prototype');
  if (proto == null || typeof proto !== 'object') return false;
  // A generator or decorated arrow can have a prototype. A proxy has
  // [[Construct]] only if its target does. Intercept before entering it.
  Reflect.construct(new Proxy(type, { construct: () => ({}) }), []);
  return true;
}

export function monoCoreReady(core, admission) {
  try {
    const registry = own(core, 'PLAN90_WASM_ENGINES');
    if (typeof own(registry, 't5bart') !== 'function' ||
        !constructorExport(core, 'WasmPlan90Ops') || !constructorExport(core, 'TfwWeights')) return false;
    const run = own(core, 'runPlan90Wasm');
    if (typeof run !== 'function') return false;
    if (admission) admission.monoRun = run;
    return true;
  } catch {
    return false;
  }
}

const typed=Object.getPrototypeOf(Uint8Array.prototype);
const tag=Object.getOwnPropertyDescriptor(typed,Symbol.toStringTag).get;
const bytes=Object.getOwnPropertyDescriptor(ArrayBuffer.prototype,'byteLength').get;
function fixed(view,size,offset){
  need(ArrayBuffer.isView(view)&&tag.call(view)==='Uint8Array','Expected Uint8Array');
  const proto=Object.getPrototypeOf(view);
  need(proto===Uint8Array.prototype||proto===globalThis.Buffer?.prototype,'Unexpected subclass');
  for(const name of ['buffer','byteOffset','byteLength','length'])
    need(!Object.hasOwn(view,name),'Shadowed view');
  const raw=view.buffer;
  need(Object.getPrototypeOf(raw)===ArrayBuffer.prototype&&!Object.hasOwn(raw,'resizable')&&
       !raw.resizable&&bytes.call(raw)>=size,'Expected fixed private buffer');
  need(view.byteLength===size&&(offset===undefined||view.byteOffset===offset),'Invalid view range');
  return new Uint8Array(raw,view.byteOffset,size);
}

function decode({ranges,graphBytes,weightsBytes,offset,pad}){
  const valid=x=>Number.isSafeInteger(x)&&x>=0&&x<2**32;
  need([graphBytes,weightsBytes,offset,pad].every(valid)&&offset%4===0&&
       pad>0&&pad%4===0&&pad<weightsBytes&&offset+weightsBytes<=2**32,'Invalid layout');
  const spans=[];
  let dst=0;
  for(let i=0;i<ranges.length;i+=3){
    const src=ranges[i],rows=ranges[i+1],cols=ranges[i+2];
    const n=4*(rows||1)*cols;
    need([src,rows,cols,n].every(valid)&&cols>0&&src+n<=graphBytes&&dst+n<=weightsBytes-pad,
         'Invalid record');
    spans.push({src,dst,rows,cols,n});
    dst+=n;
  }
  need(dst===weightsBytes-pad,'Incomplete layout');
  let end=0;
  for(const op of spans.slice().sort((a,b)=>a.src-b.src)){
    need(op.src>=end,'Overlapping sources');
    end=op.src+op.n;
  }
  return spans;
}

// Write adjacent output words together. Never round a float or align an
// unaligned source down. For FLAN each strip is at most 16*32128*4 bytes.
function strip(input,output,{src,dst,rows,cols},first,last){
  for(let j=0;j<cols;j++){
    let read=src+4*(first*cols+j);
    let write=dst+4*(j*rows+first);
    for(let i=first;i<last;i++,read+=cols*4,write+=4)
      output.setUint32(write,input.getUint32(read,true),true);
  }
}

// Only the pinned module supplies a layout. Tests use tiny geometries and a
// controlled yield point. There is no request-specific map in the adapter.
export function compileLayout(layout,pause=nextTurn,budget=4*1024*1024){
  return makeRepack(layout,decode(layout),pause,budget);
}

// Only a private FLAN snapshot may be consumed. The first page belongs
// to the SIMD probe. Each source must end before its own destination.
// Destinations are contiguous and increasing, so writing in reverse order
// preserves every source still needed, even for an unsorted ONNX layout.
export function compileOwnedLayout({graphOffset,...layout},pause=nextTurn,budget=4*1024*1024){
  const spans=decode(layout);
  const {offset,weightsBytes,graphBytes,pad}=layout;
  need(graphOffset===65536&&offset>graphOffset&&
       graphOffset+graphBytes<=offset+weightsBytes-pad,'Invalid owned graph range');
  for(const {src,dst,n} of spans)
    need(graphOffset+src+n<=offset+dst,'Unsafe FLAN overlap');
  return makeRepack(layout,spans.reverse(),pause,budget,graphOffset);
}

function ownedReservation(memory,buffer,size){
  need(memory instanceof WebAssembly.Memory&&!Object.hasOwn(memory,'buffer'),'Invalid FLAN memory');
  const get=Object.getOwnPropertyDescriptor(WebAssembly.Memory.prototype,'buffer').get;
  need(get.call(memory)===buffer&&bytes.call(buffer)===size,'Changed FLAN memory');
}

function makeRepack({graphBytes,weightsBytes,pad,offset},spans,pause,budget,graphOffset){
  const owned=graphOffset!==undefined;
  const capacity=Math.ceil((offset+weightsBytes)/65536)*65536;
  need(Number.isSafeInteger(budget)&&budget>0,'Invalid slice size');
  return async function repack(graph,reserved,options={}){
    const source=fixed(graph,graphBytes,graphOffset),target=fixed(reserved,weightsBytes,offset);
    const a=source.buffer,b=target.buffer;
    const owner=owned?own(options,'memory'):b;
    if(owned){
      need(a===b,'Expected owned FLAN memory');
      ownedReservation(owner,b,capacity);
    }else need(a!==b,'Aliased reservation');
    need(!busy.has(a)&&!busy.has(owner),'Repack busy');
    busy.add(a);busy.add(owner);
    try{
      const {signal,eligible}=options;
      if(owned)need(typeof eligible==='function','Missing FLAN revalidation');
      const check=()=>{
        eligible?.();
        if(signal!==undefined)AbortSignal.prototype.throwIfAborted.call(signal);
        if(owned)ownedReservation(owner,b,capacity);
        need(source.byteLength===graphBytes&&target.byteLength===weightsBytes,'Buffer detached or changed');
      };
      check();
      const module=owned ? own(options,'transpose16') : undefined;
      let transpose;
      if(module!==undefined){
        const {exports}=new WebAssembly.Instance(module,{env:{memory:owner}});
        need(exports.memory===owner&&typeof exports.transpose16==='function','Invalid FLAN transpose');
        ownedReservation(owner,b,capacity);
        transpose=exports.transpose16;
      }
      const input=new DataView(a,source.byteOffset,graphBytes);
      const output=new DataView(b,offset,weightsBytes);
      let used=0;
      for(const op of spans){
        if(!op.rows){
          for(let pos=0;pos<op.n;){
            if(used>=budget){await pause();check();used=0}
            const n=Math.min(budget-used,op.n-pos);
            target.set(source.subarray(op.src+pos,op.src+pos+n),op.dst+pos);
            pos+=n;used+=n;
          }
        }else{
          for(let i=0;i<op.rows;i+=16){
            const last=Math.min(i+16,op.rows);
            const bytes=(last-i)*op.cols*4;
            if(used&&used+bytes>budget){await pause();check();used=0}
            if(transpose&&last-i===16&&op.cols%4===0){
              transpose(graphOffset+op.src+4*i*op.cols,offset+op.dst+4*i,4*op.cols,4*op.rows);
            }else strip(input,output,op,i,last);
            used+=bytes;
          }
        }
      }
      check();
      target.fill(0,weightsBytes-pad);
      return reserved;
    }finally{
      busy.delete(a);busy.delete(owner);
    }
  };
}

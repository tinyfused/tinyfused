// SPDX-License-Identifier: MIT
// Private to the experimental adapter. No public factory accepts a loader or a layout.
import {compileLayout,compileOwnedLayout,monoCoreReady} from './repack.js';
import {ranges} from './ranges.js';

export const pins=Object.freeze({
  graphBytes:308292091, weightsBytes:307847168, offset:64*1024**2, pad:2560,
  digest:'beb03c12c14577a58177d8d3627b86da0710be89aeb5547616957b87cbf39f4c',
  manifestDigest:'0ff2aef8d816b995c11a48d7537e79dfe208ccf92facefd1cb7d211a690f7dff',
  weightsDigest:'f3a7f8d988746638af3f623f36f5b2c34f318c1d87d2fa56ebb7464855751ddc',
});

// Consume physical ONNX spans in TFW order. Fused tensors name the start
// of their first span. The decoder embedding is an alias, not a second copy.
export function flanManifest(){
  const tensors={};
  let index=0,offset=0;
  function tensor(name,parts=1){
    tensors[name]=offset;
    for(let i=0;i<parts;i++,index+=3)
      offset+=4*(ranges[index+1]||1)*ranges[index+2];
  }
  for(const stack of ['enc','dec']){
    const enc=stack==='enc';
    if(enc) tensor('enc.tok_emb');
    else tensors['dec.tok_emb']=tensors['enc.tok_emb'];
    for(let i=0;i<8;i++){
      const layer=stack+'.L'+i+'.';
      tensor(layer+'ln1.w');
      tensor(layer+(enc?'qkv.w':'self_qkv.w'),3);
      tensor(layer+(enc?'out.w':'self_out.w'));
      if(i===0) tensor(layer+'rel_bias');
      tensor(layer+'ln2.w');
      if(!enc){
        tensor(layer+'cross_q.w');
        tensor(layer+'cross_kv.w',2);
        tensor(layer+'cross_out.w');
        tensor(layer+'ln3.w');
      }
      tensor(layer+'fc1.w',2);
      tensor(layer+'fc2.w');
    }
    tensor(stack+'.final_ln.w');
  }
  tensor('lm_head.w');
  if(index!==ranges.length||offset+pins.pad!==pins.weightsBytes)throw Error('Incomplete FLAN map');
  const config={
    d_model:512,enc_layers:8,dec_layers:8,num_heads:6,head_dim:64,mlp_dim:1024,
    vocab_size:32128,vocab_size_pad:32128,is_rms:1,is_pre_ln:1,has_bias:0,has_pos_emb:0,
    max_pos:4096,pos_offset:0,has_emb_ln:0,emb_scale:1,ln_eps:1e-6,has_rel_pos:1,
    per_layer_rel_bias:0,num_buckets:32,max_distance:128,attn_scale:1,act_type:3,
    has_enc_final_ln:1,has_dec_final_ln:1,has_lm_head:1,has_lm_bias:0,lm_head_scale:1,
    tie_word_embeddings:0,pad_token_id:0,decoder_start_token_id:0,eos_token_id:1,
  };
  return {version:2,arch:'t5',format:'plan90_flan_fp32',total_bytes:pins.weightsBytes,config,tensors};
}

// All adapter-owned graph snapshots, including Node file reads, and WASM
// reservations are plain Uint8Arrays. The Node hash path uses subarray().
function plain(view){
  return ArrayBuffer.isView(view)&&Object.getPrototypeOf(view)===Uint8Array.prototype&&
    !['buffer','byteOffset','byteLength','length','subarray','constructor'].some(k=>Object.hasOwn(view,k));
}

// A peer can support FMA without supporting imported memory. Do not
// inspect the constructor for standalone readers without a grant.
function canImport(Ops,six){
  if(six)return typeof Ops?._fromFlanSnapshot==='function';
  return typeof Ops?._fromFlan16Snapshot==='function'&&'flan16FmaReady' in (Ops.prototype??{});
}

// Used only with the pinned constants below. Tiny synthetic tests exercise
// the same loader with a short layout and synchronous, private test doubles.
export function bindMono(pin,makeManifest,repack,six=false){
  return async function prepare(graph,{
    source,backend,projection,profile,check,core,Unsupported,matchesSnapshot,fullPrecisionPack,load,unsupported,ownedSix,ownedSixteen,
  }){
    function active(){
      const reason=check();
      if(reason)throw new Unsupported(reason);
    }
    function eligible(){
      active();
      need(monoCoreReady(core),'WASM core unavailable');
    }
    const label=six?'Plan-90 FLAN 6 FP32 ':'Plan-90 FLAN ';
    function need(ok,message){if(!ok)throw new Unsupported(label+message)}
    // An ordinary import resolves the optional core only after checking
    // the complete private graph. The explicit factory supplies it up front.
    if(load)active();else eligible();
    const weights=six?profile.sixFp32:profile.flan32;
    need(source==='onnx'&&backend==='wasm'&&projection===(six?'flan-six':'flan')&&
      profile.family==='t5bart'&&profile.version==='1.31.1'&&profile.size===pin.graphBytes&&
      profile.digest===pin.digest&&weights?.manifestDigest===pin.manifestDigest&&
      weights.weightsDigest===pin.weightsDigest,'mono profile mismatch');
    need(plain(graph)&&graph.byteLength===pin.graphBytes,'graph size mismatch');
    const verified=await matchesSnapshot(graph,pin.digest,check);
    if(load){
      active();
      if(verified!==true)throw new Unsupported(unsupported);
      core=await load(backend);
    }
    eligible();
    need(verified===true,'graph mismatch');
    const manifest=makeManifest();
    Object.freeze(manifest.config);
    Object.freeze(manifest.tensors);
    Object.freeze(manifest);
    const json=new TextEncoder().encode(JSON.stringify(manifest));
    const valid=await matchesSnapshot(json,pin.manifestDigest,check);
    eligible();
    need(valid===true&&manifest.total_bytes===pin.weightsBytes,'manifest mismatch');

    const grant=six?ownedSix:ownedSixteen;
    const shared=grant!==undefined&&canImport(core.WasmPlan90Ops,six);
    const owned=shared?grant:undefined;
    if(shared)need(owned.buffer===graph.buffer&&graph.byteOffset===65536,'foreign snapshot');
    async function initializeFlan(ops){
      const input=graph;
      graph=undefined; // consume once, including on refusal or concurrent entry
      eligible();
      need(input,'initializer consumed');
      // Older peers and hardware without fused rounding use the original
      // standalone S6 pack. Never retry a failed or partial reservation.
      if(six && ops===undefined){
        let bytes;
        try{
          bytes=new Uint8Array(pin.weightsBytes);
          await repackStandalone(input,bytes,{eligible});
        }catch(error){
          if(error instanceof Unsupported)throw error;
          eligible();
          throw new Unsupported(label+'repack failed');
        }
        eligible();
        const exact=await matchesSnapshot(bytes,pin.weightsDigest,eligible);
        eligible();
        need(exact===true,'weights mismatch');
        return fullPrecisionPack(core,bytes,manifest);
      }
      const ready=six ? (ops?.flan6FmaReady===true || (shared&&ops?.flan6ResidentReady===true)) :
        ops?.flanEncoderReuse===true&&ops.flanCrossKvReuse===true&&ops.flanSuffixReuse===true;
      need(ready&&ops.path==='simd128'&&ops.isSimd===true&&ops.totalDispatches===0&&
        ops.flanResidentWeights===true&&
        typeof ops._reserveFlan==='function'&&typeof ops._residentFlan==='function'&&
        typeof ops.e?.gemm_f32==='function'&&ops.mem instanceof WebAssembly.Memory&&
        ops.e.memory===ops.mem,'SIMD reservation unavailable');
      const mem=ops.mem;
      eligible();
      // Older peers ignore the optional argument and keep the JS transposer.
      const packing=shared&&!six ? Object.create(null) : undefined;
      const bytes=packing ? ops._reserveFlan(manifest,packing) : ops._reserveFlan(manifest);
      eligible();
      need(plain(bytes)&&(shared ?
        mem===owned&&bytes.buffer===input.buffer :
        bytes.buffer!==input.buffer),'reservation unavailable');
      const memoryBuffer=Object.getOwnPropertyDescriptor(WebAssembly.Memory.prototype,'buffer').get;
      const buffer=memoryBuffer.call(mem);
      function current(){
        need(ops.totalDispatches===0&&ops.mem===mem&&ops.e.memory===mem&&
          buffer===memoryBuffer.call(mem)&&mem.buffer===buffer&&plain(bytes)&&
          bytes.buffer===buffer&&bytes.byteOffset===pin.offset&&
          bytes.byteLength===pin.weightsBytes&&
          buffer.byteLength===Math.ceil((pin.offset+pin.weightsBytes)/65536)*65536,
          'stale reservation or unexpected work');
        eligible();
      }
      current();
      const written=shared ?
        await repackOwned(input,bytes,{memory:mem,eligible:current,transpose16:packing?.transpose16}) :
        await repack(input,bytes,{eligible:current});
      current();
      need(written===bytes,'repack mismatch');
      const exact=await matchesSnapshot(bytes,pin.weightsDigest,current);
      current();
      need(exact===true,'weights mismatch');
      const pack=fullPrecisionPack(core,bytes,manifest);
      current();
      need(pack?.bytes===bytes&&pack.buffer===buffer&&pack.byteOffset===pin.offset&&
        pack.manifest===manifest,'reader mismatch');
      current();
      const activated=ops._residentFlan(pack);
      current();
      need(activated===pack,'resident pack mismatch');
      return pack;
    }
    return {fullFlan:true,initializeFlan,core,
      ownedSix:six?owned:undefined,ownedSixteen:six?undefined:owned};
  };
}

const repack=compileLayout({...pins,ranges});
export const fromMono=bindMono(pins,flanManifest,repack);
// Identical physical layout, different graph and decoder geometry.
const sixPins=Object.freeze({...pins,digest:'b52bce003b179585856e96735217aa09f5d31abec62b8e507f1238c20f687d20'});
export const fromSix=bindMono(sixPins,flanManifest,repack,true);
const repackOwned=compileOwnedLayout({...pins,ranges,graphOffset:65536});

// WebGPU and standalone WASM readers do not share the reserved address space.
export function repackStandalone(graph, bytes, options) {
  return compileLayout({...pins, ranges, offset:0})(graph, bytes, options);
}

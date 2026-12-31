// SPDX-License-Identifier: MIT
// The pinned Bark-small codec graph uses ONNX IOFC gates and frozen
// weight-normalized convolutions. Keep its tensor layout at this boundary.
export function barkCodecLayout(get) {
  function read(name,...shape) {
    const n=shape.reduce((x,y)=>x*y);
    const value=get(name,shape);
    if(!(value instanceof Float32Array)||value.length!==n)
      throw RangeError('Unexpected Bark codec initializer shape '+name);
    return value;
  }
  function conv(path,ci,co,k,up=false) {
    const p='codec_model.decoder.layers.'+path;
    const w=up?read(p+'.weight',ci,co,k):read(p+'.weight',co,ci,k);
    return {ci,co,k,w,b:read(p+'.bias',co)};
  }
  const books=Array.from({length:8},(_,i)=>
    read('codec_model.quantizer.layers.'+i+'.codebook.embed',1024,128));
  const first=conv('0.conv',128,512,7);
  const lstm=[778,798].map(id=>({
    w:read('onnx::LSTM_'+id,1,2048,512),
    r:read('onnx::LSTM_'+(id+1),1,2048,512),
    b:read('onnx::LSTM_'+(id+2),1,4096),
  }));
  const blocks=[8,5,4,2].map((stride,i)=>{
    const layer=3+3*i,co=256>>i;
    return {
      stride,
      up:conv(layer+'.conv',2*co,co,2*stride,true),
      conv1:conv((layer+1)+'.block.1.conv',co,co/2,3),
      conv2:conv((layer+1)+'.block.3',co/2,co,1),
      shortcut:conv((layer+1)+'.shortcut',co,co,1),
    };
  });
  return {books,first,lstm,blocks,last:conv('15.conv',32,1,7)};
}

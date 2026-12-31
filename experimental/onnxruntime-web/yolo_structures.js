// SPDX-License-Identifier: MIT
// The graphs that Ultralytics 8.4.0 exports for YOLO11n at 640 x 640, batch 1.

// Each convolution has a weight and a bias, in the order of the description.
const convolutions = `0.conv 1.conv 2.cv1.conv 2.m.0.cv1.conv 2.m.0.cv2.conv 2.cv2.conv 3.conv
  4.cv1.conv 4.m.0.cv1.conv 4.m.0.cv2.conv 4.cv2.conv 5.conv 6.cv1.conv 6.m.0.cv1.conv
  6.m.0.m.0.cv1.conv 6.m.0.m.0.cv2.conv 6.m.0.m.1.cv1.conv 6.m.0.m.1.cv2.conv 6.m.0.cv2.conv
  6.m.0.cv3.conv 6.cv2.conv 7.conv 8.cv1.conv 8.m.0.cv1.conv 8.m.0.m.0.cv1.conv 8.m.0.m.0.cv2.conv
  8.m.0.m.1.cv1.conv 8.m.0.m.1.cv2.conv 8.m.0.cv2.conv 8.m.0.cv3.conv 8.cv2.conv 9.cv1.conv
  9.cv2.conv 10.cv1.conv 10.m.0.attn.qkv.conv 10.m.0.attn.pe.conv 10.m.0.attn.proj.conv
  10.m.0.ffn.0.conv 10.m.0.ffn.1.conv 10.cv2.conv 13.cv1.conv 13.m.0.cv1.conv 13.m.0.cv2.conv
  13.cv2.conv 16.cv1.conv 16.m.0.cv1.conv 16.m.0.cv2.conv 16.cv2.conv 23.cv2.0.0.conv
  23.cv2.0.1.conv 23.cv2.0.2 17.conv 19.cv1.conv 19.m.0.cv1.conv 19.m.0.cv2.conv 19.cv2.conv
  23.cv2.1.0.conv 23.cv2.1.1.conv 23.cv2.1.2 20.conv 22.cv1.conv 22.m.0.cv1.conv
  22.m.0.m.0.cv1.conv 22.m.0.m.0.cv2.conv 22.m.0.m.1.cv1.conv 22.m.0.m.1.cv2.conv 22.m.0.cv2.conv
  22.m.0.cv3.conv 22.cv2.conv 23.cv2.2.0.conv 23.cv2.2.1.conv 23.cv2.2.2 23.cv3.0.0.0.conv
  23.cv3.0.0.1.conv 23.cv3.0.1.0.conv 23.cv3.0.1.1.conv 23.cv3.0.2 23.cv3.1.0.0.conv
  23.cv3.1.0.1.conv 23.cv3.1.1.0.conv 23.cv3.1.1.1.conv 23.cv3.1.2 23.cv3.2.0.0.conv
  23.cv3.2.0.1.conv 23.cv3.2.1.0.conv 23.cv3.2.1.1.conv 23.cv3.2.2`;
export const roles = convolutions.split(/\s+/)
  .flatMap((key) => [`model.${key}.weight`, `model.${key}.bias`]);

// Constants that the kernels have built in. Their values must be exactly these.
const doubling = 'aa5b3e0ef3e85eb14fa5e9eea359ae9b4f94dec784834d64c0b29ec5a8c83844';
const bins = '58dda328598e2f7fe472621bfc54935aaa354d1a6ebcaf9562cd743fd575eb19';
const centers = 'e69fd7f31beb3c8e7690f75c4749da403440074c11f86f54fd7764633b586be8';
const strides = 'ae76db0286c343bc0bf45396d0b553180e6edc6c4d41ade11fc1700699b552e8';

// onnxslim shares one constant between the two upsamplings.
const slim = { 80: doubling, 145: bins, 146: centers, 147: centers, 148: strides };
const plain = { 80: doubling, 89: doubling, 146: bins, 147: centers, 148: centers, 149: strides };

export const graphs = {
  // Default options, opset 22 and 23.
  '306cfc5b74602e085c78b84cb309665985b5525cb876ed62c730ddd0b4fb9cac': slim,
  // Opset 13 to 21, 12 and 11.
  '0af3ccdaf8eca56ae902e7dca7ce4b26eefc283bb6276d14cf5affdda4eca9ff': slim,
  'd8b5e7d639a42108b100045d56db441a16f3ec730da6b07f78e949f872509d5e': slim,
  'cce52cb1c886d101c7369ec352a074305ca0903680075b0562732d7f5518753c': slim,
  // The same with simplify=False.
  '5d6c9f5ef1451baf952171e1beb6d8f76f04c8b6f93e15406fe5e247cf2147f7': plain,
  'd5a6360c693a5cd2c6f1ec427f1ce8b67e234ff607844798b4ec127689728618': plain,
  '96f3a31ff1f96b1e90d6023d150c76d0839496ad84e26c828502f5bb953f7dd2': plain,
  '65729dc089673543f9dbe617d32b68c3b5d35e11b066b372191c959828fd8e92': plain,
  '7aff3ba2f3865a09d4d295f5569f2bb8268d3b12770b8db991300dd2b205c3b3': plain,
};

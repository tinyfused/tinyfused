// SPDX-License-Identifier: MIT
import {readBark} from './bark_assets_read.mjs';

// suno/bark-small 1dbd7a128513b8ae4a4e2130fed57b7ac9da5bcd. Exact ONNX
// exports used by stock ORT Web (causal r1, fine r1 and codec r4).
const graphs = new Map([
  ['semantic',{size:771997232, count:93, floats:82,
    digest:'56787726ceb1123f5b0996a108d624d3f2e58254fe298cc7a57e04fa13d6619b'}],
  ['coarse',{size:417315923, count:89, floats:81,
    digest:'032bef33ae2a34457b6007fc91d967216cfbd66bf0066a85a61b6074cd4ee164'}],
  ['fine',{size:369027759, count:115, floats:105,
    digest:'494e60ba4b79aa6887a2f083f82553d1c8e77dba7d975cde7a14ffd5689d9617'}],
  ['codec',{size:33936348, count:52, floats:50,
    digest:'32f33f3cd136495fa79558992868b171725dba931a000f6c11611a06808d859a'}],
]);

/** Borrow FP32 weights in ONNX order. The returned views are read-only by convention. */
export async function barkAssets(bytes,stage) {
  const graph = graphs.get(stage);
  if (!graph) throw Error('Unsupported Bark stage');
  return readBark(bytes,graph);
}

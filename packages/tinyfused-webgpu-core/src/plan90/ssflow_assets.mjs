// SPDX-License-Identifier: MIT
import {readSsflow,ssflowLayout} from './ssflow_assets_read.mjs';

// Microsoft/TRELLIS-image-large 25e0d31ffbebe4b5a97464dd851910efc3002d96.
// W65 B1 and W87 dynamic FP32 graphs differ only in four batch dimensions.
const spec = {
  graphs:new Map([
    [363237,'39f0733f75e1e72e6b2ac058321d31326e26989f6e608ca894fc9bd43e580178'],
    [363241,'2ba29f468dc1918e3e51737ea42ad883a1c14148433ce4ec6eafbf01738a31a8'],
  ]),
  dynamicSize:363241,
  offset:358027,
  freqHash:'97280b1699e126e32cf1e88b1f02603981a549c529734af7989ecbfa3294492e',
  size:1130770840,
  header:49520,
  digest:'96dc6bfd4136fd950af564dd16b4ae533c9ba6af8f26c670646b2a9f2789b1db',
  layout:ssflowLayout(),
};

export async function ssflowAssets(graph,weights) {
  return readSsflow(graph,weights,spec);
}

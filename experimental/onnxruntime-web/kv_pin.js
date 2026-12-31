// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

const load = () => import('./kev.js');

// Six graphs of four layers each share one size. The digest names the graph.
const digests = [
  '51979d15334d13d495c7d09facf109f799703d402133c78e4ded94f2c8fcb9ce',
  '67e5d74693423d70f9553016e8ad33b114f03b77baa1023a440ceb40e85a8845',
  'f8ed20559958560cb48a4b6ca4063c1b39d6a318f799eb7f69612a72e48ad493',
  '5d9656e1d92f6a673c2668aac231c1964c44892148528a17106a1fec9ad09ca5',
  'ab182771a5543a4726c52e2ea1ce12e7d97b26d0c5816a852e5cab14973ce2cc',
  'e892da42d1aebf85eef5f4789c59f794ac7e03ba5d08564bb33ae98dc668f2f4',
];

export const entries = digests.map((digest) => [332436976, load, 'group', digest]);

export const kevCompiler = pinned(entries);

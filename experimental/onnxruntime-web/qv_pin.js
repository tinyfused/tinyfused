// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

const load = () => import('./qwen35.js');

// The four heads are consecutive vocabulary shards of one size.
export const entries = [
  [399386428, load, 'vision', 'aadd1a4d21536b4a046a76045877aed08731a627174253cbdde14129c1354ca8'],
  [254279984, load, 'head', '9e5afa2e4e215bd109cabe9f694f91c6f38047bfc23a42e561249c4d35c7d506'],
  [254279984, load, 'head', '09bc4fec54fb09a16e601fcfcd46832dcb8b8d26da98f49995b0fb44c6ccb250'],
  [254279984, load, 'head', '0467ce9a2fc28d76b9405bc7e13a74b53d2adce3e284fc9c410b2540777a8c56'],
  [254279984, load, 'head', '9e475b6969c370b8ba9652589781840389df9eb23b3a0bd89a9c65d4c28316bf'],
];

export const qwen35Compiler = pinned(entries);

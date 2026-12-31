// SPDX-License-Identifier: MIT
import { pinned } from './pins.js';

const load = () => import('./basal.js');

// Sixteen graphs of two layers each share one size. The digest names the graph.
const digests = [
  '7f536d07a6a6acd5b5582a2a40e57ac8319bdbbafaaf60e3c870224789d793cc',
  '3734017808574fd70cd864ba90913d33103c7bbe2d6e8413472449afd25a7f14',
  'aa759cb91c5dce259bdd644e8f391727f6733ca5f00d7966fcf1b99761137e40',
  'b3183bf0941fb216bfa7d161771cb0aec70d7993859e3e29127da7abf7e08c40',
  '8a2613649d63820efeb19476654832e40b0ddfd9bed2099fe2d3ebacaa488adf',
  '2506bc0c065c5af0afe1668d55dafa24821ca6f87e25ec9b816dbab240dbfa48',
  'ccca32ec575e7d8f7b313ab5c274009a30e527ae792c60aa2bae4d53bd643ced',
  '626c9897712a284fffcbf14e82b27f4b3e4e3b6e699f7f981a996bb7d3e572af',
  '95a9f7fa689268a7f1e047d46cce933f2914ee0a736fb375dd6e5ad939d7ca31',
  'be84c4af71a0d23915f786a7ef9ba7dfe13cc00f15e358b36edb0c69126a9869',
  '0eab864a863a7ceb9656fc3ef599c9ecc596772a77e2b60b3e9d8f6ecbb6634d',
  '1ddc8a0c84c38c6e95117bdf135a0a4ddd09522e59efacee88789fdd5589aff9',
  'bb88f5ab88c978b3465d2d7a05a16dcd33bbda3e20e97a0589a6ba52b4826569',
  '7b1b9a789b4b0eda573e0761b737fca0eb83c4f1bc991c89b620b495d9f9fe12',
  'b67ae8375961d4ba023b560d0ddcdb3ed639328d069807bcb5f5f5aa1c325d74',
  '2b09fe225e4eab0e7c66190367162f8e8fa4d259f6ce087805b892fb4675a353',
];

export const entries = digests.map((digest) => [375244469, load, 'group', digest]);

export const basalCompiler = pinned(entries);

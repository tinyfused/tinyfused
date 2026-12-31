// SPDX-License-Identifier: MIT
// The existing leader is a classic Web Worker. Only this private thread
// supplies the three worker globals it uses, never the application's realm.
import { parentPort } from 'node:worker_threads';
globalThis.self = { name: 'noshare-L6' };
globalThis.postMessage = (data, transfer) => parentPort.postMessage(data, transfer);
globalThis.onmessage = null;
await import('./fwd5_leader.js');
parentPort.on('message', data => globalThis.onmessage({ data }));

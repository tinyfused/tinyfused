// SPDX-License-Identifier: MIT
// Reads a model that the caller names by a URL or, in Node, by a path. ORT gets
// the bytes afterwards, so the file is requested once. ORT does the same reading
// itself. It keeps the cases below, which have their own memory or messages.
const large = 2 ** 30;

async function fromDisk(path) {
  // ORT's rule for Node, without an import that bundlers would follow.
  const files = globalThis.process.getBuiltinModule?.('node:fs/promises');
  const data = await files?.readFile(path);
  return data && new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

export async function fromNetwork(url) {
  const response = await fetch(url);
  if (response.ok && !(Number(response.headers.get('Content-Length')) >= large))
    return new Uint8Array(await response.arrayBuffer());
  await response.body?.cancel();
}

// Undefined means that ORT should load the model and report what is wrong.
export async function load(url) {
  try {
    return await (globalThis.process?.versions?.node ? fromDisk(url) : fromNetwork(url));
  } catch {
    return undefined;
  }
}

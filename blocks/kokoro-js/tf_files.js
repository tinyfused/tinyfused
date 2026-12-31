// SPDX-License-Identifier: MIT
// Files of the model repository, kept in the browser cache of the original (kokoro-js or transformers.js) under its own
// names. So a file is loaded once, also when a call later goes to the original.
async function openCache(name) {
  try { return await caches.open(name); } catch { return null; } // no secure context, private window, Node
}

async function readBody(response, onProgress) {
  const total = Number(response.headers.get('content-length')) || 0, chunks = [];
  let loaded = 0;
  const reader = response.body.getReader(); // not `for await`: Safari cannot iterate over a stream
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    chunks.push(part.value);
    loaded += part.value.length;
    onProgress(loaded, total);
  }
  return new Blob(chunks).arrayBuffer();
}

/** The bytes of `url`. `cacheName` null means no cache. `onProgress(loaded, total)` follows a download. */
export async function readFile(url, { cacheName = null, onProgress = () => {} } = {}) {
  const cache = cacheName && await openCache(cacheName);
  const hit = await cache?.match(url);
  if (hit) return hit.arrayBuffer();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url.split('/').at(-1)}: HTTP ${response.status}`);
  const bytes = await readBody(response, onProgress);
  await cache?.put(url, new Response(bytes, { headers: response.headers })).catch(() => {}); // a full disk is no failure
  return bytes;
}

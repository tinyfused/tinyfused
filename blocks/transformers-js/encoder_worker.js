// SPDX-License-Identifier: MIT
// Use a single outstanding job per worker. A worker crash must reject
// queued requests. Closing an already dead worker still succeeds.
function mailbox(worker, lost) {
  let pending, failed, queue = Promise.resolve();
  function complete(data) {
    const current = pending;
    pending = undefined;
    if (!current) return;
    if (data.error) current.reject(new Error(data.error));
    else current.resolve(data);
  }
  function fail(error) {
    failed = error;
    lost(error);
    complete({ error: error.message });
  }
  if (worker.on) {
    worker.on('message', complete);
    worker.on('error', fail);
    worker.on('exit', code => fail(new Error('worker exited: ' + code)));
  } else {
    worker.onmessage = event => complete(event.data);
    worker.onerror = event => fail(new Error('worker failed: ' + event.message));
  }
  return (message, transfer = []) => {
    const answer = queue.then(() => new Promise((resolve, reject) => {
      if (failed) return reject(failed);
      pending = { resolve, reject };
      worker.ref?.();
      worker.postMessage(message, transfer);
    })).finally(() => worker.unref?.());
    queue = answer.catch(() => {});
    return answer;
  };
}

async function startWorker(width, name) {
  if (typeof Worker === 'undefined') return nodeWorker(width, name);
  const url = width === 768 ? new URL('./fwd7_leader.js', import.meta.url) : new URL('./fwd5_leader.js', import.meta.url);
  return new Worker(url, { name });
}

async function nodeWorker(width, name) {
  if (!globalThis.process?.versions?.node) throw new Error('Worker unavailable');
  if (name !== 'noshare-L6' || width !== 384) throw new Error('unsupported Node worker');
  const builtin = 'worker_threads';
  const node = await import(/* webpackIgnore: true */ /* @vite-ignore */ `node:${builtin}`);
  // Resolve the Node entry in the installed ESM package. Only the classic
  // browser workers above are assets for the browser bundler.
  const entry = new URL(import.meta.resolve('./fwd5_node.js'));
  return new node.Worker(entry, { execArgv: [] });
}

export async function launchEncoder(width, name, bin, tensors, P, spinMs) {
  const values = [tensors.word, tensors.pos, tensors.typ, tensors.lnG, tensors.lnB,
    ...tensors.layers.flatMap(layer => [...layer.m.flat(), ...layer.ln.flat()])];
  const transfer = [...new Set(values.map(value => value.buffer))];
  const worker = await startWorker(width, name);
  const session = await launchWorker(worker, async call => {
    await call({ cmd: 'init', bin, src: 'real', tensors }, transfer);
    await call({ cmd: 'pool', P, spinMs });
  });
  return {
    lost: session.lost,
    dispose: session.dispose,
    async hidden(ids) {
      return (await session.call({ cmd: 'embed', ids: Int32Array.from(ids) })).hidden;
    },
  };
}

export async function launchWorker(worker, initialize) {
  let closing = false, dead = false;
  let resolve;
  const lost = new Promise(notify => { resolve = notify; });
  const call = mailbox(worker, error => {
    dead = true;
    if (!closing) resolve(error);
  });
  let timer, ready;
  try {
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('worker startup timeout')), 15000);
    });
    ready = await Promise.race([initialize(call), timeout]);
  } catch (error) {
    await worker.terminate();
    throw error;
  } finally { clearTimeout(timer); }

  return {
    lost,
    ready,
    call,
    async dispose() {
      closing = true;
      try {
        if (!dead) await call({ cmd: 'stop' });
      } catch (error) {
        if (!dead) throw error;
      } finally { await worker.terminate(); }
    },
  };
}

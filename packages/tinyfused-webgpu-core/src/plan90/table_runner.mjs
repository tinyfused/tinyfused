// SPDX-License-Identifier: MIT
const elements = 3 * 800 * 618;
const typedArray = Object.getPrototypeOf(Float32Array.prototype);
const lengthOf = Object.getOwnPropertyDescriptor(typedArray, 'length').get;
const kindOf = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag).get;

// A public batch is one call. Bound intermediate storage to one page on both backends.
export function tableRunner(engine, gpu) {
  let pending, closing, failed = false, pages = 0;
  let counters = engine.work();
  async function processBatch(input, batch) {
    const logits = new Float32Array(batch * 45);
    const pred_boxes = new Float32Array(batch * 60);
    for (let p = 0; p < batch; p++) {
      const before = counters;
      let page;
      try {
        page = await engine.run(input.subarray(p*elements, (p+1)*elements));
      } finally {
        counters = engine.work();
      }
      if (!Number.isSafeInteger(counters.dispatches) || counters.dispatches <= before.dispatches ||
          counters.submits !== before.submits + Number(gpu)) throw Error('missing Table Transformer work');
      if (!(page instanceof Float32Array) || page.length !== 105 ||
          !page.every((v,i) => Number.isFinite(v) && (i < 45 || (v >= 0 && v <= 1))))
        throw Error('invalid Table Transformer result');
      logits.set(page.subarray(0,45), 45*p);
      pred_boxes.set(page.subarray(45), 60*p);
      pages++;
    }
    return {logits, pred_boxes};
  }
  return {
    work: () => ({...counters, pages}),
    async run(pixels, batch) {
      if (closing || failed) throw Error('Table Transformer closed');
      if (pending) throw Error('Table Transformer busy');
      if (![1,2,4,8,16,32].includes(batch) || kindOf.call(pixels) !== 'Float32Array' ||
          lengthOf.call(pixels) !== elements * batch) throw Error('invalid Table Transformer input');
      const input = new Float32Array(pixels);
      if (input.length !== elements * batch) throw Error('changed Table Transformer input');
      for (let i = 0; i < input.length; i++) {
        if (!Number.isFinite(input[i])) throw Error('nonfinite Table Transformer input');
      }
      pending = Promise.resolve().then(() => processBatch(input, batch));
      try {
        return await pending;
      } catch (error) {
        failed = true;
        throw error;
      } finally {
        pending = null;
      }
    },
    close() {
      return closing ??= (async () => {
        await pending?.catch(() => {});
        try { await engine.close(); } finally { engine = null; }
      })();
    },
  };
}

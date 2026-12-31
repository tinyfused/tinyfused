// SPDX-License-Identifier: MIT
/* TINYFUSED_VERIFY: shadow parity for accelerated pipelines. Off by default; on, the first N calls of an accelerated
   pipeline also run the original transformers.js pipeline on the same arguments and write ONE line per call to
   console.error: `tinyfused-verify: {json}` (`tinyfused-verify WARNING: {json}` on a parity breach). The caller always
   gets the accelerated output object; a failing original is reported on the line, never thrown. Settings: the per-call
   option `{ tinyfused: { verify: true | N | false } }` wins; else (Node, Bun, Deno with process.env) TINYFUSED_VERIFY=1
   with TINYFUSED_VERIFY_CALLS (default 3), as in the Python runtime. */
import { disposeAll, lazyOriginal, pipelineLifetime } from './tf_status.js';

export const VERIFY_PREFIX = 'tinyfused-verify';
export const VERIFY_THRESHOLD = { min_cosine: 0.999, max_rel_err: 0.02 };
const DEFAULT_CALLS = 3;

const processEnv = () => { try { return (globalThis.process && globalThis.process.env) || {}; } catch (_) { return {}; } };

export function verifyBudget(tinyfused = {}, env = processEnv()) {
  const opt = tinyfused && tinyfused.verify;
  if (opt !== undefined) {
    if (opt === false || opt === 0) return 0;
    if (opt === true) return DEFAULT_CALLS;
    if (Number.isInteger(opt) && opt > 0) return opt;
    throw new TypeError(`tinyfused.verify must be true, false or a positive integer, not ${JSON.stringify(opt)}`);
  }
  const on = env.TINYFUSED_VERIFY || '0';
  if (on === '0') return 0;
  if (on !== '1') throw new TypeError(`Invalid TINYFUSED_VERIFY value ${JSON.stringify(on)}. Set it to 0 or 1.`);
  const calls = env.TINYFUSED_VERIFY_CALLS || String(DEFAULT_CALLS);
  if (!/^[0-9]+$/.test(calls) || Number(calls) < 1) throw new TypeError(`Invalid TINYFUSED_VERIFY_CALLS value ${JSON.stringify(calls)}. Set it to a positive integer.`);
  return Number(calls);
}

const isNumArray = (v) => ArrayBuffer.isView(v) && !(v instanceof DataView);
const isTensor = (v) => v && typeof v === 'object' && isNumArray(v.data) && Array.isArray(v.dims);

const EXACT = /^(u?int|bool)/;
const dtypeOf = (v) => (isTensor(v) ? v.type || null : isNumArray(v) ? v.constructor.name : null);
const mismatch = (st, why) => { st.structure = 'mismatch'; st.why = why; };

function leaf(a, b, x, y, st) {
  const ta = dtypeOf(a), tb = dtypeOf(b);
  if (ta && tb && ta !== tb) { mismatch(st, `dtype ${ta} != ${tb}`); return; }
  // A tensor's own type decides (float16 data sits in a Uint16Array); a bare typed array goes by its class.
  const exact = isTensor(a) && a.type ? EXACT.test(a.type) : /Int|Uint|BigInt/.test(x.constructor.name);
  if (exact) { st.exact.push(x.length === y.length && x.every((v, i) => v === y[i])); return; }
  st.pairs.push([x, y]);
}

function walk(a, b, st) {
  if (st.structure === 'mismatch') return;
  if (typeof a === 'string' || typeof b === 'string') { st.texts.push(a === b); return; }
  if (a == null || b == null) { if (!(a == null && b == null)) mismatch(st, 'null on one side'); return; }
  if (typeof a === 'number' && typeof b === 'number') { st.pairs.push([[a], [b]]); return; }
  if (typeof a === 'boolean' && typeof b === 'boolean') { st.texts.push(a === b); return; }
  if (isTensor(a) && isTensor(b)) {
    if (a.dims.join() !== b.dims.join()) { mismatch(st, `dims ${a.dims} != ${b.dims}`); return; }
    leaf(a, b, a.data, b.data, st); return;
  }
  if (isNumArray(a) && isNumArray(b)) {
    if (a.length !== b.length) { mismatch(st, `length ${a.length} != ${b.length}`); return; }
    leaf(a, b, a, b, st); return;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) { mismatch(st, `length ${a.length} != ${b.length}`); return; }
    a.forEach((x, i) => walk(x, b[i], st)); return;
  }
  const plain = (v) => v && typeof v === 'object' && !Array.isArray(v) && !isNumArray(v);
  if (plain(a) && plain(b)) {
    const ka = Object.keys(a), kb = Object.keys(b);
    if (ka.join() !== kb.join()) { mismatch(st, 'keys differ'); return; }
    for (const k of ka) walk(a[k], b[k], st);
    return;
  }
  st.opaque = true;
}

export function compareOutputs(native, reference) {
  const st = { structure: 'match', pairs: [], texts: [], exact: [], opaque: false };
  walk(native, reference, st);
  let structure = st.structure;
  if (structure === 'match' && !st.pairs.length && !st.texts.length && !st.exact.length) structure = 'incomparable';
  const m = {
    structure, leaves: st.pairs.length, max_abs: null, cosine: null, rel_err: null,
    text_match: st.texts.length ? st.texts.every(Boolean) : null,
    // Token ids, labels and masks (integer data) must be equal; any difference is a different answer.
    exact_leaves: st.exact.length, exact_match: st.exact.length ? st.exact.every(Boolean) : null,
  };
  if (st.why) m.why = st.why;
  if (structure !== 'match' || !st.pairs.length) return m;
  let dot = 0, na = 0, nb = 0, nd = 0, maxAbs = 0, finite = true;
  for (const [x, y] of st.pairs) {
    for (let i = 0; i < x.length; i++) {
      const p = Number(x[i]), q = Number(y[i]);
      if (!Number.isFinite(p) || !Number.isFinite(q)) { finite = false; continue; }
      const d = p - q;
      dot += p * q; na += p * p; nb += q * q; nd += d * d;
      if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    }
  }
  if (!finite) return { ...m, max_abs: Infinity, rel_err: Infinity, nonfinite: true };
  m.max_abs = maxAbs;
  m.cosine = na === 0 && nb === 0 ? 1 : na === 0 || nb === 0 ? 0 : dot / Math.sqrt(na * nb);
  m.rel_err = nd === 0 ? 0 : nb ? Math.sqrt(nd) / Math.sqrt(nb) : Infinity;
  return m;
}

export function verdict(m, t = VERIFY_THRESHOLD) {
  if (m.structure === 'incomparable') return 'incomparable';
  if (m.structure === 'mismatch' || m.nonfinite || m.text_match === false || m.exact_match === false) return 'breach';
  if (m.leaves && (m.cosine < t.min_cosine || m.rel_err > t.max_rel_err)) return 'breach';
  return 'ok';
}

const now = () => (globalThis.performance && performance.now ? performance.now() : Date.now());
const round = (v) => (typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(9)) : v === Infinity ? 'inf' : v);

function emit(log, rec) {
  const tag = rec.verdict === 'breach' ? `${VERIFY_PREFIX} WARNING:` : `${VERIFY_PREFIX}:`;
  const body = JSON.stringify(Object.fromEntries(Object.entries(rec).map(([k, v]) => [k, round(v)])));
  try { log(`${tag} ${body}`); } catch (_) { /* a broken console must not break the call */ }
}

/* The options the comparison pipeline loads with: the caller's minus our `tinyfused` key and minus progress_callback,
   so a verified call never replays load progress (and a spurious `ready`) into the caller's UI. Never mutates. */
export function shadowOptions(options) {
  if (!options || typeof options !== 'object') return options;
  const { tinyfused: _tf, progress_callback: _progress, ...rest } = options;
  return rest;
}

const nativeCount = (status) => {
  const c = status && (status.calls || status.counts);
  return c && typeof c.accelerated === 'number' ? c.accelerated + (c.cpu ?? 0) : null;
};

async function compareReference(reference, args, out, record) {
  try {
    const stock = await reference.get();
    const start = now();
    const expected = await stock(...args);
    record.original_ms = now() - start;
    record.speedup = record.native_ms > 0 ? record.original_ms / record.native_ms : null;
    Object.assign(record, compareOutputs(out, expected));
    record.verdict = verdict(record);
    Object.assign(record, VERIFY_THRESHOLD);
  } catch (error) {
    record.verdict = 'error';
    record.error = String(error?.message ?? error).slice(0, 300);
  }
}

function verifiedCall(pipeline, reference, { engine, budget, log }) {
  let used = 0;
  return async (self, args) => {
    const before = nativeCount(pipeline.tinyfused);
    const start = now();
    const out = await Reflect.apply(pipeline, self, args);
    const elapsed = now() - start;
    if (used >= budget || (before !== null && nativeCount(pipeline.tinyfused) === before)) return out;
    const record = { engine, call: ++used, native_ms: elapsed };
    await compareReference(reference, args, out, record);
    emit(log, record);
    return out;
  };
}

// No proxy or extra call when verification is disabled.
export function verifyPipeline(p, { engine, budget, original, log = line => console.error(line) }) {
  if (!budget || typeof p !== 'function' || p.tinyfused?.accelerated !== true) return p;
  const reference = lazyOriginal(async () => original());
  const verify = verifiedCall(p, reference, { engine, budget, log });
  const lifetime = pipelineLifetime(() => disposeAll([p, reference]));
  return new Proxy(p, {
    get(target, key, receiver) {
      if (key === 'dispose' && typeof target.dispose === 'function') return lifetime.dispose;
      return Reflect.get(target, key, receiver);
    },
    apply(target, self, args) {
      return lifetime.run(() => verify(self, args));
    },
  });
}

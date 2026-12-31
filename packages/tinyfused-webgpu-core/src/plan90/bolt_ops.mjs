// SPDX-License-Identifier: MIT
// Fixed FP32 Chronos Bolt geometry. These dimensions also bound the packed
// shader offsets, the unrolled tile loads and the 8×B attention grid.
import { ceilDiv } from '../common.mjs';
import { packBoltDirect } from './bolt_direct.mjs';

export function supportsBoltFused(g) {
  const limits = g.device.limits;
  return g.maxWorkgroupsPerDim >= 32 * 8 && limits.maxStorageBuffersPerShaderStage >= 5 &&
    limits.maxComputeWorkgroupStorageSize >= 8208 && limits.maxComputeInvocationsPerWorkgroup >= 256 &&
    limits.maxComputeWorkgroupSizeX >= 64 && limits.maxComputeWorkgroupSizeY >= 16;
}

function checkPass(g, b) {
  if (!g.batch || !g.chronosBoltFusedReady || ![1, 2, 4, 8, 16, 32].includes(b))
    throw new Error('Chronos Bolt requires a fused pass with a supported batch');
}

const shape = (t, n) => t?.buf && t.len === n;
function output(g, len, inputs) {
  const y = g.pool.alloc(len);
  if (!shape(y, len) || inputs.includes(y.buf)) throw new Error('Chronos Bolt output shape or alias');
  return y;
}

export function boltProject(g, b, x, w, bias, m, k, n, act, r) {
  checkPass(g, b);
  if (![b, 6*b, 7*b].includes(m) || ![32, 512, 2048].includes(k) ||
      ![128, 512, 1024, 1536, 2048].includes(n) || ![0, 1].includes(act) ||
      !shape(x, m*k) || !shape(w, k*n) || (bias !== null && !shape(bias, n)))
    throw new RangeError('Invalid Chronos Bolt projection');
  if (r !== null && (act !== 0 || ![128, 512].includes(n) || !shape(r, m*n)))
    throw new RangeError('Invalid Chronos Bolt residual');
  // Six decoder blocks, each with self V, self O, cross O and FFN WO.
  // The encoder has 224 rows and the output patch projections use bias.
  if (b === 32 && m === 32 && n === 512 && (k === 512 || (k === 2048 && r !== null)) &&
      bias === null && act === 0 && g.chronosBoltDirectReady && g.pipes.boltDecode && g.pipes.boltDecodeRes) {
    if (x.buf === w.buf || r?.buf === x.buf || r?.buf === w.buf)
      throw new RangeError('Chronos Bolt decoder input alias');
    if (!(x.buf.size >= 4*m*k && w.buf.size >= 4*k*n && (!r || r.buf.size >= 4*m*n)))
      throw new RangeError('Short Chronos Bolt decoder input binding');
    const y = output(g, m*n, [x.buf, w.buf, r?.buf]);
    if (!(y.buf.size >= 4*m*n)) throw new RangeError('Short Chronos Bolt decoder output binding');
    const buffers = [x.buf, w.buf, y.buf];
    if (r) buffers.push(r.buf);
    g._dispatch(r ? 'boltDecodeRes' : 'boltDecode', [m, k, n, 0], [], buffers, [16, 2, 1]);
    return y;
  }
  // Only the two B4 tails use 32×64 tiles below M=32. The decoder at
  // M=4 keeps the plain path. Tile loads and stores both mask the last row.
  const tail = b === 4 && (m === 24 || m === 28);
  if (r === null && !tail) return g.linear(x, w, bias, m, k, n, { act });
  const tiled = m >= 32 || tail;
  const key = r === null ? 'linearTiled' : tiled ? 'boltLinearTiledRes' : 'boltLinearRes';
  const y = output(g, m*n, [x.buf, w.buf, bias?.buf, r?.buf]);
  const buffers = [x.buf, w.buf, bias?.buf, y.buf];
  if (r) buffers.push(r.buf);
  g._dispatch(key, [m, k, n, n, k, Number(!!bias), act, 0], [], buffers,
    [n / (tiled ? 64 : 16), ceilDiv(m, tiled ? 32 : 16), 1]);
  return y;
}

export function boltAttend(g, { b, s, sk, enc, scale, causal, q, kv, bias }) {
  checkPass(g, b);
  if (typeof enc !== 'boolean' || s !== (enc ? 7 : 1) || sk !== 7 || scale !== 1 || causal !== false ||
      !shape(q, b*s*(enc ? 1536 : 512)) || !shape(kv, b*7*(enc ? 1536 : 1024)))
    throw new RangeError('Invalid Chronos Bolt attention');
  if (enc ? q !== kv || !shape(bias, 8*7*7) || bias.buf === q.buf : q.buf === kv.buf || bias !== null)
    throw new RangeError('Invalid Chronos Bolt packed bindings');
  const y = output(g, b*s*512, [q.buf, kv.buf, bias?.buf]);
  g._dispatch(enc ? 'boltQkvShared' : 'boltKvShared', [b, s, 7, 8, 8, 64, 0, Number(enc), 0, 0, 0, 0],
    [[11, 1]], [q.buf, kv.buf, kv.buf, bias?.buf, y.buf], [s, b*8, 1]);
  return y;
}

// The fused schedule already requires 256 invocations and five storage
// bindings. Direct additionally needs a 128-wide workgroup and 16 KiB.
export function supportsBoltDirect(g) {
  const limits = g.device.limits;
  return supportsBoltFused(g) && limits.maxComputeWorkgroupSizeX >= 128 &&
    limits.maxComputeWorkgroupStorageSize >= 16384;
}

export function boltCrossDirect(g, { tfw, b, x, enc, scale, s, sk, name, causal, bias, read }) {
  checkPass(g, b);
  const n = b === 32 ? 4 : b === 16 ? 2 : 1;
  const key = 'boltCrossDirect' + n;
  if (!g.chronosBoltDirectReady || !g.pipes[key] || !tfw || tfw !== g.weights)
    throw new Error('Chronos Bolt direct requires current weights and a ready pass');
  if (typeof name !== 'string' || !/^decoder\.block\.[0-5]\.layer\.1\.EncDecAttention\.$/.test(name) ||
      s !== 1 || sk !== 7 || causal !== false || bias !== null || typeof read !== 'function' ||
      !shape(x, b * 512) || !shape(enc, b * 7 * 512) || !shape(scale, 512))
    throw new RangeError('Invalid Chronos Bolt direct attention');
  const w = g._weight(tfw, 'bolt:direct:' + name, () => {
    const packed = packBoltDirect(part => read(name + part + '.weight'));
    // A re-entrant reader may have replaced the cache owner. Reject before
    // _weight publishes a matrix under the other model's name.
    if (!g.chronosBoltDirectReady || tfw !== g.weights)
      throw new Error('Changed Chronos Bolt direct weights');
    return packed;
  });
  if (!shape(w, 3 * 512 * 512)) throw new Error('Invalid Chronos Bolt direct weights');
  const inputs = [x.buf, enc.buf, scale.buf, w.buf];
  if (new Set(inputs).size !== inputs.length) throw new RangeError('Chronos Bolt direct input alias');
  const y = output(g, b * 512, inputs);
  g._dispatch(key, [b, 0, 0, 0], [], [...inputs, y.buf], [8, b / n, 1]);
  return y;
}

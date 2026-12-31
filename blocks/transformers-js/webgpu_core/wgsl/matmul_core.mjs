// SPDX-License-Identifier: MIT
// Internal (not re-exported by the package entry points): the two matmul cores shared by gemm.mjs and the implicit
// GEMMs of vision_conv.mjs (patch embedding). Each returns WGSL pieces (shared declarations + the body of `main`
// from the accumulator declaration to the final stores) that the caller wraps with its bindings, operand loaders
// and epilogue.
import { header } from '../common.mjs';

export const GEMM_TILES = Object.freeze({
  large: Object.freeze({ BM: 64, BN: 64, BK: 16, TM: 8, TN: 4 }),
  small: Object.freeze({ BM: 32, BN: 32, BK: 16, TM: 4, TN: 4 }),
});
/** Subgroup-matrix tiles: workgroup BM × BN × BK, each subgroup an SM × SN block of 8×8 result matrices. */
export const GEMM_SGMAT_TILES = Object.freeze({
  large: Object.freeze({ BM: 64, BN: 64, BK: 8, SM: 32, SN: 32 }),
  small: Object.freeze({ BM: 32, BN: 32, BK: 8, SM: 16, SN: 16 }),
});
export function tileOf(tile) {
  if (typeof tile === 'string') {
    const t = GEMM_TILES[tile];
    if (!t) throw new Error(`unknown tile ${tile}`);
    return { ...t, label: tile };
  }
  const { BM, BN, BK, TM, TN } = tile ?? {};
  const ok = [BM, BN, BK, TM, TN].every((v) => Number.isInteger(v) && v > 0) && TM % 4 === 0 && TN % 4 === 0 &&
    BM % TM === 0 && BN % TN === 0 && BK % 4 === 0 && (BM / TM) * (BN / TN) <= 256;
  if (!ok) throw new Error(`unknown tile ${JSON.stringify(tile)}: BM, BN, BK, TM, TN must be positive, TM, TN, BK multiples of 4, at most 256 invocations`);
  return { BM, BN, BK, TM, TN, label: `${BM}x${BN}x${BK}_${TM}x${TN}` };
}

export function sgmatTileOf(tile) {
  const t = typeof tile === 'string' ? GEMM_SGMAT_TILES[tile] : tile;
  if (!t) throw new Error(`unknown tile ${tile}`);
  const { BM, BN, BK, SM, SN } = t;
  if (![BM, BN, BK, SM, SN].every((v) => Number.isInteger(v) && v > 0 && v % 8 === 0) || BM % SM || BN % SN || (BM / SM) * (BN / SN) > 8) {
    throw new Error(`unknown tile ${JSON.stringify(tile)}: subgroup-matrix tiles need multiples of 8, SM | BM, SN | BN, at most 8 subgroup blocks`);
  }
  return { BM, BN, BK, SM, SN, label: typeof tile === 'string' ? tile : `${BM}x${BN}x${BK}_${SM}x${SN}` };
}

/**
 * Internal: WGSL of the portable register-tiled matmul over one BM × BN output tile, for the gemm and the implicit
 * GEMMs (patch embedding). The caller's `main` must define `lid`, `loc`, `row0`, `col0`; `K` is the WGSL
 * expression of the reduction length (default `P.K`); the module needs a function `st4(row, col, v: vec4<f32>)` storing 4 consecutive columns of one row.
 *   rowA(gm, gk)   WGSL vec4<T> = A[gm][gk .. gk+3], zero outside the matrix
 *   rowSetup(gm)   optional: a per-row WGSL value hoisted out of the K loop; rowA then receives it instead of gm
 *   seed(i,j)      optional: initial vec4<f32> expression for each register row i and column vector j
 *   b.layout 'kn'  B is [K][N]: b.vec(gk, gn) = vec4<T> B[gk][gn .. gn+3]
 *   b.layout 'nk'  B is given transposed [N][K]: b.row(gn, gk) = vec4<T> Bᵀ[gn][gk .. gk+3]
 */
export function tiledMatmulWGSL({ T, tile, rowA, b, K = 'P.K', rowSetup = null, seed = null }) {
  const { BM, BN, BK, TM, TN } = tileOf(tile);
  const WX = BN / TN, WY = BM / TM, NT = WX * WY;
  const V = `vec4<${T}>`, BM4 = BM / 4, BN4 = BN / 4, TM4 = TM / 4, TN4 = TN / 4, BK4 = BK / 4;
  const SA = BM4 + 1, SB = BN4 + (b.layout === 'nk' ? 1 : 0);   // +1 vec4 per row for the transposed block stores
  // A blocks (4 m × 4 k) are loaded as 4 row vec4 and stored transposed as 4 whole vec4 (one writer per vector).
  const NA = BM4 * BK4, LA = Math.ceil(NA / NT);
  const NB = b.layout === 'kn' ? BK * BN4 : BN4 * BK4, LB = Math.ceil(NB / NT), RB = b.layout === 'kn' ? 1 : 4;
  const guard = (i, n) => ((i + 1) * NT > n ? `if (l < ${n}u) ` : '');
  const fetch = (k) => {
    let f = `    {\n      let kb = ${k};\n`;
    for (let i = 0; i < LA; i++) {
      f += `      { let l = lid + ${i * NT}u; ${guard(i, NA)}{ let kq = l % ${BK4}u; let mq = l / ${BK4}u; let gm = row0 + mq * 4u; let gk = kb + kq * 4u;\n`;
      for (let r = 0; r < 4; r++) f += `        pa[${i * 4 + r}] = ${rowA(rowSetup ? `ra${i * 4 + r}` : `gm + ${r}u`, 'gk')};\n`;
      f += '      } }\n';
    }
    for (let i = 0; i < LB; i++) {
      if (b.layout === 'kn') {
        f += `      { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let kk = l / ${BN4}u; let nq = l % ${BN4}u;\n        pb[${i}] = ${b.vec('kb + kk', 'col0 + nq * 4u')};\n      } }\n`;
      } else {
        f += `      { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let kq = l % ${BK4}u; let nq = l / ${BK4}u; let gn = col0 + nq * 4u; let gk = kb + kq * 4u;\n`;
        for (let r = 0; r < 4; r++) f += `        pb[${i * 4 + r}] = ${b.row(`gn + ${r}u`, 'gk')};\n`;
        f += '      } }\n';
      }
    }
    return `${f}    }`;
  };
  const transposed = (arr, S, regs, i) => {
    let s = '';
    for (let r = 0; r < 4; r++) {
      const c = 'xyzw'[r];
      s += `      ${arr}[(kq * 4u + ${r}u) * ${S}u + q] = ${V}(${regs}[${i * 4}].${c}, ${regs}[${i * 4 + 1}].${c}, ${regs}[${i * 4 + 2}].${c}, ${regs}[${i * 4 + 3}].${c});\n`;
    }
    return s;
  };
  let stash = '';
  for (let i = 0; i < LA; i++) stash += `    { let l = lid + ${i * NT}u; ${guard(i, NA)}{ let kq = l % ${BK4}u; let q = l / ${BK4}u;\n${transposed('As', SA, 'pa', i)}    } }\n`;
  for (let i = 0; i < LB; i++) {
    stash += b.layout === 'kn'
      ? `    { let l = lid + ${i * NT}u; ${guard(i, NB)}{ Bs[(l / ${BN4}u) * ${SB}u + l % ${BN4}u] = pb[${i}]; } }\n`
      : `    { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let kq = l % ${BK4}u; let q = l / ${BK4}u;\n${transposed('Bs', SB, 'pb', i)}    } }\n`;
  }
  let inner = '';
  for (let g = 0; g < TM4; g++) inner += `      let a${g} = vec4<f32>(As[kk * ${SA}u + loc.y + ${g * WY}u]);\n`;
  for (let j = 0; j < TN4; j++) inner += `      let b${j} = vec4<f32>(Bs[kk * ${SB}u + loc.x + ${j * WX}u]);\n`;
  for (let i = 0; i < TM; i++) {
    for (let j = 0; j < TN4; j++) inner += `      acc[${i * TN4 + j}] = fma(vec4<f32>(a${i >> 2}.${'xyzw'[i & 3]}), b${j}, acc[${i * TN4 + j}]);\n`;
  }
  let init = '', store = '';
  for (let i = 0; i < TM; i++) {
    for (let j = 0; j < TN4; j++) {
      if (seed) init += `  acc[${i * TN4 + j}] = ${seed(i,j)};\n`;
      store += `  st4(row0 + (loc.y + ${(i >> 2) * WY}u) * 4u + ${i & 3}u, col0 + (loc.x + ${j * WX}u) * 4u, acc[${i * TN4 + j}]);\n`;
    }
  }
  const shared = `var<workgroup> As: array<${V}, ${BK * SA}>;\nvar<workgroup> Bs: array<${V}, ${BK * SB}>;\n`;
  // rowSetup: per-row values of the A rows an invocation fetches, computed once outside the K loop
  let setup = '';
  if (rowSetup) {
    for (let i = 0; i < LA; i++) for (let r = 0; r < 4; r++) setup += `  let ra${i * 4 + r} = ${rowSetup(`row0 + ((lid + ${i * NT}u) / ${BK4}u) * 4u + ${r}u`)};\n`;
  }
  const body = `${setup}  var acc: array<vec4<f32>, ${TM * TN4}>;
${init}  var pa: array<${V}, ${4 * LA}>;
  var pb: array<${V}, ${RB * LB}>;
${fetch('0u')}
  for (var k0 = 0u; k0 < ${K}; k0 += ${BK}u) {
${stash}    workgroupBarrier();
${fetch(`k0 + ${BK}u`)}
    for (var kk = 0u; kk < ${BK}u; kk++) {
${inner}    }
    workgroupBarrier();
  }
${store}`;
  const workgroupBytes = BK * (SA + SB) * 4 * (T === 'f16' ? 2 : 4);
  return { shared, body, workgroupSize: [WX, WY, 1], BM, BN, BK, workgroupBytes };
}

/**
 * Internal: WGSL of the subgroup-matrix matmul over one BM × BN output tile (f32 8×8×8 multiply-accumulate). The
 * caller's `main` must have the builtins `lid`, `sgid`, `nsg`, `sg_lane`, `sg_size` (see SGMAT_BUILTINS), define
 * `row0`, `col0`, give the reduction length `K` (default `P.K`), and pass `store(row, col, v)`: WGSL statements storing the f32 `v` at (row, col)
 * (already bounds-checked against `rows` / `cols`, two WGSL expressions for the valid extents).
 *   ldA(gm, gk)    WGSL vec4<f32> = A[gm][gk .. gk+3], zero outside (rowSetup as in tiledMatmulWGSL)
 *   b.layout 'kn'  b.vec(gk, gn) = vec4<f32> B[gk][gn .. gn+3];  'nk'  b.row(gn, gk) = vec4<f32> Bᵀ[gn][gk .. gk+3]
 * Any subgroup size works: with fewer subgroups than blocks the blocks are processed in sweeps, extra subgroups
 * idle; the epilogue goes through an 8 × 8 shared scratch per block, element-wise and bounds-checked.
 */
export function subgroupMatrixMatmulWGSL({ tile, ldA, b, store, rows, cols, K = 'P.K', rowSetup = null }) {
  const { BM, BN, BK, SM, SN, label } = sgmatTileOf(tile);
  const QN = BN / SN, NQ = (BM / SM) * QN, NT = 32 * NQ, IM = SM / 8, JN = SN / 8, BK4 = BK / 4, BN4 = BN / 4;
  const SA = BK + 4, kn = b.layout === 'kn', SB = kn ? BN + 4 : BK + 4;   // +4 floats per row against bank conflicts
  const NA = BM * BK4, NB = kn ? BK * BN4 : BN * BK4, LA = Math.ceil(NA / NT), LB = Math.ceil(NB / NT);
  const guard = (i, n) => ((i + 1) * NT > n ? `if (l < ${n}u) ` : '');
  const fetch = (k) => {
    let f = `      {\n        let kb = ${k};\n`;
    for (let i = 0; i < LA; i++) f += `        { let l = lid + ${i * NT}u; ${guard(i, NA)}{ let gm = row0 + l / ${BK4}u; let gk = kb + (l % ${BK4}u) * 4u; pa[${i}] = ${ldA(rowSetup ? `ra${i}` : 'gm', 'gk')}; } }\n`;
    for (let i = 0; i < LB; i++) {
      f += kn
        ? `        { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let gk = kb + l / ${BN4}u; let gn = col0 + (l % ${BN4}u) * 4u; pb[${i}] = ${b.vec('gk', 'gn')}; } }\n`
        : `        { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let gn = col0 + l / ${BK4}u; let gk = kb + (l % ${BK4}u) * 4u; pb[${i}] = ${b.row('gn', 'gk')}; } }\n`;
    }
    return `${f}      }`;
  };
  const put = (arr, o, v) => `${arr}[${o}] = ${v}.x; ${arr}[${o} + 1u] = ${v}.y; ${arr}[${o} + 2u] = ${v}.z; ${arr}[${o} + 3u] = ${v}.w;`;
  let stash = '';
  for (let i = 0; i < LA; i++) stash += `      { let l = lid + ${i * NT}u; ${guard(i, NA)}{ let o = (l / ${BK4}u) * ${SA}u + (l % ${BK4}u) * 4u; ${put('As', 'o', `pa[${i}]`)} } }\n`;
  for (let i = 0; i < LB; i++) {
    stash += kn
      ? `      { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let o = (l / ${BN4}u) * ${SB}u + (l % ${BN4}u) * 4u; ${put('Bs', 'o', `pb[${i}]`)} } }\n`
      : `      { let l = lid + ${i * NT}u; ${guard(i, NB)}{ let o = (l / ${BK4}u) * ${SB}u + (l % ${BK4}u) * 4u; ${put('Bs', 'o', `pb[${i}]`)} } }\n`;
  }
  let mma = '';
  for (let kk = 0; kk < BK / 8; kk++) {
    mma += '        {\n';
    for (let i = 0; i < IM; i++) mma += `        let l${i} = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&As, (qm * ${SM}u + ${i * 8}u) * ${SA}u + ${kk * 8}u, ${SA}u);\n`;
    for (let j = 0; j < JN; j++) {
      mma += kn
        ? `        let r${j} = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>, row_major>(&Bs, ${kk * 8 * SB}u + qn * ${SN}u + ${j * 8}u, ${SB}u);\n`
        : `        let r${j} = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>, col_major>(&Bs, (qn * ${SN}u + ${j * 8}u) * ${SB}u + ${kk * 8}u, ${SB}u);\n`;
    }
    for (let i = 0; i < IM; i++) for (let j = 0; j < JN; j++) mma += `        acc[${i * JN + j}] = subgroupMatrixMultiplyAccumulate(l${i}, r${j}, acc[${i * JN + j}]);\n`;
    mma += '        }\n';
  }
  const shared = `var<workgroup> As: array<f32, ${BM * SA}>;\nvar<workgroup> Bs: array<f32, ${(kn ? BK : BN) * SB}>;\nvar<workgroup> Cs: array<f32, ${NQ * 64}>;\n`;
  let setup = '';
  if (rowSetup) for (let i = 0; i < LA; i++) setup += `  let ra${i} = ${rowSetup(`row0 + (lid + ${i * NT}u) / ${BK4}u`)};\n`;
  const body = `${setup}  let sweeps = (${NQ}u + nsg - 1u) / nsg;
  for (var sweep = 0u; sweep < sweeps; sweep++) {
    let q = sweep * nsg + sgid;
    let owns = q < ${NQ}u;
    let qm = q / ${QN}u;
    let qn = q % ${QN}u;
    var acc: array<subgroup_matrix_result<f32, 8, 8>, ${IM * JN}>;
    var pa: array<vec4<f32>, ${LA}>;
    var pb: array<vec4<f32>, ${LB}>;
${fetch('0u')}
    for (var k0 = 0u; k0 < ${K}; k0 += ${BK}u) {
${stash}      workgroupBarrier();
${fetch(`k0 + ${BK}u`)}
      if (owns) {
${mma}      }
      workgroupBarrier();
    }
    for (var t = 0u; t < ${IM * JN}u; t++) {
      if (owns) { subgroupMatrixStore<row_major>(&Cs, q * 64u, acc[t], 8u); }
      workgroupBarrier();
      if (owns) {
        for (var e = sg_lane; e < 64u; e += sg_size) {
          let row = row0 + qm * ${SM}u + (t / ${JN}u) * 8u + e / 8u;
          let col = col0 + qn * ${SN}u + (t % ${JN}u) * 8u + e % 8u;
          if (row < ${rows} && col < ${cols}) {
            let v = Cs[q * 64u + e];
            ${store('row', 'col', 'v')}
          }
        }
      }
      workgroupBarrier();
    }
  }
`;
  return { shared, body, workgroupSize: [NT, 1, 1], BM, BN, label };
}
/** Entry-point builtins subgroupMatrixMatmulWGSL needs. */
export const SGMAT_BUILTINS = '@builtin(local_invocation_index) lid: u32, @builtin(subgroup_id) sgid: u32, @builtin(num_subgroups) nsg: u32,\n' +
  '        @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32';
/** Header of a subgroup-matrix kernel (f16 storage still enables f16). */
export const sgmatHeader = (T) => `${header({ precision: T, subgroups: true })}enable chromium_experimental_subgroup_matrix;\n`;

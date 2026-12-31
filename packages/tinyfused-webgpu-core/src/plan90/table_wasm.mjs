// SPDX-License-Identifier: MIT
import { WasmPlan90Ops } from './wasm_ops.mjs';
import { tableAssets, tablePosition } from './table_assets.mjs';
import { tableStemWork } from './table_simd_winograd.mjs';
import { tableStem } from './table_stem.mjs';
import { tableTransform } from './table_tfm.mjs';
import { tableRunner } from './table_runner.mjs';

/** Complete registered Table Transformer. WASM SIMD128 with FP32 host-side operations. */
export async function createTableTransformerWasm(weights) {
  const get = await tableAssets(weights);
  const position = tablePosition();
  const ops = new WasmPlan90Ops({batchedGemm:true, packedGemm:true, batchedQk:true});
  try {
    if (ops.isSimd !== true || ops.path !== 'simd128' || typeof ops.samAttention !== 'function' ||
        !['gemm_f32','gemm_packed_f32','gemv_f32','layernorm_f32'].every(k => typeof ops.e?.[k] === 'function'))
      throw Error('Table Transformer SIMD unavailable');
    return tableRunner({
      run(image) {
        const before = tableStemWork(ops);
        const features = tableStem(ops, get, image);
        const middle = tableStemWork(ops);
        if (middle <= before) throw Error('missing backbone dispatch');
        const result = tableTransform(ops, get, position, features);
        if (tableStemWork(ops) <= middle) throw Error('missing transformer dispatch');
        return result;
      },
      work: () => ({dispatches:tableStemWork(ops), submits:0}),
      close: () => ops.destroy(),
    }, false);
  } catch (error) {
    ops.destroy();
    throw error;
  }
}

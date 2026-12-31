// SPDX-License-Identifier: MIT
// Interleave eight independent paths.
import { writeFile } from 'node:fs/promises';
import wabt from 'wabt';
import { forestSource } from './forest_source.mjs';
import { source as loudScan } from './ld_scan_source.mjs';
import { stepSource as canaryStep } from './cn_step_source.mjs';
import { stepSource } from './gr_step_source.mjs';
import { extraLinear } from './ph_linear_source.mjs';
import { encoderSource } from './kitten_source.mjs';
import { decoderSource } from './nm_source.mjs';
import { piperSource } from './piper_source.mjs';
import { kokoroSource } from './kokoro_source.mjs';
import { gemm, simdSource, transforms } from './simd_source.mjs';
import { audioSource } from './vx_source.mjs';
import { wavSource } from './wav_fp32_source.mjs';

function lanes(operation) {
  return Array.from({ length: 8 }, (_, lane) => operation(lane)).join('\n');
}

function split(i) {
  const pos = '(i32.add (local.get $base) (local.get $j' + i + '))';
  return `
    (local.set $node (i32.load offset=${1024 * i} ${pos}))
    (local.set $value (f32.load (i32.add (local.get $x)
        (i32.shl (i32.and (local.get $node) (i32.const 31)) (i32.const 2)))))
    (local.set $right (select
        (f32.gt (local.get $value) (f32.load offset=${1024 * i + 4} ${pos}))
        (i32.shr_u (local.get $node) (i32.const 5))
        (f32.eq (local.get $value) (local.get $value))))
    (local.set $j${i} (i32.add (i32.shl (local.get $j${i}) (i32.const 1))
        (i32.shl (local.get $right) (i32.const 4))))`;
}

function score(i) {
  return `
    (local.set $pos (i32.sub (i32.add (local.get $base) (local.get $j${i})) (i32.const 1024)))
    (local.set $sum (f32.add (local.get $sum) (f32.load offset=${1024 * i + 8} (local.get $pos))))`;
}

// Eleven 64 KiB pages fit 128 trees, 4096 rows of 32 features and one output per row.
const source = `(module
  (memory (export "memory") 11 11)
  (func (export "run") (param $bias f32) (param $rows i32)
    (local $x i32) (local $y i32) (local $base i32) (local $value f32)
    (local $right i32) (local $node i32) (local $sum f32) (local $pos i32)
    ${lanes((i) => '(local $j' + i + ' i32)')}
    (local.set $x (i32.const 131072))
    (local.set $y (i32.const 655360))
    (loop $batch
      (local.set $base (i32.const 0))
      (local.set $sum (f32.const 0))
      (loop $trees
        ${lanes((i) => '(local.set $j' + i + ' (i32.const 16))')}
        ${lanes(split).repeat(6)}
        ${lanes(score)}
        (local.set $base (i32.add (local.get $base) (i32.const 8192)))
        (br_if $trees (i32.lt_u (local.get $base) (i32.const 131072))))
      (f32.store (local.get $y) (f32.add (local.get $sum) (local.get $bias)))
      (local.set $x (i32.add (local.get $x) (i32.const 128)))
      (local.set $y (i32.add (local.get $y) (i32.const 4)))
      (br_if $batch (local.tee $rows (i32.sub (local.get $rows) (i32.const 1)))))))`;

const fused = gemm(5, 1, true) + gemm(1, 1, true).replace('"gemm"', '"one"');
const compiler = await wabt();
for (const [file, text] of [
  ['kernel', source],
  ['forest_kernel', forestSource],
  ['piper_kernel', piperSource],
  ['kokoro_kernel', kokoroSource],
  ['simd_kernel', simdSource()],
  ['wav_kernel', wavSource()],
  ['gr_step_kernel', stepSource],
  ['cn_step_kernel', canaryStep],
  ['ld_scan_kernel', loudScan],
  ['nm_kernel', decoderSource],
  ['vx_kernel', audioSource],
  ['vg_kernel', '(module (memory (export "memory") 1 25000)' + fused + transforms() + ')'],
  ['rf_kernel', '(module (memory (export "memory") 1 1664)' + fused + ')'],
  ['kitten_kernel', '(module (memory (export "memory") 1 181)' + fused + encoderSource + ')'],
  ['ph_kernel', '(module (memory (export "memory") 1 3520)' + fused + extraLinear + ')'],
]) {
  const module = compiler.parseWat(file + '.wat', text, { relaxed_simd: true });
  try {
    module.validate({ relaxed_simd: true });
    const bytes = module.toBinary({}).buffer;
    await writeFile(
      file + '.js',
      'export const binary = new Uint8Array([' + bytes.join(',') + ']);\n',
    );
  } finally {
    module.destroy();
  }
}

// SPDX-License-Identifier: MIT
import {readCheckpoint, whisperLayout} from './whisper_assets_read.mjs';

// Original openai/whisper-tiny model.safetensors, also pinned by whisper_full.py.
const checkpoint = {
  size:151061672,
  headerSize:19104,
  digest:'7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395',
  layout:whisperLayout(),
};

/** Borrow read-only FP32 views by original HF name and exact shape. */
export async function whisperAssets(bytes) {
  return readCheckpoint(bytes,checkpoint);
}

// SPDX-License-Identifier: MIT
// Chooses a SIMD kernel for a packed forest and builds the tables it reads.
// forest_source.mjs compiles both kernels against this memory map.
export const TREES = 128;
export const LEAVES = 64;
export const COLUMNS = 32;
// Rows computed together. The kernels always finish a whole block.
export const BLOCK = 64;
// One block costs as much as 6 to 18 rows of the scalar walk on an M3 Pro.
const FEWEST_ROWS = 32;
// Every column owns 256 cuts. The last stays infinite, so ranks fit in a byte.
export const CUTS = 256;
export const BUCKET = 8;

// Byte offsets. Leaf positions fill the low byte of a score address, so
// `scores` is a multiple of 256.
export const map = {
  ranks: 0, // two views of 64 byte ranks per column
  values: 4096, // the block, stored by column
  sums: 12288,
  scores: 12544,
  splits: 45312,
  cuts: 78080,
  limits: 110848,
  x: 110976,
  y: 635264,
};
export const PAGES = 10;

// One split per tree level that sends missing values left. A record holds
// the address of the column and the cut.
function levelSplits(nodes) {
  const records = [];
  for (let tree = 0; tree < TREES; tree++)
    for (let width = 1; width < LEAVES; width *= 2) {
      const first = 4 * (tree * LEAVES + width);
      const [head, cut] = nodes.subarray(first, first + 2);
      if (head >= COLUMNS) return;
      for (let i = first; i < first + 4 * width; i += 4)
        if (nodes[i] !== head || nodes[i + 1] !== cut) return;
      records.push(map.values + head * BLOCK * 4, cut);
    }
  return Uint32Array.from(records);
}

// The rank of a value is the number of distinct cuts below it. A split
// compares it with the rank of its own cut. Missing values rank 0 in the
// first view of a column and 255 in the second, below and above every cut.
function rankedSplits(nodes) {
  const floats = new Float32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  const inner = Array.from({ length: TREES * LEAVES }, (_, i) => i).filter((i) => i % LEAVES);
  // A Set and a Map treat both zeros as one cut, as the comparison does.
  const distinct = Array.from({ length: COLUMNS }, () => new Set());
  for (const i of inner)
    if (distinct[nodes[4 * i] & 31].add(floats[4 * i + 1]).size === CUTS) return;
  const cuts = new Float32Array(COLUMNS * CUTS).fill(Infinity);
  // Bytes of cuts in full buckets. The kernel first compares the last of each.
  const limits = new Uint32Array(COLUMNS);
  const ranks = distinct.map((set, column) => {
    const sorted = Float32Array.from(set).sort();
    cuts.set(sorted, column * CUTS);
    limits[column] = Math.floor(sorted.length / BUCKET) * BUCKET * 4;
    return new Map(Array.from(sorted, (cut, rank) => [cut, rank]));
  });
  const splits = new Uint32Array(TREES * LEAVES);
  for (const i of inner) {
    const column = nodes[4 * i] & 31;
    const view = 2 * column + (nodes[4 * i] >>> 5);
    splits[i] = ranks[column].get(floats[4 * i + 1]) | ((map.ranks + view * BLOCK) << 16);
  }
  return [[map.splits, splits], [map.cuts, cuts], [map.limits, limits]];
}

// Returns the export to call and its tables, or undefined for the scalar kernel.
export function tables({ rows, nodes }) {
  if (rows < FEWEST_ROWS) return;
  const levels = levelSplits(nodes);
  const parts = levels ? [[map.splits, levels]] : rankedSplits(nodes);
  parts?.push([map.scores, nodes.filter((_, i) => i % 4 === 2)]);
  return parts && { kernel: levels ? 'columns' : 'ranks', parts };
}

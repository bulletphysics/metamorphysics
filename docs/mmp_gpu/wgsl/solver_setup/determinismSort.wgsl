// NOT A CUDA KERNEL. DeterminismSortCub's cub::DeviceRadixSort::SortPairs (MMP_SolverSetup2CUDA.cu): host code on the
// CPU engine, so there is no captured launch to port. A stable LSD radix sort of 64-bit keys (vec2<u32>: x the low
// word, y the high word) with int values by the keys' bits [0, endBit), 4 bits a pass; the result is CUB's (a stable
// sort's is unique). Each pass: determinismSortCountKernel (each tile's histogram of the pass's digit),
// determinismSortScanKernel (the exclusive scan of the histograms, digit-major: the tiles' places), and
// determinismSortScatterKernel (each tile's entries to their places, in order). A tile is TILE entries, a run of
// RUN for each of the 256 threads; the launches cover the capacity n (ceil(n / TILE) tiles) and sort the first
// min(*gCount, n) entries.
const THREADS: u32 = 256u;
const RUN: u32 = 4u;
const TILE: u32 = 1024u;   // THREADS * RUN
const NUM_DIGITS: u32 = 16u;

// the entries sorted: min(*gCount, n), or n without gCount
fn sortCount(n: i32, hasCount: bool, count: i32) -> u32 {
  if (hasCount) {
    return u32(max(min(count, n), 0));
  }
  return u32(max(n, 0));
}

fn numTiles(n: i32) -> u32 {
  return (u32(max(n, 0)) + TILE - 1u) / TILE;
}

// the key's digit at startBit (a multiple of 4), of the bits below endBit only
fn digitOf(key: vec2<u32>, startBit: u32, endBit: u32) -> u32 {
  let mask = (1u << min(4u, endBit - startBit)) - 1u;
  if (startBit < 32u) {
    return (key.x >> startBit) & mask;
  }
  return (key.y >> (startBit - 32u)) & mask;
}

// NOT A CUDA KERNEL: a pass of DeterminismSortCub's sort (see determinismSort.wgsl) - each tile's histogram of the
// digit at startBit, into histogram[digit * numTiles + tile] (zeros for the tiles past the count)
#include "solver_setup/determinismSort.wgsl"

var<workgroup> tileCounts: array<atomic<u32>, 16>;   // NUM_DIGITS

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lid = lid3.x;
  let tile = wid.x;
  var gc = 0;
  if (notNull(5u)) {
    gc = gCount[0];
  }
  let count = sortCount(P.n, notNull(5u), gc);
  if (lid < NUM_DIGITS) {
    atomicStore(&tileCounts[lid], 0u);
  }
  workgroupBarrier();
  let start = min(tile * TILE + lid * RUN, count);
  let end = min(start + RUN, count);
  for (var i = start; i < end; i++) {
    atomicAdd(&tileCounts[digitOf(keysIn[i], u32(P.startBit), u32(P.endBit))], 1u);
  }
  workgroupBarrier();
  if (lid < NUM_DIGITS) {
    histogram[lid * numTiles(P.n) + tile] = atomicLoad(&tileCounts[lid]);
  }
}

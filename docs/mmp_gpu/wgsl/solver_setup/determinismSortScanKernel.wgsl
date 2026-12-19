// NOT A CUDA KERNEL: a pass of DeterminismSortCub's sort (see determinismSort.wgsl) - the exclusive scan of the
// tiles' histograms (16 * numTiles entries, digit-major), in one group: each thread a contiguous run of them
#include "solver_setup/determinismSort.wgsl"

var<workgroup> partial: array<u32, 256>;   // THREADS

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>) {
  let lid = lid3.x;
  let total = NUM_DIGITS * numTiles(P.n);
  let chunk = (total + THREADS - 1u) / THREADS;
  let start = min(lid * chunk, total);
  let end = min(start + chunk, total);
  var s = 0u;
  for (var i = start; i < end; i++) {
    s += histogram[i];
  }
  partial[lid] = s;
  workgroupBarrier();
  for (var offset = 1u; offset < THREADS; offset <<= 1u) {
    var v = 0u;
    if (lid >= offset) {
      v = partial[lid - offset];
    }
    workgroupBarrier();
    partial[lid] += v;
    workgroupBarrier();
  }
  var run = partial[lid] - s;   // (exclusive)
  for (var i = start; i < end; i++) {
    let v = histogram[i];
    histogram[i] = run;
    run += v;
  }
}

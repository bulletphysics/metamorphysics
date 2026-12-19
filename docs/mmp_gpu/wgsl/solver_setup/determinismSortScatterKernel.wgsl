// NOT A CUDA KERNEL: a pass of DeterminismSortCub's sort (see determinismSort.wgsl) - each tile's entries to their
// places: the scanned histogram's place of the tile's digit, plus the entries of that digit before it in the tile
// (the threads' runs in order, each run in order: stable). In the last pass (lastPass), the entries past the count
// (the padding: keys of all ones, which sort last, in order) are copied as they are, from keysPad/valuesPad
// (keys[0]/values[0]), or from keysIn/valuesIn when those are null (one pass: keysIn is keys[0]).
#include "solver_setup/determinismSort.wgsl"

var<workgroup> counts: array<u32, 4096>;   // [digit * THREADS + thread]
var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lid = lid3.x;
  let tile = wid.x;
  var gc = 0;
  if (notNull(11u)) {
    gc = gCount[0];
  }
  let count = sortCount(P.n, notNull(11u), gc);
  let startBit = u32(P.startBit);
  let endBit = u32(P.endBit);
  let runStart = tile * TILE + lid * RUN;
  let start = min(runStart, count);
  let end = min(start + RUN, count);
  var c: array<u32, 16>;
  for (var d = 0u; d < NUM_DIGITS; d++) {
    c[d] = 0u;
  }
  for (var i = start; i < end; i++) {
    c[digitOf(keysIn[i], startBit, endBit)]++;
  }
  for (var d = 0u; d < NUM_DIGITS; d++) {
    counts[d * THREADS + lid] = c[d];
  }
  workgroupBarrier();
  // the exclusive scan of counts in index order: each thread its 16 entries, then the threads' totals
  var s = 0u;
  for (var k = 0u; k < NUM_DIGITS; k++) {
    s += counts[lid * NUM_DIGITS + k];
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
  var run = partial[lid] - s;
  for (var k = 0u; k < NUM_DIGITS; k++) {
    let v = counts[lid * NUM_DIGITS + k];
    counts[lid * NUM_DIGITS + k] = run;
    run += v;
  }
  workgroupBarrier();
  // this thread's place for each digit: the tile's, plus the digit's entries of the threads before it
  let tiles = numTiles(P.n);
  for (var d = 0u; d < NUM_DIGITS; d++) {
    c[d] = histogram[d * tiles + tile] + counts[d * THREADS + lid] - counts[d * THREADS];
  }
  for (var i = start; i < end; i++) {
    let key = keysIn[i];
    let d = digitOf(key, startBit, endBit);
    keysOut[c[d]] = key;
    valuesOut[c[d]] = valuesIn[i];
    c[d]++;
  }
  if (P.lastPass != 0) {
    let padStart = max(runStart, count);
    let padEnd = min(runStart + RUN, u32(max(P.n, 0)));
    for (var i = padStart; i < padEnd; i++) {
      if (notNull(5u)) {
        keysOut[i] = keysPad[i];
        valuesOut[i] = valuesPad[i];
      } else {
        keysOut[i] = keysIn[i];
        valuesOut[i] = valuesIn[i];
      }
    }
  }
}

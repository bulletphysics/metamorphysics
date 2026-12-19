// MMP_RadixSort32KernelsCUDA.cu: blockSortDataKernel - up to MMP_RADIX_BLOCK_SORT_MAX (8192) key-value pairs sorted
// by one block, stably, by the keys' low sortBits bits. CUDA's runs cub::BlockRadixSort in shared memory; this one
// (the same result: a stable sort is unique) runs 4-bit LSD passes over the data in global memory and the scratch
// buffer (an extra binding), each thread a contiguous run of the entries, 256 threads (WebGPU's default limit).
const T: u32 = 256u;
var<workgroup> counts: array<u32, 4096>;   // [digit * T + thread]
var<workgroup> partial: array<u32, 256>;
var<workgroup> wgN: i32;

fn keyAt(fromScratch: bool, i: u32) -> u32 {
  if (fromScratch) {
    return scratch[i].key;
  }
  return data[i].key;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>) {
  let lid = lid3.x;
  if (lid == 0u) {
    var n = P.n;
    if (notNull(3u)) {
      if (gN[0] > P.skipAbove) {
        n = 0;   // (sorted by the passes: MMP_RadixSort32CUDA::executeMostlySmall)
      } else {
        n = min(gN[0], n);
      }
    }
    wgN = min(n, 8192);
  }
  let n = u32(max(workgroupUniformLoad(&wgN), 0));
  if (n <= 1u) {
    return;
  }
  let chunk = (n + T - 1u) / T;
  let start = min(lid * chunk, n);
  let end = min(start + chunk, n);
  let passes = (u32(P.sortBits) + 3u) / 4u;
  for (var passIndex = 0u; passIndex < passes; passIndex++) {
    let fromScratch = (passIndex & 1u) == 1u;
    let shift = passIndex * 4u;
    let mask = (1u << min(4u, u32(P.sortBits) - shift)) - 1u;   // (the bits below sortBits only)
    var c: array<u32, 16>;
    for (var d = 0u; d < 16u; d++) {
      c[d] = 0u;
    }
    for (var i = start; i < end; i++) {
      c[(keyAt(fromScratch, i) >> shift) & mask]++;
    }
    for (var d = 0u; d < 16u; d++) {
      counts[d * T + lid] = c[d];
    }
    workgroupBarrier();
    // exclusive scan of counts in index order: each thread its 16 entries, then the threads' totals
    var s = 0u;
    for (var k = 0u; k < 16u; k++) {
      s += counts[lid * 16u + k];
    }
    partial[lid] = s;
    workgroupBarrier();
    for (var offset = 1u; offset < T; offset <<= 1u) {
      var v = 0u;
      if (lid >= offset) {
        v = partial[lid - offset];
      }
      workgroupBarrier();
      partial[lid] += v;
      workgroupBarrier();
    }
    var run = partial[lid] - s;   // (exclusive)
    for (var k = 0u; k < 16u; k++) {
      let v = counts[lid * 16u + k];
      counts[lid * 16u + k] = run;
      run += v;
    }
    workgroupBarrier();
    for (var d = 0u; d < 16u; d++) {
      c[d] = counts[d * T + lid];
    }
    for (var i = start; i < end; i++) {
      if (fromScratch) {
        let e = scratch[i];
        let d = (e.key >> shift) & mask;
        data[c[d]] = e;
        c[d]++;
      } else {
        let e = data[i];
        let d = (e.key >> shift) & mask;
        scratch[c[d]] = e;
        c[d]++;
      }
    }
    storageBarrier();
    workgroupBarrier();
  }
  if ((passes & 1u) == 1u) {
    for (var i = start; i < end; i++) {
      data[i] = scratch[i];
    }
  }
}

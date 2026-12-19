// MMP_PrefixScanKernelsCUDA.cu's scanExclusive: a Blelloch exclusive scan of the kernel's workgroup array ldsData
// (by name: WGSL passes no workgroup pointers) over n entries, returning the total (to thread 0; 0 elsewhere).
// The loop bounds are uniform, so every barrier is reached by the whole block.
fn scanExclusive(n: u32, lIdx: u32, lSize: u32) -> u32 {
  var blocksum = 0u;
  var offset = 1u;
  for (var nActive = n >> 1u; nActive > 0u; nActive >>= 1u) {
    workgroupBarrier();
    for (var iIdx = lIdx; iIdx < nActive; iIdx += lSize) {
      let ai = offset * (2u * iIdx + 1u) - 1u;
      let bi = offset * (2u * iIdx + 2u) - 1u;
      ldsData[bi] += ldsData[ai];
    }
    offset <<= 1u;
  }
  workgroupBarrier();
  if (lIdx == 0u) {
    blocksum = ldsData[n - 1u];
    ldsData[n - 1u] = 0u;
  }
  workgroupBarrier();
  offset >>= 1u;
  for (var nActive = 1u; nActive < n; nActive <<= 1u) {
    workgroupBarrier();
    for (var iIdx = lIdx; iIdx < nActive; iIdx += lSize) {
      let ai = offset * (2u * iIdx + 1u) - 1u;
      let bi = offset * (2u * iIdx + 2u) - 1u;
      let temp = ldsData[ai];
      ldsData[ai] = ldsData[bi];
      ldsData[bi] += temp;
    }
    offset >>= 1u;
  }
  workgroupBarrier();
  return blocksum;
}

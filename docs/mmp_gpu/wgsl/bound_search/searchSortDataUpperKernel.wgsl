// MMP_BoundSearchKernelsCUDA.cu: searchSortDataUpperKernel - over sorted keys, dst[key] = one past the index of the
// key's last entry
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Launch grids are sized from a reserved capacity so they stay fixed across steps, and the real count is read
  // from device memory here.
  var nSrc = P.nSrc;
  if (notNull(4u)) {
    nSrc = u32(gCount[0]);
  }

  let gIdx = i32(gid.x) + 1;

  if (u32(gIdx) < nSrc + 1u) {   // (as unsigned)
    // The original .cl also declares an unused `first` here; dropped.
    let end = SortData(P.nDst, P.nDst);

    let iData = src[gIdx - 1];
    var jData = end;
    if (u32(gIdx) != nSrc) {
      jData = src[gIdx];
    }

    if (iData.key != jData.key) {
      let k = iData.key;
      dst[k] = u32(gIdx);
    }
  }
}

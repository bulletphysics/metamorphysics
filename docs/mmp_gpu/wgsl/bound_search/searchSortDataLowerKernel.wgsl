// MMP_BoundSearchKernelsCUDA.cu: searchSortDataLowerKernel - over sorted keys, dst[key] = the index of the key's
// first entry
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Launch grids are sized from a reserved capacity so they stay fixed across steps, and the real count is read
  // from device memory here.
  var nSrc = P.nSrc;
  if (notNull(4u)) {
    nSrc = u32(gCount[0]);
  }

  let gIdx = i32(gid.x);

  if (u32(gIdx) < nSrc) {   // (an int and an unsigned: compared as unsigned)
    let first = SortData(0xffffffffu, 0xffffffffu);
    let end = SortData(P.nDst, P.nDst);

    var iData = first;
    if (gIdx != 0) {
      iData = src[gIdx - 1];
    }
    var jData = end;
    if (u32(gIdx) != nSrc) {
      jData = src[gIdx];
    }

    if (iData.key != jData.key) {
      let k = jData.key;
      dst[k] = u32(gIdx);
    }
  }
}

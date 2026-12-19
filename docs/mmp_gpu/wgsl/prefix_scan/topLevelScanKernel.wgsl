// MMP_PrefixScanKernelsCUDA.cu: topLevelScanKernel - the blocks' totals scanned in one block (cb.y of them, padded
// to cb.z, a power of 2), the grand total after them
const WG_SIZE: u32 = 128u;
var<workgroup> ldsData: array<u32, 2048>;   // MMP_PREFIX_SCAN_MAX_SCAN_BLOCKS
#include "prefix_scan/scanExclusive.wgsl"

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let lIdx = lid.x;
  for (var i = lIdx; i < P.cb.z; i += WG_SIZE) {
    var v = 0u;
    if (i < P.cb.y) {
      v = dst[i];
    }
    ldsData[i] = v;
  }
  workgroupBarrier();
  let sum = scanExclusive(P.cb.z, lIdx, WG_SIZE);
  for (var i = lIdx; i < P.cb.y; i += WG_SIZE) {
    dst[i] = ldsData[i];
  }
  if (gid.x == 0u) {
    dst[P.cb.y] = sum;
  }
}

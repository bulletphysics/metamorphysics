// MMP_PrefixScanKernelsCUDA.cu: localScanKernel - each block's 256 entries scanned, its total to sumBuffer
const WG_SIZE: u32 = 128u;   // MMP_PREFIX_SCAN_WG_SIZE
var<workgroup> ldsData: array<u32, 256>;
#include "prefix_scan/scanExclusive.wgsl"

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let gIdx = gid.x;
  let lIdx = lid.x;
  var a = 0u;
  var b = 0u;
  if (2u * gIdx < P.cb.x) {
    a = src[2u * gIdx];
  }
  if (2u * gIdx + 1u < P.cb.x) {
    b = src[2u * gIdx + 1u];
  }
  ldsData[2u * lIdx] = a;
  ldsData[2u * lIdx + 1u] = b;
  let sum = scanExclusive(WG_SIZE * 2u, lIdx, WG_SIZE);
  if (lIdx == 0u) {
    sumBuffer[wid.x] = sum;
  }
  if (2u * gIdx < P.cb.x) {
    dst[2u * gIdx] = ldsData[2u * lIdx];
  }
  if (2u * gIdx + 1u < P.cb.x) {
    dst[2u * gIdx + 1u] = ldsData[2u * lIdx + 1u];
  }
}

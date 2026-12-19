// MMP_PrefixScanKernelsCUDA.cu: addOffsetKernel - block b + 1's entries offset by the scanned totals before it
const WG_SIZE: u32 = 128u;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let blockSize = WG_SIZE * 2u;
  let myIdx = wid.x + 1u;
  let iBlockSum = blockSum[myIdx];
  let endValue = min((myIdx + 1u) * blockSize, P.cb.x);
  for (var i = myIdx * blockSize + lid.x; i < endValue; i += WG_SIZE) {
    dst[i] += iBlockSum;
  }
}

// MMP_UpdateAabbsKernelCUDA.cu: clearOverlappingPairsKernelImpl - marks each pair's cached contact index unused
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(2u)) {
    numPairs = min(numPairs, gNumPairs[0]);
  }
  let pairId = i32(gid.x);
  if (pairId < numPairs) {
    pairs[pairId].z = -1;   // 0xffffffff
  }
}

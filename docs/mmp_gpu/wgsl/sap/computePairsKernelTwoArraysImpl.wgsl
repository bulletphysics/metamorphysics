// MMP_SapKernelsCUDA.cu: computePairsKernelTwoArraysImpl - the few large AABBs (the ground) against every small one,
// a thread per (large, small) (the pair filter: none)
const NEW_PAIR_MARKER: i32 = -1;
@compute @workgroup_size(4, 64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.numUnsortedAabbs) {
    return;
  }
  let j = i32(gid.y);
  if (j >= P.numUnSortedAabbs2) {
    return;
  }
  let a = unsortedAabbs[unsortedAabbMapping[i]];
  let b = unsortedAabbs[unsortedAabbMapping2[j]];
  if (testAabbs(a, b)) {
    var xIndex = a.minIndex;
    var yIndex = b.minIndex;
    if (xIndex > yIndex) {
      let tmp = xIndex;
      xIndex = yIndex;
      yIndex = tmp;
    }
    let curPair = atomicAdd(&pairCount[0], 1);
    if (curPair < P.maxPairs) {
      pairsOut[curPair] = vec4<i32>(xIndex, yIndex, NEW_PAIR_MARKER, NEW_PAIR_MARKER);
    }
  }
}

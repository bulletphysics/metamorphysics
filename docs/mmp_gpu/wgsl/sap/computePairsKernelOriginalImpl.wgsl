// MMP_SapKernelsCUDA.cu: computePairsKernelOriginalImpl - the sweep over the sorted small AABBs, each thread its own
// (what the CPU engine runs; a GPU runs computePairsKernelLocalSharedMemoryImpl, which finds the same pairs)
const NEW_PAIR_MARKER: i32 = -1;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var axis = P.axis;
  if (notNull(6u)) {
    axis = gAxis[0];
  }
  let i = i32(gid.x);
  if (i >= P.numObjects) {
    return;
  }
  let ai = aabbs[i];
  for (var j = i + 1; j < P.numObjects; j++) {
    let aj = aabbs[j];
    if (ai.mx[axis] < aj.mn[axis]) {
      break;
    }
    if (testAabbs(ai, aj)) {
      let curPair = atomicAdd(&pairCount[0], 1);
      if (curPair < P.maxPairs) {
        pairsOut[curPair] = vec4<i32>(ai.minIndex, aj.minIndex, NEW_PAIR_MARKER, NEW_PAIR_MARKER);
      }
    }
  }
}

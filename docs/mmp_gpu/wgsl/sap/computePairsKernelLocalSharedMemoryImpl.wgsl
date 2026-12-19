// MMP_SapKernelsCUDA.cu: computePairsKernelLocalSharedMemoryImpl - the sweep with the AABBs ahead of the block in
// shared memory, 64 at a time; the block goes on until every thread's sweep has ended (the GPU engine's sweep)
const NEW_PAIR_MARKER: i32 = -1;
var<workgroup> numActiveWgItems: atomic<i32>;
var<workgroup> breakRequest: atomic<i32>;
var<workgroup> localAabbs: array<Aabb, 128>;
var<workgroup> doneFlag: u32;

fn orZero(k: i32, n: i32) -> i32 { return select(0, k, k < n); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
  var axis = P.axis;
  if (notNull(6u)) {
    axis = gAxis[0];
  }
  let numObjects = P.numObjects;
  let i = i32(gid.x);
  let localId = i32(lid3.x);
  // (an AABB's index, or 0 past the end: the CUDA kernel's `k < numObjects ? aabbs[k] : aabbs[0]`)
  let myAabb = aabbs[orZero(i, numObjects)];
  let testValue = myAabb.mx[axis];
  if (localId == 0) {
    atomicStore(&numActiveWgItems, 0);
    atomicStore(&breakRequest, 0);
  }
  var localCount = 0;
  var block = 0;
  localAabbs[localId] = aabbs[orZero(i + block, numObjects)];
  localAabbs[localId + 64] = aabbs[orZero(i + block + 64, numObjects)];
  workgroupBarrier();
  atomicAdd(&numActiveWgItems, 1);
  workgroupBarrier();
  var localBreak = 0;
  var j = i + 1;
  loop {
    workgroupBarrier();
    if (j < numObjects) {
      if (testValue < localAabbs[localCount + localId + 1].mn[axis]) {
        if (localBreak == 0) {
          atomicAdd(&breakRequest, 1);
          localBreak = 1;
        }
      }
    }
    workgroupBarrier();
    if (j >= numObjects && localBreak == 0) {
      atomicAdd(&breakRequest, 1);
      localBreak = 1;
    }
    workgroupBarrier();
    if (localBreak == 0) {
      let other = localAabbs[localCount + localId + 1];
      if (testAabbs(myAabb, other)) {
        let curPair = atomicAdd(&pairCount[0], 1);
        if (curPair < P.maxPairs) {
          pairsOut[curPair] = vec4<i32>(myAabb.minIndex, other.minIndex, NEW_PAIR_MARKER, NEW_PAIR_MARKER);
        }
      }
    }
    workgroupBarrier();
    localCount++;
    if (localCount == 64) {
      localCount = 0;
      block += 64;
      localAabbs[localId] = aabbs[orZero(i + block, numObjects)];
      localAabbs[localId + 64] = aabbs[orZero(i + 64 + block, numObjects)];
    }
    j++;
    // (do ... while (breakRequest < numActiveWgItems): the counts settled at the barrier above; one thread compares
    // them and the block reads its answer at once, so the loop's end is uniform, as the barriers need)
    if (localId == 0) {
      doneFlag = select(0u, 1u, atomicLoad(&breakRequest) >= atomicLoad(&numActiveWgItems));
    }
    if (workgroupUniformLoad(&doneFlag) != 0u) {
      break;
    }
  }
}

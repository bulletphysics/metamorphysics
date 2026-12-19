// MMP_RadixSort32KernelsCUDA.cu: prefixScanKernel - the exclusive scan of the groups' histograms
// (NUM_BUCKET * nWGs < 128 * nPerWI), in one 128-wide work group
#include "radix_sort32/radixSort32.wgsl"

const nPerWI: u32 = 16u;
const nPerLane: u32 = 4u;   // nPerWI / 4

var<workgroup> ldsTopScanData: array<u32, 256>;   // 128 * 2
var<workgroup> wgSkip: u32;

// The exclusive prefix sum of pData across the work group: (this lane's, the total). CUDA's localPrefixSum on its
// sorterSharedMemory argument, here ldsTopScanData by name (WGSL: no pointer arguments into workgroup memory). Each
// step reads its neighbours into registers, the whole block synchronises, then the owning lane updates its slot.
fn localPrefixSum(pData: u32, lIdx: u32, wgSize: u32) -> vec2<u32> {
  {  // Set data
    ldsTopScanData[lIdx] = 0u;
    ldsTopScanData[lIdx + wgSize] = pData;
  }

  workgroupBarrier();

  {  // Prefix sum
    let idx = 2u * lIdx + (wgSize + 1u);
    let isActive = lIdx < 64u;   // (CUDA: active, a reserved word in WGSL)

    var contribution = 0u;
    if (isActive) {
      contribution = ldsTopScanData[idx - 3u] + ldsTopScanData[idx - 2u] + ldsTopScanData[idx - 1u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsTopScanData[idx] += contribution;
    }
    workgroupBarrier();

    if (isActive) {
      contribution = ldsTopScanData[idx - 12u] + ldsTopScanData[idx - 8u] + ldsTopScanData[idx - 4u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsTopScanData[idx] += contribution;
    }
    workgroupBarrier();

    if (isActive) {
      contribution = ldsTopScanData[idx - 48u] + ldsTopScanData[idx - 32u] + ldsTopScanData[idx - 16u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsTopScanData[idx] += contribution;
    }
    workgroupBarrier();

    if (wgSize > 64u) {
      if (isActive) {
        contribution = ldsTopScanData[idx - 64u];
      }
      workgroupBarrier();
      if (isActive) {
        ldsTopScanData[idx] += contribution;
      }
      workgroupBarrier();
    }

    // The odd slots pick up their even neighbour; idx-1 and idx-2 belong to this lane's pair, so no other lane
    // touches them.
    if (isActive) {
      contribution = ldsTopScanData[idx - 2u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsTopScanData[idx - 1u] += contribution;
    }
  }

  workgroupBarrier();

  let totalSum = ldsTopScanData[wgSize * 2u - 1u];
  let addValue = ldsTopScanData[lIdx + wgSize - 1u];
  return vec2<u32>(addValue, totalSum);
}

// prefixScanVectorEx: the exclusive scan of a uint4's components (in *data) and their sum
fn prefixScanVectorEx(data: ptr<function, vec4<u32>>) -> u32 {
  var sum = 0u;
  var tmp = (*data).x;
  (*data).x = sum;
  sum += tmp;
  tmp = (*data).y;
  (*data).y = sum;
  sum += tmp;
  tmp = (*data).z;
  (*data).z = sum;
  sum += tmp;
  tmp = (*data).w;
  (*data).w = sum;
  sum += tmp;
  return sum;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>) {
  let lIdx = lid3.x;
  // (one thread reads *gN, and the group its answer with workgroupUniformLoad: the early return comes before
  // barriers)
  if (lIdx == 0u) {
    wgSkip = 0u;
    if (notNull(2u)) {
      if (gN[0] <= P.skipAtMost) {
        wgSkip = 1u;
      }
    }
  }
  if (workgroupUniformLoad(&wgSkip) != 0u) {
    return;
  }

  let nWGs = u32(P.cb.y);

  var data: array<u32, 16>;   // nPerWI
  for (var i = 0u; i < nPerWI; i++) {
    data[i] = 0u;
    if ((nPerWI * lIdx + i) < NUM_BUCKET * nWGs) {
      data[i] = wHistogram1[nPerWI * lIdx + i];
    }
  }

  var myData = vec4<u32>(0u, 0u, 0u, 0u);

  for (var i = 0u; i < nPerLane; i++) {
    myData.x += data[nPerLane * 0u + i];
    myData.y += data[nPerLane * 1u + i];
    myData.z += data[nPerLane * 2u + i];
    myData.w += data[nPerLane * 3u + i];
  }

  // localPrefixSum128V
  var scanned = myData;
  let s4 = prefixScanVectorEx(&scanned);
  let rank = localPrefixSum(s4, lIdx, 128u);
  scanned = scanned + vec4<u32>(rank.x, rank.x, rank.x, rank.x);

  for (var j = 0u; j < 4u; j++) {
    var sum = 0u;
    for (var i = 0u; i < nPerLane; i++) {
      let tmp = data[nPerLane * j + i];
      data[nPerLane * j + i] = sum;
      sum += tmp;
    }
  }

  for (var i = 0u; i < nPerLane; i++) {
    data[nPerLane * 0u + i] += scanned.x;
    data[nPerLane * 1u + i] += scanned.y;
    data[nPerLane * 2u + i] += scanned.z;
    data[nPerLane * 3u + i] += scanned.w;
  }

  for (var i = 0u; i < nPerWI; i++) {
    let index = nPerWI * lIdx + i;
    if (index < NUM_BUCKET * nWGs) {
      wHistogram1[nPerWI * lIdx + i] = data[i];
    }
  }
}

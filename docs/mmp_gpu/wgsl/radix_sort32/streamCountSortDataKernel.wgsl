// MMP_RadixSort32KernelsCUDA.cu: streamCountSortDataKernel - each group's histogram of the 4 bits at cb.z (startBit)
// of the keys of its blocks of 256 entries, into histogramOut[bucket * nWGs + group]. With gN, a count on the
// device, the count and the blocks per group come from it (deviceCount); nothing when *gN <= skipAtMost (sorted by
// BlockSortDataKernel then).
#include "radix_sort32/radixSort32.wgsl"

// (atomic<u32>: CUDA's atomicAdd on a u32 shared array)
var<workgroup> localHistogramMat: array<atomic<u32>, 1024>;   // NUM_BUCKET * WG_SIZE
var<workgroup> wgSkip: u32;
var<workgroup> wgN: i32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lIdx = lid3.x;
  let wgIdx = wid.x;
  // (one thread reads *gN, and the group its answer with workgroupUniformLoad: the early return comes before
  // barriers)
  if (lIdx == 0u) {
    wgSkip = 0u;
    wgN = 0;
    if (notNull(3u)) {
      let g = gN[0];
      wgN = g;
      if (g <= P.skipAtMost) {
        wgSkip = 1u;
      }
    }
  }
  if (workgroupUniformLoad(&wgSkip) != 0u) {
    return;   // (sorted in one block: BlockSortDataKernel)
  }
  let cb = deviceCount(P.cb, notNull(3u), workgroupUniformLoad(&wgN));

  let startBit = u32(cb.z);
  let n = cb.x;
  let nWGs = u32(cb.y);
  let nBlocksPerWG = cb.w;

  for (var i = 0u; i < NUM_BUCKET; i++) {
    atomicStore(&localHistogramMat[i * WG_SIZE + lIdx], 0u);   // MY_HISTOGRAM(i) = 0
  }

  workgroupBarrier();

  let blockSize = i32(ELEMENTS_PER_WORK_ITEM * WG_SIZE);

  let nBlocks = n / blockSize - nBlocksPerWG * i32(wgIdx);

  var addr = blockSize * nBlocksPerWG * i32(wgIdx) + i32(ELEMENTS_PER_WORK_ITEM * lIdx);

  for (var iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++) {
    for (var i = 0; i < i32(ELEMENTS_PER_WORK_ITEM); i++) {
      let localKey = (gSrc[addr + i].key >> startBit) & 0xfu;
      atomicAdd(&localHistogramMat[localKey * WG_SIZE + lIdx], 1u);
    }
    addr += blockSize;
  }

  workgroupBarrier();

  if (lIdx < NUM_BUCKET) {
    var sum = 0u;
    for (var i = 0u; i < WG_SIZE; i++) {   // (GET_GROUP_SIZE)
      sum += atomicLoad(&localHistogramMat[lIdx * WG_SIZE + (i + lIdx) % WG_SIZE]);
    }
    histogramOut[lIdx * nWGs + wgIdx] = sum;
  }
}

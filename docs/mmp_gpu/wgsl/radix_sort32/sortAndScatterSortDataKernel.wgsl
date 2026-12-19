// MMP_RadixSort32KernelsCUDA.cu: sortAndScatterSortDataKernel - each group sorts its blocks of 256 entries by the 4
// bits at cb.z (startBit) in shared memory (two 2-bit splits) and scatters them to their places: the scanned
// histogram's offset of the group and bucket, plus the rank in the bucket. With gN, a count on the device, the
// count and the blocks per group come from it (deviceCount); nothing when *gN <= skipAtMost.
#include "radix_sort32/radixSort32.wgsl"

// The original declares ldsSortData as `int` here and `u32` in the key-only kernel; kept unsigned.
var<workgroup> ldsSortData: array<u32, 272>;   // WG_SIZE * ELEMENTS_PER_WORK_ITEM + 16
var<workgroup> ldsSortVal: array<i32, 272>;
var<workgroup> localHistogramToCarry: array<u32, 16>;   // NUM_BUCKET
var<workgroup> localHistogram: array<u32, 32>;          // NUM_BUCKET * 2
// SET_HISTOGRAM(setIdx, key): CUDA's ldsSortData[setIdx * NUM_BUCKET + key], counted with atomicAdd; WGSL's atomics
// need an atomic type, so the four sets' histograms are an array of their own (nothing reads them through
// ldsSortData: the next block's localPrefixSum writes those words before it reads them).
var<workgroup> setHistogram: array<atomic<u32>, 64>;
var<workgroup> wgSkip: u32;
var<workgroup> wgN: i32;

// The exclusive prefix sum of pData across the work group: (this lane's, the total). CUDA's localPrefixSum on its
// sorterSharedMemory argument, here ldsSortData by name (WGSL: no pointer arguments into workgroup memory). Each step
// reads its neighbours into registers, the whole block synchronises, then the owning lane updates its slot.
fn localPrefixSum(pData: u32, lIdx: u32, wgSize: u32) -> vec2<u32> {
  {  // Set data
    ldsSortData[lIdx] = 0u;
    ldsSortData[lIdx + wgSize] = pData;
  }

  workgroupBarrier();

  {  // Prefix sum
    let idx = 2u * lIdx + (wgSize + 1u);
    let isActive = lIdx < 64u;   // (CUDA: active, a reserved word in WGSL)

    var contribution = 0u;
    if (isActive) {
      contribution = ldsSortData[idx - 3u] + ldsSortData[idx - 2u] + ldsSortData[idx - 1u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsSortData[idx] += contribution;
    }
    workgroupBarrier();

    if (isActive) {
      contribution = ldsSortData[idx - 12u] + ldsSortData[idx - 8u] + ldsSortData[idx - 4u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsSortData[idx] += contribution;
    }
    workgroupBarrier();

    if (isActive) {
      contribution = ldsSortData[idx - 48u] + ldsSortData[idx - 32u] + ldsSortData[idx - 16u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsSortData[idx] += contribution;
    }
    workgroupBarrier();

    if (wgSize > 64u) {
      if (isActive) {
        contribution = ldsSortData[idx - 64u];
      }
      workgroupBarrier();
      if (isActive) {
        ldsSortData[idx] += contribution;
      }
      workgroupBarrier();
    }

    // The odd slots pick up their even neighbour; idx-1 and idx-2 belong to this lane's pair, so no other lane
    // touches them.
    if (isActive) {
      contribution = ldsSortData[idx - 2u];
    }
    workgroupBarrier();
    if (isActive) {
      ldsSortData[idx - 1u] += contribution;
    }
  }

  workgroupBarrier();

  let totalSum = ldsSortData[wgSize * 2u - 1u];
  let addValue = ldsSortData[lIdx + wgSize - 1u];
  return vec2<u32>(addValue, totalSum);
}

fn unpack4Key(key: u32, keyIdx: u32) -> u32 { return (key >> (keyIdx * 8u)) & 0xffu; }

fn bit8Scan(v: u32) -> u32 { return (v << 8u) + (v << 16u) + (v << 24u); }

// 2 scan, 2 exchange
fn sort4Bits1KeyValue(sortData: ptr<function, array<u32, 4>>, sortVal: ptr<function, array<i32, 4>>, startBit: u32,
                      lIdx: u32) {
  for (var ibit = 0u; ibit < BITS_PER_PASS; ibit += 2u) {
    let b = vec4<u32>(((*sortData)[0] >> (startBit + ibit)) & 0x3u, ((*sortData)[1] >> (startBit + ibit)) & 0x3u,
                      ((*sortData)[2] >> (startBit + ibit)) & 0x3u, ((*sortData)[3] >> (startBit + ibit)) & 0x3u);

    var key4: u32;
    var sKeyPacked = array<u32, 4>(0u, 0u, 0u, 0u);
    {
      sKeyPacked[0] |= 1u << (8u * b.x);
      sKeyPacked[1] |= 1u << (8u * b.y);
      sKeyPacked[2] |= 1u << (8u * b.z);
      sKeyPacked[3] |= 1u << (8u * b.w);

      key4 = sKeyPacked[0] + sKeyPacked[1] + sKeyPacked[2] + sKeyPacked[3];
    }

    let ranked = localPrefixSum(key4, lIdx, WG_SIZE);
    let rankPacked = ranked.x;
    let sumPacked = ranked.y;

    workgroupBarrier();

    var newOffset = array<u32, 4>(0u, 0u, 0u, 0u);
    {
      let sumScanned = bit8Scan(sumPacked);

      var scannedKeys: array<u32, 4>;
      scannedKeys[0] = 1u << (8u * b.x);
      scannedKeys[1] = 1u << (8u * b.y);
      scannedKeys[2] = 1u << (8u * b.z);
      scannedKeys[3] = 1u << (8u * b.w);
      {  // 4 scans at once
        var sum4 = 0u;
        for (var ie = 0; ie < 4; ie++) {
          let tmp = scannedKeys[ie];
          scannedKeys[ie] = sum4;
          sum4 += tmp;
        }
      }

      {
        let sumPlusRank = sumScanned + rankPacked;
        scannedKeys[0] += sumPlusRank;
        newOffset[0] = unpack4Key(scannedKeys[0], b.x);
        scannedKeys[1] += sumPlusRank;
        newOffset[1] = unpack4Key(scannedKeys[1], b.y);
        scannedKeys[2] += sumPlusRank;
        newOffset[2] = unpack4Key(scannedKeys[2], b.z);
        scannedKeys[3] += sumPlusRank;
        newOffset[3] = unpack4Key(scannedKeys[3], b.w);
      }
    }

    workgroupBarrier();

    {
      ldsSortData[newOffset[0]] = (*sortData)[0];
      ldsSortData[newOffset[1]] = (*sortData)[1];
      ldsSortData[newOffset[2]] = (*sortData)[2];
      ldsSortData[newOffset[3]] = (*sortData)[3];

      ldsSortVal[newOffset[0]] = (*sortVal)[0];
      ldsSortVal[newOffset[1]] = (*sortVal)[1];
      ldsSortVal[newOffset[2]] = (*sortVal)[2];
      ldsSortVal[newOffset[3]] = (*sortVal)[3];

      workgroupBarrier();

      let dstAddr = 4u * lIdx;
      (*sortData)[0] = ldsSortData[dstAddr + 0u];
      (*sortData)[1] = ldsSortData[dstAddr + 1u];
      (*sortData)[2] = ldsSortData[dstAddr + 2u];
      (*sortData)[3] = ldsSortData[dstAddr + 3u];

      (*sortVal)[0] = ldsSortVal[dstAddr + 0u];
      (*sortVal)[1] = ldsSortVal[dstAddr + 1u];
      (*sortVal)[2] = ldsSortVal[dstAddr + 2u];
      (*sortVal)[3] = ldsSortVal[dstAddr + 3u];

      workgroupBarrier();
    }
  }
}

// The tail of the per-bucket histogram scan. The original runs this under `if (lIdx < NUM_BUCKET)` with mem_fence
// only.
fn scanLocalHistogram(lIdx: u32) {
  let hIdx = NUM_BUCKET + lIdx;
  let isActive = lIdx < NUM_BUCKET;

  var contribution = 0u;
  if (isActive) {
    contribution = localHistogram[hIdx - 1u];
  }
  workgroupBarrier();
  if (isActive) {
    localHistogram[hIdx] = contribution;
  }
  workgroupBarrier();

  if (isActive) {
    contribution = localHistogram[hIdx - 3u] + localHistogram[hIdx - 2u] + localHistogram[hIdx - 1u];
  }
  workgroupBarrier();
  if (isActive) {
    localHistogram[hIdx] += contribution;
  }
  workgroupBarrier();

  if (isActive) {
    contribution = localHistogram[hIdx - 12u] + localHistogram[hIdx - 8u] + localHistogram[hIdx - 4u];
  }
  workgroupBarrier();
  if (isActive) {
    localHistogram[hIdx] += contribution;
  }
  workgroupBarrier();
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lIdx = lid3.x;
  let wgIdx = wid.x;
  // (one thread reads *gN, and the group its answer with workgroupUniformLoad: the early return comes before
  // barriers, and the count bounds the loop of blocks, which has barriers)
  if (lIdx == 0u) {
    wgSkip = 0u;
    wgN = 0;
    if (notNull(4u)) {
      let g = gN[0];
      wgN = g;
      if (g <= P.skipAtMost) {
        wgSkip = 1u;
      }
    }
  }
  if (workgroupUniformLoad(&wgSkip) != 0u) {
    return;
  }
  let cb = deviceCount(P.cb, notNull(4u), workgroupUniformLoad(&wgN));

  let n = cb.x;
  let nWGs = u32(cb.y);
  let startBit = u32(cb.z);
  let nBlocksPerWG = cb.w;

  if (lIdx < NUM_BUCKET) {
    localHistogramToCarry[lIdx] = rHistogram[lIdx * nWGs + wgIdx];
  }

  workgroupBarrier();

  let blockSize = i32(ELEMENTS_PER_WORK_ITEM * WG_SIZE);

  let nBlocks = n / blockSize - nBlocksPerWG * i32(wgIdx);

  var addr = blockSize * nBlocksPerWG * i32(wgIdx) + i32(ELEMENTS_PER_WORK_ITEM * lIdx);

  for (var iblock = 0; iblock < min(nBlocksPerWG, nBlocks); iblock++) {
    var myHistogram = 0u;

    var sortData: array<u32, 4>;   // ELEMENTS_PER_WORK_ITEM
    var sortVal: array<i32, 4>;

    for (var i = 0; i < i32(ELEMENTS_PER_WORK_ITEM); i++) {
      sortData[i] = gSrc[addr + i].key;
      sortVal[i] = i32(gSrc[addr + i].value);
    }

    sort4Bits1KeyValue(&sortData, &sortVal, startBit, lIdx);

    var keys: array<u32, 4>;
    for (var i = 0; i < i32(ELEMENTS_PER_WORK_ITEM); i++) {
      keys[i] = (sortData[i] >> startBit) & 0xfu;
    }

    {  // create histogram
      let setIdx = lIdx / 16u;
      if (lIdx < NUM_BUCKET) {
        localHistogram[lIdx] = 0u;
      }
      atomicStore(&setHistogram[lIdx], 0u);   // ldsSortData[lIdx] = 0
      workgroupBarrier();

      for (var i = 0; i < i32(ELEMENTS_PER_WORK_ITEM); i++) {
        atomicAdd(&setHistogram[setIdx * NUM_BUCKET + keys[i]], 1u);
      }

      workgroupBarrier();

      if (lIdx < NUM_BUCKET) {
        var sum = 0u;
        for (var i = 0u; i < WG_SIZE / 16u; i++) {
          sum += atomicLoad(&setHistogram[i * NUM_BUCKET + lIdx]);
        }
        myHistogram = sum;
        localHistogram[NUM_BUCKET + lIdx] = sum;
      }
      workgroupBarrier();

      scanLocalHistogram(lIdx);
      workgroupBarrier();
    }

    {
      for (var ie = 0u; ie < ELEMENTS_PER_WORK_ITEM; ie++) {
        let dataIdx = ELEMENTS_PER_WORK_ITEM * lIdx + ie;
        let binIdx = keys[ie];
        let groupOffset = i32(localHistogramToCarry[binIdx]);
        let myIdx = i32(dataIdx - localHistogram[NUM_BUCKET + binIdx]);
        if ((groupOffset + myIdx) < n) {
          gDst[groupOffset + myIdx].key = sortData[ie];
          gDst[groupOffset + myIdx].value = u32(sortVal[ie]);
        }
      }
    }

    workgroupBarrier();

    if (lIdx < NUM_BUCKET) {
      localHistogramToCarry[lIdx] += myHistogram;
    }
    workgroupBarrier();
    addr += blockSize;
  }
}

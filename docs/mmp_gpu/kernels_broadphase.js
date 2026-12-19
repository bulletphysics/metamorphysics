// The broadphase's kernels (AABBs, SAP), and the parallel primitives' (radix sort, prefix scan, copy, fill). See kernels.js.
export const BROADPHASE_KERNELS = {
  // ---- RigidBody/kernels/MMP_UpdateAabbsKernelCUDA.cu
  initializeGpuAabbsFullKernel: {
    file: 'update_aabbs/initializeGpuAabbsFullKernel.wgsl', block: [64, 1, 1],
    args: [['numNodes', 'i32'], ['gBodies', 'ptr', 'Body'], ['collidables', 'ptr', 'Collidable'],
      ['plocalShapeAABB', 'ptr', 'Aabb'], ['pAABB', 'ptr', 'Aabb'], ['spec', 'Speculative']],
  },
  clearOverlappingPairsKernelImpl: {
    file: 'update_aabbs/clearOverlappingPairsKernelImpl.wgsl', block: [64, 1, 1],
    args: [['pairs', 'ptr', 'vec4<i32>'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
  },
  // ---- BroadphaseCollision/kernels/MMP_SapKernelsCUDA.cu
  prepareSumVarianceKernelImpl: {
    file: 'sap/prepareSumVarianceKernelImpl.wgsl', block: [64, 1, 1],
    args: [['allAabbs', 'ptr', 'Aabb'], ['smallAabbMapping', 'ptr', 'i32'], ['sum', 'ptr', 'vec4<f32>'],
      ['sum2', 'ptr', 'vec4<f32>'], ['numAabbs', 'i32']],
    compare: { 2: 'xyz', 3: 'xyz' },
  },
  reduceVarianceSumsStage1Kernel: {
    file: 'sap/reduceVarianceSumsStage1Kernel.wgsl', block: [64, 1, 1],
    args: [['sum', 'ptr', 'vec4<f32>'], ['sum2', 'ptr', 'vec4<f32>'], ['n', 'i32'], ['partials', 'ptr', 'vec4<f32>'],
      ['partials2', 'ptr', 'vec4<f32>']],
    compare: { 3: 'xyz', 4: 'xyz' },
  },
  selectBestVarianceAxisKernelImpl: {
    file: 'sap/selectBestVarianceAxisKernelImpl.wgsl', block: [1, 1, 1],
    args: [['sumTotal', 'ptr', 'vec4<f32>'], ['sum2Total', 'ptr', 'vec4<f32>'], ['numAabbs', 'i32'],
      ['axisOut', 'ptr', 'i32']],
  },
  flipFloatKernelImpl: {
    file: 'sap/flipFloatKernelImpl.wgsl', block: [64, 1, 1],
    args: [['allAabbs', 'ptr', 'Aabb'], ['smallAabbMapping', 'ptr', 'i32'], ['sortData', 'ptr', 'vec2<i32>'],
      ['numObjects', 'i32'], ['axis', 'i32'], ['gAxis', 'ptr', 'i32']],
  },
  scatterKernelImpl: {
    file: 'sap/scatterKernelImpl.wgsl', block: [64, 1, 1],
    args: [['allAabbs', 'ptr', 'Aabb'], ['smallAabbMapping', 'ptr', 'i32'], ['sortData', 'ptr', 'vec2<i32>'],
      ['sortedAabbs', 'ptr', 'Aabb'], ['numObjects', 'i32']],
  },
  computePairsKernelTwoArraysImpl: {
    file: 'sap/computePairsKernelTwoArraysImpl.wgsl', block: [4, 64, 1],
    args: [['unsortedAabbs', 'ptr', 'Aabb'], ['unsortedAabbMapping', 'ptr', 'i32'], ['unsortedAabbMapping2', 'ptr', 'i32'],
      ['pairsOut', 'ptr', 'vec4<i32>'], ['pairCount', 'ptr', 'atomic<i32>'], ['numUnsortedAabbs', 'i32'],
      ['numUnSortedAabbs2', 'i32'], ['axis', 'i32'], ['maxPairs', 'i32'], ['gAxis', 'ptr', 'i32'], ['filter', 'empty']],
    compare: { 3: { set: 16, countArg: 4 } },
  },
  computePairsKernelOriginalImpl: {
    file: 'sap/computePairsKernelOriginalImpl.wgsl', block: [64, 1, 1],
    args: [['aabbs', 'ptr', 'Aabb'], ['pairsOut', 'ptr', 'vec4<i32>'], ['pairCount', 'ptr', 'atomic<i32>'],
      ['numObjects', 'i32'], ['axis', 'i32'], ['maxPairs', 'i32'], ['gAxis', 'ptr', 'i32'], ['filter', 'empty']],
    compare: { 1: { set: 16, countArg: 2 } },
  },
  // (the GPU's sweep; same arguments as the CPU's, so a capture of that tests it too)
  computePairsKernelLocalSharedMemoryImpl: {
    file: 'sap/computePairsKernelLocalSharedMemoryImpl.wgsl', block: [64, 1, 1], replays: 'computePairsKernelOriginalImpl',
    args: [['aabbs', 'ptr', 'Aabb'], ['pairsOut', 'ptr', 'vec4<i32>'], ['pairCount', 'ptr', 'atomic<i32>'],
      ['numObjects', 'i32'], ['axis', 'i32'], ['maxPairs', 'i32'], ['gAxis', 'ptr', 'i32'], ['filter', 'empty']],
    compare: { 1: { set: 16, countArg: 2 } },
  },
  // ---- ParallelPrimitives/kernels/MMP_RadixSort32KernelsCUDA.cu
  blockSortDataKernel: {
    file: 'radix_sort32/blockSortDataKernel.wgsl', block: [512, 1, 1], workgroup: [256, 1, 1],
    args: [['data', 'ptr', 'SortData'], ['n', 'i32'], ['gN', 'ptr', 'i32'], ['sortBits', 'i32'], ['skipAbove', 'i32']],
    extra: [['scratch', 'SortData', (launch) => 8 * 8192]],
  },
  // ---- ParallelPrimitives/kernels/MMP_CopyKernelsCUDA.cu
  clampCountKernel: {
    file: 'copy/clampCountKernel.wgsl', block: [1, 1, 1],
    args: [['count', 'ptr', 'i32'], ['capacity', 'i32'], ['outCount', 'ptr', 'i32'], ['failOnOverflow', 'bool']],
  },
  // ---- ParallelPrimitives/kernels/MMP_PrefixScanKernelsCUDA.cu (MMP_PrefixScanCUDA::execute: an exclusive scan of n
  // unsigned ints in blocks of 256, the blocks' totals, then the totals added; the CPU engine scans on the host, so
  // these have no capture: test/prefix_scan.html)
  localScanKernel: {
    file: 'prefix_scan/localScanKernel.wgsl', block: [128, 1, 1],
    args: [['dst', 'ptr', 'u32'], ['src', 'ptr', 'u32'], ['sumBuffer', 'ptr', 'u32'], ['cb', 'uint4']],
  },
  topLevelScanKernel: {
    file: 'prefix_scan/topLevelScanKernel.wgsl', block: [128, 1, 1],
    args: [['dst', 'ptr', 'u32'], ['cb', 'uint4']],
  },
  addOffsetKernel: {
    file: 'prefix_scan/addOffsetKernel.wgsl', block: [128, 1, 1],
    args: [['dst', 'ptr', 'u32'], ['blockSum', 'ptr', 'u32'], ['cb', 'uint4']],
  },
  // ---- ParallelPrimitives/kernels/MMP_FillKernelsCUDA.cu
  fillUnsignedIntKernel: {
    file: 'fill/fillUnsignedIntKernel.wgsl', block: [64, 1, 1],
    args: [['dstInt', 'ptr', 'u32'], ['num', 'i32'], ['value', 'u32'], ['offset', 'i32']],
  },
};

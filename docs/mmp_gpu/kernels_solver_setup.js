// The contacts' determinism sort and batching (MMP_SolverSetup2CUDA.cu, MMP_BatchingKernelsFastCUDA.cu,
// MMP_BoundSearchKernelsCUDA.cu, the radix sort's passes). See kernels.js.
export const SOLVER_SETUP_KERNELS = {
  // ---- RigidBody/kernels/MMP_SolverSetup2CUDA.cu
  copyConstraintKernelImpl: {
    file: 'solver_setup/copyConstraintKernelImpl.wgsl', block: [64, 1, 1],
    args: [['gIn', 'ptr', 'Contact4'], ['gOut', 'ptr', 'Contact4'], ['cb', 'int4'], ['gCount', 'ptr', 'i32']],
  },
  determinismKeysKernel: {
    file: 'solver_setup/determinismKeysKernel.wgsl', block: [256, 1, 1],
    args: [['contacts', 'ptr', 'Contact4'], ['keys', 'ptr', 'vec2<u32>'], ['values', 'ptr', 'i32'],
      ['order', 'ptr', 'i32'], ['n', 'i32'], ['numBodies', 'i32'], ['bodyBits', 'i32'], ['children', 'i32'],
      ['gCount', 'ptr', 'i32']],
  },
  reorderContactsKernel: {
    file: 'solver_setup/reorderContactsKernel.wgsl', block: [256, 1, 1],
    args: [['inContacts', 'ptr', 'Contact4'], ['outContacts', 'ptr', 'Contact4'], ['order', 'ptr', 'i32'],
      ['n', 'i32'], ['gCount', 'ptr', 'i32']],
  },
  setSortDataKernelImpl: {
    file: 'solver_setup/setSortDataKernelImpl.wgsl', block: [64, 1, 1],
    args: [['gContact', 'ptr', 'Contact4'], ['gBodies', 'ptr', 'Body'], ['gSortDataOut', 'ptr', 'vec2<i32>'],
      ['nContacts', 'i32'], ['scale', 'f32'], ['nSplit', 'int4'], ['staticIdx', 'i32'], ['gCount', 'ptr', 'i32'],
      ['bodyGroups', 'ptr', 'i32'], ['numGroups', 'i32']],
  },
  reorderContactKernelImpl: {
    file: 'solver_setup/reorderContactKernelImpl.wgsl', block: [64, 1, 1],
    args: [['inContacts', 'ptr', 'Contact4'], ['outContacts', 'ptr', 'Contact4'], ['sortData', 'ptr', 'vec2<i32>'],
      ['cb', 'int4'], ['gCount', 'ptr', 'i32']],
  },
  // DeterminismSortCub's cub::DeviceRadixSort::SortPairs (keys[0] -> keys[1], values[0] -> values[1], by the keys'
  // bits [0, endBit)): NOT CUDA KERNELS. CUB's sort is host code on the CPU engine, so nothing is captured; these are
  // a stable LSD radix sort, 4 bits a pass, with the same result (a stable sort's is unique). A pass is three launches:
  // count (ceil(n / 1024) groups), scan (1 group), scatter (ceil(n / 1024) groups), from keysIn/valuesIn to
  // keysOut/valuesOut, alternating between keys[1]/values[1] and a scratch pair so that the last pass writes
  // keys[1]/values[1] (keys[0]/values[0] stay as they are, as with CUB). n is the capacity the launches cover; with
  // gCount, the first min(*gCount, n) entries are sorted, and the last pass copies the entries past them (the padding,
  // keys of all ones, which a sort of all n leaves there in order) from keysPad/valuesPad (keys[0]/values[0]; null
  // when the last pass reads keys[0] itself, with one pass). See test/solver_setup_sort.js for the host side.
  determinismSortCountKernel: {
    file: 'solver_setup/determinismSortCountKernel.wgsl', block: [256, 1, 1], notCuda: true,
    args: [['keysIn', 'ptr', 'vec2<u32>'], ['histogram', 'ptr', 'u32'], ['n', 'i32'], ['startBit', 'i32'],
      ['endBit', 'i32'], ['gCount', 'ptr', 'i32']],
  },
  determinismSortScanKernel: {
    file: 'solver_setup/determinismSortScanKernel.wgsl', block: [256, 1, 1], notCuda: true,
    args: [['histogram', 'ptr', 'u32'], ['n', 'i32']],
  },
  determinismSortScatterKernel: {
    file: 'solver_setup/determinismSortScatterKernel.wgsl', block: [256, 1, 1], notCuda: true,
    args: [['keysIn', 'ptr', 'vec2<u32>'], ['valuesIn', 'ptr', 'i32'], ['histogram', 'ptr', 'u32'],
      ['keysOut', 'ptr', 'vec2<u32>'], ['valuesOut', 'ptr', 'i32'], ['keysPad', 'ptr', 'vec2<u32>'],
      ['valuesPad', 'ptr', 'i32'], ['n', 'i32'], ['startBit', 'i32'], ['endBit', 'i32'], ['lastPass', 'i32'],
      ['gCount', 'ptr', 'i32']],
  },
  // ---- ParallelPrimitives/kernels/MMP_RadixSort32KernelsCUDA.cu (the passes of a sort with a count on the device;
  // blockSortDataKernel is in kernels_broadphase.js)
  padSortDataKernel: {
    file: 'radix_sort32/padSortDataKernel.wgsl', block: [256, 1, 1],
    args: [['data', 'ptr', 'SortData'], ['gN', 'ptr', 'i32'], ['capacity', 'i32']],
  },
  streamCountSortDataKernel: {
    file: 'radix_sort32/streamCountSortDataKernel.wgsl', block: [64, 1, 1],
    args: [['gSrc', 'ptr', 'SortData'], ['histogramOut', 'ptr', 'u32'], ['cb', 'int4'], ['gN', 'ptr', 'i32'],
      ['skipAtMost', 'i32']],
  },
  prefixScanKernel: {
    file: 'radix_sort32/prefixScanKernel.wgsl', block: [128, 1, 1],
    args: [['wHistogram1', 'ptr', 'u32'], ['cb', 'int4'], ['gN', 'ptr', 'i32'], ['skipAtMost', 'i32']],
  },
  sortAndScatterSortDataKernel: {
    file: 'radix_sort32/sortAndScatterSortDataKernel.wgsl', block: [64, 1, 1],
    args: [['gSrc', 'ptr', 'SortData'], ['rHistogram', 'ptr', 'u32'], ['gDst', 'ptr', 'SortData'], ['cb', 'int4'],
      ['gN', 'ptr', 'i32'], ['skipAtMost', 'i32']],
  },
  // ---- ParallelPrimitives/kernels/MMP_BoundSearchKernelsCUDA.cu
  searchSortDataLowerKernel: {
    file: 'bound_search/searchSortDataLowerKernel.wgsl', block: [64, 1, 1],
    args: [['src', 'ptr', 'SortData'], ['dst', 'ptr', 'u32'], ['nSrc', 'u32'], ['nDst', 'u32'], ['gCount', 'ptr', 'i32']],
  },
  searchSortDataUpperKernel: {
    file: 'bound_search/searchSortDataUpperKernel.wgsl', block: [64, 1, 1],
    args: [['src', 'ptr', 'SortData'], ['dst', 'ptr', 'u32'], ['nSrc', 'u32'], ['nDst', 'u32'], ['gCount', 'ptr', 'i32']],
  },
  subtractKernel: {
    file: 'bound_search/subtractKernel.wgsl', block: [64, 1, 1],
    args: [['A', 'ptr', 'u32'], ['B', 'ptr', 'u32'], ['C', 'ptr', 'u32'], ['nSrc', 'u32'], ['nDst', 'u32']],
  },
  // ---- RigidBody/kernels/MMP_BatchingKernelsFastCUDA.cu (one block per solver cell; 34,824 bytes of workgroup
  // memory, more than the 32 KiB some adapters have)
  createBatchesFastImpl: {
    file: 'batching/createBatchesFastImpl.wgsl', block: [256, 1, 1],
    args: [['gConstraints', 'ptr', 'Contact4'], ['gScratch', 'ptr', 'Contact4'], ['gWork', 'ptr', 'vec4<i32>'],
      ['gN', 'ptr', 'u32'], ['gStart', 'ptr', 'u32'], ['batchSizes', 'ptr', 'i32'], ['staticIdx', 'i32'],
      ['extraBodies', 'i32']],
  },
};

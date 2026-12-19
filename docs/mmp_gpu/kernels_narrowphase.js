// The narrowphase's kernels (MMP_PrimitiveContactsCUDA.cu, MMP_MprCUDA.cu, MMP_SatCUDA.cu, MMP_SatClipHullContactsCUDA.cu). See kernels.js.
//
// Ported for convex hull against convex hull (the box stack: every shape a hull, the floor a big box hull): what
// MMP_GpuNarrowPhaseCUDA::computeContacts -> GpuSatCollisionCUDA::computeConvexConvexContactsGPUSAT launches for
// such pairs, in this order:
//   primitiveContactsKernelImpl, mprPenetrationKernelImpl, findSeparatingAxisVertexFaceKernelImpl,
//   findSeparatingAxisEdgeEdgeKernelImpl, findSeparatingAxisUnitSphereKernelImpl, findCompoundPairsKernelImpl
//   (the BVH midphase's instantiation, Legacy = false), findClippingFacesKernelImpl,
//   clipFacesAndFindContactsKernelImpl, newContactReductionKernelImpl.
// The other shapes' branches (spheres, capsules, planes, compounds, meshes) are left out, each where it would be, with
// a comment: a pair of those shapes gets nothing from these kernels.
//
// Contacts are appended with atomics, so their order (and the contact index a pair keeps in its z or w) is the order
// the GPU's threads got there: the replay compares them as records moved by atomics (`moved`, matched by their
// m_batchIdx, the pair's index) and the pairs' indices of them as references to those records (`refs`).
// The arithmetic is wgsl/narrowphase/fma_math.wgsl's: CUDA's contraction into fma made explicit as the CPU engine's
// build has it, and / and sqrt correctly rounded, so the kernels give the CPU engine's results to the bit (but one
// ulp of one word of the captures'), MPR's refinement included, which a float's last bit steers.

// MMP_cuSpeculative's device pointers (spec.convexGpu, spec.convexBodies), for the kernels that read spec.convex
const specPointers = (argIndex) => [[argIndex, 16, 'convexGpu', 'f32'], [argIndex, 24, 'convexBodies', 'f32']];

// the arguments every pair kernel of MMP_SatCUDA.cu starts with
const hullArgs = [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['collidables', 'ptr', 'Collidable'],
  ['convexShapes', 'ptr', 'ConvexPolyhedron'], ['vertices', 'ptr', 'vec4<f32>'], ['uniqueEdges', 'ptr', 'vec4<f32>'],
  ['faces', 'ptr', 'GpuFace'], ['indices', 'ptr', 'i32']];

// Contacts (MMP_cuContact4Data, 112 bytes) appended by atomics: matched by m_batchIdx (word 21, the pair's index)
const contacts = (countArg) => ({ moved: 112, countArg, key: 21 });

export const NARROWPHASE_KERNELS = {
  // ---- NarrowphaseCollision/kernels/MMP_PrimitiveContactsCUDA.cu
  primitiveContactsKernelImpl: {
    file: 'narrowphase/primitiveContactsKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs, ['globalContactsOut', 'ptr', 'Contact4'], ['nGlobalContactsOut', 'ptr', 'atomic<i32>'],
      ['numPairs', 'i32'], ['maxContactCapacity', 'i32'], ['gNumPairs', 'ptr', 'i32'], ['spec', 'Speculative'],
      ['childShapes', 'ptr', 'ChildShape']],
    compare: { 8: contacts(9) },
  },
  // ---- NarrowphaseCollision/kernels/MMP_MprCUDA.cu
  mprPenetrationKernelImpl: {
    file: 'narrowphase/mprPenetrationKernelImpl.wgsl', block: [64, 1, 1],
    args: [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['collidables', 'ptr', 'Collidable'],
      ['convexShapes', 'ptr', 'ConvexPolyhedron'], ['vertices', 'ptr', 'vec4<f32>'],
      ['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'],
      ['globalContactsOut', 'ptr', 'Contact4'], ['nGlobalContactsOut', 'ptr', 'atomic<i32>'], ['contactCapacity', 'i32'],
      ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    compare: { 0: { refs: { stride: 4, words: [2, 3], target: 7 } }, 7: contacts(8) },
  },
  findSeparatingAxisUnitSphereKernelImpl: {
    file: 'narrowphase/findSeparatingAxisUnitSphereKernelImpl.wgsl', block: [64, 1, 1],
    args: [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['collidables', 'ptr', 'Collidable'],
      ['convexShapes', 'ptr', 'ConvexPolyhedron'], ['vertices', 'ptr', 'vec4<f32>'],
      ['unitSphereDirections', 'ptr', 'vec4<f32>'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['dmins', 'ptr', 'f32'], ['numUnitSphereDirections', 'i32'],
      ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'], ['spec', 'Speculative']],
    embedded: specPointers(12),
    
  },
  // ---- NarrowphaseCollision/kernels/MMP_SatCUDA.cu
  findSeparatingAxisVertexFaceKernelImpl: {
    file: 'narrowphase/findSeparatingAxisVertexFaceKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs, ['aabbs', 'ptr', 'Aabb'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['dmins', 'ptr', 'f32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'],
      ['spec', 'Speculative']],
    embedded: specPointers(14),
    
  },
  findSeparatingAxisEdgeEdgeKernelImpl: {
    file: 'narrowphase/findSeparatingAxisEdgeEdgeKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs, ['aabbs', 'ptr', 'Aabb'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['dmins', 'ptr', 'f32'], ['unitSphereDirections', 'ptr', 'vec4<f32>'],
      ['numUnitSphereDirections', 'i32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'], ['spec', 'Speculative']],
    embedded: specPointers(16),
    
  },
  // (the instantiation the BVH and flat midphases launch, Legacy = false: findCompoundPairsKernelImpl<false>)
  findCompoundPairsKernelImpl: {
    file: 'narrowphase/findCompoundPairsKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs, ['aabbLocalSpace', 'ptr', 'Aabb'], ['gpuChildShapes', 'ptr', 'ChildShape'],
      ['gpuCompoundPairsOut', 'ptr', 'vec4<i32>'], ['numCompoundPairsOut', 'ptr', 'atomic<i32>'],
      // (MMP_cuBvhSubtreeInfo, MMP_cuQuantizedBvhNode, MMP_cuBvhInfo: read by the compound branches, not ported)
      ['subtrees', 'ptr', 'u32'], ['quantizedNodes', 'ptr', 'u32'], ['bvhInfos', 'ptr', 'u32'],
      ['numPairs', 'i32'], ['maxNumCompoundPairsCapacity', 'i32'], ['gNumPairs', 'ptr', 'i32'], ['midphase', 'i32'],
      ['spec', 'Speculative']],
    compare: { 10: { set: 16, countArg: 11 } },
  },
  // ---- NarrowphaseCollision/kernels/MMP_SatClipHullContactsCUDA.cu
  findClippingFacesKernelImpl: {
    file: 'narrowphase/findClippingFacesKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs, ['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'],
      ['clippingFacesOut', 'ptr', 'vec4<i32>'], ['worldVertsA1', 'ptr', 'vec4<f32>'],
      ['worldNormalsA1', 'ptr', 'vec4<f32>'], ['worldVertsB1', 'ptr', 'vec4<f32>'], ['capacityWorldVerts', 'i32'],
      ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    
  },
  clipFacesAndFindContactsKernelImpl: {
    file: 'narrowphase/clipFacesAndFindContactsKernelImpl.wgsl', block: [64, 1, 1],
    args: [['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'],
      ['clippingFacesOut', 'ptr', 'vec4<i32>'], ['worldVertsA1', 'ptr', 'vec4<f32>'],
      ['worldNormalsA1', 'ptr', 'vec4<f32>'], ['worldVertsB1', 'ptr', 'vec4<f32>'], ['worldVertsB2', 'ptr', 'vec4<f32>'],
      ['vertexFaceCapacity', 'i32'], ['numPairs', 'i32'], ['debugMode', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    
  },
  newContactReductionKernelImpl: {
    file: 'narrowphase/newContactReductionKernelImpl.wgsl', block: [64, 1, 1],
    args: [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['globalContactsOut', 'ptr', 'Contact4'], ['clippingFaces', 'ptr', 'vec4<i32>'],
      ['worldVertsB2', 'ptr', 'vec4<f32>'], ['nGlobalContactsOut', 'ptr', 'atomic<i32>'], ['vertexFaceCapacity', 'i32'],
      ['contactCapacity', 'i32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    compare: { 0: { refs: { stride: 4, words: [2, 3], target: 4 } }, 4: contacts(7) },
  },
};

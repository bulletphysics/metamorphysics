// The PGS manifold solver's kernels (MMP_PgsManifoldKernelsCUDA.cu). See kernels.js.
// The WGSL structs (BodyState, BodyMass, ContactConstraint, WarmContact, WarmImpulse) are in wgsl/pgs/pgs_common.wgsl.
import { STRUCTS } from './gpu.js';

const softness = (name) => [[`${name}_biasRate`, 'f32'], [`${name}_massScale`, 'f32'],
  [`${name}_impulseScale`, 'f32'], [`${name}_pad`, 'f32']];

Object.assign(STRUCTS, {
  // MMP_cuda::pgsmanifold::Params (192 bytes, align 16), passed by value; its Softness members as four floats each
  PgsParams: { size: 192, align: 16, fields: [
    ['h', 'f32'], ['invH', 'f32'], ['dt', 'f32'], ['invDt', 'f32'],
    ...softness('contactSoftness'), ...softness('staticSoftness'),
    ['contactSpeed', 'f32'], ['maxLinearSpeed', 'f32'], ['maxAngularSpeed', 'f32'], ['linearDamping', 'f32'],
    ['angularDamping', 'f32'], ['restitutionThreshold', 'f32'], ['warmStartScale', 'f32'],
    ['warmStartTolerance2', 'f32'], ['speculativeDistance', 'f32'], ['enableGyroscopic', 'i32'],
    ['deferNormalImpulseAccumulation', 'i32'], ['pushPassFriction', 'i32'], ['twistFriction', 'f32'],
    ['robotContactErp', 'f32'], ['staticContactErp', 'f32'], ['restOffset', 'f32'], ['recycleDistance', 'f32'],
    ['recycleAngularDistance', 'f32'], ['recycleDistanceMulti', 'f32'], ['recycleAngularDistanceMulti', 'f32'],
    ['persistentContacts', 'i32'], ['splitPush', 'i32'], ['frictionAnchors', 'i32'], ['anchorMaxSlip', 'f32'],
    ['anchorMaxTwist', 'f32'],
    ['pushVelocities', 'ptr64'],    // byte 152: MMP_cuFloat4*, with splitPush (2 per body), else null
    ['collidableFlags', 'ptr64'],   // byte 160: const int*, MMP_COLLIDABLE_* per collidable, or null
    ['gravity', 'float4'],          // byte 176
  ] },
});

// The two pointers in Params (argument argIndex), bound by every kernel that takes it
const paramsPointers = (argIndex) => [[argIndex, 152, 'pushVelocities', 'vec4<f32>'],
  [argIndex, 160, 'collidableFlags', 'i32']];

// solvePass(): 8 colour launches of grid.x * grid.y * grid.z / 8 workgroups of 32 (a warp per cell)
const solvePassArgs = [['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'],
  ['constraints', 'ptr', 'ContactConstraint'], ['gN', 'ptr', 'u32'], ['gOffsets', 'ptr', 'u32'],
  ['batchSizes', 'ptr', 'i32'], ['colour', 'i32'], ['grid', 'int4'], ['p', 'PgsParams']];

// (compare, for the replay test: 'float' for buffers of floats only, and { floats, ints } for records of floats with
// int words - a ContactConstraint's bodyA, bodyB, pointCount, batch - so that a zero compares as a float. Values that
// cancel to zero come out as 0 on one engine and ~1e-12 on the other, as the CPU build (GCC -O3 -march=x86-64-v3)
// and the GPU's compiler fuse different multiply-adds; and the CPU's fminf/fmaxf (glibc) return +0 where the GPU's
// min/max return -0 (a twist impulse clamped to [-0, +0]).)
const solvePassCompare = { 1: 'float', 2: { floats: 384, ints: [92, 93, 94, 95] } };

export const PGS_KERNELS = {
  stampSlotsKernel: {
    file: 'pgs/stampSlotsKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['contacts', 'ptr', 'Contact4'], ['gCount', 'ptr', 'i32']],
  },
  prepareBodiesKernel: {
    file: 'pgs/prepareBodiesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['inertias', 'ptr', 'Inertia'], ['states', 'ptr', 'BodyState'],
      ['masses', 'ptr', 'BodyMass'], ['localAabbs', 'ptr', 'vec4<f32>'], ['list', 'ptr', 'i32'], ['gCount', 'ptr', 'i32']],
    compare: { 2: 'float', 3: 'float', 4: 'float' },
  },
  prepareContactsKernel: {
    file: 'pgs/prepareContactsKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['contacts', 'ptr', 'Contact4'], ['bodies', 'ptr', 'Body'], ['states', 'ptr', 'BodyState'],
      ['masses', 'ptr', 'BodyMass'], ['constraints', 'ptr', 'ContactConstraint'], ['prevWarm', 'ptr', 'WarmContact'],
      ['prevKeys', 'ptr', 'vec2<u32>'], ['prevOrder', 'ptr', 'i32'], ['prevImpulses', 'ptr', 'WarmImpulse'],
      ['numPrev', 'i32'], ['nextWarm', 'ptr', 'WarmContact'], ['nextKeys', 'ptr', 'vec2<u32>'], ['sortedSlots', 'i32'],
      ['p', 'PgsParams'], ['gCount', 'ptr', 'i32'], ['gNumPrev', 'ptr', 'i32']],
    embedded: paramsPointers(14),
  },
  integrateVelocitiesKernel: {
    file: 'pgs/integrateVelocitiesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'],
      ['p', 'PgsParams'], ['list', 'ptr', 'i32'], ['gCount', 'ptr', 'i32']],
    embedded: paramsPointers(4),
    compare: { 3: 'float' },
  },
  integratePositionsKernel: {
    file: 'pgs/integratePositionsKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'], ['p', 'PgsParams'],
      ['list', 'ptr', 'i32'], ['gCount', 'ptr', 'i32']],
    embedded: paramsPointers(3),
    compare: { 2: 'float' },
  },
  'solvePassKernel<PASS_WARM_START>': {
    file: 'pgs/solvePassKernel_PASS_WARM_START.wgsl', block: [32, 1, 1], args: solvePassArgs, embedded: paramsPointers(8),
    compare: solvePassCompare,
  },
  'solvePassKernel<PASS_PUSH>': {
    file: 'pgs/solvePassKernel_PASS_PUSH.wgsl', block: [32, 1, 1], args: solvePassArgs, embedded: paramsPointers(8),
    compare: solvePassCompare,
  },
  'solvePassKernel<PASS_RELAX>': {
    file: 'pgs/solvePassKernel_PASS_RELAX.wgsl', block: [32, 1, 1], args: solvePassArgs, embedded: paramsPointers(8),
    compare: solvePassCompare,
  },
  storeImpulsesKernel: {
    file: 'pgs/storeImpulsesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['constraints', 'ptr', 'ContactConstraint'], ['contacts', 'ptr', 'Contact4'],
      ['impulses', 'ptr', 'WarmImpulse'], ['sortData', 'ptr', 'vec2<i32>'], ['sortedSlots', 'i32'],
      ['gCount', 'ptr', 'i32'], ['anchorBodies', 'ptr', 'Body'], ['anchorStates', 'ptr', 'BodyState'],
      ['anchorWarm', 'ptr', 'WarmContact'], ['maxSlip', 'f32'], ['maxTwist', 'f32']],
  },
  finalizeBodiesKernel: {
    file: 'pgs/finalizeBodiesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['states', 'ptr', 'BodyState'], ['list', 'ptr', 'i32'],
      ['gCount', 'ptr', 'i32']],
  },
};

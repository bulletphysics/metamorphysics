// MMP_SatCUDA.cu: findCompoundPairsKernelImpl<false> (the instantiation the BVH and flat compound midphases launch)
// - the (child, child) pairs of pairs with a compound, appended to gpuCompoundPairsOut. A pair of convex hulls (the
// box stack's) has none, and this is what such a pair goes through. NOT PORTED, where it is below: the compounds'
// branches - the flat midphase (midphase MMP_COMPOUND_MIDPHASE_FLAT: MMP_cuMidphaseTreeVsTree, MMP_cuMidphaseQuery)
// and the legacy one's children against a hull (and Legacy = true's walk of two compounds' BVHs, the other
// instantiation, not this kernel); a pair with a compound gets no compound pairs from this kernel.
// (MMP_CU_SPECULATIVE_FROM_DEVICE and MMP_CU_SPECULATIVE_FOR_PAIR are left out with them: only those branches read
// spec, so spec.convexGpu and spec.convexBodies are not bound - the kernel has 16 storage buffers without them.)
#include "narrowphase/np_common.wgsl"

const COMPOUND_MIDPHASE_LEGACY: i32 = 0;
const COMPOUND_MIDPHASE_FLAT: i32 = 1;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(17u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);

  if (i < numPairs) {
    let bodyIndexA = pairs[i].x;
    let bodyIndexB = pairs[i].y;

    let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
    let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

    // once the broadphase avoids static-static pairs, we can remove this test
    if (rigidBodies[bodyIndexA].invMass == 0.0 && rigidBodies[bodyIndexB].invMass == 0.0) {
      return;
    }

    let compoundA = collidables[collidableIndexA].shapeType == SHAPE_COMPOUND_OF_CONVEX_HULLS;
    let compoundB = collidables[collidableIndexB].shapeType == SHAPE_COMPOUND_OF_CONVEX_HULLS;
    if (P.midphase != COMPOUND_MIDPHASE_LEGACY && (compoundA || compoundB)) {
      if (P.midphase != COMPOUND_MIDPHASE_FLAT) {
        return;
      }
      // NOT PORTED: the flat midphase's pairs of a compound's children (MMP_cuMidphaseTreeVsTree of two compounds,
      // MMP_cuMidphaseQuery of one against the other shape's box)
      return;
    }

    if (compoundA || compoundB) {
      // NOT PORTED: the legacy midphase's children of a compound against the other compound's or against the other
      // shape (every child whose box overlaps, or every child against a hull)
      return;
    }
  }
}

// MMP_MprCUDA.cu: mprPenetrationKernelImpl - MPR (shared/MMP_MprPenetration.h) for each pair of convex hulls, a
// contact of one point for each that penetrates, appended to globalContactsOut, its index in the pair's z.
// (With MMP_SetUseMprContactPointCUDA(false), the default, newContactReductionKernelImpl replaces its point with face
// clipping's, in the same contact; the kernel is the same either way.)
#include "narrowphase/np_common.wgsl"
#include "narrowphase/fma_math.wgsl"
#include "narrowphase/mpr_penetration.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(11u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  let pairIndex = i;
  if (i < numPairs) {
    let bodyIndexA = pairs[i].x;
    let bodyIndexB = pairs[i].y;

    let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
    let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

    // once the broadphase avoids static-static pairs, we can remove this test
    if (rigidBodies[bodyIndexA].invMass == 0.0 && rigidBodies[bodyIndexB].invMass == 0.0) {
      return;
    }

    if (collidables[collidableIndexA].shapeType != SHAPE_CONVEX_HULL ||
        collidables[collidableIndexB].shapeType != SHAPE_CONVEX_HULL) {
      return;
    }

    var mpr: MprResult;
    let res = mprPenetration(pairIndex, bodyIndexA, bodyIndexB, &mpr);

    if (res == 0) {
      // add a contact
      let dstIdx = atomicAdd(&nGlobalContactsOut[0], 1);
      if (dstIdx < P.contactCapacity) {
        pairs[pairIndex].z = dstIdx;
        globalContactsOut[dstIdx].worldNormalOnB = -mpr.dir;
        globalContactsOut[dstIdx].restitutionFriction = CONTACT_RESTITUTION_FRICTION;
        globalContactsOut[dstIdx].batchIdx = pairIndex;
        let bodyA = pairs[pairIndex].x;
        let bodyB = pairs[pairIndex].y;
        globalContactsOut[dstIdx].bodyAPtrAndSignBit = select(bodyA, -bodyA, rigidBodies[bodyA].invMass == 0.0);
        globalContactsOut[dstIdx].bodyBPtrAndSignBit = select(bodyB, -bodyB, rigidBodies[bodyB].invMass == 0.0);
        globalContactsOut[dstIdx].childIndexA = -1;
        globalContactsOut[dstIdx].childIndexB = -1;
        var posOut = mpr.pos;
        posOut.w = -mpr.depth;
        globalContactsOut[dstIdx].worldPosB[0] = posOut;
        globalContactsOut[dstIdx].worldNormalOnB.w = 1.0;   // GET_NPOINTS(*c) = 1
      }
    }
  }
}

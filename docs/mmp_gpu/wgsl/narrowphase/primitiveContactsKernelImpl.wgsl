// MMP_PrimitiveContactsCUDA.cu: primitiveContactsKernelImpl - the closed form contacts of pairs with a sphere, a
// capsule or a plane. A pair of convex hulls (the box stack's: every shape a hull) gets none here (MPR and SAT's
// kernels take it), and this is what such a pair goes through. NOT PORTED, each where it is below: the branches of
// the other shapes - a compound of one capsule child (singleChildCapsulePair's computeContactCapsule), capsules
// (computeContactCapsule), plane-hull (computeContactPlaneConvex, which also sets the pair's z), plane-sphere
// (computeContactPlaneSphere), sphere-hull (computeContactSphereConvex) and sphere-sphere; a pair of those shapes gets
// no contact from this kernel.
// (MMP_CU_SPECULATIVE_FROM_DEVICE and MMP_CU_SPECULATIVE_FOR_PAIR are left out with them: only those branches read
// spec, so spec.convexGpu and spec.convexBodies are not bound.)
#include "narrowphase/np_common.wgsl"

// a compound of one child: that child's index (in the compounds' children), else -1 (singleChild)
fn singleChild(collidable: i32) -> i32 {
  let c = collidables[collidable];
  return select(-1, c.shapeIndex, c.shapeType == SHAPE_COMPOUND_OF_CONVEX_HULLS && c.numChildShapes == 1);
}

// capsuleContactPartner / capsulePartner
fn capsulePartner(t: i32) -> bool {
  return t == SHAPE_CAPSULE || t == SHAPE_SPHERE || t == SHAPE_PLANE || t == SHAPE_CONVEX_HULL;
}

// singleChildCapsulePair (shared/MMP_NarrowphasePrelude.h)
fn singleChildCapsulePair(collidableA: i32, collidableB: i32) -> bool {
  if (!notNull(14u)) {
    return false;
  }
  let a = singleChild(collidableA);
  let b = singleChild(collidableB);
  if (a < 0 && b < 0) {
    return false;
  }
  let typeA = collidables[select(collidableA, childShapes[max(a, 0)].shapeIndex, a >= 0)].shapeType;
  let typeB = collidables[select(collidableB, childShapes[max(b, 0)].shapeIndex, b >= 0)].shapeType;
  return (typeA == SHAPE_CAPSULE || typeB == SHAPE_CAPSULE) && capsulePartner(typeA) && capsulePartner(typeB);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(12u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);

  if (i < numPairs) {
    let bodyIndexA = pairs[i].x;
    let bodyIndexB = pairs[i].y;
    // filterPairsKernel uses equal indices for a rejected pair. A spherical sentinel otherwise produces a spurious
    // sphere/sphere contact.
    if (bodyIndexA == bodyIndexB) {
      return;
    }

    let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
    let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

    if (singleChildCapsulePair(collidableIndexA, collidableIndexB)) {
      // NOT PORTED: a compound of one child as that child at its pose, computeContactCapsule
      return;
    }

    let typeA = collidables[collidableIndexA].shapeType;
    let typeB = collidables[collidableIndexB].shapeType;
    if ((typeA == SHAPE_CAPSULE || typeB == SHAPE_CAPSULE) && capsulePartner(typeA) && capsulePartner(typeB)) {
      // NOT PORTED: computeContactCapsule
      return;
    }

    if ((typeA == SHAPE_PLANE && typeB == SHAPE_CONVEX_HULL) || (typeA == SHAPE_CONVEX_HULL && typeB == SHAPE_PLANE)) {
      // NOT PORTED: computeContactPlaneConvex (and pairs[i].z = its contact's index)
      return;
    }

    if ((typeA == SHAPE_PLANE && typeB == SHAPE_SPHERE) || (typeA == SHAPE_SPHERE && typeB == SHAPE_PLANE)) {
      // NOT PORTED: computeContactPlaneSphere
      return;
    }

    if ((typeA == SHAPE_SPHERE && typeB == SHAPE_CONVEX_HULL) || (typeA == SHAPE_CONVEX_HULL && typeB == SHAPE_SPHERE)) {
      // NOT PORTED: computeContactSphereConvex
      return;
    }

    if (typeA == SHAPE_SPHERE && typeB == SHAPE_SPHERE) {
      // NOT PORTED: sphere-sphere
      return;
    }
  }
}

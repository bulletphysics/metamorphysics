// MMP_SatCUDA.cu: findSeparatingAxisVertexFaceKernelImpl - a pair of convex hulls' best separating axis among the
// face normals of both, and whether they are apart along one (hasSeparatingAxis 0), else the axis of least
// penetration (separatingNormals, dmins, hasSeparatingAxis 1). Pairs of other shapes, and of two static bodies, get
// hasSeparatingAxis 0.
#include "narrowphase/np_common.wgsl"
#include "narrowphase/speculative.wgsl"
#include "narrowphase/project.wgsl"
#include "narrowphase/sat.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  speculativeFromDevice();
  var numPairs = P.numPairs;
  if (notNull(13u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  if (i < numPairs) {
    let bodyIndexA = pairs[i].x;
    let bodyIndexB = pairs[i].y;
    speculativeForPair(bodyIndexA, bodyIndexB);

    let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
    let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

    let shapeIndexA = collidables[collidableIndexA].shapeIndex;
    let shapeIndexB = collidables[collidableIndexB].shapeIndex;

    hasSeparatingAxis[i] = 0;

    // once the broadphase avoids static-static pairs, we can remove this test
    if (rigidBodies[bodyIndexA].invMass == 0.0 && rigidBodies[bodyIndexB].invMass == 0.0) {
      return;
    }

    if (collidables[collidableIndexA].shapeType != SHAPE_CONVEX_HULL ||
        collidables[collidableIndexB].shapeType != SHAPE_CONVEX_HULL) {
      return;
    }

    var dmin = FLT_MAX;
    dmins[i] = dmin;

    var posA = rigidBodies[bodyIndexA].pos;
    posA.w = 0.0;
    var posB = rigidBodies[bodyIndexB].pos;
    posB.w = 0.0;
    let hullA = convexShapes[shapeIndexA];
    let hullB = convexShapes[shapeIndexB];
    let ornA = rigidBodies[bodyIndexA].quat;
    let c0 = transformPointc(hullA.localCenter, posA, ornA);
    let ornB = rigidBodies[bodyIndexB].quat;
    let c1 = transformPointc(hullB.localCenter, posB, ornB);
    let deltaC2 = c0 - c1;
    // (CUDA leaves it uninitialized; a WGSL var is 0)
    var sepNormal: vec4<f32>;

    let sepA = findSeparatingAxis(hullA, hullB, posA, ornA, posB, ornB, deltaC2, &sepNormal, &dmin, specConvex);
    hasSeparatingAxis[i] = 4;
    if (!sepA) {
      hasSeparatingAxis[i] = 0;
    } else {
      let sepB = findSeparatingAxis(hullB, hullA, posB, ornB, posA, ornA, deltaC2, &sepNormal, &dmin, specConvex);
      if (sepB) {
        dmins[i] = dmin;
        hasSeparatingAxis[i] = 1;
        separatingNormals[i] = sepNormal;
      }
    }
  }
}

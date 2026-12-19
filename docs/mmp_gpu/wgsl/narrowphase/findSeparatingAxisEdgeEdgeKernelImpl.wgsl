// MMP_SatCUDA.cu: findSeparatingAxisEdgeEdgeKernelImpl - for a pair findSeparatingAxisVertexFaceKernelImpl left
// with an axis, the cross products of the hulls' unique edges as well, while there are at most
// MMP_CU_MAX_EDGE_EDGE_AXES of them (with more, findSeparatingAxisUnitSphereKernelImpl's directions instead).
#include "narrowphase/np_common.wgsl"
#include "narrowphase/speculative.wgsl"
#include "narrowphase/project.wgsl"
#include "narrowphase/sat.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  speculativeFromDevice();
  var numPairs = P.numPairs;
  if (notNull(15u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  if (i < numPairs) {
    if (hasSeparatingAxis[i] != 0) {
      let bodyIndexA = pairs[i].x;
      let bodyIndexB = pairs[i].y;
      speculativeForPair(bodyIndexA, bodyIndexB);

      let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
      let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

      let shapeIndexA = collidables[collidableIndexA].shapeIndex;
      let shapeIndexB = collidables[collidableIndexB].shapeIndex;

      var dmin = dmins[i];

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
      var sepNormal = separatingNormals[i];

      var sepEE = false;
      let numEdgeEdgeDirections = hullA.numUniqueEdges * hullB.numUniqueEdges;
      if (numEdgeEdgeDirections <= MAX_EDGE_EDGE_AXES) {
        sepEE = findSeparatingAxisEdgeEdge(hullA, hullB, posA, ornA, posB, ornB, deltaC2, &sepNormal, &dmin,
                                           specConvex);
        if (!sepEE) {
          hasSeparatingAxis[i] = 0;
        } else {
          hasSeparatingAxis[i] = 1;
          separatingNormals[i] = sepNormal;
        }
      }
    }
  }
}

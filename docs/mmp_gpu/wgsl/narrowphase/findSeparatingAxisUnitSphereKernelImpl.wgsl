// MMP_MprCUDA.cu: findSeparatingAxisUnitSphereKernelImpl - for a pair with an axis whose hulls have more than
// MMP_CU_MAX_EDGE_EDGE_AXES edge-edge axes, the fixed unit sphere directions (MMP_UnitSphere162.h) in their place.
#include "narrowphase/np_common.wgsl"
#include "narrowphase/speculative.wgsl"
#include "narrowphase/project.wgsl"

fn findSeparatingAxisUnitSphere(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA1: vec4<f32>, ornA: vec4<f32>,
                                posB1: vec4<f32>, ornB: vec4<f32>, deltaC2: vec4<f32>, sep: ptr<function, vec4<f32>>,
                                dmin: ptr<function, f32>, margin: f32) -> bool {
  var posA = posA1;
  posA.w = 0.0;
  var posB = posB1;
  posB.w = 0.0;
  // Test unit sphere directions
  for (var i = 0; i < P.numUnitSphereDirections; i++) {
    var crossje = unitSphereDirections[i];
    if (dot3c(deltaC2, crossje) > 0.0) {
      crossje = crossje * -1.0;
    }
    let p0 = project(hullA, posA, ornA, crossje);
    let p1 = project(hullB, posB, ornB, crossje);
    if (projectionsApart(p0.mn, p0.mx, p1.mn, p1.mx, margin)) {
      return false;
    }
    let d0 = p0.mx - p1.mn;
    let d1 = p1.mx - p0.mn;
    let dist = select(d1, d0, d0 < d1);
    if (dist < *dmin) {
      *dmin = dist;
      *sep = crossje;
    }
  }
  if (dot3c(-deltaC2, *sep) > 0.0) {
    *sep = -(*sep);
  }
  return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  speculativeFromDevice();
  var numPairs = P.numPairs;
  if (notNull(11u)) {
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

      let numEdgeEdgeDirections = hullA.numUniqueEdges * hullB.numUniqueEdges;
      if (numEdgeEdgeDirections > MAX_EDGE_EDGE_AXES) {
        let sepEE = findSeparatingAxisUnitSphere(hullA, hullB, posA, ornA, posB, ornB, deltaC2, &sepNormal, &dmin,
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

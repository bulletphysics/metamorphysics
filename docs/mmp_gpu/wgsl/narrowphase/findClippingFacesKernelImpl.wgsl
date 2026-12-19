// MMP_SatClipHullContactsCUDA.cu: findClippingFacesKernelImpl - for a pair with a separating axis, the faces face
// clipping takes: B's incident face (the most aligned with the axis), its vertices in world space (worldVertsB1),
// and A's reference face (the most opposed), its world normal (worldNormalsA1) and vertices (worldVertsA1); the
// pair's clippingFacesOut is (face A, face B, vertices of A's, vertices of B's).
#include "narrowphase/np_common.wgsl"
#include "narrowphase/fma_math.wgsl"

// findClippingFaces (minDist, maxDist: unused)
fn findClippingFaces(separatingNormal: vec4<f32>, hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA: vec4<f32>,
                     ornA: vec4<f32>, posB: vec4<f32>, ornB: vec4<f32>, capacityWorldVerts: i32, pairIndex: i32) -> i32 {
  let numContactsOut = 0;
  var numWorldVertsB1 = 0;

  var closestFaceB = -1;
  var dmax = -FLT_MAX;
  for (var face = 0; face < hullB.numFaces; face++) {
    let plane = faces[hullB.faceOffset + face].plane;
    let Normal = vec4<f32>(plane.x, plane.y, plane.z, 0.0);
    let WorldNormal = quatRotatec(ornB, Normal);
    let d = dot3c(WorldNormal, separatingNormal);
    if (d > dmax) {
      dmax = d;
      closestFaceB = face;
    }
  }

  {
    let polyB = faces[hullB.faceOffset + closestFaceB];
    let numVertices = min(polyB.numIndices, capacityWorldVerts);
    for (var e0 = 0; e0 < numVertices; e0++) {
      let b = vertices[hullB.vertexOffset + indices[polyB.indexOffset + e0]];
      worldVertsB1[pairIndex * capacityWorldVerts + numWorldVertsB1] = transformPointc(b, posB, ornB);
      numWorldVertsB1++;
    }
  }

  var closestFaceA = -1;
  {
    var dmin = FLT_MAX;
    for (var face = 0; face < hullA.numFaces; face++) {
      let plane = faces[hullA.faceOffset + face].plane;
      let Normal = vec4<f32>(plane.x, plane.y, plane.z, 0.0);
      let faceANormalWS = quatRotatec(ornA, Normal);
      let d = dot3c(faceANormalWS, separatingNormal);
      if (d < dmin) {
        dmin = d;
        closestFaceA = face;
        worldNormalsA1[pairIndex] = faceANormalWS;
      }
    }
  }

  let polyA = faces[hullA.faceOffset + closestFaceA];
  let numVerticesA = min(polyA.numIndices, capacityWorldVerts);
  for (var e0 = 0; e0 < numVerticesA; e0++) {
    let a = vertices[hullA.vertexOffset + indices[polyA.indexOffset + e0]];
    worldVertsA1[pairIndex * capacityWorldVerts + e0] = transformPointc(a, posA, ornA);
  }

  clippingFacesOut[pairIndex] = vec4<i32>(closestFaceA, closestFaceB, numVerticesA, numWorldVertsB1);

  return numContactsOut;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(16u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  if (i < numPairs) {
    if (hasSeparatingAxis[i] != 0) {
      let bodyIndexA = pairs[i].x;
      let bodyIndexB = pairs[i].y;

      let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
      let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

      let shapeIndexA = collidables[collidableIndexA].shapeIndex;
      let shapeIndexB = collidables[collidableIndexB].shapeIndex;

      _ = findClippingFaces(separatingNormals[i], convexShapes[shapeIndexA], convexShapes[shapeIndexB],
                            rigidBodies[bodyIndexA].pos, rigidBodies[bodyIndexA].quat, rigidBodies[bodyIndexB].pos,
                            rigidBodies[bodyIndexB].quat, P.capacityWorldVerts, i);
    }
  }
}

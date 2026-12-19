// MMP_SatClipHullContactsCUDA.cu: clipFacesAndFindContactsKernelImpl - for a pair with a separating axis, B's
// incident face (findClippingFacesKernelImpl's worldVertsB1) clipped by the side planes of A's reference face, and the
// points that end up below it, or less than maxDist above, as contact points (x, y, z, depth): in worldVertsB2 and
// copied to worldVertsB1, their number in clippingFacesOut's w.
// CUDA swaps the pointers pVtxIn and pVtxOut into the two scratch buffers after each plane; WGSL has no pointers
// into storage, so a flag says which buffer is the input (inB1) and the helpers read or write the one it names.
#include "narrowphase/np_common.wgsl"
#include "narrowphase/fma_math.wgsl"

// MMP_CLIP_HULL_REFERENCE (MMP_MeshEdgeFlagBits.h): findClippingFaces flags an edge contact whose reference face is B's
const CLIP_HULL_REFERENCE: i32 = 0x40000000;

// the pair's clipping scratch, element k: worldVertsB1's or worldVertsB2's
fn scratchRead(inB1: bool, k: i32) -> vec4<f32> {
  if (inB1) {
    return worldVertsB1[k];
  }
  return worldVertsB2[k];
}
fn scratchWrite(toB1: bool, k: i32, v: vec4<f32>) {
  if (toB1) {
    worldVertsB1[k] = v;
  } else {
    worldVertsB2[k] = v;
  }
}

// clipFace: the face (numVertsIn vertices at base of one scratch buffer) clipped to the back of the plane, into the
// other buffer at base; returns the number of vertices out, at most capacity
fn clipFace(inB1: bool, base: i32, numVertsIn: i32, planeNormalWS: vec4<f32>, planeEqWS: f32, capacity: i32) -> i32 {
  let outB1 = !inB1;
  var numVertsOut = 0;
  // double-check next test
  if (numVertsIn < 2) {
    return 0;
  }

  var firstVertex = scratchRead(inB1, base + numVertsIn - 1);
  var endVertex = scratchRead(inB1, base + 0);

  var ds = dot3c(planeNormalWS, firstVertex) + planeEqWS;

  for (var ve = 0; ve < numVertsIn; ve++) {
    endVertex = scratchRead(inB1, base + ve);

    let de = dot3c(planeNormalWS, endVertex) + planeEqWS;

    if (ds < 0.0) {
      if (de < 0.0) {
        // Start < 0, end < 0, so output endVertex
        if (numVertsOut < capacity) {
          scratchWrite(outB1, base + numVertsOut, endVertex);
          numVertsOut++;
        }
      } else {
        // Start < 0, end >= 0, so output intersection
        if (numVertsOut < capacity) {
          scratchWrite(outB1, base + numVertsOut, lerp3c(firstVertex, endVertex, divcr(ds, ds - de)));
          numVertsOut++;
        }
      }
    } else {
      if (de < 0.0) {
        // Start >= 0, end < 0 so output intersection and end
        if (numVertsOut < capacity) {
          scratchWrite(outB1, base + numVertsOut, lerp3c(firstVertex, endVertex, divcr(ds, ds - de)));
          numVertsOut++;
        }
        if (numVertsOut < capacity) {
          scratchWrite(outB1, base + numVertsOut, endVertex);
          numVertsOut++;
        }
      }
    }
    firstVertex = endVertex;
    ds = de;
  }
  return numVertsOut;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(10u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  let pairIndex = i;

  let minDist = -1e30;
  let maxDist = 0.02;

  if (i < numPairs) {
    if (hasSeparatingAxis[i] != 0) {
      var numLocalContactsOut = 0;

      let capacityWorldVertsB2 = P.vertexFaceCapacity;
      let base = pairIndex * capacityWorldVertsB2;

      // pVtxIn = &worldVertsB1[base], pVtxOut = &worldVertsB2[base]
      var inB1 = true;

      {
        let closestFaceA = clippingFacesOut[pairIndex].x;
        let closestFaceB = clippingFacesOut[pairIndex].y;
        let numVertsInA = clippingFacesOut[pairIndex].z;
        var numVertsInB = clippingFacesOut[pairIndex].w;

        var numVertsOut = 0;
        // findClippingFaces (MMP_SatCUDA.cu) flags an edge contact whose reference face is B's.
        let hullReference = (closestFaceA & CLIP_HULL_REFERENCE) != 0;

        if (closestFaceA >= 0) {
          // clip polygon to back of planes of all faces of hull A that are adjacent to witness face
          for (var e0 = 0; e0 < numVertsInA; e0++) {
            let aw = worldVertsA1[base + e0];
            let bw = worldVertsA1[base + ((e0 + 1) % numVertsInA)];
            let WorldEdge0 = aw - bw;
            let worldPlaneAnormal1 = worldNormalsA1[pairIndex];
            let planeNormalWS1 = -cross3c(WorldEdge0, worldPlaneAnormal1);
            let worldA1 = aw;
            let planeEqWS1 = -dot3c(worldA1, planeNormalWS1);
            let planeNormalWS = planeNormalWS1;
            let planeEqWS = planeEqWS1;
            numVertsOut = clipFace(inB1, base, numVertsInB, planeNormalWS, planeEqWS, capacityWorldVertsB2);
            // (swap pVtxIn and pVtxOut)
            inB1 = !inB1;
            numVertsInB = numVertsOut;
            numVertsOut = 0;
          }

          let planeNormalWS = worldNormalsA1[pairIndex];
          let planeEqWS = -dot3c(planeNormalWS, worldVertsA1[base]);

          for (var j = 0; j < numVertsInB; j++) {
            var depth = dot3c(planeNormalWS, scratchRead(inB1, base + j)) + planeEqWS;
            if (depth <= minDist) {
              depth = minDist;
            }

            if (depth <= maxDist) {
              var pointInWorld = scratchRead(inB1, base + j);
              // Clipped against B's face, the points lie on the triangle; the contact's points belong on B, depth
              // along the reference normal.
              if (hullReference) {
                pointInWorld = vec4<f32>(fma(-planeNormalWS.x, depth, pointInWorld.x), fma(-planeNormalWS.y, depth, pointInWorld.y),
                                         fma(-planeNormalWS.z, depth, pointInWorld.z), fma(-planeNormalWS.w, depth, pointInWorld.w));
              }
              scratchWrite(!inB1, base + numLocalContactsOut, vec4<f32>(pointInWorld.x, pointInWorld.y, pointInWorld.z, depth));
              numLocalContactsOut++;
            }
          }
        }
        clippingFacesOut[pairIndex].w = numLocalContactsOut;
      }

      for (var j = 0; j < numLocalContactsOut; j++) {
        scratchWrite(inB1, base + j, scratchRead(!inB1, base + j));
      }
    }
  }
}

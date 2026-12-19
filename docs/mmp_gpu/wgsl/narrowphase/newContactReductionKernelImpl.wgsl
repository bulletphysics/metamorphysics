// MMP_SatClipHullContactsCUDA.cu: newContactReductionKernelImpl - a pair's clipped contact points
// (clipFacesAndFindContactsKernelImpl's, in worldVertsB2) reduced to at most 4 (extractManifoldSequentialGlobal), as
// a contact: in MPR's contact of the pair (its index in the pair's z) when it has one, else appended; its index in the
// pair's w.
#include "narrowphase/np_common.wgsl"
#include "narrowphase/fma_math.wgsl"

// g_MMP_UseMprContactPoint (MMP_SetUseMprContactPointCUDA, a __device__ global, false by default): whether MPR's
// point stays the contact's point 0. A constant here: false, as the engine has it.
const USE_MPR_CONTACT_POINT: bool = false;

// extractManifoldSequentialGlobal: the points at base of worldVertsB2; contactIdx in and out
fn extractManifoldSequentialGlobal(base: i32, nPoints: i32, nearNormal: vec4<f32>,
                                   contactIdx: ptr<function, vec4<i32>>) -> i32 {
  if (nPoints == 0) {
    return 0;
  }

  if (nPoints <= 4) {
    return nPoints;
  }

  //	(all of them: the clipped face is in scratch of twice the largest face's vertices, vertexFaceCapacity - the
  //	first 64 only were taken, all there were while faces had at most 32)

  var center = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  {
    for (var i = 0; i < nPoints; i++) {
      center += worldVertsB2[base + i];
    }
    center = div4cr(center, f32(nPoints));
  }

  // sample 4 directions

  let aVector = worldVertsB2[base + 0] - center;
  var u = cross3c(nearNormal, aVector);
  var v = cross3c(nearNormal, u);
  u = normalize3c(u);
  v = normalize3c(v);

  // keep point with deepest penetration
  var minW = FLT_MAX;

  var minIndex = -1;

  var maxDots: vec4<f32>;
  maxDots.x = FLT_MIN;
  maxDots.y = FLT_MIN;
  maxDots.z = FLT_MIN;
  maxDots.w = FLT_MIN;

  // idx, distance
  for (var ie = 0; ie < nPoints; ie++) {
    let p = worldVertsB2[base + ie];
    if (p.w < minW) {
      minW = p.w;
      minIndex = ie;
    }
    let r = p - center;
    var f = dot3c(u, r);
    if (f < maxDots.x) {
      maxDots.x = f;
      (*contactIdx).x = ie;
    }

    f = dot3c(-u, r);
    if (f < maxDots.y) {
      maxDots.y = f;
      (*contactIdx).y = ie;
    }

    f = dot3c(v, r);
    if (f < maxDots.z) {
      maxDots.z = f;
      (*contactIdx).z = ie;
    }

    f = dot3c(-v, r);
    if (f < maxDots.w) {
      maxDots.w = f;
      (*contactIdx).w = ie;
    }
  }

  if ((*contactIdx).x != minIndex && (*contactIdx).y != minIndex && (*contactIdx).z != minIndex &&
      (*contactIdx).w != minIndex) {
    // replace the first contact with minimum (todo: replace contact with least penetration)
    (*contactIdx).x = minIndex;
  }

  return 4;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(11u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  let pairIndex = i;

  var contactIdx = vec4<i32>(0, 1, 2, 3);

  if (i < numPairs) {
    if (hasSeparatingAxis[i] != 0) {
      let nPoints = clippingFaces[pairIndex].w;

      if (nPoints > 0) {
        let base = pairIndex * P.vertexFaceCapacity;
        let normal = -separatingNormals[i];

        let nReducedContacts = extractManifoldSequentialGlobal(base, nPoints, normal, &contactIdx);

        var mprContactIndex = pairs[pairIndex].z;
        // A concave pair (findConcaveSeparatingAxisKernel) has -2 - its triangle in z, and the compound child of B (0
        // for a plain hull) in w.
        let triangle = select(-1, -2 - mprContactIndex, mprContactIndex <= -2);
        let childB = select(-1, pairs[pairIndex].w, triangle >= 0);
        if (triangle >= 0) {
          mprContactIndex = -1;
        }

        var dstIdx = mprContactIndex;

        if (dstIdx < 0) {
          dstIdx = atomicAdd(&nGlobalContactsOut[0], 1);
        }

        if (dstIdx < P.contactCapacity) {
          globalContactsOut[dstIdx].worldNormalOnB = -normal;
          globalContactsOut[dstIdx].restitutionFriction = CONTACT_RESTITUTION_FRICTION;
          globalContactsOut[dstIdx].batchIdx = pairIndex;
          let bodyA = pairs[pairIndex].x;
          let bodyB = pairs[pairIndex].y;

          pairs[pairIndex].w = dstIdx;

          globalContactsOut[dstIdx].bodyAPtrAndSignBit = select(bodyA, -bodyA, rigidBodies[bodyA].invMass == 0.0);
          globalContactsOut[dstIdx].bodyBPtrAndSignBit = select(bodyB, -bodyB, rigidBodies[bodyB].invMass == 0.0);
          globalContactsOut[dstIdx].childIndexA = triangle;
          globalContactsOut[dstIdx].childIndexB = childB;

          // (CUDA's switch falls through from case nReducedContacts down to case 1)
          if (nReducedContacts == 4) {
            globalContactsOut[dstIdx].worldPosB[3] = worldVertsB2[base + contactIdx.w];
          }
          if (nReducedContacts >= 3 && nReducedContacts <= 4) {
            globalContactsOut[dstIdx].worldPosB[2] = worldVertsB2[base + contactIdx.z];
          }
          if (nReducedContacts >= 2 && nReducedContacts <= 4) {
            globalContactsOut[dstIdx].worldPosB[1] = worldVertsB2[base + contactIdx.y];
          }
          if (nReducedContacts >= 1 && nReducedContacts <= 4) {
            // See the note in clipHullHullKernelImpl above.
            if (mprContactIndex < 0 || !USE_MPR_CONTACT_POINT) {
              globalContactsOut[dstIdx].worldPosB[0] = worldVertsB2[base + contactIdx.x];
            }
          }

          globalContactsOut[dstIdx].worldNormalOnB.w = f32(nReducedContacts);   // GET_NPOINTS(*c) = nReducedContacts
        }
      }
    }
  }
}

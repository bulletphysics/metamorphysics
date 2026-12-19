// MMP_PgsManifoldKernelsCUDA.cu: prepareContactsKernel - constraint i from batched contact i (prepareManifold), and its
// entry in the next step's manifold cache (nextWarm, and with sortedSlots nextKeys, at the contact's slot). The
// previous step's WarmContacts/WarmImpulses are looked up through prevKeys, sorted, with prevOrder mapping a sorted
// position back to one (null: the identity). gCount: the count on the device (n is then a capacity), gNumPrev the
// previous step's (for numPrev).
// (64-bit keys are vec2<u32>, x the low word; helpers read the bindings by name, as WGSL has no storage pointer
// arguments)
#include "pgs/pgs_params.wgsl"

const MMP_COLLIDABLE_NO_CONTACT_RECYCLING: i32 = 1;   // shared/MMP_Collidable.h

// The lookup key of a contact's body pair. With sortedSlots it is the raw signed body fields - the key the determinism
// sort orders contacts by - so a table written in that order is sorted already; otherwise abs() as before.
fn pairKey(c: Contact4, sortedSlots: i32) -> vec2<u32> {
  var a = c.bodyAPtrAndSignBit;
  var b = c.bodyBPtrAndSignBit;
  if (sortedSlots == 0) {
    a = abs(a);
    b = abs(b);
  }
  return vec2<u32>(u32(b), u32(a));   // (a << 32) | b
}
// (unsigned long long's < and ==)
fn keyLess(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn keyEqual(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x == b.x && a.y == b.y; }

// prevOrder maps a sorted position to a WarmContact; null means the identity (the table is in key order already).
fn findWarmContact(key: vec2<u32>, childA: i32, childB: i32, numPrev: i32) -> i32 {
  var lo = 0;
  var hi = numPrev;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    if (keyLess(prevKeys[mid], key)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  for (var j = lo; j < numPrev && keyEqual(prevKeys[j], key); j++) {
    var index = j;
    if (notNull(8u)) {
      index = prevOrder[j];
    }
    if (prevWarm[index].childA == childA && prevWarm[index].childB == childB) {
      return index;
    }
  }
  return -1;
}

// The area lambda of persistentManifold (q by pointer: a function-scope array)
fn area(q: ptr<function, array<vec3<f32>, 8>>, a: i32, b: i32, c_: i32) -> f32 {
  let x = crossv((*q)[b] - (*q)[a], (*q)[c_] - (*q)[a]);
  return dotv(x, x);
}

// Bullet's persistent manifold (btPersistentManifold): the last step's points, kept on each body in its frame, follow
// the bodies, and are dropped once they have separated, or slid apart, by more than the speculative distance; this
// step's points are merged in - one near an old point takes its place and its impulse - and at most four kept: the
// deepest, and those spanning the largest area. A manifold has one normal, this step's: with a different one (a new
// feature), the old points go.
// (CUDA's w and wi, null without a previous manifold, are prevWarm[prev] and prevImpulses[prev] here, prev < 0 for
// null; its reference outputs are function pointers)
fn persistentManifold(c: Contact4, posA: vec3<f32>, qA: Quat, posB: vec3<f32>, qB: Quat, prev: i32,
                      normalOut: ptr<function, vec3<f32>>, pointCount: ptr<function, i32>,
                      rAs: ptr<function, array<vec3<f32>, 4>>, rBs: ptr<function, array<vec3<f32>, 4>>,
                      sep: ptr<function, array<f32, 4>>, normalImpulse: ptr<function, array<f32, 4>>,
                      next: ptr<function, WarmContact>) {
  let tol = P.p_speculativeDistance;
  let normal = -v3(c.worldNormalOnB);  // A to B
  *normalOut = normal;
  let fresh = min(max(i32(c.worldNormalOnB.w), 0), 4);
  var onA: array<vec3<f32>, 8>;
  var onB: array<vec3<f32>, 8>;
  var impulse: array<f32, 8>;
  var n = 0;
  // (a manifold without points is one a contact filter disabled: no old ones either)
  if (prev >= 0 && fresh > 0 && dotv(v3(prevWarm[prev].normal), normal) > 0.95) {
    let old = min(max(i32(prevWarm[prev].normal.w), 0), 4);
    for (var k = 0; k < old; k++) {
      let a = posA + rotate(qA, v3(prevWarm[prev].anchorA[k]));
      let b = posB + rotate(qB, v3(prevWarm[prev].anchorB[k]));
      let d = dotv(b - a, normal);
      let slide = (b - a) - d * normal;
      if (d > tol || dotv(slide, slide) > tol * tol) {
        continue;
      }
      onA[n] = a;
      onB[n] = b;
      impulse[n] = P.p_warmStartScale * prevImpulses[prev].normal[k];
      n++;
    }
  }
  let old = n;
  var claimed = 0u;
  for (var f = 0; f < fresh; f++) {
    let b = v3(c.worldPosB[f]);
    let a = b - c.worldPosB[f].w * normal;  // (the separation is along the normal)
    var best = -1;
    var bestD2 = tol * tol;
    for (var j = 0; j < old; j++) {
      let d = onA[j] - a;
      let d2 = dotv(d, d);
      if ((claimed & (1u << u32(j))) == 0u && d2 < bestD2) {
        bestD2 = d2;
        best = j;
      }
    }
    if (best >= 0) {
      claimed |= 1u << u32(best);
      onA[best] = a;
      onB[best] = b;
    } else {
      onA[n] = a;
      onB[n] = b;
      impulse[n] = 0.0;
      n++;
    }
  }

  // At most four: the deepest, the farthest from it, the largest triangle, and the point adding the most area (in the
  // contact plane).
  var keep = array<i32, 4>(0, 1, 2, 3);
  if (n > 4) {
    var q: array<vec3<f32>, 8>;
    for (var i = 0; i < n; i++) {
      q[i] = onA[i] - dotv(onA[i], normal) * normal;
    }
    var i0 = 0;
    for (var i = 1; i < n; i++) {
      if (dotv(onB[i] - onA[i], normal) < dotv(onB[i0] - onA[i0], normal)) {
        i0 = i;
      }
    }
    var i1 = select(0, 1, i0 == 0);
    for (var i = 0; i < n; i++) {
      if (i != i0 && dotv(q[i] - q[i0], q[i] - q[i0]) > dotv(q[i1] - q[i0], q[i1] - q[i0])) {
        i1 = i;
      }
    }
    var i2 = -1;
    for (var i = 0; i < n; i++) {
      if (i != i0 && i != i1 && (i2 < 0 || area(&q, i0, i1, i) > area(&q, i0, i1, i2))) {
        i2 = i;
      }
    }
    var i3 = -1;
    var best = -1.0;
    for (var i = 0; i < n; i++) {
      if (i == i0 || i == i1 || i == i2) {
        continue;
      }
      let added = sqrt(area(&q, i0, i1, i)) + sqrt(area(&q, i1, i2, i)) + sqrt(area(&q, i2, i0, i));
      if (added > best) {
        best = added;
        i3 = i;
      }
    }
    keep[0] = i0;
    keep[1] = i1;
    keep[2] = i2;
    keep[3] = i3;
    n = 4;
  }

  *pointCount = n;
  for (var k = 0; k < 4; k++) {
    (*rAs)[k] = vec3<f32>(0.0, 0.0, 0.0);
    (*rBs)[k] = (*rAs)[k];
    (*next).anchorA[k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    (*next).anchorB[k] = (*next).anchorA[k];
    if (k >= n) {
      continue;
    }
    let i = keep[k];
    let middle = 0.5 * (onA[i] + onB[i]);
    (*sep)[k] = dotv(onB[i] - onA[i], normal);
    (*rAs)[k] = middle - posA;
    (*rBs)[k] = middle - posB;
    (*normalImpulse)[k] = impulse[i];
    (*next).anchorA[k] = f4(invRotate(qA, onA[i] - posA), 0.0);
    (*next).anchorB[k] = f4(invRotate(qB, onB[i] - posB), 0.0);
  }
  (*next).normal = f4(normal, f32(n));
  (*next).cachedQA = f4q(qA);
  (*next).cachedQB = f4q(qB);
  (*next).relativePosition = f4(invRotate(qA, posB - posA), 0.0);
  (*next).relativeRotation = f4q(mulQuat(conjugate(qA), qB));
}

// The recycling test (see prepareManifold): whether the pair (a, b) has moved and turned little enough since its
// cached manifold w was built.
fn recycles(w: WarmContact, posA: vec3<f32>, qA: Quat, posB: vec3<f32>, qB: Quat, mA: f32, mB: f32, a: i32,
            b: i32) -> bool {
  let multi = i32(w.normal.w) > 1;
  let angleA = dotQuat(qA, quat(w.cachedQA));
  let angleB = dotQuat(qB, quat(w.cachedQB));
  let angularDistance = min(angleA * angleA, angleB * angleB);
  let relP = invRotate(qA, posB - posA);
  let dRel = relP - v3(w.relativePosition);
  let distSquared = dotv(dRel, dRel);
  let tol = select(P.p_recycleDistance, P.p_recycleDistanceMulti, multi);
  if (angularDistance > select(P.p_recycleAngularDistance, P.p_recycleAngularDistanceMulti, multi) &&
      distSquared < tol * tol) {
    let slack = tol - sqrt(distSquared);
    let relQ = mulQuat(conjugate(qA), qB);
    let qr = mulQuat(conjugate(quat(w.relativeRotation)), relQ);
    var extentA = vec3<f32>(0.0, 0.0, 0.0);
    if (mA != 0.0) {
      extentA = v3(masses[a].maxExtent);
    }
    var extentB = vec3<f32>(0.0, 0.0, 0.0);
    if (mB != 0.0) {
      extentB = v3(masses[b].maxExtent);
    }
    let maxExtent = vec3<f32>(max(extentA.x, extentB.x), max(extentA.y, extentB.y), max(extentA.z, extentB.z));
    let arc = modifiedCross(vec3<f32>(abs(qr.v.x), abs(qr.v.y), abs(qr.v.z)), maxExtent);
    return 4.0 * dotv(arc, arc) < slack * slack;
  }
  return false;
}

// Manifold i's constraint, and its entry in the next step's manifold cache. Builds the constraint of one manifold,
// preceded by contact recycling: while a pair has barely moved since its manifold was built, that manifold - normal and
// anchors frozen in the world - is reused with only its separations updated, instead of this step's fresh one.
fn prepareManifold(i: i32, numPrev: i32) -> ContactConstraint {
  let c = contacts[i];
  let sortedSlots = P.sortedSlots;
  // Where this manifold is cached for the next step: its position in the determinism-sorted order (stamped before
  // batching), or just i.
  let slot = select(i, c.unused1, sortedSlots != 0);
  let a = abs(c.bodyAPtrAndSignBit);
  let b = abs(c.bodyBPtrAndSignBit);

  let mA = masses[a].invI[0].w;
  let mB = masses[b].invI[0].w;
  let iA = loadMat(masses[a].invI[0], masses[a].invI[1], masses[a].invI[2]);
  let iB = loadMat(masses[b].invI[0], masses[b].invI[1], masses[b].invI[2]);
  let posA = v3(bodies[a].pos);
  let posB = v3(bodies[b].pos);
  let qA = quat(bodies[a].quat);
  let qB = quat(bodies[b].quat);
  let vA = v3(states[a].v);
  let wA = v3(states[a].w);
  let vB = v3(states[b].v);
  let wB = v3(states[b].w);

  // The same body pair's manifold from the previous step. (The CPU backend's narrowphase can have found it already,
  // in m_unused2: an #ifdef MMP_CPU branch, not in the GPU build ported here; `recycled` stays false.)
  var prev = -1;
  let recycled = false;
  if (numPrev > 0) {
    prev = findWarmContact(pairKey(c, sortedSlots), c.childIndexA, c.childIndexB, numPrev);
  }

  // Recycling test: small relative translation and rotation since the cached manifold was built, including the arc
  // the bodies' extents sweep. The anchors stay as built while the bodies turn: one point (a sphere or a corner on a
  // surface) still bears where it did, but the points of an edge or a face span the support, whose lever arms turning
  // bodies make wrong, so such manifolds are recycled within smaller tolerances. A manifold whose points were zeroed
  // this step - a user contact filter's way of disabling it - is never recycled back to life, nor is one of a body
  // whose shape has recycling off (MMP_Collidable.h).
  let recyclable = !hasCollidableFlags() ||
      ((collidableFlags[bodies[a].collidableIdx] | collidableFlags[bodies[b].collidableIdx]) &
       MMP_COLLIDABLE_NO_CONTACT_RECYCLING) == 0;
  var recycle = recycled;
  if (!recycle && prev >= 0 && P.p_recycleDistance > 0.0 && i32(c.worldNormalOnB.w) > 0 &&
      P.p_persistentContacts == 0 && recyclable) {
    recycle = recycles(prevWarm[prev], posA, qA, posB, qB, mA, mB, a, b);
  }

  // The manifold this step solves: normal (A to B), anchors, separations.
  var normal: vec3<f32>;
  var pointCount: i32;
  var rAs: array<vec3<f32>, 4>;
  var rBs: array<vec3<f32>, 4>;
  var sep = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var normalImpulse = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var next: WarmContact;
  next.bodyA = a;
  next.bodyB = b;
  next.childA = c.childIndexA;
  next.childB = c.childIndexB;

  if (P.p_persistentContacts != 0) {
    persistentManifold(c, posA, qA, posB, qB, prev, &normal, &pointCount, &rAs, &rBs, &sep, &normalImpulse, &next);
  } else if (recycle) {
    // The anchors and normal stay exactly as they were built; only the separation is updated from how far the
    // anchor points have moved.
    let w = prevWarm[prev];
    normal = v3(w.normal);
    pointCount = min(max(i32(w.normal.w), 0), 4);
    let dqA = mulQuat(qA, conjugate(quat(w.cachedQA)));
    let dqB = mulQuat(qB, conjugate(quat(w.cachedQB)));
    let dc = posB - posA;
    for (var k = 0; k < 4; k++) {
      rAs[k] = v3(w.anchorA[k]);
      rBs[k] = v3(w.anchorB[k]);
      if (k < pointCount) {
        let dp = dc + rotate(dqB, rBs[k]) - rotate(dqA, rAs[k]);
        sep[k] = w.anchorA[k].w + dotv(dp, normal);
        normalImpulse[k] = P.p_warmStartScale * prevImpulses[prev].normal[k];
      }
    }
    next.normal = w.normal;
    for (var k = 0; k < 4; k++) {
      next.anchorA[k] = w.anchorA[k];
      next.anchorB[k] = f4(v3(w.anchorB[k]), 0.0);
    }
    next.cachedQA = w.cachedQA;
    next.cachedQB = w.cachedQB;
    next.relativePosition = w.relativePosition;
    next.relativeRotation = w.relativeRotation;
  } else {
    // This step's manifold. Its normal is on B pointing to A; the solver's points from A to B.
    normal = -v3(c.worldNormalOnB);
    pointCount = min(max(i32(c.worldNormalOnB.w), 0), 4);
    for (var k = 0; k < 4; k++) {
      rAs[k] = vec3<f32>(0.0, 0.0, 0.0);
      rBs[k] = rAs[k];
      if (k >= pointCount) {
        continue;
      }
      sep[k] = c.worldPosB[k].w;  // signed separation, negative when overlapping
      // Points go half way between the surfaces (the narrowphase reports them on B), which keeps them in place when
      // the reference face swaps.
      let point = v3(c.worldPosB[k]) - (0.5 * sep[k]) * normal;
      rAs[k] = point - posA;
      rBs[k] = point - posB;
    }

    // Warm start the points from the previous manifold. Clipped points carry no feature id, so the nearest unclaimed
    // old anchor in A's frame is used.
    if (prev >= 0 && P.p_warmStartScale > 0.0) {
      let w = prevWarm[prev];
      // A flipped or swung normal means a different contact feature.
      if (dotv(v3(w.normal), normal) > 0.95) {
        let cachedQA = quat(w.cachedQA);
        let prevCount = min(max(i32(w.normal.w), 0), 4);
        // (the old anchors in A's frame, once for all the new points)
        var prevLocal: array<vec3<f32>, 4>;
        for (var j = 0; j < prevCount; j++) {
          prevLocal[j] = invRotate(cachedQA, v3(w.anchorA[j]));
        }
        var claimed = 0u;
        for (var k = 0; k < pointCount; k++) {
          let localPoint = invRotate(qA, rAs[k]);
          var best = -1;
          var bestD2 = P.p_warmStartTolerance2;
          for (var j = 0; j < prevCount; j++) {
            if ((claimed & (1u << u32(j))) != 0u) {
              continue;
            }
            let d = localPoint - prevLocal[j];
            let d2 = dotv(d, d);
            if (d2 < bestD2) {
              bestD2 = d2;
              best = j;
            }
          }
          if (best >= 0) {
            claimed |= 1u << u32(best);
            normalImpulse[k] = P.p_warmStartScale * prevImpulses[prev].normal[best];
          }
        }
      }
    }

    // Cache this manifold for recycling: frozen anchors, the separation it was built with, and the bodies' poses at
    // the time.
    next.normal = f4(normal, f32(pointCount));
    for (var k = 0; k < 4; k++) {
      next.anchorA[k] = f4(rAs[k], sep[k]);
      next.anchorB[k] = f4(rBs[k], 0.0);
    }
    next.cachedQA = f4q(qA);
    next.cachedQB = f4q(qB);
    next.relativePosition = f4(invRotate(qA, posB - posA), 0.0);
    next.relativeRotation = f4q(mulQuat(conjugate(qA), qB));
  }

  let tangent1 = perp(normal);
  let tangent2 = crossv(tangent1, normal);

  // Friction and twist carry over whenever the pair was in contact last step.
  var frictionImpulse = vec2<f32>(0.0, 0.0);
  var twistImpulse = 0.0;
  if (prev >= 0 && P.p_warmStartScale > 0.0 && dotv(v3(prevWarm[prev].normal), normal) > 0.95) {
    let fi = v3(prevImpulses[prev].friction);
    frictionImpulse = vec2<f32>(P.p_warmStartScale * dotv(fi, tangent1), P.p_warmStartScale * dotv(fi, tangent2));
    twistImpulse = P.p_warmStartScale * prevImpulses[prev].friction.w;
  }
  next.frictionImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  nextWarm[slot] = next;
  if (sortedSlots != 0) {
    nextKeys[slot] = pairKey(c, 1);
  }

  // Material mixing: product of the friction coefficients, clamped as the PGS solver does; restitution takes the
  // larger.
  let friction = min(10.0, max(0.0, bodies[a].frictionCoeff * bodies[b].frictionCoeff));
  let restitution = max(bodies[a].restitutionCoeff, bodies[b].restitutionCoeff);
  let isStatic = (mA == 0.0 || mB == 0.0);

  var centerA = vec3<f32>(0.0, 0.0, 0.0);
  var centerB = centerA;
  var totalWeight = 0.0;
  let invTau = 1.0 / P.p_speculativeDistance;
  var baseSep = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var normalMass = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var relVel = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

  for (var k = 0; k < pointCount; k++) {
    let rA = rAs[k];
    let rB = rBs[k];
    // (the rest offset: the solver's surfaces are this far out, in every sweep; the recycling cache keeps the
    // geometric separation)
    let s = sep[k] - P.p_restOffset;
    baseSep[k] = s - dotv(rB - rA, normal);

    let rnA = crossv(rA, normal);
    let rnB = crossv(rB, normal);
    let kNormal = mA + mB + dotv(rnA, mulMV(iA, rnA)) + dotv(rnB, mulMV(iB, rnB));
    if (kNormal > 0.0) {
      normalMass[k] = 1.0 / kNormal;
    }

    let vrA = vA + crossv(wA, rA);
    let vrB = vB + crossv(wB, rB);
    relVel[k] = dotv(normal, vrB - vrA);

    let weight = min(max(2.0 - s * invTau, kMinFrictionWeight), 1.0);
    centerA = centerA + weight * rA;
    centerB = centerB + weight * rB;
    totalWeight += weight;
  }

  if (totalWeight > 0.0) {
    let invWeight = 1.0 / totalWeight;
    centerA = invWeight * centerA;
    centerB = invWeight * centerB;
  }

  var cc: ContactConstraint;
  let rtA1 = crossv(centerA, tangent1);
  let rtA2 = crossv(centerA, tangent2);
  let rtB1 = crossv(centerB, tangent1);
  let rtB2 = crossv(centerB, tangent2);
  let k00 = mA + mB + dotv(rtA1, mulMV(iA, rtA1)) + dotv(rtB1, mulMV(iB, rtB1));
  let k11 = mA + mB + dotv(rtA2, mulMV(iA, rtA2)) + dotv(rtB2, mulMV(iB, rtB2));
  let k01 = dotv(rtA1, mulMV(iA, rtA2)) + dotv(rtB1, mulMV(iB, rtB2));
  let det = k00 * k11 - k01 * k01;
  var invDet = 0.0;
  if (abs(det) > kTinyDet) {
    invDet = 1.0 / det;
  }
  // Inverse of the symmetric 2x2 K
  // a reduced manifold's points stand for its group's support points: their push weight (reduceManifolds)
  var pushWeight = 1.0;
  if (c.childIndexA >= kReducedChildFlag) {
    pushWeight = max(bitcast<f32>(c.unused2), 1.0);
  }
  cc.tangentMass = vec4<f32>(invDet * k11, -invDet * k01, invDet * k00, pushWeight);

  let kTwist = dotv(normal, mulMV(addMat(iA, iB), normal));
  var twistMass = 0.0;
  if (kTwist > 0.0) {
    twistMass = 1.0 / kTwist;
  }

  cc.normal = f4(normal, friction);
  cc.tangent1 = f4(tangent1, restitution);
  cc.tangent2 = f4(tangent2, twistMass);
  cc.centerA = f4(centerA, twistImpulse);
  cc.centerB = f4(centerB, 0.0);
  for (var k = 0; k < 4; k++) {
    let used = k < pointCount;
    cc.rA[k] = f4(select(vec3<f32>(0.0, 0.0, 0.0), rAs[k], used), baseSep[k]);
    cc.rB[k] = f4(select(vec3<f32>(0.0, 0.0, 0.0), rBs[k], used), normalMass[k]);
  }
  cc.normalImpulse = vec4<f32>(normalImpulse[0], normalImpulse[1], normalImpulse[2], normalImpulse[3]);
  cc.totalNormalImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.relativeVelocity = vec4<f32>(relVel[0], relVel[1], relVel[2], relVel[3]);
  var lever = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var k = 0; k < 4; k++) {
    let d = rAs[k] - centerA;
    if (k < pointCount) {
      lever[k] = P.p_twistFriction * sqrt(dotv(d, d));
    }
  }
  cc.leverArm = vec4<f32>(lever[0], lever[1], lever[2], lever[3]);
  cc.restitutionImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.friction = vec4<f32>(frictionImpulse.x, frictionImpulse.y, select(0.0, 1.0, isStatic), 0.0);
  cc.pushImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  // Friction anchors: the slip and twist the pair's manifold had at the last step's end (storeImpulses), in this
  // manifold's tangents - while it is the same contact, as the friction's warm start - else a new anchor here.
  cc.anchor = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.anchorImpulse = cc.anchor;
  if (P.p_frictionAnchors != 0 && prev >= 0 && dotv(v3(prevWarm[prev].normal), normal) > 0.95) {
    // (kept in A's frame: the anchor turns with the bodies, as a held part with the hand)
    let slip = prevWarm[prev].frictionImpulse;
    let e = rotate(qA, v3(slip));
    cc.anchor = vec4<f32>(dotv(e, tangent1), dotv(e, tangent2), slip.w, 0.0);
  }
  cc.bodyA = a;
  cc.bodyB = b;
  cc.pointCount = pointCount;
  cc.batch = c.batchIdx;
  return cc;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.n;
  if (notNull(15u)) {
    n = min(n, gCount[0]);
  }
  var numPrev = P.numPrev;
  if (notNull(16u)) {
    numPrev = gNumPrev[0];
  }
  let i = i32(gid.x);
  if (i >= n) {
    return;
  }
  constraints[i] = prepareManifold(i, numPrev);
}

// shared/MMP_MprPenetration.h: Minkowski Portal Refinement (libccd's mpr.c, by Daniel Fiser) of two convex hulls,
// their penetration depth, direction and point. Reads the bindings rigidBodies, collidables, convexShapes, vertices,
// and writes separatingNormals and hasSeparatingAxis, as the CUDA functions do through their pointer arguments.
// The portal (MMP_cuMprSimplex_t) is a function array of 4 supports, passed by pointer; its size (`last` + 1) is
// only read by MMP_cuDiscoverPortal's loop, which keeps it in a local.
// Vector helpers as the header's: Vec3Dot/Len2 and Vec3Cross on x, y, z (w 0); Vec3Sub2, Vec3Scale and Vec3Copy on
// all four components; Vec3Add and Vec3Set on x, y, z (Add leaves w as it was, Set makes it 0). The arithmetic is
// fma_math.wgsl's (CUDA's contraction made explicit, / and sqrtf correctly rounded): where the header scales a
// vector and adds it to another (Vec3Scale, then Vec3Add), that is one fma per component, as CUDA contracts it.

const MPR_TOLERANCE: f32 = 1e-6;
const MPR_MAX_ITERATIONS: i32 = 1000;

struct MprSupport {
  v: vec4<f32>,    // support point in minkowski sum
  v1: vec4<f32>,   // support point in obj1
  v2: vec4<f32>,   // support point in obj2
}

fn mprIsZero(val: f32) -> bool { return abs(val) < FLT_EPSILON; }

fn mprEq(a_: f32, b_: f32) -> bool {
  let ab = abs(a_ - b_);
  if (abs(ab) < FLT_EPSILON) {
    return true;
  }
  let a = abs(a_);
  let b = abs(b_);
  if (b > a) {
    return ab < FLT_EPSILON * b;
  } else {
    return ab < FLT_EPSILON * a;
  }
}

fn mprVec3Eq(a: vec4<f32>, b: vec4<f32>) -> bool {
  return mprEq(a.x, b.x) && mprEq(a.y, b.y) && mprEq(a.z, b.z);
}

// MMP_cuMprVec3Add: x, y, z
fn mprVec3Add(v: vec4<f32>, w: vec4<f32>) -> vec4<f32> { return vec4<f32>(v.x + w.x, v.y + w.y, v.z + w.z, v.w); }
// MMP_cuMprVec3Scale(&w, k) then MMP_cuMprVec3Add(&v, &w): v + w * k on x, y, z (fused), v's w
fn mprVec3AddScaled(v: vec4<f32>, w: vec4<f32>, k: f32) -> vec4<f32> {
  return vec4<f32>(fma(w.x, k, v.x), fma(w.y, k, v.y), fma(w.z, k, v.z), v.w);
}

// MMP_cuMprVec3Normalize: all four components scaled by 1 / |xyz|
fn mprVec3Normalize(d: vec4<f32>) -> vec4<f32> {
  let k = divcr(1.0, sqrtcr(dot3c(d, d)));
  return d * k;
}

fn mprVec3Dist2(a: vec4<f32>, b: vec4<f32>) -> f32 {
  let ab = a - b;
  return dot3c(ab, ab);
}

// MMP_cuMaxDot
fn maxDotIndex(dir: vec4<f32>, vertexOffset: i32, vecLen: i32) -> i32 {
  var maxDot = -MMP_INFINITY;
  var ptIndex = -1;
  for (var i = 0; i < vecLen; i++) {
    let d = dot3c(vertices[vertexOffset + i], dir);
    if (d > maxDot) {
      maxDot = d;
      ptIndex = i;
    }
  }
  if (ptIndex < 0) {
    ptIndex = 0;
  }
  return ptIndex;
}

// MMP_cuLocalGetSupportVertex
fn localGetSupportVertex(supportVec: vec4<f32>, hull: ConvexPolyhedron) -> vec4<f32> {
  let supVec = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  if (0 < hull.numVertices) {
    let index = maxDotIndex(supportVec, hull.vertexOffset, hull.numVertices);
    return vertices[hull.vertexOffset + index];
  }
  return supVec;
}

// MMP_cuMprConvexSupport (logme 0): the body's hull's support point along the world direction, in world space
fn mprConvexSupport(bodyIndex: i32, dir_: vec4<f32>) -> vec4<f32> {
  let pos = rigidBodies[bodyIndex].pos;
  let orn = rigidBodies[bodyIndex].quat;
  let dir = vec4<f32>(dir_.x, dir_.y, dir_.z, 0.0);
  let localDir = quatRotatec(quatInvert(orn), dir);
  let colIndex = rigidBodies[bodyIndex].collidableIdx;
  let hull = convexShapes[collidables[colIndex].shapeIndex];
  let pInA = localGetSupportVertex(localDir, hull);
  return transformPointc(pInA, pos, orn);
}

// MMP_cuMprSupport
fn mprSupport(bodyIndexA: i32, bodyIndexB: i32, dir: vec4<f32>) -> MprSupport {
  var supp: MprSupport;
  supp.v1 = mprConvexSupport(bodyIndexA, dir);
  supp.v2 = mprConvexSupport(bodyIndexB, dir * -1.0);
  supp.v = supp.v1 - supp.v2;
  return supp;
}

// MMP_cuFindOrigin: the difference of the hulls' centers
fn mprFindOrigin(bodyIndexA: i32, bodyIndexB: i32) -> MprSupport {
  let a = rigidBodies[bodyIndexA];
  let b = rigidBodies[bodyIndexB];
  var center: MprSupport;
  center.v1 = transformPointc(convexShapes[collidables[a.collidableIdx].shapeIndex].localCenter, a.pos, a.quat);
  center.v2 = transformPointc(convexShapes[collidables[b.collidableIdx].shapeIndex].localCenter, b.pos, b.quat);
  center.v = center.v1 - center.v2;
  return center;
}

fn mprPortalDir(portal: ptr<function, array<MprSupport, 4>>) -> vec4<f32> {
  let v2v1 = (*portal)[2].v - (*portal)[1].v;
  let v3v1 = (*portal)[3].v - (*portal)[1].v;
  return mprVec3Normalize(cross3c(v2v1, v3v1));
}

fn mprPortalEncapsulesOrigin(portal: ptr<function, array<MprSupport, 4>>, dir: vec4<f32>) -> bool {
  let d = dot3c(dir, (*portal)[1].v);
  return mprIsZero(d) || d > 0.0;
}

fn mprPortalReachTolerance(portal: ptr<function, array<MprSupport, 4>>, v4: MprSupport, dir: vec4<f32>) -> bool {
  // find the smallest dot product of dir and {v1-v4, v2-v4, v3-v4}
  let dv1 = dot3c((*portal)[1].v, dir);
  let dv2 = dot3c((*portal)[2].v, dir);
  let dv3 = dot3c((*portal)[3].v, dir);
  let dv4 = dot3c(v4.v, dir);
  var dot1 = dv4 - dv1;
  let dot2 = dv4 - dv2;
  let dot3 = dv4 - dv3;
  dot1 = select(dot2, dot1, dot1 < dot2);
  dot1 = select(dot3, dot1, dot1 < dot3);
  return mprEq(dot1, MPR_TOLERANCE) || dot1 < MPR_TOLERANCE;
}

fn mprPortalCanEncapsuleOrigin(v4: MprSupport, dir: vec4<f32>) -> bool {
  let d = dot3c(v4.v, dir);
  return mprIsZero(d) || d > 0.0;
}

fn mprExpandPortal(portal: ptr<function, array<MprSupport, 4>>, v4: MprSupport) {
  let v4v0 = cross3c(v4.v, (*portal)[0].v);
  var d = dot3c((*portal)[1].v, v4v0);
  if (d > 0.0) {
    d = dot3c((*portal)[2].v, v4v0);
    if (d > 0.0) {
      (*portal)[1] = v4;
    } else {
      (*portal)[3] = v4;
    }
  } else {
    d = dot3c((*portal)[3].v, v4v0);
    if (d > 0.0) {
      (*portal)[2] = v4;
    } else {
      (*portal)[1] = v4;
    }
  }
}

// MMP_cuDiscoverPortal: 0 with a portal, 1 when the origin lies on v1, 2 on the segment v0-v1, -1 no contact
fn mprDiscoverPortal(bodyIndexA: i32, bodyIndexB: i32, portal: ptr<function, array<MprSupport, 4>>) -> i32 {
  let origin = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  // vertex 0 is center of portal
  (*portal)[0] = mprFindOrigin(bodyIndexA, bodyIndexB);
  var size = 1;

  if (mprVec3Eq((*portal)[0].v, origin)) {
    // Portal's center lies on origin (0,0,0) => we know that objects intersect but we would need to know
    // penetration info. So move center little bit...
    let va = vec4<f32>(FLT_EPSILON * 10.0, 0.0, 0.0, 0.0);
    (*portal)[0].v = mprVec3Add((*portal)[0].v, va);
  }

  // vertex 1 = support in direction of origin
  var dir = (*portal)[0].v;
  dir = dir * -1.0;
  dir = mprVec3Normalize(dir);

  (*portal)[1] = mprSupport(bodyIndexA, bodyIndexB, dir);
  size = 2;

  // test if origin isn't outside of v1
  var d = dot3c((*portal)[1].v, dir);
  if (mprIsZero(d) || d < 0.0) {
    return -1;
  }

  // vertex 2
  dir = cross3c((*portal)[0].v, (*portal)[1].v);
  if (mprIsZero(dot3c(dir, dir))) {
    if (mprVec3Eq((*portal)[1].v, origin)) {
      // origin lies on v1
      return 1;
    } else {
      // origin lies on v0-v1 segment
      return 2;
    }
  }

  dir = mprVec3Normalize(dir);
  (*portal)[2] = mprSupport(bodyIndexA, bodyIndexB, dir);

  d = dot3c((*portal)[2].v, dir);
  if (mprIsZero(d) || d < 0.0) {
    return -1;
  }

  size = 3;

  // vertex 3 direction
  var va = (*portal)[1].v - (*portal)[0].v;
  var vb = (*portal)[2].v - (*portal)[0].v;
  dir = mprVec3Normalize(cross3c(va, vb));

  // it is better to form portal faces to be oriented "outside" origin
  d = dot3c(dir, (*portal)[0].v);
  if (d > 0.0) {
    let tmp = (*portal)[1];
    (*portal)[1] = (*portal)[2];
    (*portal)[2] = tmp;
    dir = dir * -1.0;
  }

  // bounded like the refinement: a degenerate portal can circle the origin forever, and then counts as no contact
  for (var i = 0; size < 4; i++) {
    if (i == MPR_MAX_ITERATIONS) {
      return -1;
    }

    (*portal)[3] = mprSupport(bodyIndexA, bodyIndexB, dir);

    d = dot3c((*portal)[3].v, dir);
    if (mprIsZero(d) || d < 0.0) {
      return -1;
    }

    var cont = false;

    // test if origin is outside (v1, v0, v3) - set v2 as v3 and continue
    va = cross3c((*portal)[1].v, (*portal)[3].v);
    d = dot3c(va, (*portal)[0].v);
    if (d < 0.0 && !mprIsZero(d)) {
      (*portal)[2] = (*portal)[3];
      cont = true;
    }

    if (!cont) {
      // test if origin is outside (v3, v0, v2) - set v1 as v3 and continue
      va = cross3c((*portal)[3].v, (*portal)[2].v);
      d = dot3c(va, (*portal)[0].v);
      if (d < 0.0 && !mprIsZero(d)) {
        (*portal)[1] = (*portal)[3];
        cont = true;
      }
    }

    if (cont) {
      va = (*portal)[1].v - (*portal)[0].v;
      vb = (*portal)[2].v - (*portal)[0].v;
      dir = mprVec3Normalize(cross3c(va, vb));
    } else {
      size = 4;
    }
  }

  return 0;
}

// MMP_cuRefinePortal
fn mprRefinePortal(bodyIndexA: i32, bodyIndexB: i32, portal: ptr<function, array<MprSupport, 4>>) -> i32 {
  for (var i = 0; i < MPR_MAX_ITERATIONS; i++) {
    // compute direction outside the portal (from v0 throught v1,v2,v3 face)
    let dir = mprPortalDir(portal);

    // test if origin is inside the portal
    if (mprPortalEncapsulesOrigin(portal, dir)) {
      return 0;
    }

    // get next support point
    let v4 = mprSupport(bodyIndexA, bodyIndexB, dir);

    // test if v4 can expand portal to contain origin and if portal expanding doesn't reach given tolerance
    if (!mprPortalCanEncapsuleOrigin(v4, dir) || mprPortalReachTolerance(portal, v4, dir)) {
      return -1;
    }

    // v1-v2-v3 triangle must be rearranged to face outside Minkowski difference (direction from v0).
    mprExpandPortal(portal, v4);
  }
  return -1;
}

// MMP_cuFindPos
fn mprFindPos(portal: ptr<function, array<MprSupport, 4>>) -> vec4<f32> {
  let origin = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  let dir = mprPortalDir(portal);

  // use barycentric coordinates of tetrahedron to find origin
  // (The CPU engine's compiled arithmetic, which the tests compare with: the products of cross(v1, v2) are shared with
  // cross(v2, v1), which is then its negation, and those of cross(v3, v2) with the other branch's cross(v2, v3), in
  // another block, where they are not fused - cross3u - and cross(v2, v3) is again the negation; the second branch's
  // cross(v1, v2) is the first's.)
  var b: array<f32, 4>;
  let c12 = cross3c((*portal)[1].v, (*portal)[2].v);
  let c32 = cross3u((*portal)[3].v, (*portal)[2].v);
  b[0] = dot3c(c12, (*portal)[3].v);

  b[1] = dot3c(c32, (*portal)[0].v);

  let vv = cross3c((*portal)[0].v, (*portal)[1].v);
  b[2] = dot3c(vv, (*portal)[3].v);

  b[3] = dot3c(-c12, (*portal)[0].v);

  var sum = b[0] + b[1] + b[2] + b[3];

  if (mprIsZero(sum) || sum < 0.0) {
    b[0] = 0.0;

    b[1] = dot3c(-c32, dir);
    b[2] = dot3c(cross3c((*portal)[3].v, (*portal)[1].v), dir);
    b[3] = dot3c(c12, dir);

    sum = b[1] + b[2] + b[3];
  }

  let inv = divcr(1.0, sum);

  var p1 = origin;
  var p2 = origin;
  for (var i = 0; i < 4; i++) {
    p1 = mprVec3AddScaled(p1, (*portal)[i].v1, b[i]);
    p2 = mprVec3AddScaled(p2, (*portal)[i].v2, b[i]);
  }
  // (p1 * inv + p2 * inv: the first product fused)
  p2 = p2 * inv;
  var pos = mprVec3AddScaled(p2, p1, inv);
  pos.w = p1.w * inv;
  pos = pos * 0.5;
  return pos;
}

// _MMP_cuMprVec3PointSegmentDist2, with a witness (every call has one)
fn mprPointSegmentDist2(P_: vec4<f32>, x0: vec4<f32>, b: vec4<f32>, witness: ptr<function, vec4<f32>>) -> f32 {
  var dist: f32;

  // direction of segment
  let d = b - x0;
  // precompute vector from P to x0
  let a = x0 - P_;

  var t = -1.0 * dot3c(a, d);
  t = divcr(t, dot3c(d, d));

  if (t < 0.0 || mprIsZero(t)) {
    dist = mprVec3Dist2(x0, P_);
    *witness = x0;
  } else if (t > 1.0 || mprEq(t, 1.0)) {
    dist = mprVec3Dist2(b, P_);
    *witness = b;
  } else {
    // (witness = d; witness *= t; witness += x0)
    *witness = mprVec3AddScaled(x0, d, t);
    (*witness).w = d.w * t;
    dist = mprVec3Dist2(*witness, P_);
  }
  return dist;
}

// MMP_cuMprVec3PointTriDist2, with a witness (every call has one)
fn mprPointTriDist2(P_: vec4<f32>, x0: vec4<f32>, B: vec4<f32>, C: vec4<f32>, witness: ptr<function, vec4<f32>>) -> f32 {
  // Computation comes from analytic expression for triangle (x0, B, C)
  //      T(s, t) = x0 + s.d1 + t.d2, where d1 = B - x0 and d2 = C - x0 and
  // Then equation for distance is:
  //      D(s, t) = | T(s, t) - P |^2
  // This leads to minimization of quadratic function of two variables.
  // The solution from is taken only if s is between 0 and 1, t is
  // between 0 and 1 and t + s < 1, otherwise distance from segment is
  // computed.
  var d1 = B - x0;
  var d2 = C - x0;
  let a = x0 - P_;

  let u = dot3c(a, a);
  let v = dot3c(d1, d1);
  let w = dot3c(d2, d2);
  let p = dot3c(a, d1);
  let q = dot3c(a, d2);
  let r = dot3c(d1, d2);

  let s = divcr(fma(q, r, -(w * p)), fma(w, v, -(r * r)));
  let t = divcr(fma(-s, r, -q), w);

  var dist: f32;
  if ((mprIsZero(s) || s > 0.0) && (mprEq(s, 1.0) || s < 1.0) && (mprIsZero(t) || t > 0.0) &&
      (mprEq(t, 1.0) || t < 1.0) && (mprEq(t + s, 1.0) || t + s < 1.0)) {
    // (d1 *= s; d2 *= t; witness = x0; witness += d1; witness += d2)
    *witness = mprVec3AddScaled(mprVec3AddScaled(x0, d1, s), d2, t);
    dist = mprVec3Dist2(*witness, P_);
  } else {
    var witness2: vec4<f32>;
    dist = mprPointSegmentDist2(P_, x0, B, witness);

    var dist2 = mprPointSegmentDist2(P_, x0, C, &witness2);
    if (dist2 < dist) {
      dist = dist2;
      *witness = witness2;
    }

    dist2 = mprPointSegmentDist2(P_, B, C, &witness2);
    if (dist2 < dist) {
      dist = dist2;
      *witness = witness2;
    }
  }
  return dist;
}

struct MprResult {
  depth: f32,
  dir: vec4<f32>,
  pos: vec4<f32>,
}

// MMP_cuFindPenetr
fn mprFindPenetr(bodyIndexA: i32, bodyIndexB: i32, portal: ptr<function, array<MprSupport, 4>>) -> MprResult {
  let origin = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  var res: MprResult;
  var iterations = 1;
  for (var i = 0; i < MPR_MAX_ITERATIONS; i++) {
    // compute portal direction and obtain next support point
    let dir = mprPortalDir(portal);
    let v4 = mprSupport(bodyIndexA, bodyIndexB, dir);

    // reached tolerance -> find penetration info
    if (mprPortalReachTolerance(portal, v4, dir) || iterations == MPR_MAX_ITERATIONS) {
      var pdir: vec4<f32>;
      res.depth = mprPointTriDist2(origin, (*portal)[1].v, (*portal)[2].v, (*portal)[3].v, &pdir);
      res.depth = sqrtcr(res.depth);

      if (mprIsZero(pdir.x) && mprIsZero(pdir.y) && mprIsZero(pdir.z)) {
        pdir = dir;
      }
      res.dir = mprVec3Normalize(pdir);

      // barycentric coordinates:
      res.pos = mprFindPos(portal);
      return res;
    }

    mprExpandPortal(portal, v4);
    iterations++;
  }
  return res;
}

// MMP_cuFindPenetrTouch: touching contact on portal's v1
fn mprFindPenetrTouch(portal: ptr<function, array<MprSupport, 4>>) -> MprResult {
  var res: MprResult;
  res.depth = 0.0;
  res.dir = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  var pos = (*portal)[1].v1;
  pos = mprVec3Add(pos, (*portal)[1].v2);
  res.pos = pos * 0.5;
  return res;
}

// MMP_cuFindPenetrSegment: origin lies on v0-v1 segment
fn mprFindPenetrSegment(portal: ptr<function, array<MprSupport, 4>>) -> MprResult {
  var res: MprResult;
  var pos = (*portal)[1].v1;
  pos = mprVec3Add(pos, (*portal)[1].v2);
  res.pos = pos * 0.5;
  let dir = (*portal)[1].v;
  res.depth = sqrtcr(dot3c(dir, dir));
  res.dir = mprVec3Normalize(dir);
  return res;
}

// MMP_cuMprPenetration: 0 with a contact (result), -1 without
fn mprPenetration(pairIndex: i32, bodyIndexA: i32, bodyIndexB: i32, result: ptr<function, MprResult>) -> i32 {
  var portal: array<MprSupport, 4>;

  hasSeparatingAxis[pairIndex] = 0;

  // Phase 1: Portal discovery
  var res = mprDiscoverPortal(bodyIndexA, bodyIndexB, &portal);

  switch (res) {
    case 0: {
      // Phase 2: Portal refinement
      res = mprRefinePortal(bodyIndexA, bodyIndexB, &portal);
      if (res < 0) {
        return -1;
      }
      // Phase 3. Penetration info
      *result = mprFindPenetr(bodyIndexA, bodyIndexB, &portal);
      hasSeparatingAxis[pairIndex] = 1;
      separatingNormals[pairIndex] = -(*result).dir;
    }
    case 1: {
      // Touching contact on portal's v1.
      *result = mprFindPenetrTouch(&portal);
    }
    case 2: {
      *result = mprFindPenetrSegment(&portal);
    }
    default: {
      hasSeparatingAxis[pairIndex] = 0;
      // Origin isn't inside portal - no collision.
      return -1;
    }
  }
  return 0;
}

// MMP_PgsManifoldKernelsCUDA.h/.cu: the PGS manifold solver's structs (byte for byte the CUDA ones) and the .cu's
// small vector, quaternion and matrix helpers, in CUDA's operation order. A float3 is a vec3<f32>; the .cu's Mat3 of
// float3 rows is M3 here (common.wgsl's Mat3 has float4 rows). Nothing here reads a binding or P, so every kernel of
// the .cu can include it.

const kBodyBlock: i32 = 64;
const kSolveWidth: i32 = 32;               // lanes per cell, as the PGS contact solve kernels
const kMinFrictionWeight: f32 = 1e-10f;    // MMP_MIN_FRICTION_WEIGHT
const kReducedChildFlag: i32 = 0x40000000; // a reduced manifold's child indices (reduceManifolds)
const FLT_MIN: f32 = 0x1p-126f;
const FLT_EPSILON: f32 = 0x1p-23f;
const kTinyDet: f32 = 1000.0f * FLT_MIN;   // (1000.f * FLT_MIN, as CUDA's float product)

const PASS_WARM_START: i32 = 0;
const PASS_PUSH: i32 = 1;
const PASS_RELAX: i32 = 2;
const PASS_RESTITUTION: i32 = 3;

// The (hertz, damping ratio) spring as the three scalars the impulse update uses.
struct Softness {
  biasRate: f32,
  massScale: f32,
  impulseScale: f32,
  pad: f32,
}

// Solver velocities and the position/rotation accumulated over the sub-steps (64 bytes).
struct BodyState {
  v: vec4<f32>,    // linear velocity
  w: vec4<f32>,    // angular velocity
  dp: vec4<f32>,   // delta position
  dq: vec4<f32>,   // delta rotation, quaternion (x, y, z, w)
}

// Mass properties frozen for the step (112 bytes): the world inverse inertia (rows, w of row 0 = inverse mass) and
// the local inertia the gyroscopic solve needs.
struct BodyMass {
  invI: array<vec4<f32>, 3>,
  localI: array<vec4<f32>, 3>,
  maxExtent: vec4<f32>,   // per local axis, for the contact recycling test
}

// One manifold (one MMP_Contact4), up to four points (384 bytes).
struct ContactConstraint {
  normal: vec4<f32>,      // from A to B; w = friction
  tangent1: vec4<f32>,    // w = restitution
  tangent2: vec4<f32>,    // w = twist mass
  centerA: vec4<f32>,     // friction centre relative to A; w = twist impulse
  centerB: vec4<f32>,     // w = 1: a robot link's manifold, not solved here
  rA: array<vec4<f32>, 4>,   // anchors; w = base separation
  rB: array<vec4<f32>, 4>,   // w = normal mass
  normalImpulse: vec4<f32>,
  totalNormalImpulse: vec4<f32>,
  relativeVelocity: vec4<f32>,
  leverArm: vec4<f32>,
  restitutionImpulse: vec4<f32>,
  tangentMass: vec4<f32>,    // inverse 2x2, (k00, k01, k11); w = push weight
  friction: vec4<f32>,       // accumulated (t1, t2) impulse; z = 1 against a static body
  pushImpulse: vec4<f32>,    // with Params::splitPush: the sub-step's push-out impulse per point
  anchor: vec4<f32>,         // with Params::frictionAnchors: carried slip (t1, t2) and twist
  anchorImpulse: vec4<f32>,  // with Params::frictionAnchors: the anchor's share of the friction impulse
  bodyA: i32,
  bodyB: i32,
  pointCount: i32,
  batch: i32,
}

// A manifold kept for the next step (240 bytes): for warm starting, and for contact recycling.
struct WarmContact {
  bodyA: i32,
  bodyB: i32,
  childA: i32,
  childB: i32,
  normal: vec4<f32>,              // world, A to B, as built; w = point count
  anchorA: array<vec4<f32>, 4>,   // world, as built; w = separation when built (persistent: the point on A, in A's frame)
  anchorB: array<vec4<f32>, 4>,   // w unused (persistent: the point on B, in B's frame)
  frictionImpulse: vec4<f32>,     // with Params::frictionAnchors the anchor's slip (A's frame) and twist (w); else 0
  cachedQA: vec4<f32>,            // orientations when the manifold was built
  cachedQB: vec4<f32>,
  relativePosition: vec4<f32>,    // B's position in A's frame when built
  relativeRotation: vec4<f32>,    // conj(qA) * qB when built
}

// A manifold's accumulated impulses, kept for the next step's warm start alongside its WarmContact (same index).
struct WarmImpulse {
  normal: vec4<f32>,    // per point
  friction: vec4<f32>,  // world vector; w = twist impulse
}

// --- small vector and quaternion helpers ---------------------------------------
// (dotv and crossv spell out CUDA's sums, which WGSL's dot and cross leave to the compiler)

fn v3(a: vec4<f32>) -> vec3<f32> { return a.xyz; }
fn f4(a: vec3<f32>, w: f32) -> vec4<f32> { return vec4<f32>(a.x, a.y, a.z, w); }
fn dotv(a: vec3<f32>, b: vec3<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z; }
fn crossv(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
fn normalize3(a: vec3<f32>) -> vec3<f32> {
  let len = sqrt(dotv(a, a));
  if (len < FLT_EPSILON) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  return (1.0 / len) * a;
}

struct Quat {
  v: vec3<f32>,
  s: f32,
}
fn quat(q: vec4<f32>) -> Quat { return Quat(vec3<f32>(q.x, q.y, q.z), q.w); }
fn f4q(q: Quat) -> vec4<f32> { return vec4<f32>(q.v.x, q.v.y, q.v.z, q.s); }

// Rotates v by q: v + 2 * cross(q.v, cross(q.v, v) + q.s * v)
fn rotate(q: Quat, v: vec3<f32>) -> vec3<f32> {
  let t1 = crossv(q.v, v);
  let t2 = t1 + q.s * v;
  let t3 = crossv(q.v, t2);
  return v + 2.0 * t3;
}
// Rotates v by the inverse of q.
fn invRotate(q: Quat, v: vec3<f32>) -> vec3<f32> {
  let t1 = crossv(q.v, v);
  let t2 = t1 - q.s * v;
  let t3 = crossv(q.v, t2);
  return v + 2.0 * t3;
}
// Quaternion product.
fn mulQuat(q1: Quat, q2: Quat) -> Quat {
  let t1 = crossv(q1.v, q2.v);
  let t2 = t1 + q1.s * q2.v;
  let t3 = t2 + q2.s * q1.v;
  return Quat(t3, q1.s * q2.s - dotv(q1.v, q2.v));
}
// Normalizes a quaternion.
fn normalizeQuat(q: Quat) -> Quat {
  let lengthSq = dotv(q.v, q.v) + q.s * q.s;
  if (lengthSq > kTinyDet) {
    let s = 1.0 / sqrt(lengthSq);
    return Quat(s * q.v, s * q.s);
  }
  return Quat(vec3<f32>(0.0, 0.0, 0.0), 1.0);
}
// First-order rotation update (Giesen).
fn integrateRotation(q1: Quat, deltaRotation: vec3<f32>) -> Quat {
  let qd = mulQuat(Quat(0.5 * deltaRotation, 0.0), q1);
  return normalizeQuat(Quat(q1.v + qd.v, qd.s + q1.s));
}
fn conjugate(q: Quat) -> Quat { return Quat(-q.v, q.s); }
fn dotQuat(a: Quat, b: Quat) -> f32 { return dotv(a.v, b.v) + a.s * b.s; }

// A unit vector perpendicular to a unit vector.
fn perp(a: vec3<f32>) -> vec3<f32> {
  var p: vec3<f32>;
  if (a.x < -0.5 || 0.5 < a.x) {
    p = vec3<f32>(a.y, -a.x, 0.0);
  } else {
    p = vec3<f32>(0.0, a.z, -a.y);
  }
  return normalize3(p);
}

// Row-major 3x3 as three float3 rows.
struct M3 {
  r0: vec3<f32>,
  r1: vec3<f32>,
  r2: vec3<f32>,
}
fn mulMV(m: M3, v: vec3<f32>) -> vec3<f32> { return vec3<f32>(dotv(m.r0, v), dotv(m.r1, v), dotv(m.r2, v)); }
// (CUDA's loadMat takes a pointer to the rows: here their values)
fn loadMat(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>) -> M3 { return M3(v3(r0), v3(r1), v3(r2)); }
fn addMat(a: M3, b: M3) -> M3 { return M3(a.r0 + b.r0, a.r1 + b.r1, a.r2 + b.r2); }
fn zeroMat() -> M3 { return M3(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }

// The rotation matrix of a quaternion, as rows.
fn matrixFromQuat(q: Quat) -> M3 {
  let x = q.v.x;
  let y = q.v.y;
  let z = q.v.z;
  let w = q.s;
  let x2 = x + x;
  let y2 = y + y;
  let z2 = z + z;
  let xx = x * x2;
  let xy = x * y2;
  let xz = x * z2;
  let yy = y * y2;
  let yz = y * z2;
  let zz = z * z2;
  let wx = w * x2;
  let wy = w * y2;
  let wz = w * z2;
  return M3(vec3<f32>(1.0 - (yy + zz), xy - wz, xz + wy), vec3<f32>(xy + wz, 1.0 - (xx + zz), yz - wx),
            vec3<f32>(xz - wy, yz + wx, 1.0 - (xx + yy)));
}

fn transposeM(m: M3) -> M3 {
  return M3(vec3<f32>(m.r0.x, m.r1.x, m.r2.x), vec3<f32>(m.r0.y, m.r1.y, m.r2.y), vec3<f32>(m.r0.z, m.r1.z, m.r2.z));
}

fn mulMat(a: M3, b: M3) -> M3 {
  let bt = transposeM(b);
  return M3(vec3<f32>(dotv(a.r0, bt.r0), dotv(a.r0, bt.r1), dotv(a.r0, bt.r2)),
            vec3<f32>(dotv(a.r1, bt.r0), dotv(a.r1, bt.r1), dotv(a.r1, bt.r2)),
            vec3<f32>(dotv(a.r2, bt.r0), dotv(a.r2, bt.r1), dotv(a.r2, bt.r2)));
}

fn invertMat(m: M3) -> M3 {
  // rows of the inverse are the cross products of the columns, over the determinant
  let t = transposeM(m);  // t.r* are the columns of m
  let c0 = crossv(t.r1, t.r2);
  let c1 = crossv(t.r2, t.r0);
  let c2 = crossv(t.r0, t.r1);
  let det = dotv(t.r0, c0);
  if (abs(det) <= kTinyDet) {
    return zeroMat();
  }
  let inv = 1.0 / det;
  return M3(inv * c0, inv * c1, inv * c2);
}

// Solves a 3x3 system given by its columns.
fn solve3(cx: vec3<f32>, cy: vec3<f32>, cz: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  var det = dotv(cx, crossv(cy, cz));
  if (abs(det) > kTinyDet) {
    det = 1.0 / det;
  }
  return vec3<f32>(det * dotv(b, crossv(cy, cz)), det * dotv(cx, crossv(b, cz)), det * dotv(cx, crossv(cy, b)));
}

// Component-wise cross of absolute values, used by the recycling arc test.
fn modifiedCross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(a.y * b.z + a.z * b.y, a.z * b.x + a.x * b.z, a.x * b.y + a.y * b.x);
}

// Friction anchors (Params::frictionAnchors): the slip of the manifold's friction anchor now (a world vector) - how
// far the material points at its friction centre, B's minus A's, have moved apart since the step began, plus the
// slip the manifold carried in (c.anchor, along the tangents), which turns with A - and the twist about the normal,
// the same way (to *twist). The bodies' accumulated deltas (dp, dq) move the friction centre's arms here, so this is
// the slip of the material points themselves.
fn anchorSlip(c: ContactConstraint, dp: vec3<f32>, dqA: Quat, dqB: Quat, normal: vec3<f32>,
              twist: ptr<function, f32>) -> vec3<f32> {
  let cA = v3(c.centerA);
  let cB = v3(c.centerB);
  let carried = c.anchor.x * v3(c.tangent1) + c.anchor.y * v3(c.tangent2);
  // (B's turn relative to A's, about the normal, as a small angle)
  let r = mulQuat(dqB, conjugate(dqA));
  *twist = c.anchor.z + select(2.0, -2.0, r.s < 0.0) * dotv(r.v, normal);
  return rotate(dqA, carried) + dp + (rotate(dqB, cB) - cB) - (rotate(dqA, cA) - cA);
}

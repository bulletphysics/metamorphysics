// The Metamorphysics data and math the WebGPU kernels share: a port of src/Metamorphysics/shared (MMP_CudaMath.h,
// MMP_Float4Utils.h, MMP_Quat.h, MMP_Mat3x3.h, MMP_RigidBodyData.h, MMP_Collidable.h, MMP_Aabb.h,
// MMP_Contact4Data.h, MMP_ConvexPolyhedronData.h). The structs have the CUDA structs' byte layout, so buffers are
// the same bytes on both engines (and a capture of the CPU engine's buffers feeds a kernel here as it is).
// Where CUDA keeps an int in a float4's w (an AABB's body index), WGSL reads it with bitcast<i32>.

// MMP_cuRigidBodyData (80 bytes)
struct Body {
  pos: vec4<f32>,
  quat: vec4<f32>,
  linVel: vec4<f32>,
  angVel: vec4<f32>,
  collidableIdx: i32,
  invMass: f32,
  restitutionCoeff: f32,
  frictionCoeff: f32,
}

// MMP_cuMat3x3: three rows of float4
struct Mat3 {
  r0: vec4<f32>,
  r1: vec4<f32>,
  r2: vec4<f32>,
}

// MMP_cuInertiaData (96 bytes)
struct Inertia {
  invInertiaWorld: Mat3,
  initInvInertia: Mat3,
}

// MMP_cuCollidable (16 bytes): m_numChildShapes|m_bvhIndex, m_radius|m_compoundBvhIndex (float bits),
// m_shapeType, m_shapeIndex|m_height (float bits)
struct Collidable {
  numChildShapes: i32,
  radiusBits: i32,
  shapeType: i32,
  shapeIndex: i32,
}

// MMP_cuAabb / btAabbCL (32 bytes): the w of each corner is an int - m_minIndices[3] (the body),
// m_signedMaxIndices[3] (1 for a dynamic body, 0 static; or the AABB's own index) - read as ints, not bitcast floats
struct Aabb {
  mn: vec3<f32>,
  minIndex: i32,
  mx: vec3<f32>,
  maxIndex: i32,
}

// MMP_SortData / SortDataCL
struct SortData {
  key: u32,
  value: u32,
}

// MMP_cuContact4Data (112 bytes). restitutionFriction: m_restituitionCoeffCmp (low 16 bits) and
// m_frictionCoeffCmp (high 16 bits), the two unsigned shorts of the CUDA struct.
struct Contact4 {
  worldPosB: array<vec4<f32>, 4>,
  worldNormalOnB: vec4<f32>,   // w: the number of points
  restitutionFriction: u32,
  batchIdx: i32,
  bodyAPtrAndSignBit: i32,
  bodyBPtrAndSignBit: i32,
  childIndexA: i32,
  childIndexB: i32,
  unused1: i32,
  unused2: i32,
}

// MMP_cuGpuFace (32 bytes)
struct GpuFace {
  plane: vec4<f32>,
  indexOffset: i32,
  numIndices: i32,
  edgeFlags: i32,
  unusedPadding2: i32,
}

// MMP_cuConvexPolyhedronData (96 bytes)
struct ConvexPolyhedron {
  localCenter: vec4<f32>,
  extents: vec4<f32>,
  mC: vec4<f32>,
  mE: vec4<f32>,
  radius: f32,
  faceOffset: i32,
  numFaces: i32,
  numVertices: i32,
  vertexOffset: i32,
  uniqueEdgesOffset: i32,
  numUniqueEdges: i32,
  unused: i32,
}

// MMP_CU_SHAPE_* (shared/MMP_Collidable.h)
const SHAPE_HEIGHT_FIELD: i32 = 1;
const SHAPE_CONVEX_HULL: i32 = 3;
const SHAPE_PLANE: i32 = 4;
const SHAPE_CONCAVE_TRIMESH: i32 = 5;
const SHAPE_COMPOUND_OF_CONVEX_HULLS: i32 = 6;
const SHAPE_SPHERE: i32 = 7;
const SHAPE_CAPSULE: i32 = 8;

const MMP_INFINITY: f32 = 1e18;
const MMP_LARGE_FLOAT: f32 = 1e18;

// ---- MMP_CudaMath.h / MMP_Float4Utils.h ---------------------------------------------------------------------------
// (as CUDA's, term by term: a*b + c*d + ..., in that order)
fn dot4(a: vec4<f32>, b: vec4<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
fn dot3F4(a: vec4<f32>, b: vec4<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z + 0.0 * 0.0; }
fn cross3(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x, 0.0);
}
fn length4(a: vec4<f32>) -> f32 { return sqrt(dot4(a, a)); }
fn normalize4(a: vec4<f32>) -> vec4<f32> { return a * (1.0 / length4(a)); }
fn fastNormalize4(v: vec4<f32>) -> vec4<f32> {
  let a = vec4<f32>(v.xyz, 0.0);
  return a * inverseSqrt(dot4(a, a));
}
fn isAlmostZero(v: vec4<f32>) -> bool {
  return !(abs(v.x) > 1e-6 || abs(v.y) > 1e-6 || abs(v.z) > 1e-6);
}

// ---- MMP_Quat.h ----------------------------------------------------------------------------------------------------
fn quatMul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  var ans = cross3(a, b);
  ans = ans + (a.w * b + b.w * a);
  ans.w = a.w * b.w - dot3F4(a, b);
  return ans;
}
fn quatNormalized(q_: vec4<f32>) -> vec4<f32> {
  var q = q_;
  let len = sqrt(dot4(q, q));
  if (len > 0.0) {
    q = q * (1.0 / len);
  } else {
    q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  return q;
}
fn quatInvert(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.x, -q.y, -q.z, q.w); }
fn quatRotate(q: vec4<f32>, vec: vec4<f32>) -> vec4<f32> {
  let qInv = quatInvert(q);
  var vcpy = vec;
  vcpy.w = 0.0;
  return quatMul(quatMul(q, vcpy), qInv);
}
fn quatInvRotate(q: vec4<f32>, vec: vec4<f32>) -> vec4<f32> { return quatRotate(quatInvert(q), vec); }
fn transformPoint(point: vec4<f32>, translation: vec4<f32>, orientation: vec4<f32>) -> vec4<f32> {
  return quatRotate(orientation, point) + translation;
}

// ---- MMP_Mat3x3.h --------------------------------------------------------------------------------------------------
fn quatGetRotationMatrix(quat: vec4<f32>) -> Mat3 {
  let q2 = vec4<f32>(quat.x * quat.x, quat.y * quat.y, quat.z * quat.z, 0.0);
  var m: Mat3;
  m.r0 = vec4<f32>(1.0 - 2.0 * q2.y - 2.0 * q2.z, 2.0 * quat.x * quat.y - 2.0 * quat.w * quat.z,
                   2.0 * quat.x * quat.z + 2.0 * quat.w * quat.y, 0.0);
  m.r1 = vec4<f32>(2.0 * quat.x * quat.y + 2.0 * quat.w * quat.z, 1.0 - 2.0 * q2.x - 2.0 * q2.z,
                   2.0 * quat.y * quat.z - 2.0 * quat.w * quat.x, 0.0);
  m.r2 = vec4<f32>(2.0 * quat.x * quat.z - 2.0 * quat.w * quat.y, 2.0 * quat.y * quat.z + 2.0 * quat.w * quat.x,
                   1.0 - 2.0 * q2.x - 2.0 * q2.y, 0.0);
  return m;
}
fn absMat3(m: Mat3) -> Mat3 { return Mat3(abs(m.r0), abs(m.r1), abs(m.r2)); }
fn mtTranspose(m: Mat3) -> Mat3 {
  return Mat3(vec4<f32>(m.r0.x, m.r1.x, m.r2.x, 0.0), vec4<f32>(m.r0.y, m.r1.y, m.r2.y, 0.0),
              vec4<f32>(m.r0.z, m.r1.z, m.r2.z, 0.0));
}
fn mtMul(a_: Mat3, b: Mat3) -> Mat3 {
  let t = mtTranspose(b);
  var a = a_;
  a.r0.w = 0.0; a.r1.w = 0.0; a.r2.w = 0.0;
  return Mat3(vec4<f32>(dot3F4(a.r0, t.r0), dot3F4(a.r0, t.r1), dot3F4(a.r0, t.r2), 0.0),
              vec4<f32>(dot3F4(a.r1, t.r0), dot3F4(a.r1, t.r1), dot3F4(a.r1, t.r2), 0.0),
              vec4<f32>(dot3F4(a.r2, t.r0), dot3F4(a.r2, t.r1), dot3F4(a.r2, t.r2), 0.0));
}
// matrix * vector
fn mtMul1(a: Mat3, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(dot3F4(a.r0, b), dot3F4(a.r1, b), dot3F4(a.r2, b), 0.0);
}
// vector * matrix (CUDA leaves w as it was; 0 here)
fn mtMul3(a: vec4<f32>, b: Mat3) -> vec4<f32> {
  let colx = vec4<f32>(b.r0.x, b.r1.x, b.r2.x, 0.0);
  let coly = vec4<f32>(b.r0.y, b.r1.y, b.r2.y, 0.0);
  let colz = vec4<f32>(b.r0.z, b.r1.z, b.r2.z, 0.0);
  return vec4<f32>(dot3F4(a, colx), dot3F4(a, coly), dot3F4(a, colz), 0.0);
}

// ---- MMP_Aabb.h ----------------------------------------------------------------------------------------------------
struct AabbMinMax { mn: vec4<f32>, mx: vec4<f32> }
fn transformAabb2(localAabbMin: vec4<f32>, localAabbMax: vec4<f32>, margin: f32, pos: vec4<f32>,
                  orn: vec4<f32>) -> AabbMinMax {
  var localHalfExtents = 0.5 * (localAabbMax - localAabbMin);
  localHalfExtents = localHalfExtents + vec4<f32>(margin, margin, margin, 0.0);
  let localCenter = 0.5 * (localAabbMax + localAabbMin);
  let m = quatGetRotationMatrix(orn);
  let absB = absMat3(m);
  let center = transformPoint(localCenter, pos, orn);
  let extent = vec4<f32>(dot3F4(localHalfExtents, absB.r0), dot3F4(localHalfExtents, absB.r1),
                         dot3F4(localHalfExtents, absB.r2), 0.0);
  return AabbMinMax(center - extent, center + extent);
}
fn testAabbAgainstAabb(aMin: vec3<f32>, aMax: vec3<f32>, bMin: vec3<f32>, bMax: vec3<f32>) -> bool {
  var overlap = true;
  overlap = select(overlap, false, aMin.x > bMax.x || aMax.x < bMin.x);
  overlap = select(overlap, false, aMin.z > bMax.z || aMax.z < bMin.z);
  overlap = select(overlap, false, aMin.y > bMax.y || aMax.y < bMin.y);
  return overlap;
}
// sap.cl's TestAabbAgainstAabb2
fn testAabbs(a: Aabb, b: Aabb) -> bool { return testAabbAgainstAabb(a.mn, a.mx, b.mn, b.mx); }

// ---- MMP_Contact4Data.h --------------------------------------------------------------------------------------------
fn contactNumPoints(c: Contact4) -> i32 { return i32(c.worldNormalOnB.w); }

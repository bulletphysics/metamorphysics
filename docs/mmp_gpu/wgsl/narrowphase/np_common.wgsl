// What the narrowphase kernels share: the C constants they use, the structs of theirs common.wgsl does not have, and
// small helpers. (Their vector and quaternion math is fma_math.wgsl's: the prelude's qtRotate is quatRotatec,
// qtInvRotate quatInvRotatec, transform(&p, &translation, &orientation) transformPointc, dot3F4 dot3c.)

const FLT_MAX: f32 = 0x1.fffffep+127f;   // 3.40282347e+38
const FLT_MIN: f32 = 0x1p-126f;         // 1.17549435e-38
const FLT_EPSILON: f32 = 0x1p-23f;      // 1.1920929e-07

// MMP_CU_MAX_EDGE_EDGE_AXES (shared/MMP_Collidable.h): the edge-edge axes a pair of hulls is tested along, at most
const MAX_EDGE_EDGE_AXES: i32 = 1024;

// A contact's m_restituitionCoeffCmp (0.f * 0xffff, the low half) and m_frictionCoeffCmp (0.7f * 0xffff = 45874.5,
// truncated to an unsigned short, the high half), as the one word Contact4 keeps them in
const CONTACT_RESTITUTION_FRICTION: u32 = 45874u << 16u;

// btGpuChildShape (shared/MMP_NarrowphasePrelude.h) / MMP_cuGpuChildShape: 48 bytes
struct ChildShape {
  childPosition: vec4<f32>,
  childOrientation: vec4<f32>,
  shapeIndex: i32,
  unused0: i32,
  unused1: i32,
  unused2: i32,
}

// MMP_CU_PROJECTIONS_APART (shared/MMP_Collidable.h)
fn projectionsApart(min0: f32, max0: f32, min1: f32, max1: f32, margin: f32) -> bool {
  return (max0 + margin < min1) || (max1 + margin < min0);
}

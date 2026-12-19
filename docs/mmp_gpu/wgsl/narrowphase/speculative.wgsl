// shared/MMP_Collidable.h's MMP_CU_SPECULATIVE_FROM_DEVICE and MMP_CU_SPECULATIVE_FOR_PAIR, for a kernel whose
// MMP_cuSpeculative argument is `spec` with its pointers bound (kernel.embedded: convexGpu, convexBodies). CUDA
// changes its by-value copy of spec.convex; the WGSL keeps that copy in specConvex.

var<private> specConvex: f32;

// (a pointer in a value argument is null when both its words are 0)
fn specConvexGpuSet() -> bool { return (P.spec_convexGpu_lo | P.spec_convexGpu_hi) != 0u; }
fn specConvexBodiesSet() -> bool { return (P.spec_convexBodies_lo | P.spec_convexBodies_hi) != 0u; }

// MMP_CU_SPECULATIVE_FROM_DEVICE
fn speculativeFromDevice() {
  specConvex = P.spec_convex;
  if (specConvexGpuSet()) {
    specConvex = convexGpu[0];
  }
}

// MMP_cuOwnReach: NaN for the world's. (NaN tested on the bits: WGSL may assume there are no NaNs.)
fn ownReach(own: f32, world: f32) -> f32 {
  let isNan = (bitcast<u32>(own) & 0x7fffffffu) > 0x7f800000u;
  return select(own, world, isNan);
}

// MMP_CU_SPECULATIVE_FOR_PAIR
fn speculativeForPair(a: i32, b: i32) {
  if (specConvexBodiesSet()) {
    let reachA = ownReach(convexBodies[a], specConvex);
    let reachB = ownReach(convexBodies[b], specConvex);
    specConvex = select(0.5 * (reachA + reachB), 0.0, reachA < 0.0 || reachB < 0.0);
  }
}

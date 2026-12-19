// The by-value MMP_cuda::pgsmanifold::Params of the kernels that take it as `p` (P.p_<field>, see kernels_pgs.js),
// and its two pointers: pushVelocities (byte 152) and collidableFlags (byte 160), bound as `embedded` buffers of the
// same names; a null one is all zero in P.
#include "pgs/pgs_common.wgsl"

fn contactSoftness() -> Softness {
  return Softness(P.p_contactSoftness_biasRate, P.p_contactSoftness_massScale, P.p_contactSoftness_impulseScale, 0.0);
}
fn staticSoftness() -> Softness {
  return Softness(P.p_staticSoftness_biasRate, P.p_staticSoftness_massScale, P.p_staticSoftness_impulseScale, 0.0);
}
// (CUDA's `if (p.collidableFlags)`)
fn hasCollidableFlags() -> bool { return (P.p_collidableFlags_lo | P.p_collidableFlags_hi) != 0u; }

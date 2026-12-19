// MMP_PgsManifoldKernelsCUDA.cu: prepareBodiesKernel - per body the world inverse inertia, the solver velocities and
// zero deltas. Every body, or with a list the bodies list[0 .. *gCount), the grid striding over them.
#include "pgs/pgs_common.wgsl"

fn prepareBody(i: i32) {
  let body = bodies[i];
  let invMass = body.invMass;
  let invLocal = loadMat(inertias[i].initInvInertia.r0, inertias[i].initInvInertia.r1, inertias[i].initInvInertia.r2);

  // The world inverse inertia from the step-start orientation, as finalizing a step computes it for the next one.
  // The CUDA pipeline never updates m_invInertiaWorld after registration, so it is refreshed here too.
  let R = matrixFromQuat(quat(body.quat));
  let invWorld = mulMat(mulMat(R, invLocal), transposeM(R));
  var localI = zeroMat();
  if (invMass > 0.0) {
    localI = invertMat(invLocal);
  }

  var m: BodyMass;
  m.invI[0] = f4(invWorld.r0, invMass);
  m.invI[1] = f4(invWorld.r1, 0.0);
  m.invI[2] = f4(invWorld.r2, 0.0);
  m.localI[0] = f4(localI.r0, 0.0);
  m.localI[1] = f4(localI.r1, 0.0);
  m.localI[2] = f4(localI.r2, 0.0);
  // Largest distance from the centre along each local axis, for the recycling test; from the shape's local AABB.
  m.maxExtent = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  if (notNull(5u)) {
    let lo = localAabbs[2 * body.collidableIdx];
    let hi = localAabbs[2 * body.collidableIdx + 1];
    m.maxExtent = vec4<f32>(max(abs(lo.x), abs(hi.x)), max(abs(lo.y), abs(hi.y)), max(abs(lo.z), abs(hi.z)), 0.0);
  }
  masses[i] = m;

  inertias[i].invInertiaWorld.r0 = f4(invWorld.r0, 0.0);
  inertias[i].invInertiaWorld.r1 = f4(invWorld.r1, 0.0);
  inertias[i].invInertiaWorld.r2 = f4(invWorld.r2, 0.0);

  var s: BodyState;
  let isDynamic = invMass > 0.0;
  s.v = select(vec4<f32>(0.0, 0.0, 0.0, 0.0), body.linVel, isDynamic);
  s.w = select(vec4<f32>(0.0, 0.0, 0.0, 0.0), body.angVel, isDynamic);
  s.v.w = 0.0;
  s.w.w = 0.0;
  s.dp = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  s.dq = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  states[i] = s;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // bodyCount(n, list, gCount)
  var count = P.n;
  if (notNull(6u)) {
    count = min(P.n, gCount[0]);
  }
  for (var t = i32(gid.x); t < count; t += i32(P.gridX) * kBodyBlock) {
    var i = t;
    if (notNull(6u)) {
      i = list[t];
    }
    prepareBody(i);
  }
}

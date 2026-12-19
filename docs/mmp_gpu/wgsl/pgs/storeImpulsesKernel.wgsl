// MMP_PgsManifoldKernelsCUDA.cu: storeImpulsesKernel - the accumulated impulses go into a compact record per manifold
// (WarmImpulse), at the manifold's cache slot that prepareContacts wrote: 32 contiguous bytes, rather than eight
// scattered floats in the 240-byte WarmContact. With sortedSlots that is all - the cache is in key order already (see
// prepareContacts); otherwise sort data for the (bodyB, bodyA) sorts. With anchorWarm (Params::frictionAnchors) also
// each manifold's friction anchor at the step's end.
#include "pgs/pgs_common.wgsl"

fn warmImpulseOf(c: ContactConstraint) -> WarmImpulse {
  var w: WarmImpulse;
  w.normal = c.normalImpulse;
  w.friction = f4(c.friction.x * v3(c.tangent1) + c.friction.y * v3(c.tangent2), c.centerA.w);
  return w;
}

// A manifold's friction anchor at the step's end, as its WarmContact keeps it for the next step (frictionImpulse): the
// slip in the tangent plane as a vector in A's frame (A's orientation at the step's end: its step-start one, bodies,
// turned by its delta), the twist in w; past maxSlip or maxTwist, none (the next step anchors anew).
// (bodies and states are the anchorBodies and anchorStates bindings)
fn anchorAtEnd(c: ContactConstraint, maxSlip: f32, maxTwist: f32) -> vec4<f32> {
  if (c.pointCount <= 0) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let sA = anchorStates[c.bodyA];
  let sB = anchorStates[c.bodyB];
  let dqA = quat(sA.dq);
  var twist: f32;
  var slip = anchorSlip(c, v3(sB.dp) - v3(sA.dp), dqA, quat(sB.dq), v3(c.normal), &twist);
  let qA = mulQuat(dqA, quat(anchorBodies[c.bodyA].quat));
  // (in A's frame, without the part along the normal - a change of separation, no slip)
  slip = invRotate(qA, slip);
  let normal = invRotate(qA, rotate(dqA, v3(c.normal)));
  slip = slip - dotv(slip, normal) * normal;
  if (!(dotv(slip, slip) <= maxSlip * maxSlip)) {
    slip = vec3<f32>(0.0, 0.0, 0.0);
  }
  if (!(abs(twist) <= maxTwist)) {
    twist = 0.0;
  }
  return f4(slip, twist);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.n;
  if (notNull(6u)) {
    n = min(n, gCount[0]);
  }
  let i = i32(gid.x);
  if (i >= n) {
    return;
  }
  let c = constraints[i];
  let slot = select(i, contacts[i].unused1, P.sortedSlots != 0);
  impulses[slot] = warmImpulseOf(c);
  if (notNull(9u)) {
    anchorWarm[slot].frictionImpulse = anchorAtEnd(c, P.maxSlip, P.maxTwist);
  }
  if (P.sortedSlots == 0) {
    sortData[i] = vec2<i32>(c.bodyB, i);
  }
}

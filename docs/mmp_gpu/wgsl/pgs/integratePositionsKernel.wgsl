// MMP_PgsManifoldKernelsCUDA.cu: integratePositionsKernel - speed caps, then accumulate the deltas, per body (or per
// body of a list, as prepareBodiesKernel).
#include "pgs/pgs_params.wgsl"

fn integratePosition(i: i32) {
  if (masses[i].invI[0].w == 0.0) {
    return;
  }

  var s = states[i];
  var v = v3(s.v);
  var w = v3(s.w);

  let vv = dotv(v, v);
  if (vv > P.p_maxLinearSpeed * P.p_maxLinearSpeed) {
    v = (P.p_maxLinearSpeed / sqrt(vv)) * v;
  }
  let ww = dotv(w, w);
  if (ww > P.p_maxAngularSpeed * P.p_maxAngularSpeed) {
    w = (P.p_maxAngularSpeed / sqrt(ww)) * w;
  }

  s.v = f4(v, 0.0);
  s.w = f4(w, 0.0);
  if (P.p_splitPush != 0) {
    // the push velocities move the body too, but are no part of its velocity
    v = v + v3(pushVelocities[2 * i]);
    w = w + v3(pushVelocities[2 * i + 1]);
  }
  s.dp = f4(v3(s.dp) + P.p_h * v, 0.0);
  s.dq = f4q(integrateRotation(quat(s.dq), P.p_h * w));
  states[i] = s;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // bodyCount(n, list, gCount)
  var count = P.n;
  if (notNull(4u)) {
    count = min(P.n, gCount[0]);
  }
  for (var t = i32(gid.x); t < count; t += i32(P.gridX) * kBodyBlock) {
    var i = t;
    if (notNull(4u)) {
      i = list[t];
    }
    integratePosition(i);
  }
}

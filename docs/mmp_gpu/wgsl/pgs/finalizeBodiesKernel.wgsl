// MMP_PgsManifoldKernelsCUDA.cu: finalizeBodiesKernel - the transform part of finishing a step: positions and
// orientations from the accumulated deltas, and the solver velocities, per body (or per body of a list).
#include "pgs/pgs_common.wgsl"

fn finalizeBody(i: i32) {
  if (bodies[i].invMass == 0.0) {
    return;
  }
  let s = states[i];
  let pos = bodies[i].pos;
  bodies[i].pos = f4(v3(pos) + v3(s.dp), pos.w);
  bodies[i].quat = f4q(normalizeQuat(mulQuat(quat(s.dq), quat(bodies[i].quat))));
  bodies[i].linVel = s.v;
  bodies[i].angVel = s.w;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // bodyCount(n, list, gCount)
  var count = P.n;
  if (notNull(3u)) {
    count = min(P.n, gCount[0]);
  }
  for (var t = i32(gid.x); t < count; t += i32(P.gridX) * kBodyBlock) {
    var i = t;
    if (notNull(3u)) {
      i = list[t];
    }
    finalizeBody(i);
  }
}

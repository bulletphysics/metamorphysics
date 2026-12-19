// MMP_PgsManifoldKernelsCUDA.cu: integrateVelocitiesKernel - gravity, Pade damping and the implicit gyroscopic solve,
// per body (or per body of a list, as prepareBodiesKernel).
#include "pgs/pgs_params.wgsl"

fn integrateVelocity(i: i32) {
  let invMass = masses[i].invI[0].w;
  if (invMass == 0.0) {
    return;
  }
  if (P.p_splitPush != 0) {
    // (the push velocities of the sub-step, from zero)
    pushVelocities[2 * i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    pushVelocities[2 * i + 1] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }

  let s = states[i];
  let h = P.p_h;
  var v = v3(s.v);
  var w = v3(s.w);

  let linearDamping = 1.0 / (1.0 + h * P.p_linearDamping);
  let angularDamping = 1.0 / (1.0 + h * P.p_angularDamping);
  v = h * v3(P.p_gravity) + linearDamping * v;
  w = angularDamping * w;

  if (P.p_enableGyroscopic != 0) {
    let q = mulQuat(quat(s.dq), quat(bodies[i].quat));
    let m = masses[i];
    let i00 = m.localI[0].x;
    let i01 = m.localI[0].y;
    let i02 = m.localI[0].z;
    let i11 = m.localI[1].y;
    let i12 = m.localI[1].z;
    let i22 = m.localI[2].z;

    let omega1 = invRotate(q, w);
    var omega2 = omega1;

    // One Newton iteration (MMP_GYROSCOPIC_ITERATIONS) on I * (w2 - w1) + h * cross(w2, I * w2) = 0, in local
    // coordinates.
    let w1 = omega2.x;
    let w2 = omega2.y;
    let w3 = omega2.z;
    let Iw1 = i00 * w1 + i01 * w2 + i02 * w3;
    let Iw2 = i01 * w1 + i11 * w2 + i12 * w3;
    let Iw3 = i02 * w1 + i12 * w2 + i22 * w3;
    let dw = omega2 - omega1;
    let b = vec3<f32>(i00 * dw.x + i01 * dw.y + i02 * dw.z + h * (w2 * Iw3 - w3 * Iw2),
                      i01 * dw.x + i11 * dw.y + i12 * dw.z + h * (w3 * Iw1 - w1 * Iw3),
                      i02 * dw.x + i12 * dw.y + i22 * dw.z + h * (w1 * Iw2 - w2 * Iw1));
    let cx = vec3<f32>(i00 + h * (w2 * i02 - w3 * i01), i01 + h * (w3 * i00 - w1 * i02 - Iw3),
                       i02 + h * (w1 * i01 - w2 * i00 + Iw2));
    let cy = vec3<f32>(i01 + h * (w2 * i12 - w3 * i11 + Iw3), i11 + h * (w3 * i01 - w1 * i12),
                       i12 + h * (w1 * i11 - w2 * i01 - Iw1));
    let cz = vec3<f32>(i02 + h * (w2 * i22 - w3 * i12 - Iw2), i12 + h * (w3 * i02 - w1 * i22 + Iw1),
                       i22 + h * (w1 * i12 - w2 * i02));
    omega2 = omega2 - solve3(cx, cy, cz, b);
    w = rotate(q, omega2);
  }

  states[i].v = f4(v, 0.0);
  states[i].w = f4(w, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // bodyCount(n, list, gCount)
  var count = P.n;
  if (notNull(5u)) {
    count = min(P.n, gCount[0]);
  }
  for (var t = i32(gid.x); t < count; t += i32(P.gridX) * kBodyBlock) {
    var i = t;
    if (notNull(5u)) {
      i = list[t];
    }
    integrateVelocity(i);
  }
}

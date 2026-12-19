// MMP_PgsManifoldKernelsCUDA.cu: solvePassKernel<PassType> - one colour of one Gauss-Seidel pass over the contacts
// (warm start, push or relax: a file per pass sets PASS_TYPE and includes this one). Same cell walk as
// batchSolveKernelContactImpl: one warp per cell of the colour, the lanes spread over one batch at a time; cells of
// one colour share no dynamic body, and within a cell the constraints of one batch do not either, so no atomics.
// (CUDA's warp is a 32-invocation workgroup here. Its __syncwarp between batches is storageBarrier(), which also
// makes a batch's writes to the bodies' states visible to the next batch's lanes. The cell's count and its number of
// batches come from storage, so they go through workgroupUniformLoad: the early return and the batch loop around the
// barrier stay uniform, as WGSL needs.)
#include "pgs/pgs_params.wgsl"

// Twist friction about the normal, then the central friction, bounded by this pass's normal impulses. The relax pass
// always runs it; the push pass too with Params::pushPassFriction. Both work on the same accumulators (c.friction.xy,
// c.centerA.w), which are warm-started. With an anchor (the push pass with Params::frictionAnchors: the pass's contact
// softness, and anchorSlip's slip and twist) each row also aims at a velocity that pulls the slip back at the
// softness's bias rate, as the push pass's normal rows do a penetration. The share of the impulse that pull added is
// kept apart (c.anchorImpulse) and lets go of the softness's impulse scale of itself every pass, so it is a spring
// whose force follows the slip, not an integral of it. The rest of the impulse is the friction's as without anchors.
// Where a row reaches the friction cone the contact slides, and its anchor is dragged along: slip and anchor impulse
// shrink by the factor the cone took off the impulse.
// (CUDA's `const Softness* anchorSoftness = nullptr` is `anchor` and a value here; its references are function
// pointers)
fn solveFriction(c: ptr<function, ContactConstraint>, normal: vec3<f32>, friction: f32, totalNormalImpulse: f32,
                 totalTwistLimit: f32, mA: f32, mB: f32, iA: M3, iB: M3, vA: ptr<function, vec3<f32>>,
                 wA: ptr<function, vec3<f32>>, vB: ptr<function, vec3<f32>>, wB: ptr<function, vec3<f32>>,
                 anchor: bool, anchorSoftness: Softness, slip1: f32, slip2: f32, twist: f32) {
  let anchorRate = select(0.0, anchorSoftness.biasRate, anchor);
  let anchorLeak = select(0.0, anchorSoftness.impulseScale, anchor);
  // Twist friction about the normal
  {
    let twistSpeed = dotv(normal, *wB - *wA);
    let maxImpulse = friction * totalTwistLimit;
    var delta = -(*c).tangent2.w * twistSpeed;
    let old = (*c).centerA.w;
    var pull = 0.0;
    if (anchor) {
      pull = -(*c).tangent2.w * anchorRate * twist - anchorLeak * (*c).anchorImpulse.z;
      delta += pull;
    }
    let impulse = min(max(old + delta, -maxImpulse), maxImpulse);
    if (anchor) {
      (*c).anchorImpulse.z += pull;
      if (impulse != old + delta) {
        let scale = impulse / (old + delta);
        (*c).anchorImpulse.z *= scale;
        (*c).anchor.z -= (1.0 - scale) * twist;
      }
    }
    (*c).centerA.w = impulse;
    delta = impulse - old;
    *wA = *wA - mulMV(iA, delta * normal);
    *wB = *wB + mulMV(iB, delta * normal);
  }

  // Central friction: one coupled 2D impulse at the friction centre
  {
    let t1 = v3((*c).tangent1);
    let t2 = v3((*c).tangent2);
    let rA = v3((*c).centerA);
    let rB = v3((*c).centerB);
    let vr = (*vB + crossv(*wB, rB)) - (*vA + crossv(*wA, rA));
    let vt1 = dotv(vr, t1);
    let vt2 = dotv(vr, t2);
    let K = (*c).tangentMass;
    var d1 = -(K.x * vt1 + K.y * vt2);
    var d2 = -(K.y * vt1 + K.z * vt2);
    var pull1 = 0.0;
    var pull2 = 0.0;
    if (anchor) {
      pull1 = -anchorRate * (K.x * slip1 + K.y * slip2) - anchorLeak * (*c).anchorImpulse.x;
      pull2 = -anchorRate * (K.y * slip1 + K.z * slip2) - anchorLeak * (*c).anchorImpulse.y;
      d1 += pull1;
      d2 += pull2;
    }
    var n1 = (*c).friction.x + d1;
    var n2 = (*c).friction.y + d2;
    let maxImpulse = friction * totalNormalImpulse;
    let lengthSquared = n1 * n1 + n2 * n2;
    if (anchor) {
      (*c).anchorImpulse.x += pull1;
      (*c).anchorImpulse.y += pull2;
    }
    if (lengthSquared > maxImpulse * maxImpulse) {
      let scale = maxImpulse / sqrt(lengthSquared);
      n1 *= scale;
      n2 *= scale;
      if (anchor) {
        (*c).anchorImpulse.x *= scale;
        (*c).anchorImpulse.y *= scale;
        (*c).anchor.x -= (1.0 - scale) * slip1;
        (*c).anchor.y -= (1.0 - scale) * slip2;
      }
    }
    d1 = n1 - (*c).friction.x;
    d2 = n2 - (*c).friction.y;
    (*c).friction.x = n1;
    (*c).friction.y = n2;

    let Pf = d1 * t1 + d2 * t2;
    *vA = *vA - mA * Pf;
    *wA = *wA - mulMV(iA, crossv(rA, Pf));
    *vB = *vB + mB * Pf;
    *wB = *wB + mulMV(iB, crossv(rB, Pf));
  }
}

// One manifold, one pass: warm start, push or relax (PASS_TYPE). (CUDA's impulse vector P is Pn/Pf/... here: P is
// the uniform.)
fn solveManifold(idx: i32) {
  // (a copy, as the GPU build makes: the accumulators are written back below)
  var c = constraints[idx];
  // A manifold with a robot link: MMP_GpuArticulationsCUDA's passes solve it.
  if (c.centerB.w != 0.0) {
    return;
  }
  let a = c.bodyA;
  let b = c.bodyB;
  let mA = masses[a].invI[0].w;
  let mB = masses[b].invI[0].w;
  let iA = loadMat(masses[a].invI[0], masses[a].invI[1], masses[a].invI[2]);
  let iB = loadMat(masses[b].invI[0], masses[b].invI[1], masses[b].invI[2]);

  let sA = states[a];
  let sB = states[b];
  var vA = v3(sA.v);
  var wA = v3(sA.w);
  var vB = v3(sB.v);
  var wB = v3(sB.w);
  let dqA = quat(sA.dq);
  let dqB = quat(sB.dq);
  let dp = v3(sB.dp) - v3(sA.dp);
  let normal = v3(c.normal);
  let pointCount = c.pointCount;

  if (PASS_TYPE == PASS_WARM_START) {
    c.pushImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);  // (a sub-step's split push starts from zero)
    for (var k = 0; k < pointCount; k++) {
      let Pn = c.normalImpulse[k] * normal;
      wA = wA - mulMV(iA, crossv(v3(c.rA[k]), Pn));
      vA = vA - mA * Pn;
      wB = wB + mulMV(iB, crossv(v3(c.rB[k]), Pn));
      vB = vB + mB * Pn;
    }
    {
      let Pf = c.friction.x * v3(c.tangent1) + c.friction.y * v3(c.tangent2);
      wA = wA - mulMV(iA, crossv(v3(c.centerA), Pf));
      vA = vA - mA * Pf;
      wB = wB + mulMV(iB, crossv(v3(c.centerB), Pf));
      vB = vB + mB * Pf;
    }
    {
      let Pt = c.centerA.w * normal;
      wA = wA - mulMV(iA, Pt);
      wB = wB + mulMV(iB, Pt);
    }
  } else if (PASS_TYPE == PASS_PUSH) {
    // Soft non-penetration (no restitution); friction only with p.pushPassFriction or p.frictionAnchors.
    var soft = contactSoftness();
    if (c.friction.z != 0.0) {
      soft = staticSoftness();
    }
    var totalNormalImpulse = 0.0;
    var totalTwistLimit = 0.0;
    // (with a split push, the bodies' push velocities)
    var vpA = vec3<f32>(0.0, 0.0, 0.0);
    var wpA = vpA;
    var vpB = vpA;
    var wpB = vpA;
    if (P.p_splitPush != 0) {
      if (mA != 0.0) {
        vpA = v3(pushVelocities[2 * a]);
        wpA = v3(pushVelocities[2 * a + 1]);
      }
      if (mB != 0.0) {
        vpB = v3(pushVelocities[2 * b]);
        wpB = v3(pushVelocities[2 * b + 1]);
      }
    }
    for (var k = 0; k < pointCount; k++) {
      let rA = v3(c.rA[k]);
      let rB = v3(c.rB[k]);
      let ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
      let s = dotv(ds, normal) + c.rA[k].w;

      var velocityBias: f32;
      var massScale: f32;
      var impulseScale: f32;
      if (s > 0.0) {
        velocityBias = s * P.p_invH;  // speculative
        massScale = 1.0;
        impulseScale = 0.0;
      } else if (c.friction.z != 0.0 && P.p_staticContactErp > 0.0) {
        velocityBias = max(P.p_staticContactErp * P.p_invH * s, -P.p_contactSpeed);  // rigid (Bullet's)
        massScale = 1.0;
        impulseScale = 0.0;
      } else {
        // (a reduced manifold's points push as the support points they stand for - a stiffer spring, the same rigid
        // response - at most half the overlap out in a sub-step)
        let rate = soft.massScale * soft.biasRate;
        let weight = min(max(c.tangentMass.w, 1.0), 0.5 / max(rate * P.p_h, 1e-9));
        velocityBias = max(weight * rate * s, -P.p_contactSpeed);
        massScale = soft.massScale;
        impulseScale = soft.impulseScale;
      }
      if (P.p_splitPush != 0 && s <= 0.0) {
        // split: the push-out bias on the push velocities (its own impulse, at least zero), the velocities without it
        // (rigid, as the relax pass)
        let vnp = dotv((vpB + crossv(wpB, rB)) - (vpA + crossv(wpA, rA)), normal);
        let oldPush = c.pushImpulse[k];
        let push = max(oldPush - c.rB[k].w * (vnp + velocityBias), 0.0);
        c.pushImpulse[k] = push;
        let Pp = (push - oldPush) * normal;
        vpA = vpA - mA * Pp;
        wpA = wpA - mulMV(iA, crossv(rA, Pp));
        vpB = vpB + mB * Pp;
        wpB = wpB + mulMV(iB, crossv(rB, Pp));
        velocityBias = 0.0;
        massScale = 1.0;
        impulseScale = 0.0;
      }

      let vn = dotv((vB + crossv(wB, rB)) - (vA + crossv(wA, rA)), normal);
      let old = c.normalImpulse[k];
      var delta = -c.rB[k].w * (massScale * vn + velocityBias) - impulseScale * old;
      let impulse = max(old + delta, 0.0);
      delta = impulse - old;
      c.normalImpulse[k] = impulse;
      totalNormalImpulse += impulse;
      totalTwistLimit += c.leverArm[k] * impulse;

      let Pn = delta * normal;
      vA = vA - mA * Pn;
      wA = wA - mulMV(iA, crossv(rA, Pn));
      vB = vB + mB * Pn;
      wB = wB + mulMV(iB, crossv(rB, Pn));
    }
    if (P.p_frictionAnchors != 0) {
      var twist: f32;
      let slip = anchorSlip(c, dp, dqA, dqB, normal, &twist);
      solveFriction(&c, normal, c.normal.w, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, &vA, &wA, &vB, &wB,
                    true, soft, dotv(slip, v3(c.tangent1)), dotv(slip, v3(c.tangent2)), twist);
    } else if (P.p_pushPassFriction != 0) {
      solveFriction(&c, normal, c.normal.w, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, &vA, &wA, &vB, &wB,
                    false, soft, 0.0, 0.0, 0.0);
    }
    if (P.p_splitPush != 0) {
      if (mA != 0.0) {
        pushVelocities[2 * a] = f4(vpA, 0.0);
        pushVelocities[2 * a + 1] = f4(wpA, 0.0);
      }
      if (mB != 0.0) {
        pushVelocities[2 * b] = f4(vpB, 0.0);
        pushVelocities[2 * b + 1] = f4(wpB, 0.0);
      }
    }
  } else if (PASS_TYPE == PASS_RELAX) {
    let friction = c.normal.w;
    var totalNormalImpulse = 0.0;
    var totalTwistLimit = 0.0;
    for (var k = 0; k < pointCount; k++) {
      let rA = v3(c.rA[k]);
      let rB = v3(c.rB[k]);
      let ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
      let s = dotv(ds, normal) + c.rA[k].w;
      let velocityBias = select(0.0, s * P.p_invH, s > 0.0);

      let vn = dotv((vB + crossv(wB, rB)) - (vA + crossv(wA, rA)), normal);
      let old = c.normalImpulse[k];
      var delta = -c.rB[k].w * (vn + velocityBias);
      let impulse = max(old + delta, 0.0);
      delta = impulse - old;
      c.normalImpulse[k] = impulse;
      if (P.p_deferNormalImpulseAccumulation == 0) {
        c.totalNormalImpulse[k] = c.totalNormalImpulse[k] + impulse;
      }
      totalNormalImpulse += impulse;
      totalTwistLimit += c.leverArm[k] * impulse;

      let Pn = delta * normal;
      vA = vA - mA * Pn;
      wA = wA - mulMV(iA, crossv(rA, Pn));
      vB = vB + mB * Pn;
      wB = wB + mulMV(iB, crossv(rB, Pn));
    }

    solveFriction(&c, normal, friction, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, &vA, &wA, &vB, &wB, false,
                  contactSoftness(), 0.0, 0.0, 0.0);
  }

  // Accumulators changed only in these fields.
  constraints[idx].normalImpulse = c.normalImpulse;
  constraints[idx].totalNormalImpulse = c.totalNormalImpulse;
  constraints[idx].restitutionImpulse = c.restitutionImpulse;
  constraints[idx].friction = c.friction;
  constraints[idx].centerA.w = c.centerA.w;
  constraints[idx].pushImpulse = c.pushImpulse;
  if (PASS_TYPE == PASS_PUSH && P.p_frictionAnchors != 0) {
    constraints[idx].anchor = c.anchor;
    constraints[idx].anchorImpulse = c.anchorImpulse;
  }

  // Static bodies stay at rest.
  if (mA != 0.0) {
    states[a].v = f4(vA, 0.0);
    states[a].w = f4(wA, 0.0);
  }
  if (mB != 0.0) {
    states[b].v = f4(vB, 0.0);
    states[b].w = f4(wB, 0.0);
  }
}

var<workgroup> cellCount: u32;
var<workgroup> cellBatches: i32;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let lIdx = i32(lid.x);
  let wgIdx = i32(wid.x);
  let colour = P.colour;
  let grid = P.grid;
  if (colour >= 0 && wgIdx >= grid.x * grid.y * grid.z / 8) {
    return;
  }

  let zIdx = (wgIdx / ((grid.x * grid.y) / 4)) * 2 + ((colour & 4) >> 2u);
  let remain = (wgIdx % ((grid.x * grid.y) / 4));
  let yIdx = (remain / (grid.x / 2)) * 2 + ((colour & 2) >> 1u);
  let xIdx = (remain % (grid.x / 2)) * 2 + (colour & 1);
  var cellIdx = xIdx + yIdx * grid.x + zIdx * (grid.x * grid.y);
  if (colour < 0) {
    cellIdx = wgIdx;
  }

  // (gN[cellIdx] and batchSizes[cellIdx], read by one lane and shared uniformly)
  if (lIdx == 0) {
    cellCount = gN[cellIdx];
    cellBatches = batchSizes[cellIdx];
  }
  if (workgroupUniformLoad(&cellCount) == 0u) {
    return;
  }

  let maxBatch = workgroupUniformLoad(&cellBatches);
  let start = i32(gOffsets[cellIdx]);
  let end = start + i32(gN[cellIdx]);

  var idx = start + lIdx;
  for (var batch = 0; batch < maxBatch; batch++) {
    for (; idx < end && constraints[idx].batch == batch; idx += kSolveWidth) {
      solveManifold(idx);
    }
    storageBarrier();   // __syncwarp()
  }
}

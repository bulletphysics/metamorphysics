// hand_task.cu lines 714-849 in WGSL: k_substep. (after hand_common.wgsl)
//
// The self-collision pass (231 pairs, one world a thread, as on CUDA) is most of this kernel's time: ~165 us at
// N = 64 on an RTX 5090 (~2 us without it), latency-bound with few worlds.

// the hull (CUDA's const Hull* H = hulls_sc + (b - NSC)): hulls[hc]
fn H_link() -> i32 { return hulls[hc].link; }
fn H_nf() -> i32 { return hulls[hc].nf; }
fn H_center() -> vec3f { return hulls[hc].center; }
fn H_radius() -> f32 { return hulls[hc].radius; }
fn H_fn(f: i32) -> vec4f { return hulls[hc].fn_[f]; }

// before a sub-step: gravity (the cube's velocity; the hand's feedforward torques); at a world step's first sub-step,
// the actuators' torques and the joint velocities before the step
@compute @workgroup_size(64)
fn k_substep(@builtin(global_invocation_id) gid: vec3u) {
  let N = U.N; let i = i32(gid.x);
  let first = U.first;
  if (i >= N) { return; }
  let g = v3(TF[B_grav(i)], TF[B_grav(N + i)], TF[B_grav(2 * N + i)]);
  let h = M.h;
  for (var k = 0; k < 3; k++) { Sset(M.row_cqd + 3 + k, i, S(M.row_cqd + 3 + k, i) + comp(g, k) * h); }
  var q: array<f32, NJ>;
  var tau: array<f32, NJ>;
  for (var j = 0; j < NJ; j++) {
    q[j] = S(M.row_q + j, i);
    tau[j] = 0.0f;
  }
  if (first != 0) {
    for (var j = 0; j < NJ; j++) {
      let qd = S(M.row_qd + j, i);
      let target_ = ph[B_control((M.row_tgt + j) * N + i)];
      let t = TF[B_kp(j * N + i)] * (target_ - q[j]) - TF[B_kd(j * N + i)] * qd;
      TF[B_tau(j * N + i)] = min(max(t, -M.effort[j]), M.effort[j]);
      TF[B_qd_before(j * N + i)] = qd;
    }
  }
  let sc = i32(P_[p_self_collision]);
  if (P_[p_gravity_hand] != 0.0f || sc > 0) {
    var Pl: array<vec3f, NL>;
    var Rl: array<M3, NL>;
    fk_all(&q, &Pl, &Rl);
    if (P_[p_gravity_hand] != 0.0f) {
      for (var l = 1; l < NL; l++) {
        if (M.mass[l] <= 0.0f) { continue; }
        let c = Pl[l] + mulv(Rl[l], vload(M.com[l]));
        let F = g * M.mass[l];
        for (var k = l; k > 0; k = M.parent[k]) {
          let j = M.joint[k];
          if (j < 0) { continue; }
          tau[j] += dot3(mulv(Rl[k], vload(M.axis[k])), cross3(c - Pl[k], F));
        }
      }
    }
    if (sc > 0) {
      // self-collision: penalty forces f = max(0, k depth - c v_n) at the pairs' deepest points, as joint torques
      var qd: array<f32, NJ>;
      for (var j = 0; j < NJ; j++) { qd[j] = S(M.row_qd + j, i); }
      var c0: array<vec3f, NSC>;
      var c1: array<vec3f, NSC>;
      var cm: array<vec3f, NSC>;
      for (var k = 0; k < NSC; k++) {
        let l = M.cap_link[k];
        c0[k] = Pl[l] + mulv(Rl[l], vload(M.cap_p0[k]));
        c1[k] = Pl[l] + mulv(Rl[l], vload(M.cap_p1[k]));
        cm[k] = (c0[k] + c1[k]) * 0.5f;
      }
      // (the bounding spheres' tests: a 0.1 mm allowance, so they only skip pairs the exact tests would)
      const SLACK = 1e-4f;
      let ks = P_[p_sc_stiffness]; let cs = P_[p_sc_damping]; let thr = P_[p_contact_threshold];
      var mask = 0;
      for (var p = 0; p < M.n_pairs; p++) {
        let a = pair_a(p); let b = pair_b(p);
        let ra = M.cap_r[a];
        var n: vec3f;
        var x: vec3f;
        var depth: f32;
        var lb: i32;
        if (b < NSC) {
          let rb = M.cap_r[b];
          // (a bounding check: the capsules' spheres)
          let reach = M.cap_reach[a] + M.cap_reach[b] + SLACK;
          let dm = cm[a] - cm[b];
          if (dot3(dm, dm) > reach * reach) { continue; }
          let pp = closest_segments(c0[a], c1[a], c0[b], c1[b]);
          let pa = pp[0]; let pb = pp[1];
          let d = pa - pb;
          let dist = norm3(d);
          depth = ra + rb - dist;
          if (depth <= 0.0f) { continue; }
          n = select(v3(0.0f, 0.0f, 1.0f), d * (1.0f / dist), dist > 1e-9f);
          x = (pa - n * ra + pb + n * rb) * 0.5f;
          lb = M.cap_link[b];
        } else {
          // a hull of the fixed base (the palm, the mount): the capsule's axis samples against its planes
          // (const Hull* H = hulls_sc + (b - NSC))
          hc = b - NSC;
          lb = H_link();
          let RB = Rl[lb];
          let PB = Pl[lb];
          {  // (a bounding check: the capsule's sphere and the hull's; else no sample is near the hull)
            let dh = cm[a] - (PB + mulv(RB, H_center()));
            let reach = M.cap_reach[a] + H_radius() + SLACK;
            if (dot3(dh, dh) > reach * reach) { continue; }
          }
          depth = 0.0f;
          for (var sidx = 0; sidx < 5; sidx++) {
            let xw = c0[a] + (c1[a] - c0[a]) * (0.25f * f32(sidx));
            let xl = mulTv(RB, xw - PB);
            let dh = xl - H_center();
            if (dot3(dh, dh) > (H_radius() + ra) * (H_radius() + ra)) { continue; }
            var best = -1e30f;
            var bf = 0;
            for (var f = 0; f < H_nf(); f++) {
              let fnf = H_fn(f);
              let dd = dot3(fnf.xyz, xl) - fnf.w;
              if (dd > best) { best = dd; bf = f; }
            }
            let dep = ra - best;
            if (dep > depth) {
              depth = dep;
              n = mulv(RB, H_fn(bf).xyz);
              x = xw - n * (ra - 0.5f * dep);
            }
          }
          if (depth <= 0.0f) { continue; }
        }
        let la = M.cap_link[a];
        let vr = point_velocity(la, x, &Pl, &Rl, &qd) - point_velocity(lb, x, &Pl, &Rl, &qd);
        let f = max(ks * depth - cs * dot3(vr, n), 0.0f);
        if (f > thr) {
          mask |= 1 << u32(a);
          if (b < NSC) { mask |= 1 << u32(b); }
        }
        if (sc < 2) { continue; }
        let F = n * f;
        for (var k = la; k > 0; k = M.parent[k]) {
          let j = M.joint[k];
          if (j >= 0) { tau[j] += dot3(mulv(Rl[k], vload(M.axis[k])), cross3(x - Pl[k], F)); }
        }
        for (var k = lb; k > 0; k = M.parent[k]) {
          let j = M.joint[k];
          if (j >= 0) { tau[j] -= dot3(mulv(Rl[k], vload(M.axis[k])), cross3(x - Pl[k], F)); }
        }
      }
      TI[B_sc_mask(i)] = mask;
    }
  }
  for (var j = 0; j < NJ; j++) { ph[B_control((M.row_tau + j) * N + i)] = tau[j]; }
}

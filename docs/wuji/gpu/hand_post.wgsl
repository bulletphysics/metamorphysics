// hand_task.cu lines 851-1466 in WGSL: k_pre, k_post1, k_cur, the resets, the command, the disturbance, the
// observations, k_post2, k_startup, k_reset_mask. (after hand_common.wgsl) k_begin_iter and k_end_iter (training
// only) are not ported.

@compute @workgroup_size(128)
fn k_pre(@builtin(global_invocation_id) gid: vec3u) {
  let N = U.N; let i = i32(gid.x);
  if (i >= N) { return; }
  let warm = TI[B_ep_len(i)] < i32(P_[p_warmup_steps]);
  let alpha = P_[p_ema_alpha]; let scale = P_[p_action_scale];
  for (var j = 0; j < NJ; j++) {
    let k = j * N + i;
    let a = TF[B_actions(i * U.AR + j)];
    TF[B_prev_act(k)] = TF[B_act(k)];
    TF[B_act(k)] = a;
    let raw = min(max(M.q0[j] + min(max(a, -1.0f), 1.0f) * scale, M.soft_lo[j]), M.soft_hi[j]);
    let sm = alpha * raw + (1.0f - alpha) * TF[B_proc(k)];
    let pr = select(sm, M.q0[j], warm);
    TF[B_proc(k)] = pr;
    ph[B_control((M.row_tgt + j) * N + i)] = pr - TF[B_bias(k)];
  }
}

fn norm_joint(j: i32, x: f32) -> f32 {
  let c = 0.5f * (M.soft_lo[j] + M.soft_hi[j]); let hr = 0.5f * (M.soft_hi[j] - M.soft_lo[j]);
  return min(max((x - c) / (hr + 1e-6f), -1.0f), 1.0f);
}

fn slot_force(c: i32, i: i32) -> f32 {
  var s = 0.0f;
  for (var k = 0; k < M.P; k++) { s += ph[B_impulses((M.slot_i[c] + k) * U.N + i)]; }
  return s / M.h;
}

// the tag's pose in the hand frame (the mount is the fixed base)
fn tag_pose() -> Pose {  // (p, and q as a matrix's quaternion: tag_q is returned by tag_q())
  var r: Pose;
  let mq = vec4f(M.mount_q[0], M.mount_q[1], M.mount_q[2], M.mount_q[3]);
  r.p = vload(M.mount_pos) + qrot(mq, vload(M.tag_pos));
  return r;
}
fn tag_q() -> vec4f {
  let mq = vec4f(M.mount_q[0], M.mount_q[1], M.mount_q[2], M.mount_q[3]);
  return qmul(mq, vec4f(M.tag_q[0], M.tag_q[1], M.tag_q[2], M.tag_q[3]));
}

// k_post1's warp reductions (warp_add) as a workgroup's: each thread's values in wg_red, summed by one thread per
// value, added to the log or cur with a compare-exchange loop; __any_sync as a workgroup flag
const NRED = 1 + NR + NM + NCMD + 9;   // L_RESETS, L_REW, L_MET, L_CMD; cur's C_N .. C_EARLY
var<workgroup> wg_flag: atomic<u32>;
var<workgroup> wg_any: u32;
var<workgroup> wg_red: array<f32, NRED * 64>;

@compute @workgroup_size(64)
fn k_post1(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  let N = U.N; let i = i32(gid.x);
  let t = U.t;
  let live = i < N;
  let ii = select(0, i, live);
  let dt = M.step_dt;
  var q: array<f32, NJ>;
  var qd: array<f32, NJ>;
  var bad = false;
  for (var j = 0; j < NJ; j++) {
    q[j] = S(M.row_q + j, ii);
    qd[j] = S(M.row_qd + j, ii);
    bad = bad || !isfinite_(q[j]) || !isfinite_(qd[j]);
  }
  for (var r = 0; r < 13; r++) { bad = bad || !isfinite_(S(select(M.row_cqd + r - 7, M.row_cq + r, r < 7), ii)); }
  let len = TI[B_ep_len(ii)] + 1;
  if (live) { TI[B_ep_len(i)] = len; }
  // terminations (cage_drop reads the counter of the previous step's reward)
  let time_out = len >= i32(P_[p_episode_steps]);
  let drop = TF[B_cage(ii)] >= P_[p_cage_max_outside];
  let terminated = drop || bad;
  let done = time_out || terminated;
  // the kinematics
  var Pl: array<vec3f, NL>;
  var Rl: array<M3, NL>;
  if (bad) {
    for (var j = 0; j < NJ; j++) { q[j] = 0.0f; qd[j] = 0.0f; }
  }
  fk_all(&q, &Pl, &Rl);
  var cb = cube_state(ii);
  if (bad) { cb.q = vec4f(0, 0, 0, 1); cb.com = Pl[M.palm]; cb.c = cb.com; cb.w = v3(0, 0, 0); cb.v = cb.w; cb.R = qmat(cb.q); }
  let v_link = cb.v + cross3(cb.w, cb.c - cb.com);
  // contacts (the last sub-step's normal impulses)
  let thr = P_[p_contact_threshold];
  var tip_found: array<bool, NFG>;
  var n_tip = 0;
  for (var f = 0; f < NFG; f++) {
    tip_found[f] = slot_force(M.tip_cols[f][0], ii) > thr || slot_force(M.tip_cols[f][1], ii) > thr;
    n_tip += i32(tip_found[f]);
  }
  var palm_found = false;
  var distal_found = false;
  for (var k = 0; k < M.n_palm; k++) { palm_found = palm_found || slot_force(M.grp_palm[k], ii) > thr; }
  for (var k = 0; k < M.n_distal; k++) { distal_found = distal_found || slot_force(M.grp_distal[k], ii) > thr; }
  // (finger bodies in self-contact)
  let n_self = select(0, i32(countOneBits(u32(TI[B_sc_mask(ii)]))), P_[p_self_collision] > 0.0f);
  // rewards
  let goal = vec4f(TF[B_goal(ii)], TF[B_goal(N + ii)], TF[B_goal(2 * N + ii)], TF[B_goal(3 * N + ii)]);
  let err = quat_err(cb.q, goal);
  let bound = P_[p_align_bound];
  var r: array<f32, NR>;
  r[0] = select(max(1.0f - (err - bound) / P_[p_align_margin], 0.0f), 1.0f, err <= bound);
  var pose = 0.0f; var hf = 0.0f; var torq = 0.0f; var sat = 0.0f; var acc = 0.0f; var vel2 = 0.0f;
  var dlt = 0.0f; var jrk = 0.0f;
  let age = TI[B_hf_age(ii)];
  let rs = done;  // (the jerk metric zeroes its cached delta where the env resets this step)
  for (var j = 0; j < NJ; j++) {
    let k = j * N + ii;
    let d = q[j] - M.q0[j];
    pose += d * d;
    let c = TF[B_proc(k)]; let c1 = TF[B_c1(k)]; let c2 = TF[B_c2(k)];
    let jk = c - 2.0f * c1 + c2;
    hf += jk * jk;
    if (live) { TF[B_c2(k)] = c1; TF[B_c1(k)] = c; }
    let tq = TF[B_tau(k)];
    torq += tq * tq;
    sat += select(0.0f, 1.0f, abs(tq) > 0.9f * M.effort[j]);
    let a = (qd[j] - TF[B_qd_before(k)]) / M.physics_dt;
    acc += a * a;
    vel2 += qd[j] * qd[j];
    let da = TF[B_act(k)] - TF[B_prev_act(k)];
    dlt += da * da;
    let pd = select(TF[B_jerk_prev(k)], 0.0f, rs);
    jrk += (da - pd) * (da - pd);
    if (live) { TF[B_jerk_prev(k)] = da; }
  }
  r[1] = pose;
  r[2] = select(0.0f, hf, age >= 2);
  if (live) { TI[B_hf_age(i)] = age + 1; }
  r[3] = torq;
  var slide = 0.0f;
  for (var f = 0; f < NFG; f++) {
    if (!tip_found[f]) { continue; }
    let l = M.tip_site[f];
    let vt = point_velocity(l, Pl[l], &Pl, &Rl, &qd);
    slide += norm3(vt - v_link);
  }
  r[4] = slide;
  // the cage: the palm and the finger links in the palm's frame
  let pp = Pl[M.palm];
  let PR = Rl[M.palm];
  var lo = v3(1e30f, 1e30f, 1e30f);
  var hi = v3(-1e30f, -1e30f, -1e30f);
  for (var k = 0; k < NCAGE; k++) {
    let x = mulTv(PR, Pl[M.cage[k]] - pp);
    lo = v3(min(lo.x, x.x), min(lo.y, x.y), min(lo.z, x.z));
    hi = v3(max(hi.x, x.x), max(hi.y, x.y), max(hi.z, x.z));
  }
  let cm = P_[p_cage_margin];
  let up_hi = hi.y + P_[p_cage_up_margin];
  lo = lo - v3(cm, cm, cm);
  hi = hi + v3(cm, cm, cm);
  hi.y = up_hi;
  let xc = mulTv(PR, cb.c - pp);
  let esc = max(lo.x - xc.x, 0.0f) + max(lo.y - xc.y, 0.0f) + max(lo.z - xc.z, 0.0f) +
            max(xc.x - hi.x, 0.0f) + max(xc.y - hi.y, 0.0f) + max(xc.z - hi.z, 0.0f);
  let outside = esc > 0.0f;
  var counter = TF[B_cage(ii)];
  counter = select(max(counter - P_[p_cage_decay], 0.0f), counter + 1.0f, outside);
  counter = min(counter, P_[p_cage_max_count]);
  if (live) { TF[B_cage(i)] = counter; }
  r[5] = select(0.0f, counter / max(P_[p_cage_max_outside], 1.0f) * P_[p_cage_drop_scale], outside);
  r[6] = f32(n_self);
  r[7] = select(0.0f, f32(TI[B_rhold_snap(ii)]), TI[B_inwin(ii)] != 0 && TI[B_within(ii)] != 0);
  r[8] = select(0.0f, 1.0f, !palm_found && distal_found);
  var reward = 0.0f;
  let w = array<f32, NR>(P_[p_w_orientation_alignment], P_[p_w_hand_pose], P_[p_w_action_hf], P_[p_w_torque],
                         P_[p_w_tip_slide], P_[p_w_cage_escape], P_[p_w_finger_collision], P_[p_w_hold_escalation],
                         P_[p_w_palm_detach]);
  var rsum: array<f32, NR>;
  for (var k = 0; k < NR; k++) {
    let v = r[k] * w[k] * dt;
    reward += v;
    rsum[k] = TF[B_rew_sum(k * N + ii)] + v;
    if (live) { TF[B_rew_sum(k * N + i)] = rsum[k]; }
  }
  if (!isfinite_(reward)) { reward = 0.0f; }
  // the episode metrics (ReorientMetrics, after the rewards)
  var m: array<f32, NM>;
  m[0] = sqrt(dlt / f32(NJ));
  m[1] = sqrt(jrk / f32(NJ));
  m[2] = select(0.0f, 1.0f, counter > 0.0f);
  m[3] = f32(n_tip);
  m[4] = sat / f32(NJ);
  m[5] = sqrt(acc / f32(NJ));
  m[6] = sqrt(vel2 / f32(NJ));
  m[7] = xc.y;
  m[8] = select(0.0f, 1.0f, n_self > 0);
  m[9] = r[8];
  m[10] = f32(len);
  m[11] = f32(TI[B_gtimer(ii)]);
  m[12] = f32(TI[B_greach(ii)]);
  let cnt = TF[B_met_cnt(ii)] + 1.0f;
  var msum: array<f32, NM>;
  for (var k = 0; k < NM; k++) {
    msum[k] = TF[B_met_sum(k * N + ii)] + select(0.0f, m[k], isfinite_(m[k]));
    if (live) { TF[B_met_sum(k * N + i)] = msum[k]; }
  }
  if (live) { TF[B_met_cnt(i)] = cnt; }
  // outputs for the learner, the logger's episode returns
  if (live) {
    TF[B_reward(i)] = reward;
    TI[B_done(i)] = i32(done);
    TI[B_time_out(i)] = i32(time_out);
    let er = TF[B_ep_ret(i)] + reward; let el = TF[B_ep_steps(i)] + 1.0f;
    if (done) {
      let slot = i32(atomicAdd(&G[G_RING_HEAD], 1u)) % RING;
      G_set_f32(G_RING + slot, er);
      G_set_f32(G_RING + RING + slot, el);
      TF[B_ep_ret(i)] = 0.0f;
      TF[B_ep_steps(i)] = 0.0f;
    } else {
      TF[B_ep_ret(i)] = er;
      TF[B_ep_steps(i)] = el;
    }
  }
  // the logger's and the curriculum's sums over the worlds that reset now
  let dl = live && done;
  // (__any_sync(0xffffffffu, dl): over the workgroup)
  if (dl) { atomicOr(&wg_flag, 1u); }
  workgroupBarrier();
  if (lane == 0u) { wg_any = atomicLoad(&wg_flag); }
  if (workgroupUniformLoad(&wg_any) != 0u) {
    let lg = G_LOG + (i32(atomicLoad(&G[G_ITER]) % u32(U.K)) * U.T + t) * L_N;
    let one = select(0.0f, 1.0f, dl);
    var red: array<f32, NRED>;
    red[0] = one;                                                                   // lg + L_RESETS
    for (var k = 0; k < NR; k++) { red[1 + k] = select(0.0f, rsum[k], dl); }       // lg + L_REW + k
    for (var k = 0; k < NM; k++) { red[1 + NR + k] = select(0.0f, msum[k] / max(cnt, 1.0f), dl); }  // lg + L_MET + k
    // the command's metrics, as its last update left them
    let cmd = array<f32, NCMD>(f32(TI[B_greach(ii)]), TF[B_ori_err(ii)], f32(TI[B_hold(ii)]), f32(TI[B_gtimer(ii)]),
                               f32(TI[B_inwin(ii)]), f32(TI[B_wtimer(ii)]));
    for (var k = 0; k < NCMD; k++) { red[1 + NR + NM + k] = select(0.0f, cmd[k], dl); }  // lg + L_CMD + k
    // the curriculum (before the reset: this episode's length and termination)
    let grc = f32(TI[B_greach(ii)]);
    let succ = grc >= P_[p_cur_count_threshold];
    let steps = f32(len);
    let tgt = max(P_[p_cur_target_steps], 1.0f);
    let prog = min(max(steps / tgt, 0.0f), 1.0f);
    let reached = steps >= tgt;
    let early = terminated && !reached;
    // (CUDA: in double)
    let adelta = select(0.0f, P_[p_cur_inc_rate], reached) -
                 select(0.0f, pow(1.0f - prog, P_[p_cur_drop_gamma]) * P_[p_cur_dec_rate], early);
    let c0 = 1 + NR + NM + NCMD;
    red[c0 + 0] = select(0.0f, 1.0f, dl);                         // cur + C_N
    red[c0 + 1] = select(0.0f, select(-1.0f, 1.0f, succ), dl);    // cur + C_SDELTA
    red[c0 + 2] = select(0.0f, grc, dl);                          // cur + C_GRC
    red[c0 + 3] = select(0.0f, 1.0f, dl && succ);                 // cur + C_SCOUNT
    red[c0 + 4] = select(0.0f, adelta, dl);                       // cur + C_ADELTA
    red[c0 + 5] = select(0.0f, steps, dl);                        // cur + C_STEPS
    red[c0 + 6] = select(0.0f, prog, dl);                         // cur + C_PROG
    red[c0 + 7] = select(0.0f, 1.0f, dl && reached);              // cur + C_REACHED
    red[c0 + 8] = select(0.0f, 1.0f, dl && early);                // cur + C_EARLY
    for (var k = 0; k < NRED; k++) { wg_red[k * 64 + i32(lane)] = red[k]; }
    workgroupBarrier();
    if (i32(lane) < NRED) {
      let k = i32(lane);
      var s = 0.0f;
      for (var l = 0; l < 64; l++) { s += wg_red[k * 64 + l]; }
      var dst = G_CUR + C_N + (k - c0);
      if (k < 1 + NR + NM) { dst = lg + k; }                      // (L_RESETS, L_REW, L_MET are adjacent)
      else if (k < c0) { dst = lg + L_CMD + (k - 1 - NR - NM); }
      if (s != 0.0f) { G_add_f32(dst, s); }
    }
    if (dl) {  // the last episodes' terminations
      let bits = select(0, 1, time_out) | select(0, 2, drop) | select(0, 4, bad);
      let old = TI[B_last_term(i)];
      for (var k = 0; k < NT; k++) {
        let ob = (old >> u32(k)) & 1; let nbit = (bits >> u32(k)) & 1;
        if (ob != nbit) { atomicAdd(&G[G_TERM + k], u32(nbit - ob)); }
      }
      TI[B_last_term(i)] = bits;
    }
  }
}

fn linear_progress(counter: vec2u) -> f32 {
  let total = max(P_[p_max_common_steps], 1.0f);
  let step = u64_to_f32(counter); let warm = P_[p_pert_warmup_frac] * total; let ramp = P_[p_pert_rampup_frac] * total;
  if (step <= warm) { return 0.0f; }
  if (step >= ramp) { return 1.0f; }
  return (step - warm) / max(ramp - warm, 1.0f);
}

@compute @workgroup_size(1)
fn k_cur() {
  // (double* c = B.cur: G_CUR + k, as f32)
  let lg = G_LOG + (i32(atomicLoad(&G[G_ITER]) % u32(U.K)) * U.T + U.t) * L_N;
  let cnt = add64(G_counter(), vec2u(1u, 0u));   // (*B.counter += 1ull)
  atomicStore(&G[G_COUNTER], cnt.x);
  atomicStore(&G[G_COUNTER + 1], cnt.y);
  let n = G_f32(G_CUR + C_N);
  for (var k = 0; k < NT; k++) { G_set_f32(lg + L_TERM + k, f32(bitcast<i32>(atomicLoad(&G[G_TERM + k]))) / f32(U.N)); }
  if (n > 0.0f) {
    if (P_[p_cur_enabled] != 0.0f) {
      let sdelta = G_f32(G_CUR + C_SDELTA) * P_[p_cur_delta_per_loop] / f32(U.N);
      G_set_f32(G_CUR + C_SUCC, max(min(G_f32(G_CUR + C_SUCC) + sdelta, 1.0f), 0.0f));
      let adelta = G_f32(G_CUR + C_ADELTA) / f32(U.N);
      G_set_f32(G_CUR + C_ADAPT, max(min(G_f32(G_CUR + C_ADAPT) + adelta, 1.0f), P_[p_cur_min_scale]));
      G_set_f32(lg + L_CUR_S + 0, G_f32(G_CUR + C_SUCC));
      G_set_f32(lg + L_CUR_S + 1, G_f32(G_CUR + C_GRC) / n);
      G_set_f32(lg + L_CUR_S + 2, G_f32(G_CUR + C_SCOUNT) / n);
      G_set_f32(lg + L_CUR_S + 3, sdelta);
      G_set_f32(lg + L_CUR_A + 0, G_f32(G_CUR + C_ADAPT));
      G_set_f32(lg + L_CUR_A + 1, G_f32(G_CUR + C_STEPS) / n);
      G_set_f32(lg + L_CUR_A + 2, G_f32(G_CUR + C_PROG) / n);
      G_set_f32(lg + L_CUR_A + 3, G_f32(G_CUR + C_REACHED) / n);
      G_set_f32(lg + L_CUR_A + 4, G_f32(G_CUR + C_EARLY) / n);
      G_set_f32(lg + L_CUR_A + 5, adelta);
    }
  }
  for (var k = C_N; k < C_NUM; k++) { G_set_f32(G_CUR + k, 0.0f); }
}

// --- resets and observations
fn reset_world(i: i32, counter: vec2u, full: bool) {
  let N = U.N;
  var rng = rng_new(i, counter, R_RESET);
  // the root's pitch about the world's y axis through the mount
  let th = rng_uniform2(&rng, P_[p_pitch_lo], P_[p_pitch_hi]);
  let tilt = vec4f(0.0f, sinf_(0.5f * th), 0.0f, cosf_(0.5f * th));
  TF[B_tilt(i)] = tilt.x; TF[B_tilt(N + i)] = tilt.y; TF[B_tilt(2 * N + i)] = tilt.z; TF[B_tilt(3 * N + i)] = tilt.w;
  let g = qrotinv(tilt, v3(0.0f, 0.0f, -P_[p_gravity]));
  TF[B_grav(i)] = g.x; TF[B_grav(N + i)] = g.y; TF[B_grav(2 * N + i)] = g.z;
  // the joints: the default pose plus offsets, within the soft limits, at rest
  for (var j = 0; j < NJ; j++) {
    let lo = M.reset_lo[j]; let hi = M.reset_hi[j];
    var o = lo;
    if (hi > lo) { o = rng_uniform2(&rng, lo, hi); }
    let x = M.q0[j] + o;
    Sset(M.row_q + j, i, min(max(x, M.soft_lo[j]), M.soft_hi[j]));
    Sset(M.row_qd + j, i, 0.0f);
  }
  // the cube: at its world spawn point (with noise), a uniformly random orientation, at rest
  let pn = P_[p_cube_pos_noise];
  let nx = rng_uniform2(&rng, -pn, pn); let ny = rng_uniform2(&rng, -pn, pn); let nz = rng_uniform2(&rng, -pn, pn);
  let pw = vload(M.cube_init_pos) + v3(nx, ny, nz);
  let mo = vload(M.mount_pos);
  let pc = mo + qrotinv(tilt, pw - mo);
  let cq = rng_rotation(&rng);
  let off = v3(TF[B_ccom(i)], TF[B_ccom(N + i)], TF[B_ccom(2 * N + i)]);
  let com = pc + qrot(cq, off);
  Sset(M.row_cq + 0, i, cq.x); Sset(M.row_cq + 1, i, cq.y);
  Sset(M.row_cq + 2, i, cq.z); Sset(M.row_cq + 3, i, cq.w);
  Sset(M.row_cq + 4, i, com.x); Sset(M.row_cq + 5, i, com.y); Sset(M.row_cq + 6, i, com.z);
  for (var k = 0; k < 6; k++) { Sset(M.row_cqd + k, i, 0.0f); }
  // the contacts' warm start, the slots' points
  for (var c = 0; c < NH; c++) {
    for (var k = 0; k < M.P + 3; k++) { ph[B_impulses((M.slot_i[c] + k) * N + i)] = 0.0f; }
    for (var k = 0; k < M.P; k++) { ph[B_contacts((M.slot_c[c] + 4 + 8 * k + 7) * N + i)] = 0.0f; }
  }
  // the action term, the reward terms' state, the metrics, the disturbance caches and timer, the history
  for (var j = 0; j < NJ; j++) {
    let k = j * N + i;
    TF[B_act(k)] = 0.0f;
    TF[B_prev_act(k)] = 0.0f;
    TF[B_proc(k)] = M.q0[j];
    TF[B_c1(k)] = 0.0f;
    TF[B_c2(k)] = 0.0f;
    ph[B_control((M.row_tgt + j) * N + i)] = M.q0[j] - TF[B_bias(k)];
    if (full) { TF[B_jerk_prev(k)] = 0.0f; TF[B_tau(k)] = 0.0f; TF[B_qd_before(k)] = 0.0f; }
  }
  TI[B_hf_age(i)] = 0;
  TF[B_cage(i)] = 0.0f;
  for (var k = 0; k < NR; k++) { TF[B_rew_sum(k * N + i)] = 0.0f; }
  for (var k = 0; k < NM; k++) { TF[B_met_sum(k * N + i)] = 0.0f; }
  TF[B_met_cnt(i)] = 0.0f;
  for (var k = 0; k < 3; k++) { TF[B_pert_dir(k * N + i)] = 0.0f; }
  for (var k = 0; k < 6; k++) { TF[B_pert_vel(k * N + i)] = 0.0f; }
  TF[B_pert_left(i)] = rng_uniform2(&rng, P_[p_pert_interval_lo], P_[p_pert_interval_hi]);
  TI[B_pushes(i)] = 0;
  TI[B_sc_mask(i)] = 0;
  TI[B_ep_len(i)] = 0;
  // the command: a new goal, uniform in the tag's frame, and its counters
  let tq = tag_q();
  let gq = qmul(tq, rng_rotation(&rng));
  TF[B_goal(i)] = gq.x; TF[B_goal(N + i)] = gq.y; TF[B_goal(2 * N + i)] = gq.z; TF[B_goal(3 * N + i)] = gq.w;
  TI[B_hold(i)] = 0; TI[B_gtimer(i)] = 0; TI[B_greach(i)] = 0; TI[B_wtimer(i)] = 0; TI[B_rwtimer(i)] = 0;
  TI[B_rhold(i)] = 0; TI[B_rhold_snap(i)] = 0;
  TI[B_inwin(i)] = 0; TI[B_within(i)] = 0;
  TF[B_ori_err(i)] = 0.0f;
}

fn command_update(i: i32, counter: vec2u) {
  let N = U.N;
  let cb = cube_state(i);
  var goal = vec4f(TF[B_goal(i)], TF[B_goal(N + i)], TF[B_goal(2 * N + i)], TF[B_goal(3 * N + i)]);
  var gt = TI[B_gtimer(i)] + 1;
  let err = quat_err(cb.q, goal);
  let within = err < P_[p_success_threshold];
  let appr = TI[B_inwin(i)] == 0;
  var hold = TI[B_hold(i)];
  hold = select(select(hold, 0, appr), hold + 1, appr && within);
  let just = appr && hold >= i32(P_[p_success_hold_steps]);
  var inwin = TI[B_inwin(i)] != 0 || just;
  var wt = select(TI[B_wtimer(i)], 0, just);
  if (just) { hold = 0; }
  TI[B_greach(i)] += select(0, 1, just);
  if (inwin) { wt += 1; }
  var rh = select(TI[B_rhold(i)], TI[B_rhold(i)] + 1, inwin && within);
  if (just) { rh = 0; }
  let sw = inwin && wt >= i32(P_[p_goal_switch_delay]) && gt >= i32(P_[p_min_goal_steps]);
  var metric = err;
  if (sw) {
    var rng = rng_new(i, counter, R_CMD);
    let tq = tag_q();
    goal = qmul(tq, rng_rotation(&rng));
    TF[B_goal(i)] = goal.x; TF[B_goal(N + i)] = goal.y; TF[B_goal(2 * N + i)] = goal.z; TF[B_goal(3 * N + i)] = goal.w;
    metric = quat_err(cb.q, goal);
  }
  TI[B_rwtimer(i)] = wt;
  TI[B_rhold_snap(i)] = rh;
  if (sw) { inwin = false; wt = 0; hold = 0; gt = 0; rh = 0; }
  TI[B_within(i)] = i32(within);
  TI[B_hold(i)] = hold;
  TI[B_gtimer(i)] = gt;
  TI[B_inwin(i)] = i32(inwin);
  TI[B_wtimer(i)] = wt;
  TI[B_rhold(i)] = rh;
  TF[B_ori_err(i)] = metric;
}

fn disturbance(i: i32, counter: vec2u) {
  let N = U.N;
  let left = TF[B_pert_left(i)] - M.step_dt;
  if (left >= 1e-6f) { TF[B_pert_left(i)] = left; return; }
  var rng = rng_new(i, counter, R_PERT);
  TF[B_pert_left(i)] = rng_uniform2(&rng, P_[p_pert_interval_lo], P_[p_pert_interval_hi]);
  if (P_[p_pert_enabled] == 0.0f) { return; }
  for (var k = 0; k < 3; k++) { TF[B_pert_dir(k * N + i)] = 0.0f; }
  for (var k = 0; k < 6; k++) { TF[B_pert_vel(k * N + i)] = 0.0f; }
  if (f32(TI[B_ep_len(i)]) * M.step_dt < P_[p_pert_warmup_time]) { return; }
  let lp = select(1.0f, linear_progress(counter), P_[p_pert_time_ramp] != 0.0f);
  let mn = P_[p_pert_min_speed];
  let cur_max = mn + (P_[p_pert_max_speed] - mn) * lp * G_f32(G_CUR + C_ADAPT);
  let n0 = rng_normal(&rng); let n1 = rng_normal(&rng); let n2 = rng_normal(&rng);
  var d = v3(n0, n1, n2);
  d = d * (1.0f / max(norm3(d), 1e-6f));
  let speed = rng_uniform2(&rng, mn, max(mn, cur_max));
  let vw = d * speed;
  for (var k = 0; k < 3; k++) {
    TF[B_pert_dir(k * N + i)] = comp(d, k);
    TF[B_pert_vel(k * N + i)] = comp(vw, k);
  }
  let tilt = vec4f(TF[B_tilt(i)], TF[B_tilt(N + i)], TF[B_tilt(2 * N + i)], TF[B_tilt(3 * N + i)]);
  let vh = qrotinv(tilt, vw);
  for (var k = 0; k < 3; k++) { Sset(M.row_cqd + 3 + k, i, S(M.row_cqd + 3 + k, i) + comp(vh, k)); }
}

fn rot6d(q: vec4f) -> array<f32, 6> {
  let R = qmat(q);
  var o: array<f32, 6>;
  for (var k = 0; k < 6; k++) { o[k] = R.m[3 + k]; }
  return o;
}

// (observe's term(dst, feat, dim): the 3 history frames of a feature into the observation row)
fn term(dst: i32, feat: i32, dim: i32, i: i32) {
  let N = U.N;
  for (var h = 0; h < 3; h++) {
    for (var k = 0; k < dim; k++) { TF[B_obs(dst + h * dim + k)] = TF[B_hist((h * NFEAT + feat + k) * N + i)]; }
  }
}

// the observations: a history frame appended, then the raw row (the actor's 207, the critic's 413)
fn observe(i: i32, counter: vec2u) {
  let N = U.N;
  var rng = rng_new(i, counter, R_OBS);
  var q: array<f32, NJ>;
  var qd: array<f32, NJ>;
  for (var j = 0; j < NJ; j++) {
    q[j] = S(M.row_q + j, i);
    qd[j] = S(M.row_qd + j, i);
  }
  var Pl: array<vec3f, NL>;
  var Rl: array<M3, NL>;
  fk_all(&q, &Pl, &Rl);
  let cb = cube_state(i);
  let tilt = vec4f(TF[B_tilt(i)], TF[B_tilt(N + i)], TF[B_tilt(2 * N + i)], TF[B_tilt(3 * N + i)]);
  let mo = vload(M.mount_pos);
  let tp = tag_pose().p;
  let tq = tag_q();
  let corrupt = P_[p_corruption] != 0.0f;
  var fr: array<f32, NFEAT>;
  for (var j = 0; j < NJ; j++) {
    let ja = norm_joint(j, q[j]);
    fr[F_JA + j] = ja;
    var nz = 0.0f;
    if (corrupt) { nz = rng_uniform2(&rng, -P_[p_noise_joint], P_[p_noise_joint]); }
    fr[F_JA_N + j] = ja + nz;
    fr[F_QERR + j] = ja - norm_joint(j, TF[B_proc(j * N + i)]);
    fr[F_ACT + j] = TF[B_prev_act(j * N + i)];
    fr[F_QREL + j] = q[j] - M.q0[j];
    fr[F_QD + j] = qd[j];
  }
  let pt = qrotinv(tq, cb.c - tp);
  fr[F_POS] = pt.x; fr[F_POS + 1] = pt.y; fr[F_POS + 2] = pt.z;
  let goal = vec4f(TF[B_goal(i)], TF[B_goal(N + i)], TF[B_goal(2 * N + i)], TF[B_goal(3 * N + i)]);
  let ti = qconj(tq);
  let qe = qmul(qmul(ti, cb.q), qconj(qmul(ti, goal)));
  let o6 = rot6d(qe);
  for (var k = 0; k < 6; k++) { fr[F_ORI + k] = o6[k]; }
  // the actor's: injections (lost tag detections) and noise
  let inj = select(0.0f, P_[p_injection_prob], corrupt);
  let inj_pos = inj > 0.0f && rng_uniform(&rng) < inj;
  for (var k = 0; k < 3; k++) {
    var x = fr[F_POS + k];
    if (inj_pos) { x = rng_uniform2(&rng, -0.5f, 0.5f); }
    var nz = 0.0f;
    if (corrupt) { nz = rng_uniform2(&rng, -P_[p_noise_pos], P_[p_noise_pos]); }
    fr[F_POS_N + k] = x + nz;
  }
  let inj_ori = inj > 0.0f && rng_uniform(&rng) < inj;
  var rnd6: array<f32, 6>;
  if (inj_ori) { rnd6 = rot6d(rng_rotation(&rng)); }
  for (var k = 0; k < 6; k++) {
    let x = select(fr[F_ORI + k], rnd6[k], inj_ori);
    var nz = 0.0f;
    if (corrupt) { nz = P_[p_noise_ori] * rng_normal(&rng); }
    fr[F_ORI_N + k] = x + nz;
  }
  // the fingertips (the distal links' origins) relative to the env origin, less (0, 0, 0.5), x 5
  for (var f = 0; f < NFG; f++) {
    let pw = mo + qrot(tilt, Pl[M.tip_link[f]] - mo);
    fr[F_TIP + 3 * f] = 5.0f * pw.x;
    fr[F_TIP + 3 * f + 1] = 5.0f * pw.y;
    fr[F_TIP + 3 * f + 2] = 5.0f * (pw.z - 0.5f);
  }
  // the history (3 frames, oldest first): a reset world's first frame fills all three
  let pushes = TI[B_pushes(i)];
  for (var f = 0; f < NFEAT; f++) {
    let s0 = B_hist(f * N + i); let s1 = B_hist((NFEAT + f) * N + i); let s2 = B_hist((2 * NFEAT + f) * N + i);
    if (pushes == 0) {
      TF[s0] = fr[f]; TF[s1] = fr[f]; TF[s2] = fr[f];
    } else {
      TF[s0] = TF[s1];
      TF[s1] = TF[s2];
      TF[s2] = fr[f];
    }
  }
  TI[B_pushes(i)] = pushes + 1;
  let o = i * U.OR;   // (float* o = B.obs + i * OR)
  // the actor's
  term(o + 0, F_JA_N, 20, i);
  term(o + 60, F_QERR, 20, i);
  term(o + 120, F_POS_N, 3, i);
  term(o + 129, F_ORI_N, 6, i);
  term(o + 147, F_ACT, 20, i);
  // the critic's
  let c = o + OA;
  term(c + 0, F_JA, 20, i);
  term(c + 60, F_QERR, 20, i);
  term(c + 120, F_POS, 3, i);
  term(c + 129, F_ORI, 6, i);
  term(c + 147, F_ACT, 20, i);
  term(c + 207, F_QREL, 20, i);
  term(c + 267, F_QD, 20, i);
  term(c + 327, F_TIP, 15, i);
  for (var k = 0; k < 3; k++) { TF[B_obs(c + 372 + k)] = fr[F_POS + k]; }
  for (var k = 0; k < 6; k++) { TF[B_obs(c + 375 + k)] = fr[F_ORI + k]; }
  let vl = qrot(tilt, cb.v + cross3(cb.w, cb.c - cb.com));
  let wl = qrot(tilt, cb.w);
  TF[B_obs(c + 381)] = vl.x; TF[B_obs(c + 382)] = vl.y; TF[B_obs(c + 383)] = vl.z;
  TF[B_obs(c + 384)] = wl.x; TF[B_obs(c + 385)] = wl.y; TF[B_obs(c + 386)] = wl.z;
  for (var k = 0; k < 3; k++) { TF[B_obs(c + 387 + k)] = TF[B_pert_dir(k * N + i)]; }
  for (var k = 0; k < 6; k++) { TF[B_obs(c + 390 + k)] = TF[B_pert_vel(k * N + i)]; }
  TF[B_obs(c + 396)] = f32(TI[B_hold(i)]) / max(P_[p_success_hold_steps], 1.0f);
  TF[B_obs(c + 397)] = f32(TI[B_rwtimer(i)]) / max(P_[p_goal_switch_delay], 1.0f);
  TF[B_obs(c + 398)] = f32(TI[B_ep_len(i)]) / P_[p_episode_steps];
  TF[B_obs(c + 399)] = f32(TI[B_greach(i)]);
  TF[B_obs(c + 400)] = min(TF[B_cage(i)] / max(P_[p_cage_max_outside], 1.0f), 1.0f);
  TF[B_obs(c + 401)] = TF[B_fric_ratio(i)];
  TF[B_obs(c + 402)] = TF[B_mass_ratio(i)];
  TF[B_obs(c + 403)] = TF[B_kp_ratio(i)];
  TF[B_obs(c + 404)] = TF[B_kd_ratio(i)];
  TF[B_obs(c + 405)] = 1.0f;
  TF[B_obs(c + 406)] = TF[B_size_ratio(i)];
  let palm = qmul(tilt, mat_quat(Rl[M.palm]));
  let p6 = rot6d(palm);
  for (var k = 0; k < 6; k++) { TF[B_obs(c + 407 + k)] = p6[k]; }
  for (var k = OA + OC; k < U.OR; k++) { TF[B_obs(o + k)] = 0.0f; }
}

@compute @workgroup_size(64)
fn k_post2(@builtin(global_invocation_id) gid: vec3u) {
  let i = i32(gid.x);
  if (i >= U.N) { return; }
  let counter = G_counter();
  if (TI[B_done(i)] != 0) { reset_world(i, counter, false); }
  command_update(i, counter);
  disturbance(i, counter);
  observe(i, counter);
}

// startup: domain randomization, then a reset, the command's first update and the observations (ReorientEnv.reset)
@compute @workgroup_size(64)
fn k_startup(@builtin(global_invocation_id) gid: vec3u) {
  let N = U.N; let i = i32(gid.x);
  if (i >= N) { return; }
  var rng = rng_new(i, vec2u(0u, 0u), R_STARTUP);
  let dr = P_[p_dr_enabled] != 0.0f;
  var fs = 0.0f;
  for (var c = 0; c < NH; c++) {
    var f = M.hand_friction;
    if (dr && P_[p_dr_friction] != 0.0f) { f = rng_uniform2(&rng, M.fric_lo, M.fric_hi); }
    TF[B_fric(c * N + i)] = f;
    fs += f;
  }
  TF[B_fric_ratio(i)] = fs / f32(NH) / M.hand_friction;
  var s = 1.0f;
  if (dr && P_[p_dr_size] != 0.0f) { s = rng_uniform2(&rng, M.size_lo, M.size_hi); }
  TF[B_size_ratio(i)] = s;
  TF[B_chalf(i)] = M.cube_half * s;
  let cr = select(0.0f, P_[p_dr_cube_com], dr);
  for (var k = 0; k < 3; k++) {
    var o = 0.0f;
    if (cr > 0.0f) { o = rng_uniform2(&rng, -cr, cr); }
    TF[B_ccom(k * N + i)] = o;
  }
  var mr = 1.0f;
  if (dr) { mr = rng_uniform2(&rng, P_[p_dr_mass_lo], P_[p_dr_mass_hi]); }
  TF[B_mass_ratio(i)] = mr;
  let mass = M.cube_mass * mr; let edge = 2.0f * TF[B_chalf(i)]; let I = mass * edge * edge / 6.0f;
  ph[B_params(M.row_par * N + i)] = mass;
  for (var k = 1; k < 4; k++) { ph[B_params((M.row_par + k) * N + i)] = I; }
  var kps = 0.0f;
  var kds = 0.0f;
  for (var j = 0; j < NJ; j++) {
    var kpr = 1.0f;
    if (dr) { kpr = expf_(rng_uniform2(&rng, logf_(P_[p_dr_kp_lo]), logf_(P_[p_dr_kp_hi]))); }
    var kdr = 1.0f;
    if (dr) { kdr = expf_(rng_uniform2(&rng, logf_(P_[p_dr_kd_lo]), logf_(P_[p_dr_kd_hi]))); }
    let k = j * N + i;
    TF[B_kp(k)] = M.kp0[j] * kpr;
    TF[B_kd(k)] = M.kd0[j] * kdr;
    kps += kpr;
    kds += kdr;
    ph[B_control((M.row_kp + j) * N + i)] = TF[B_kp(k)];
    ph[B_control((M.row_kd + j) * N + i)] = TF[B_kd(k)];
    ph[B_control((M.row_tau + j) * N + i)] = 0.0f;
    var b = 0.0f;
    if (dr && P_[p_dr_bias] > 0.0f) { b = rng_uniform2(&rng, -P_[p_dr_bias], P_[p_dr_bias]); }
    TF[B_bias(k)] = b;
  }
  TF[B_kp_ratio(i)] = kps / f32(NJ);
  TF[B_kd_ratio(i)] = kds / f32(NJ);
  TI[B_last_term(i)] = 0;
  TF[B_ep_ret(i)] = 0.0f;
  TF[B_ep_steps(i)] = 0.0f;
  reset_world(i, vec2u(0u, 0u), true);
  command_update(i, vec2u(0u, 0u));
  observe(i, vec2u(0u, 0u));
}

// a reset of the worlds where mask is set (evaluation), with the command's first update and the observations
@compute @workgroup_size(64)
fn k_reset_mask(@builtin(global_invocation_id) gid: vec3u) {
  let i = i32(gid.x);
  if (i >= U.N) { return; }
  if (TI[B_mask(i)] == 0) { return; }
  let cs = add64(G_counter(), vec2u(U.salt_lo, U.salt_hi));   // (*B.counter + salt)
  reset_world(i, cs, true);
  TF[B_ep_ret(i)] = 0.0f;
  TF[B_ep_steps(i)] = 0.0f;
  command_update(i, cs);
  observe(i, cs);
}

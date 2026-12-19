// Kernels that are not in hand_task.cu, for the browser (after hand_common.wgsl):
//   k_copy    hand_tds.Physics.substep's copies after tds_bake's step: impulses <- impulses_next, state <- next_state
//             (Batch.step's torch copies; WebGPU cannot copy a buffer onto itself);
//   k_count   the counters of wuji_core.cpp's wuji_env_step, per world: goals over all episodes, the episodes, drops
//             and time outs, the last and the first episode's goals (eval.py's metric);
//   k_poses   wuji_core.cpp's compute_poses (render.py's Scene.update) for every world: 35 bodies x 7 floats;
//   k_pull    the page's cube drag (preview.html's pullCube) on one world, on the GPU.

@compute @workgroup_size(64)
fn k_copy(@builtin(global_invocation_id) gid: vec3u) {
  let k = i32(gid.x);
  let ns = DIM_STATE * U.N;
  let ni = DIM_IMPULSES * U.N;
  if (k < ns) { ph[U.o_state + k] = ph[U.o_next_state + k]; }
  else if (k < ns + ni) { ph[U.o_impulses + k - ns] = ph[U.o_impulses_next + k - ns]; }
}

@compute @workgroup_size(64)
fn k_count(@builtin(global_invocation_id) gid: vec3u) {
  let i = i32(gid.x);
  if (i >= U.N) { return; }
  let prev = TI[B_prev_greach(i)];   // (the goals before this step)
  let g = TI[B_greach(i)];
  if (TI[B_done(i)] != 0) {
    let e = TI[B_episodes(i)] + 1;
    TI[B_episodes(i)] = e;
    TI[B_last_goals(i)] = prev;
    let to = TI[B_time_out(i)] != 0;
    if (to) { TI[B_timeouts(i)] += 1; } else { TI[B_drops(i)] += 1; }
    if (e == 1) { TI[B_first_goals(i)] = prev; TI[B_first_end(i)] = select(2, 1, to); }   // (1 time out, 2 drop)
  } else if (g > prev) {
    TI[B_goals_total(i)] += g - prev;
  }
  TI[B_prev_greach(i)] = g;
}

fn store_pose(o: i32, p: vec3f, q: vec4f) {
  TF[o] = p.x; TF[o + 1] = p.y; TF[o + 2] = p.z;
  TF[o + 3] = q.x; TF[o + 4] = q.y; TF[o + 5] = q.z; TF[o + 6] = q.w;
}
// render.py's Scene.update: the links' poses from the joints (fk_all, the hand's frame), the hand tilted by the
// world's reset pitch about the mount; the cube's centre and orientation tilted the same way; the goal (the cube's
// target orientation) 0.105 m above the cube
@compute @workgroup_size(64)
fn k_poses(@builtin(global_invocation_id) gid: vec3u) {
  let N = U.N; let i = i32(gid.x);
  if (i >= N) { return; }
  var q: array<f32, NJ>;
  for (var j = 0; j < NJ; j++) { q[j] = S(M.row_q + j, i); }
  var P: array<vec3f, NL>;
  var R: array<M3, NL>;
  fk_all(&q, &P, &R);
  let tilt = vec4f(TF[B_tilt(i)], TF[B_tilt(N + i)], TF[B_tilt(2 * N + i)], TF[B_tilt(3 * N + i)]);
  let Rt = qmat(tilt);
  let mo = vload(M.mount_pos);
  let o = U.o_poses + i * (NL + 2) * 7;
  for (var l = 0; l < NL; l++) { store_pose(o + 7 * l, mo + mulv(Rt, P[l] - mo), mat_quat(mulm(Rt, R[l]))); }
  let cb = cube_state(i);
  let c = mo + mulv(Rt, cb.c - mo);
  store_pose(o + 7 * NL, c, qmul(tilt, cb.q));
  let goal = vec4f(TF[B_goal(i)], TF[B_goal(N + i)], TF[B_goal(2 * N + i)], TF[B_goal(3 * N + i)]);
  store_pose(o + 7 * (NL + 1), c + v3(0.0f, 0.0f, 0.105f), qmul(tilt, goal));
}

// The cube of world U.pull_world follows the pointer: the point grabbed (U.pull_local, in the cube's frame) is pulled
// toward U.pull_target (world) with a velocity of 10 / s, at most 1.5 m/s, set as the cube's linear velocity (in the
// hand's frame: the inverse of the episode's tilt); its angular velocity damped by 0.8 (preview.html's pullCube)
@compute @workgroup_size(1)
fn k_pull() {
  if (U.pull_on == 0) { return; }
  let N = U.N; let i = U.pull_world;
  let cb = cube_state(i);
  let tilt = vec4f(TF[B_tilt(i)], TF[B_tilt(N + i)], TF[B_tilt(2 * N + i)], TF[B_tilt(3 * N + i)]);
  let mo = vload(M.mount_pos);
  let c = mo + mulv(qmat(tilt), cb.c - mo);
  let at = c + qrot(qmul(tilt, cb.q), U.pull_local.xyz);
  var v = (U.pull_target.xyz - at) * 10.0f;
  let s = length(v);
  if (s > 1.5f) { v = v * (1.5f / s); }
  let vh = qrotinv(tilt, v);
  Sset(M.row_cqd + 3, i, vh.x); Sset(M.row_cqd + 4, i, vh.y); Sset(M.row_cqd + 5, i, vh.z);
  for (var k = 0; k < 3; k++) { Sset(M.row_cqd + k, i, S(M.row_cqd + k, i) * 0.8f); }
}

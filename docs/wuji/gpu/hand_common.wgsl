// hand_task.cu (Wuji-Hand2-Metamorphysics) in WGSL, one to one: this file has what every kernel shares (hand_task.cu
// lines 38-372: the constants, the parameters, Model and Hull, the math, the Philox generator, the kinematics, the
// cube's state); hand_collide.wgsl, hand_substep.wgsl and hand_post.wgsl have the kernels, in hand_task.cu's order and
// with its names and comments. wuji_gpu.js puts a generated prelude before this file (the task arrays' rows: B_<name>)
// and concatenates it with one kernel file per module.
//
// The CUDA Buf (passed by value) is split over a uniform and a few storage buffers (WGSL has no pointers in buffers):
//   U     the launch's values: Buf's sizes (N, T, AR, OR, K), the kernels' scalar arguments (first, t, salt), the
//         offsets of the arrays inside ph and TF;
//   M     the Model (byte for byte hand_task.cu's struct; its unsigned char arrays packed 4 to a u32);
//   hulls the Hulls (likewise);
//   P_    the task parameters (NPARAM floats);
//   ph    tds_bake's arrays (state, control, contacts, impulses, params, rows, next_state, impulses_next, scratch),
//         (dim, N) each at U.o_<name> (the same buffer the generated tds kernels bind range by range);
//   TF    the task's float arrays, (rows, N): B.<name>[k] is TF[B_<name>(k)]; then obs (N x OR), actions (N x AR) and
//         the poses (N x 35 x 7) at U.o_obs, U.o_actions, U.o_poses;
//   TI    the task's int arrays likewise (done, time_out and mask, CUDA's uint8_t, as i32);
//   G     the global values: the step counter (unsigned long long as lo, hi), iter, the episode ring and its head,
//         term_count, cur (CUDA's doubles as f32: statistics and curricula), the log, istats; all atomic<u32>.
//
// What WGSL changes (each also noted where it happens):
//   - no 64-bit integers: counter is (lo, hi), its additions carry by hand; Philox's __umulhi is a 16-bit split;
//   - no doubles: cur (the curricula and k_post1's sums of the worlds that reset) is f32; it feeds only the log and,
//     in eval.py's TRAIN config, C_ADAPT (1.0 exactly);
//   - no float atomics: k_post1's warp_add becomes a workgroup sum and a compare-exchange loop on the f32's bits;
//   - no warp votes: __any_sync is a workgroup flag (workgroupUniformLoad);
//   - the math library: sinf, cosf, expf, logf, atan2f, sinpif, cospif, expm1f here (Cephes' single-precision
//     algorithms, within 1-2 ulp) rather than the GPU's approximations (WGSL allows sin/cos 2^-11 absolute error);
//     sqrt, division and inverseSqrt are the device's (Vulkan: within 1-3 ulp, as CUDA's --use_fast_math);
//   - a test hook: the Philox stream's world index is i & U.rng_mask (all ones, so world i draws world i's stream as
//     on CUDA; 0 in the kernel tests, where every world draws world 0's as the WebAssembly core does).

// ------------------------------------------------------------------------------------------------- constants
const NSC = 25; const NSP = 320;
const NJ = 20; const NL = 33; const NH = 27; const HV = 32; const HF = 64; const HE = 96; const HFI = 192;
const NCAGE = 21; const NFG = 5; const SP = 4;
const NR = 9; const NM = 13; const NT = 3; const NCMD = 6;
const OA = 207; const OC = 413;
const RING = 100;
const ISN = 32;  // per-iteration stats: iteration, mean reward, mean length, episodes in the ring, curricula,
                 // counter, then MMP_PPO's 16 stats from 8
const PI = 3.14159265358979f;

// tds_bake's dims (gen/tds_dims.h; wuji_gpu.js checks them against kernels_wgsl.json)
const DIM_STATE = 53; const DIM_IMPULSES = 189;

// ------------------------------------------------------------------------------------------------- parameters
// (hand_task.cu's PARAMS(X) order; wuji_gpu.js checks the names against wuji_data.json)
const p_w_orientation_alignment = 0; const p_w_hand_pose = 1; const p_w_action_hf = 2; const p_w_torque = 3;
const p_w_tip_slide = 4; const p_w_cage_escape = 5; const p_w_finger_collision = 6; const p_w_hold_escalation = 7;
const p_w_palm_detach = 8; const p_align_bound = 9; const p_align_margin = 10; const p_action_scale = 11;
const p_ema_alpha = 12; const p_warmup_steps = 13; const p_success_threshold = 14; const p_success_hold_steps = 15;
const p_goal_switch_delay = 16; const p_min_goal_steps = 17; const p_cage_margin = 18; const p_cage_up_margin = 19;
const p_cage_max_outside = 20; const p_cage_max_count = 21; const p_cage_drop_scale = 22; const p_cage_decay = 23;
const p_contact_threshold = 24; const p_episode_steps = 25; const p_corruption = 26; const p_noise_joint = 27;
const p_noise_pos = 28; const p_noise_ori = 29; const p_injection_prob = 30; const p_pitch_lo = 31;
const p_pitch_hi = 32; const p_cube_pos_noise = 33; const p_pert_enabled = 34; const p_pert_interval_lo = 35;
const p_pert_interval_hi = 36; const p_pert_min_speed = 37; const p_pert_max_speed = 38;
const p_pert_warmup_time = 39; const p_pert_warmup_frac = 40; const p_pert_rampup_frac = 41;
const p_pert_time_ramp = 42; const p_dr_enabled = 43; const p_dr_friction = 44; const p_dr_size = 45;
const p_dr_cube_com = 46; const p_dr_mass_lo = 47; const p_dr_mass_hi = 48; const p_dr_kp_lo = 49;
const p_dr_kp_hi = 50; const p_dr_kd_lo = 51; const p_dr_kd_hi = 52; const p_dr_bias = 53; const p_cur_enabled = 54;
const p_cur_count_threshold = 55; const p_cur_delta_per_loop = 56; const p_cur_target_steps = 57;
const p_cur_inc_rate = 58; const p_cur_dec_rate = 59; const p_cur_min_scale = 60; const p_cur_drop_gamma = 61;
const p_max_common_steps = 62; const p_gravity = 63; const p_contact_margin = 64; const p_contact_slop = 65;
const p_gravity_hand = 66; const p_self_collision = 67; const p_sc_stiffness = 68; const p_sc_damping = 69;
const p_collide_debug = 70;
const NPARAM = 71;

// the logger's values per policy step (sums over the worlds that reset at that step, unless noted)
const L_RESETS = 0;
const L_REW = 1;                // episode reward sums (NR)
const L_MET = L_REW + NR;       // episode metric means (NM)
const L_TERM = L_MET + NM;      // fraction of all worlds whose last episode ended by each term (NT; k_cur)
const L_CMD = L_TERM + NT;      // the command's metrics (NCMD)
const L_CUR_S = L_CMD + NCMD;   // success curriculum: value, mean_goal_reach_count, success_env_frac, delta (k_cur)
const L_CUR_A = L_CUR_S + 4;    // adaptive: value, mean_episode_steps, mean_progress, reached_target_frac,
                                // early_drop_frac, delta (k_cur)
const L_N = L_CUR_A + 6;
// the curriculum's doubles: values, then the sums of the current step's resets
const C_SUCC = 0; const C_ADAPT = 1; const C_N = 2; const C_SDELTA = 3; const C_GRC = 4; const C_SCOUNT = 5;
const C_ADELTA = 6; const C_STEPS = 7; const C_PROG = 8; const C_REACHED = 9; const C_EARLY = 10; const C_NUM = 11;

// G's layout (the log for eval.py's K = 10 iterations of T = 1 step)
const LOG_K = 10; const LOG_T = 1;
const G_COUNTER = 0;               // unsigned long long counter: lo, hi
const G_ITER = 2;                  // unsigned iter
const G_RING_HEAD = 3;             // int ring_head
const G_TERM = 4;                  // int term_count[NT]
const G_CUR = 8;                   // double cur[C_NUM], as f32
const G_LOG = 20;                  // float log[K * T * L_N]
const G_ISTATS = G_LOG + LOG_K * LOG_T * L_N;   // float istats[K * ISN]
const G_RING = G_ISTATS + LOG_K * ISN;          // float ring[2 * RING]
const G_SIZE = G_RING + 2 * RING;

// --------------------------------------------------------------------------------------------- model, hulls
struct Hull {
  nv: i32, nf: i32, ne: i32, link: i32,
  center: vec3f, radius: f32,
  v: array<array<f32, 3>, HV>,
  fn_: array<vec4f, HF>,         // outward normal, offset (n . x = offset on the face)  (CUDA's fn)
  fsc: array<u32, 32>,           // unsigned char fstart[HF], fcount[HF]
  fidx: array<u32, 48>,          // unsigned char fidx[HFI]
  e: array<u32, HE>,             // unsigned char e[HE][4]: vertices, the face of v0 -> v1, the other face
}

struct Model {
  N: i32, substeps: i32, decimation: i32, P: i32,
  h: f32, physics_dt: f32, step_dt: f32, pad0: f32,
  row_q: i32, row_qd: i32, row_cq: i32, row_cqd: i32, row_tgt: i32, row_kp: i32, row_kd: i32, row_tau: i32,
  row_par: i32,
  slot_c: array<i32, NH>, slot_i: array<i32, NH>,
  parent: array<i32, NL>, joint: array<i32, NL>,
  lpos: array<array<f32, 3>, NL>, lrot: array<array<f32, 9>, NL>, axis: array<array<f32, 3>, NL>,
  mass: array<f32, NL>, com: array<array<f32, 3>, NL>,
  palm: i32, mount: i32,
  cage: array<i32, NCAGE>, tip_site: array<i32, NFG>, tip_link: array<i32, NFG>,
  n_palm: i32, grp_palm: array<i32, 16>, n_distal: i32, grp_distal: array<i32, 16>,
  tip_cols: array<array<i32, 2>, NFG>,
  finger_col: array<i32, 25>,
  q0: array<f32, NJ>, kp0: array<f32, NJ>, kd0: array<f32, NJ>, effort: array<f32, NJ>, soft_lo: array<f32, NJ>,
  soft_hi: array<f32, NJ>, reset_lo: array<f32, NJ>, reset_hi: array<f32, NJ>,
  mount_pos: array<f32, 3>, mount_q: array<f32, 4>, tag_pos: array<f32, 3>, tag_q: array<f32, 4>,
  cube_init_pos: array<f32, 3>, cube_half: f32, cube_mass: f32, hand_friction: f32, fric_lo: f32, fric_hi: f32,
  size_lo: f32, size_hi: f32,
  seed_lo: u32, seed_hi: u32,
  // self-collision: the finger bodies' capsules (link, ends, radius), the pairs (a capsule; a capsule < NSC, or
  // NSC + the collider of a hull)
  cap_link: array<i32, NSC>,
  cap_p0: array<array<f32, 3>, NSC>, cap_p1: array<array<f32, 3>, NSC>, cap_r: array<f32, NSC>,
  n_pairs: i32,
  pair_ab: array<u32, 160>,      // unsigned char pair_a[NSP], pair_b[NSP]
  cap_reach: array<f32, NSC>,    // a capsule's bounding sphere about its segment's midpoint: half its length + radius
}
fn pair_a(p: i32) -> i32 { return i32((M.pair_ab[p >> 2u] >> (u32(p & 3) * 8u)) & 0xffu); }
fn pair_b(p: i32) -> i32 { let q = NSP + p; return i32((M.pair_ab[q >> 2u] >> (u32(q & 3) * 8u)) & 0xffu); }

// ------------------------------------------------------------------------------------------------- bindings
struct Uni {
  N: i32, T: i32, AR: i32, OR: i32,
  K: i32, first: i32, t: i32, rng_mask: u32,
  salt_lo: u32, salt_hi: u32, o_state: i32, o_control: i32,
  o_contacts: i32, o_impulses: i32, o_params: i32, o_next_state: i32,
  o_impulses_next: i32, o_obs: i32, o_actions: i32, o_poses: i32,
  pull_world: i32, pull_on: i32, pad0: i32, pad1: i32,
  pull_target: vec4f,
  pull_local: vec4f,
}
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var<storage, read> M: Model;
@group(0) @binding(2) var<storage, read> hulls: array<Hull>;
@group(0) @binding(3) var<storage, read> P_: array<f32>;
@group(0) @binding(4) var<storage, read_write> ph: array<f32>;
@group(0) @binding(5) var<storage, read_write> TF: array<f32>;
@group(0) @binding(6) var<storage, read_write> TI: array<i32>;
@group(0) @binding(7) var<storage, read_write> G: array<atomic<u32>>;

// tds_bake's arrays, (dim, N)
fn S(row: i32, i: i32) -> f32 { return ph[U.o_state + row * U.N + i]; }
fn Sset(row: i32, i: i32, v: f32) { ph[U.o_state + row * U.N + i] = v; }
fn B_control(k: i32) -> i32 { return U.o_control + k; }
fn B_contacts(k: i32) -> i32 { return U.o_contacts + k; }
fn B_impulses(k: i32) -> i32 { return U.o_impulses + k; }
fn B_params(k: i32) -> i32 { return U.o_params + k; }
fn B_obs(k: i32) -> i32 { return U.o_obs + k; }
fn B_actions(k: i32) -> i32 { return U.o_actions + k; }

// the global values
fn G_f32(k: i32) -> f32 { return bitcast<f32>(atomicLoad(&G[k])); }
fn G_set_f32(k: i32, v: f32) { atomicStore(&G[k], bitcast<u32>(v)); }
// CUDA's atomicAdd(float*) (and double's, here in f32): a compare-exchange loop on the bits
fn G_add_f32(k: i32, v: f32) {
  var old = atomicLoad(&G[k]);
  loop {
    let r = atomicCompareExchangeWeak(&G[k], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) { break; }
    old = r.old_value;
  }
}
// unsigned long long counter (lo, hi)
fn G_counter() -> vec2u { return vec2u(atomicLoad(&G[G_COUNTER]), atomicLoad(&G[G_COUNTER + 1])); }
fn add64(a: vec2u, b: vec2u) -> vec2u {
  let lo = a.x + b.x;
  return vec2u(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn u64_to_f32(a: vec2u) -> f32 { return f32(a.y) * 4294967296.0f + f32(a.x); }

// ------------------------------------------------------------------------------------------- the math library
// (Cephes' single-precision algorithms: CUDA's sinf, cosf, ... are within 1-2 ulp, as these; WGSL's built-ins may be
// the hardware's approximations)
const DP1 = 0.78515625f;
const DP2 = 2.4187564849853515625e-4f;
const DP3 = 3.77489497744594108e-8f;
const FOPI = 1.27323954473516f;  // 4 / pi
fn sin_poly(x: f32) -> f32 {     // sin x, |x| <= pi / 4
  let z = x * x;
  return ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * x + x;
}
fn cos_poly(x: f32) -> f32 {     // cos x, |x| <= pi / 4
  let z = x * x;
  return ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z - 0.5f * z + 1.0f;
}
fn sinf_(xx: f32) -> f32 {
  var sgn = 1.0f;
  var x = xx;
  if (x < 0.0f) { sgn = -1.0f; x = -x; }
  var j = u32(FOPI * x);
  var y = f32(j);
  if ((j & 1u) != 0u) { j += 1u; y += 1.0f; }
  j = j & 7u;
  if (j > 3u) { sgn = -sgn; j -= 4u; }
  let r = ((x - y * DP1) - y * DP2) - y * DP3;
  if (j == 1u || j == 2u) { return sgn * cos_poly(r); }
  return sgn * sin_poly(r);
}
fn cosf_(xx: f32) -> f32 {
  let x = abs(xx);
  var j = u32(FOPI * x);
  var y = f32(j);
  if ((j & 1u) != 0u) { j += 1u; y += 1.0f; }
  j = j & 7u;
  var sgn = 1.0f;
  if (j > 3u) { j -= 4u; sgn = -sgn; }
  if (j > 1u) { sgn = -sgn; }
  let r = ((x - y * DP1) - y * DP2) - y * DP3;
  if (j == 1u || j == 2u) { return sgn * sin_poly(r); }
  return sgn * cos_poly(r);
}
// sin(pi x), cos(pi x): x = n / 2 + r with |r| <= 1 / 4 (exactly), then the polynomials at pi r
fn sinpif_(x: f32) -> f32 {
  let n = round(2.0f * x);
  let r = (x - 0.5f * n) * PI;
  let q = i32(n) & 3;
  if (q == 0) { return sin_poly(r); }
  if (q == 1) { return cos_poly(r); }
  if (q == 2) { return -sin_poly(r); }
  return -cos_poly(r);
}
fn cospif_(x: f32) -> f32 {
  let n = round(2.0f * x);
  let r = (x - 0.5f * n) * PI;
  let q = i32(n) & 3;
  if (q == 0) { return cos_poly(r); }
  if (q == 1) { return -sin_poly(r); }
  if (q == 2) { return -cos_poly(r); }
  return sin_poly(r);
}
fn expf_(xx: f32) -> f32 {
  if (xx > 88.72283905206835f) { return xx * 3.0e38f; }   // (+inf, made at run time: WGSL rejects a constant inf)
  if (xx < -103.972077083991796f) { return 0.0f; }
  let z = floor(1.44269504088896341f * xx + 0.5f);
  let x = xx - z * 0.693359375f - z * -2.12194440e-4f;
  let n = i32(z);
  let x2 = x * x;
  let y = (((((1.9875691500e-4f * x + 1.3981999507e-3f) * x + 8.3334519073e-3f) * x + 4.1665795894e-2f) * x +
            1.6666665459e-1f) * x + 5.0000001201e-1f) * x2 + x + 1.0f;
  return ldexp(y, n);
}
fn logf_(xx: f32) -> f32 {
  if (xx <= 0.0f) { return select(sqrt(xx), -1.0f / abs(xx), xx == 0.0f); }   // (NaN, -inf at run time)
  let fe_ = frexp(xx);
  var x = fe_.fract;
  var e = fe_.exp;
  if (x < 0.707106781186547524f) { e -= 1; x = x + x - 1.0f; } else { x = x - 1.0f; }
  var z = x * x;
  var y = ((((((((7.0376836292e-2f * x - 1.1514610310e-1f) * x + 1.1676998740e-1f) * x - 1.2420140846e-1f) * x +
               1.4249322787e-1f) * x - 1.6668057665e-1f) * x + 2.0000714765e-1f) * x - 2.4999993993e-1f) * x +
           3.3333331174e-1f) * x * z;
  let fe = f32(e);
  y += -2.12194440e-4f * fe;
  y += -0.5f * z;
  z = x + y;
  z += 0.693359375f * fe;
  return z;
}
const PIO2F = 1.5707963267948966192f;
const PIO4F = 0.7853981633974483096f;
fn atanf_(xx: f32) -> f32 {
  var sgn = 1.0f;
  var x = xx;
  if (x < 0.0f) { sgn = -1.0f; x = -x; }
  var y = 0.0f;
  if (x > 2.414213562373095f) { y = PIO2F; x = -(1.0f / x); }
  else if (x > 0.4142135623730950f) { y = PIO4F; x = (x - 1.0f) / (x + 1.0f); }
  let z = x * x;
  y += (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) * z * x + x;
  return sgn * y;
}
fn atan2f_(y: f32, x: f32) -> f32 {
  var code = 0;
  if (x < 0.0f) { code = 2; }
  if (y < 0.0f) { code = code | 1; }
  if (x == 0.0f) {
    if ((code & 1) != 0) { return -PIO2F; }
    if (y == 0.0f) { return 0.0f; }
    return PIO2F;
  }
  if (y == 0.0f) {
    if ((code & 2) != 0) { return PI; }
    return 0.0f;
  }
  var w = 0.0f;
  if (code == 2) { w = PI; } else if (code == 3) { w = -PI; }
  return w + atanf_(y / x);
}
// expm1f: the series on [-1/2, 1/2] (within 1 ulp), expf - 1 beyond
fn expm1f_(x: f32) -> f32 {
  if (abs(x) > 0.5f) { return expf_(x) - 1.0f; }
  return x * (1.0f + x * (0.5f + x * (1.6666667163e-1f + x * (4.1666667908e-2f + x * (8.3333337680e-3f +
         x * (1.3888889225e-3f + x * (1.9841270114e-4f + x * (2.4801587642e-5f + x * 2.7557319e-6f))))))));
}
fn isfinite_(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn copysignf_(a: f32, b: f32) -> f32 {
  return bitcast<f32>((bitcast<u32>(a) & 0x7fffffffu) | (bitcast<u32>(b) & 0x80000000u));
}

// --------------------------------------------------------------------------------------------------- math
// V3 is vec3f (its +, -, * are CUDA's operators); dot, cross as hand_task.cu writes them
fn v3(x: f32, y: f32, z: f32) -> vec3f { return vec3f(x, y, z); }
fn dot3(a: vec3f, b: vec3f) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z; }
fn cross3(a: vec3f, b: vec3f) -> vec3f {
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
fn norm3(a: vec3f) -> f32 { return sqrt(dot3(a, a)); }
fn comp(a: vec3f, k: i32) -> f32 { return a[k]; }
fn unit(k: i32, s: f32) -> vec3f {
  return v3(select(0.0f, s, k == 0), select(0.0f, s, k == 1), select(0.0f, s, k == 2));
}

struct M3 {
  m: array<f32, 9>,  // row-major
}
fn mulv(R: M3, v: vec3f) -> vec3f {
  return v3(R.m[0] * v.x + R.m[1] * v.y + R.m[2] * v.z, R.m[3] * v.x + R.m[4] * v.y + R.m[5] * v.z,
            R.m[6] * v.x + R.m[7] * v.y + R.m[8] * v.z);
}
fn mulTv(R: M3, v: vec3f) -> vec3f {
  return v3(R.m[0] * v.x + R.m[3] * v.y + R.m[6] * v.z, R.m[1] * v.x + R.m[4] * v.y + R.m[7] * v.z,
            R.m[2] * v.x + R.m[5] * v.y + R.m[8] * v.z);
}
fn mulm(A: M3, B: M3) -> M3 {
  var C: M3;
  for (var i = 0; i < 3; i++) {
    for (var j = 0; j < 3; j++) {
      C.m[3 * i + j] = A.m[3 * i] * B.m[j] + A.m[3 * i + 1] * B.m[3 + j] + A.m[3 * i + 2] * B.m[6 + j];
    }
  }
  return C;
}
fn mulTA(A: M3, B: M3) -> M3 {  // A^T B
  var C: M3;
  for (var i = 0; i < 3; i++) {
    for (var j = 0; j < 3; j++) { C.m[3 * i + j] = A.m[i] * B.m[j] + A.m[3 + i] * B.m[3 + j] + A.m[6 + i] * B.m[6 + j]; }
  }
  return C;
}
fn axis_angle(a: vec3f, th: f32) -> M3 {  // rotation about the unit axis a
  let s = sinf_(th);
  let c = cosf_(th);
  let t = 1.0f - c;
  var R: M3;
  R.m[0] = c + t * a.x * a.x; R.m[1] = t * a.x * a.y - s * a.z; R.m[2] = t * a.x * a.z + s * a.y;
  R.m[3] = t * a.x * a.y + s * a.z; R.m[4] = c + t * a.y * a.y; R.m[5] = t * a.y * a.z - s * a.x;
  R.m[6] = t * a.x * a.z - s * a.y; R.m[7] = t * a.y * a.z + s * a.x; R.m[8] = c + t * a.z * a.z;
  return R;
}

// Q4 is vec4f (x, y, z, w)
fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
               a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
fn qconj(q: vec4f) -> vec4f { return vec4f(-q.x, -q.y, -q.z, q.w); }
fn qnorm(q: vec4f) -> vec4f {
  let n = inverseSqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  return vec4f(q.x * n, q.y * n, q.z * n, q.w * n);
}
fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let u = v3(q.x, q.y, q.z);
  let t = 2.0f * cross3(u, v);
  return v + q.w * t + cross3(u, t);
}
fn qrotinv(q: vec4f, v: vec3f) -> vec3f { return qrot(qconj(q), v); }
fn qmat(q: vec4f) -> M3 {
  var R: M3;
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  R.m[0] = 1 - 2 * (y * y + z * z); R.m[1] = 2 * (x * y - z * w); R.m[2] = 2 * (x * z + y * w);
  R.m[3] = 2 * (x * y + z * w); R.m[4] = 1 - 2 * (x * x + z * z); R.m[5] = 2 * (y * z - x * w);
  R.m[6] = 2 * (x * z - y * w); R.m[7] = 2 * (y * z + x * w); R.m[8] = 1 - 2 * (x * x + y * y);
  return R;
}
fn mat_quat(R: M3) -> vec4f {
  let t = R.m[0] + R.m[4] + R.m[8];
  var q: vec4f;
  if (t > 0.0f) {
    let s = 0.5f * inverseSqrt(t + 1.0f);
    q = vec4f((R.m[7] - R.m[5]) * s, (R.m[2] - R.m[6]) * s, (R.m[3] - R.m[1]) * s, 0.25f / s);
  } else if (R.m[0] > R.m[4] && R.m[0] > R.m[8]) {
    let s = 2.0f * sqrt(1.0f + R.m[0] - R.m[4] - R.m[8]);
    q = vec4f(0.25f * s, (R.m[1] + R.m[3]) / s, (R.m[2] + R.m[6]) / s, (R.m[7] - R.m[5]) / s);
  } else if (R.m[4] > R.m[8]) {
    let s = 2.0f * sqrt(1.0f + R.m[4] - R.m[0] - R.m[8]);
    q = vec4f((R.m[1] + R.m[3]) / s, 0.25f * s, (R.m[5] + R.m[7]) / s, (R.m[2] - R.m[6]) / s);
  } else {
    let s = 2.0f * sqrt(1.0f + R.m[8] - R.m[0] - R.m[4]);
    q = vec4f((R.m[2] + R.m[6]) / s, (R.m[5] + R.m[7]) / s, 0.25f * s, (R.m[3] - R.m[1]) / s);
  }
  return qnorm(q);
}
// Isaac Lab's quat_error_magnitude: the angle of q1 q2^-1, in [0, pi]
fn quat_err(a: vec4f, b: vec4f) -> f32 {
  let d = qmul(a, qconj(b));
  return 2.0f * atan2f_(sqrt(d.x * d.x + d.y * d.y + d.z * d.z), abs(d.w));
}

// ------------------------------------------------------------------------------------- random numbers (Philox)
// __umulhi: the high word of the 64-bit product, from 16-bit halves (WGSL has no 64-bit integers)
fn umulhi(a: u32, b: u32) -> u32 {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}
fn philox(c_: vec4u, k_: vec2u) -> vec4u {
  var c = c_;
  var k = k_;
  for (var r = 0; r < 10; r++) {
    let hi0 = umulhi(0xD2511F53u, c.x); let lo0 = 0xD2511F53u * c.x;
    let hi1 = umulhi(0xCD9E8D57u, c.z); let lo1 = 0xCD9E8D57u * c.z;
    c = vec4u(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}
struct Rng {
  ctr: vec4u, buf: vec4u,
  key: vec2u,
  n: i32,
}
// Rng(M, world, step, tag) (step: the unsigned long long counter, lo and hi)
fn rng_new(world: i32, step: vec2u, tag: u32) -> Rng {
  var r: Rng;
  r.ctr = vec4u(u32(world) & U.rng_mask, step.x, step.y ^ (tag << 20u), 0u);
  r.key = vec2u(M.seed_lo, M.seed_hi);
  r.n = 0;
  return r;
}
fn rng_next(r: ptr<function, Rng>) -> u32 {
  if ((*r).n == 0) {
    (*r).buf = philox((*r).ctr, (*r).key);
    (*r).ctr.w += 1u;
    (*r).n = 4;
  }
  (*r).n -= 1;
  let n = (*r).n;
  let b = (*r).buf;
  return select(select(select(b.w, b.z, n == 1), b.y, n == 2), b.x, n == 3);
}
fn rng_uniform(r: ptr<function, Rng>) -> f32 { return f32(rng_next(r) >> 8u) * (1.0f / 16777216.0f); }  // [0, 1)
fn rng_uniform2(r: ptr<function, Rng>, lo: f32, hi: f32) -> f32 { return lo + (hi - lo) * rng_uniform(r); }
fn rng_normal(r: ptr<function, Rng>) -> f32 {
  let u1 = (f32(rng_next(r) >> 8u) + 1.0f) * (1.0f / 16777216.0f);
  let u2 = rng_uniform(r);
  return sqrt(-2.0f * logf_(u1)) * cospif_(2.0f * u2);
}
// Shoemake: uniform on SO(3)
fn rng_rotation(r: ptr<function, Rng>) -> vec4f {
  let u1 = rng_uniform(r);
  let u2 = rng_uniform(r);
  let u3 = rng_uniform(r);
  let a = sqrt(1.0f - u1);
  let b = sqrt(u1);
  return vec4f(a * cospif_(2.0f * u2), b * sinpif_(2.0f * u3), b * cospif_(2.0f * u3), a * sinpif_(2.0f * u2));
}
const R_STARTUP = 1u; const R_RESET = 2u; const R_CMD = 3u; const R_PERT = 4u; const R_OBS = 5u; const R_INIT = 6u;

// the history frame's features
const F_JA_N = 0; const F_JA = 20; const F_QERR = 40; const F_POS_N = 60; const F_POS = 63; const F_ORI_N = 66;
const F_ORI = 72; const F_ACT = 78; const F_QREL = 98; const F_QD = 118; const F_TIP = 138; const NFEAT = 153;

// ------------------------------------------------------------------------------------------ kinematics
struct Pose {
  p: vec3f,
  R: M3,
}
fn lrot(l: i32) -> M3 { return M3(M.lrot[l]); }
fn vload(a: array<f32, 3>) -> vec3f { return v3(a[0], a[1], a[2]); }
fn base_pose() -> Pose {
  var b: Pose;
  b.p = vload(M.mount_pos);
  b.R = qmat(vec4f(M.mount_q[0], M.mount_q[1], M.mount_q[2], M.mount_q[3]));
  return b;
}
// a link's pose in the hand frame, walking up its chain (q: the 20 joint positions)
fn link_pose(link: i32, q: ptr<function, array<f32, NJ>>) -> Pose {
  var chain: array<i32, 8>;
  var n = 0;
  for (var l = link; l > 0 && n < 8; l = M.parent[l]) { chain[n] = l; n++; }
  var P = base_pose();
  for (var k = n - 1; k >= 0; k--) {
    let l = chain[k];
    var L = lrot(l);
    if (M.joint[l] >= 0) { L = mulm(L, axis_angle(vload(M.axis[l]), (*q)[M.joint[l]])); }
    P.p = P.p + mulv(P.R, vload(M.lpos[l]));
    P.R = mulm(P.R, L);
  }
  return P;
}
// every link's pose (parents come before their children)
fn fk_all(q: ptr<function, array<f32, NJ>>, P: ptr<function, array<vec3f, NL>>, R: ptr<function, array<M3, NL>>) {
  let b = base_pose();
  (*P)[0] = b.p;
  (*R)[0] = b.R;
  for (var l = 1; l < NL; l++) {
    let p = M.parent[l];
    var L = lrot(l);
    if (M.joint[l] >= 0) { L = mulm(L, axis_angle(vload(M.axis[l]), (*q)[M.joint[l]])); }
    (*P)[l] = (*P)[p] + mulv((*R)[p], vload(M.lpos[l]));
    (*R)[l] = mulm((*R)[p], L);
  }
}
// the world velocity of a point fixed to link l (a fixed-base tree: the joints' contributions)
fn point_velocity(l: i32, x: vec3f, P: ptr<function, array<vec3f, NL>>, R: ptr<function, array<M3, NL>>,
                  qd: ptr<function, array<f32, NJ>>) -> vec3f {
  var v = v3(0, 0, 0);
  for (var k = l; k > 0; k = M.parent[k]) {
    let j = M.joint[k];
    if (j < 0) { continue; }
    let a = mulv((*R)[k], vload(M.axis[k]));
    v = v + (*qd)[j] * cross3(a, x - (*P)[k]);
  }
  return v;
}

// the cube: its body frame is at its centre of mass (tds_bake's inertia_input), the box centred at -com there
struct Cube {
  c: vec3f,     // the box's centre (the root link), hand frame
  q: vec4f,
  R: M3,
  com: vec3f,   // the centre of mass
  w: vec3f, v: vec3f,  // angular velocity, the centre of mass's velocity
}
fn cube_state(i: i32) -> Cube {
  let N = U.N;
  var c: Cube;
  c.q = qnorm(vec4f(S(M.row_cq, i), S(M.row_cq + 1, i), S(M.row_cq + 2, i), S(M.row_cq + 3, i)));
  c.com = v3(S(M.row_cq + 4, i), S(M.row_cq + 5, i), S(M.row_cq + 6, i));
  c.R = qmat(c.q);
  let off = v3(TF[B_ccom(i)], TF[B_ccom(N + i)], TF[B_ccom(2 * N + i)]);
  c.c = c.com - mulv(c.R, off);
  c.w = v3(S(M.row_cqd, i), S(M.row_cqd + 1, i), S(M.row_cqd + 2, i));
  c.v = v3(S(M.row_cqd + 3, i), S(M.row_cqd + 4, i), S(M.row_cqd + 5, i));
  return c;
}

// --------------------------------------------------------------------------------------------- the hulls
// (CUDA's const Hull* H: hulls[hc] here; k_collide's file reads the shared copy instead when its block has one)
var<private> hc: i32;
fn H_byte(w: u32, k: i32) -> i32 { return i32((w >> (u32(k & 3) * 8u)) & 0xffu); }

// (c1, c2 returned)
fn closest_segments(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f) -> array<vec3f, 2> {
  let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
  let a = dot3(d1, d1); let e = dot3(d2, d2); let f = dot3(d2, r);
  var s = 0.0f;
  var t = 0.0f;
  if (a <= 1e-12f && e <= 1e-12f) {
  } else if (a <= 1e-12f) {
    t = min(max(f / e, 0.0f), 1.0f);
  } else {
    let c = dot3(d1, r);
    if (e <= 1e-12f) {
      s = min(max(-c / a, 0.0f), 1.0f);
    } else {
      let b = dot3(d1, d2); let den = a * e - b * b;
      s = select(0.0f, min(max((b * f - c * e) / den, 0.0f), 1.0f), den > 1e-12f);
      t = (b * s + f) / e;
      if (t < 0.0f) { t = 0.0f; s = min(max(-c / a, 0.0f), 1.0f); }
      else if (t > 1.0f) { t = 1.0f; s = min(max((b - c) / a, 0.0f), 1.0f); }
    }
  }
  return array<vec3f, 2>(p1 + d1 * s, p2 + d2 * t);
}

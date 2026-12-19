// hand_task.cu lines 374-712 in WGSL: collision, a hull against the cube (clip_plane, hull_box) and k_collide.
// (after hand_common.wgsl)
//
// What WGSL changes here: hull_box's point buffers (CUDA's V3 buf0[CLIPN], buf1[CLIPN] swapped through pointers, and
// mid, sp) are private arrays: clip[0..CLIPN) and clip[CLIPN..2 CLIPN) with the in / out halves as offsets; the hull
// is read through H_* below (the shared copy or hulls[hc]: WGSL has no pointers that could point at either); the
// outputs (pts, seps, normal) are pointers to the caller's function variables; the shared Hull is copied field by
// field (CUDA: as ints).

// ------------------------------------------------------------------------------------------ the hull
// (CUDA's const Hull* H: the hull in shared memory in k_collide when the block's threads share a collider, else
// hulls[hc])
var<workgroup> sh: Hull;
var<private> hsh: bool;
fn H_nv() -> i32 { if (hsh) { return sh.nv; } return hulls[hc].nv; }
fn H_nf() -> i32 { if (hsh) { return sh.nf; } return hulls[hc].nf; }
fn H_ne() -> i32 { if (hsh) { return sh.ne; } return hulls[hc].ne; }
fn H_link() -> i32 { if (hsh) { return sh.link; } return hulls[hc].link; }
fn H_center() -> vec3f { if (hsh) { return sh.center; } return hulls[hc].center; }
fn H_radius() -> f32 { if (hsh) { return sh.radius; } return hulls[hc].radius; }
fn H_v(k: i32) -> vec3f { if (hsh) { return vload(sh.v[k]); } return vload(hulls[hc].v[k]); }
fn H_fn(f: i32) -> vec4f { if (hsh) { return sh.fn_[f]; } return hulls[hc].fn_[f]; }
fn H_fstart(f: i32) -> i32 { if (hsh) { return H_byte(sh.fsc[f >> 2u], f); } return H_byte(hulls[hc].fsc[f >> 2u], f); }
fn H_fcount(f: i32) -> i32 {
  let k = HF + f;
  if (hsh) { return H_byte(sh.fsc[k >> 2u], k); }
  return H_byte(hulls[hc].fsc[k >> 2u], k);
}
fn H_fidx(m: i32) -> i32 { if (hsh) { return H_byte(sh.fidx[m >> 2u], m); } return H_byte(hulls[hc].fidx[m >> 2u], m); }
fn H_e(e: i32, k: i32) -> i32 { if (hsh) { return H_byte(sh.e[e], k); } return H_byte(hulls[hc].e[e], k); }

// --------------------------------------------------------------------------- collision: a hull against the cube
const CLIPN = 32;
var<private> clip: array<vec3f, 64>;   // buf0, buf1
var<private> mid: array<vec3f, CLIPN>;
var<private> sp: array<f32, CLIPN>;

// Sutherland-Hodgman: keep the part of poly (n points at clip[src..]) with dot(m, p) <= d, into clip[dst..]
fn clip_plane(src: i32, n: i32, m: vec3f, d: f32, dst: i32) -> i32 {
  var k = 0;
  if (n == 0) { return 0; }
  var a = clip[src + n - 1];
  var da = dot3(m, a) - d;
  for (var i = 0; i < n; i++) {
    let b = clip[src + i];
    let db = dot3(m, b) - d;
    if (da <= 0.0f) {
      if (k < CLIPN) { clip[dst + k] = a; k++; }
      if (db > 0.0f && k < CLIPN) { clip[dst + k] = a + (b - a) * (da / (da - db)); k++; }
    } else if (db <= 0.0f && k < CLIPN) {
      clip[dst + k] = a + (b - a) * (da / (da - db)); k++;
    }
    a = b;
    da = db;
  }
  return k;
}

// The contact manifold of a hull and the box, in the hull's (the link's) frame: the box's centre c, axes u[3] (unit,
// link frame) and half extent a. Up to SP points (link frame) with their separations and the normal (link frame) from
// the box toward the hull. Returns the number of points (0: apart by more than margin). The hull's data is read where
// H points (shared memory when a block's threads share a collider).
fn hull_box(c: vec3f, u_: array<vec3f, 3>, a: f32, margin: f32, slop: f32, pts: ptr<function, array<vec3f, SP>>,
            seps: ptr<function, array<f32, SP>>, normal: ptr<function, vec3f>) -> i32 {
  var u = u_;
  let nv = H_nv(); let nf = H_nf(); let ne = H_ne();
  let hc_ = H_center();
  // the box's faces: the hull's extent along each box axis
  var best_box = -1e30f;
  var box_axis = 0;
  var box_sign = 1.0f;
  for (var k = 0; k < 3; k++) {
    var lo = 1e30f;
    var hi = -1e30f;
    let ck = dot3(c, u[k]);
    for (var i = 0; i < nv; i++) {
      let x = dot3(H_v(i), u[k]) - ck;
      lo = min(lo, x);
      hi = max(hi, x);
    }
    let sp_ = lo - a; let sn = -a - hi;  // (the +k face, the -k face)
    let s = max(sp_, sn);
    if (s > margin) { return 0; }
    if (s > best_box) { best_box = s; box_axis = k; box_sign = select(-1.0f, 1.0f, sp_ >= sn); }
  }
  // the hull's faces: the box's support against each
  var best_hull = -1e30f;
  var hull_face = 0;
  for (var f = 0; f < nf; f++) {
    let fnf = H_fn(f);
    let n = fnf.xyz;
    let s = dot3(c, n) - a * (abs(dot3(n, u[0])) + abs(dot3(n, u[1])) + abs(dot3(n, u[2]))) - fnf.w;
    if (s > margin) { return 0; }
    if (s > best_hull) { best_hull = s; hull_face = f; }
  }
  // edge pairs that build a face of the Minkowski difference (Gregorius): a hull edge (faces A, B) and a box edge along
  // u_k with faces s_j u_j, s_l u_l (negated for the difference): the test reduces to A_k B_k < 0,
  // s_l = sign(bxa_j B_k), s_j = -s_l sign(bxa_j bxa_l) - one box edge at most per hull edge and axis
  var best_edge = -1e30f;
  var edge = -1;
  var edge_k = 0;
  var edge_sj = 0.0f;
  var edge_sl = 0.0f;
  var edge_axis = v3(0, 0, 0);
  for (var e = 0; e < ne; e++) {
    let A = H_fn(H_e(e, 2)).xyz; let Bn = H_fn(H_e(e, 3)).xyz;
    let bxa = cross3(Bn, A);
    let P1 = H_v(H_e(e, 0)); let EA = H_v(H_e(e, 1)) - P1;
    for (var k = 0; k < 3; k++) {
      let j = (k + 1) % 3; let l = (k + 2) % 3;
      let Ak = dot3(A, u[k]); let Bk = dot3(Bn, u[k]); let bj = dot3(bxa, u[j]); let bl = dot3(bxa, u[l]);
      if (!(Ak * Bk < 0.0f) || bj == 0.0f || bl == 0.0f) { continue; }
      let sl = select(-1.0f, 1.0f, bj * Bk > 0.0f);
      let sj = select(sl, -sl, bj * bl > 0.0f);
      var ax = cross3(EA, u[k]);
      let len = norm3(ax);
      if (len < 0.005f * norm3(EA)) { continue; }  // (near parallel: no reliable axis, Gregorius' tolerance)
      ax = ax * (1.0f / len);
      if (dot3(ax, P1 - hc_) < 0.0f) { ax = -ax; }  // (from the hull outward)
      let Q1 = c + u[j] * (sj * a) + u[l] * (sl * a);
      let s = dot3(ax, Q1 - P1);
      if (s > margin) { return 0; }
      if (s > best_edge) { best_edge = s; edge = e; edge_k = k; edge_sj = sj; edge_sl = sl; edge_axis = ax; }
    }
  }
  let tol = 0.5f * slop;
  let face_best = max(best_box, best_hull);
  if (edge >= 0 && best_edge > 0.9f * face_best + tol) {
    // an edge contact: the closest points of the two edges
    let P1 = H_v(H_e(edge, 0)); let P2 = H_v(H_e(edge, 1));
    let Qm = c + u[(edge_k + 1) % 3] * (edge_sj * a) + u[(edge_k + 2) % 3] * (edge_sl * a);
    let cc = closest_segments(P1, P2, Qm - u[edge_k] * a, Qm + u[edge_k] * a);
    *normal = -edge_axis;  // (box toward hull)
    (*pts)[0] = (cc[0] + cc[1]) * 0.5f;
    (*seps)[0] = best_edge;
    return 1;
  }
  var n = 0;
  var cin = 0;          // (V3* in = buf0)
  var cout = CLIPN;     // (V3* out = buf1)
  var k2 = 0;
  if (best_hull > 0.98f * best_box + tol) {
    // the hull's face is the reference: clip the box's most anti-parallel face against its sides
    let fnr = H_fn(hull_face);
    let nr = fnr.xyz;
    let off = fnr.w;
    var d: array<f32, 3>;
    var k = 0;
    for (var m = 0; m < 3; m++) { d[m] = dot3(nr, u[m]); }
    if (abs(d[1]) > abs(d[k])) { k = 1; }
    if (abs(d[2]) > abs(d[k])) { k = 2; }
    let j = (k + 1) % 3; let l = (k + 2) % 3;
    let fc = c + u[k] * select(a, -a, d[k] > 0.0f);  // (the incident face's centre)
    var cj = array<f32, 4>(-1, 1, 1, -1);
    var cl = array<f32, 4>(-1, -1, 1, 1);
    for (var m = 0; m < 4; m++) { clip[cin + m] = fc + u[j] * (cj[m] * a) + u[l] * (cl[m] * a); }
    n = 4;
    let fs = H_fstart(hull_face); let fcn = H_fcount(hull_face);
    for (var m = 0; m < fcn && n > 0; m++) {
      let va = H_v(H_fidx(fs + m)); let vc = H_v(H_fidx(fs + (m + 1) % fcn));
      let side = cross3(vc - va, nr);
      n = clip_plane(cin, n, side, dot3(side, va), cout);
      let tmp = cin; cin = cout; cout = tmp;
    }
    *normal = -nr;
    for (var m = 0; m < n && k2 < CLIPN - 1; m++) {
      let sep = dot3(nr, clip[cin + m]) - off;
      if (sep <= margin) { mid[k2] = clip[cin + m] - nr * (0.5f * sep); sp[k2] = sep; k2++; }
    }
    // the box's deepest corner along the axis (the SAT depth: clipping against a small reference face can miss it)
    let corner = c - u[0] * copysignf_(a, d[0]) - u[1] * copysignf_(a, d[1]) - u[2] * copysignf_(a, d[2]);
    let sep = dot3(nr, corner) - off;
    if (sep <= margin) { mid[k2] = corner - nr * (0.5f * sep); sp[k2] = sep; k2++; }
  } else {
    // the box's face is the reference: clip the hull's most anti-parallel face against its four sides
    let nr = u[box_axis] * box_sign;
    var inc = 0;
    var least = 1e30f;
    for (var f = 0; f < nf; f++) {
      let dd = dot3(H_fn(f).xyz, nr);
      if (dd < least) { least = dd; inc = f; }
    }
    let fs = H_fstart(inc); let fcn = H_fcount(inc);
    for (var m = 0; m < fcn && m < CLIPN; m++) { clip[cin + n] = H_v(H_fidx(fs + m)); n++; }
    let j = (box_axis + 1) % 3; let l = (box_axis + 2) % 3;
    var sides = array<vec3f, 4>(u[j], -u[j], u[l], -u[l]);
    for (var m = 0; m < 4 && n > 0; m++) {
      n = clip_plane(cin, n, sides[m], dot3(sides[m], c) + a, cout);
      let tmp = cin; cin = cout; cout = tmp;
    }
    *normal = nr;
    let cn = dot3(nr, c);
    for (var m = 0; m < n && k2 < CLIPN - 1; m++) {
      let sep = dot3(nr, clip[cin + m]) - cn - a;
      if (sep <= margin) { mid[k2] = clip[cin + m] - nr * (0.5f * sep); sp[k2] = sep; k2++; }
    }
    // the hull's deepest vertex along the axis (the SAT depth: its incident face can lie beyond the box face's sides)
    var dv = 0;
    var lo = 1e30f;
    for (var m = 0; m < nv; m++) {
      let x = dot3(nr, H_v(m));
      if (x < lo) { lo = x; dv = m; }
    }
    let sep = lo - cn - a;
    if (sep <= margin) { mid[k2] = H_v(dv) - nr * (0.5f * sep); sp[k2] = sep; k2++; }
  }
  n = k2;
  if (n == 0) { return 0; }
  // (V3* buf = mid)
  // reduce to SP points: the deepest, the farthest from it, the largest triangle, the largest quadrilateral
  var pick: array<i32, SP>;
  var np = 0;
  let nrm = *normal;
  if (n <= SP) {
    for (var m = 0; m < n; m++) { pick[np] = m; np++; }
  } else {
    var i0 = 0;
    for (var m = 1; m < n; m++) { if (sp[m] < sp[i0]) { i0 = m; } }
    var i1 = -1;
    var best = -1.0f;
    for (var m = 0; m < n; m++) {
      let d = mid[m] - mid[i0];
      let q = dot3(d, d);
      if (m != i0 && q > best) { best = q; i1 = m; }
    }
    var i2 = -1;
    best = -1.0f;
    for (var m = 0; m < n; m++) {
      if (m == i0 || m == i1) { continue; }
      let q = abs(dot3(cross3(mid[i1] - mid[i0], mid[m] - mid[i0]), nrm));
      if (q > best) { best = q; i2 = m; }
    }
    // the fourth: the point that adds the most area on the far side of the triangle's edges
    var i3 = -1;
    best = -1.0f;
    for (var m = 0; m < n; m++) {
      if (m == i0 || m == i1 || m == i2) { continue; }
      var ids = array<i32, 3>(i0, i1, i2);
      var q = 0.0f;
      for (var e = 0; e < 3; e++) {
        let ea = mid[ids[e]]; let eb = mid[ids[(e + 1) % 3]];
        q = max(q, -dot3(cross3(eb - ea, mid[m] - ea), nrm) *
                     select(-1.0f, 1.0f, dot3(cross3(mid[i1] - mid[i0], mid[i2] - mid[i0]), nrm) >= 0.0f));
      }
      if (q > best) { best = q; i3 = m; }
    }
    pick[np] = i0; np++;
    if (i1 >= 0) { pick[np] = i1; np++; }
    if (i2 >= 0) { pick[np] = i2; np++; }
    if (i3 >= 0) { pick[np] = i3; np++; }
  }
  for (var m = 0; m < np; m++) {
    (*pts)[m] = mid[pick[m]];
    (*seps)[m] = sp[pick[m]];
  }
  return np;
}

// --------------------------------------------------------------------------------------------- kernels
// (CUDA: the shared Hull copied as ints by the block's threads; here field by field)
fn load_shared_hull(c0: i32, t: i32) {
  if (t == 0) {
    sh.nv = hulls[c0].nv; sh.nf = hulls[c0].nf; sh.ne = hulls[c0].ne; sh.link = hulls[c0].link;
    sh.center = hulls[c0].center; sh.radius = hulls[c0].radius;
  }
  for (var k = t; k < HV; k += 64) { sh.v[k] = hulls[c0].v[k]; }
  for (var k = t; k < HF; k += 64) { sh.fn_[k] = hulls[c0].fn_[k]; }
  for (var k = t; k < 32; k += 64) { sh.fsc[k] = hulls[c0].fsc[k]; }
  for (var k = t; k < 48; k += 64) { sh.fidx[k] = hulls[c0].fidx[k]; }
  for (var k = t; k < HE; k += 64) { sh.e[k] = hulls[c0].e[k]; }
}

@compute @workgroup_size(64)  // (__launch_bounds__(64))
fn k_collide(@builtin(workgroup_id) blockIdx: vec3u, @builtin(local_invocation_id) threadIdx: vec3u) {
  let N = U.N;
  let idx = i32(blockIdx.x) * 64 + i32(threadIdx.x);
  // the hull in shared memory when the block's threads share a collider (N a multiple of the block size)
  let c0 = min(i32(blockIdx.x) * 64 / N, NH - 1);
  let shared_ = N % 64 == 0;
  if (shared_) {
    load_shared_hull(c0, i32(threadIdx.x));
    workgroupBarrier();
  }
  if (idx >= NH * N) { return; }
  let c = idx / N; let i = idx - c * N;
  hsh = shared_;  // (const Hull* H = shared ? &sh : hulls + c)
  hc = c;
  var q: array<f32, NJ>;
  for (var j = 0; j < NJ; j++) { q[j] = S(M.row_q + j, i); }
  let L = link_pose(H_link(), &q);
  let cb = cube_state(i);
  let a = TF[B_chalf(i)]; let margin = P_[p_contact_margin];
  // the box in the link's frame
  let bc = mulTv(L.R, cb.c - L.p);
  var u: array<vec3f, 3>;
  for (var k = 0; k < 3; k++) { u[k] = mulTv(L.R, v3(cb.R.m[k], cb.R.m[3 + k], cb.R.m[6 + k])); }
  let hcen = H_center();
  let r = H_radius();
  let con = B_contacts(M.slot_c[c] * N + i);    // (float* con)
  let imp = B_impulses(M.slot_i[c] * N + i);    // (float* imp)
  let P = M.P;
  let fr = TF[B_fric(c * N + i)];
  // the previous world step's points (for the warm start)
  var old_a: array<vec3f, SP>;
  var old_use: array<bool, SP>;
  var old_lam: array<f32, SP>;
  let old_n = v3(ph[con], ph[con + N], ph[con + 2 * N]);
  for (var k = 0; k < P; k++) {
    let pk = con + (4 + 8 * k) * N;
    old_a[k] = v3(ph[pk], ph[pk + N], ph[pk + 2 * N]);
    old_use[k] = ph[pk + 7 * N] > 0.5f;
    old_lam[k] = ph[imp + k * N];
  }
  var pts: array<vec3f, SP>;
  var seps: array<f32, SP>;
  var nrm = v3(0, 0, 1);
  var np = 0;
  // cull: the hull's bounding sphere against the box
  let d = hcen - bc;
  let dx = max(abs(dot3(d, u[0])) - a, 0.0f); let dy = max(abs(dot3(d, u[1])) - a, 0.0f);
  let dz = max(abs(dot3(d, u[2])) - a, 0.0f);
  if (P_[p_collide_debug] != 1.0f && dx * dx + dy * dy + dz * dz <= (r + margin) * (r + margin)) {
    np = hull_box(bc, u, a, margin, P_[p_contact_slop], &pts, &seps, &nrm);
  }
  // the slot: the normal (hand frame, from the cube toward the link), the friction, then per point the anchors
  let nw = mulv(L.R, nrm);
  ph[con] = nw.x;
  ph[con + N] = nw.y;
  ph[con + 2 * N] = nw.z;
  ph[con + 3 * N] = fr;
  let off = v3(TF[B_ccom(i)], TF[B_ccom(N + i)], TF[B_ccom(2 * N + i)]);
  var taken = array<bool, SP>(false, false, false, false);
  for (var k = 0; k < P; k++) {
    let pk = con + (4 + 8 * k) * N;
    if (k < np) {
      let la = pts[k];
      let rel = la - bc;
      let lb = v3(dot3(rel, u[0]), dot3(rel, u[1]), dot3(rel, u[2])) - off;
      ph[pk] = la.x; ph[pk + N] = la.y; ph[pk + 2 * N] = la.z;
      ph[pk + 3 * N] = lb.x; ph[pk + 4 * N] = lb.y; ph[pk + 5 * N] = lb.z;
      ph[pk + 6 * N] = seps[k];
      ph[pk + 7 * N] = 1.0f;
      // the warm start: the impulse of the nearest previous point within 2 mm (on the link)
      var best = -1;
      var bd = 4e-6f;
      for (var m = 0; m < P; m++) {
        if (!old_use[m] || taken[m]) { continue; }
        let dd = old_a[m] - la;
        let q2 = dot3(dd, dd);
        if (q2 < bd) { bd = q2; best = m; }
      }
      if (best >= 0) { taken[best] = true; }
      ph[imp + k * N] = select(0.0f, old_lam[max(best, 0)], best >= 0);
    } else {
      ph[pk + 6 * N] = 1.0f;
      ph[pk + 7 * N] = 0.0f;
      ph[imp + k * N] = 0.0f;
    }
  }
  if (np == 0 || dot3(nw, old_n) < 0.95f) {
    for (var k = P; k < P + 3; k++) { ph[imp + k * N] = 0.0f; }  // (the friction and twist impulses)
  }
}

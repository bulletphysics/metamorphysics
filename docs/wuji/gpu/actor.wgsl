// The policy's actor as MMP_PPO evaluates it (mmp_ppo: k_obs_in, the GEMMs with bias + ELU, k_act with
// deterministic = 1), for N worlds: wuji_core.cpp's policy_act, one layer a launch. x = (obs - mean) / (std + 1e-2)
// (the first layer's input, from the observation row's actor part), y = x W^T + b with ELU on the hidden layers
// (elu(h) = h > 0 ? h : expm1f(h)), the output layer's first NJ columns (the means) as the actions, zeros after them
// in the env's action row. Each output is a dot product summed in input order in FP32, as wuji_core.cpp does (cuBLAS
// sums in blocks with FMA; the GPU's compiler may contract a * b + c here too).
//
// A 16 x 16 tile of (worlds, outputs) a workgroup; the inputs and weights pass through workgroup memory 16 at a time.

struct AU {
  N: i32, ni: i32, nout: i32, ncols: i32,      // worlds, inputs, outputs computed, outputs written (zeros past nout)
  x_off: i32, x_stride: i32, y_off: i32, y_stride: i32,
  w_off: i32, b_off: i32, mean_off: i32, std_off: i32,  // in wts: W (nout rows of ni), b, the normalizer
  first: i32, last: i32, pad0: i32, pad1: i32,  // first: normalize the input; last: no ELU
}
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<storage, read> wts: array<f32>;
@group(0) @binding(2) var<storage, read_write> xin: array<f32>;
@group(0) @binding(3) var<storage, read_write> yout: array<f32>;

const TS = 16;
const NORM_EPS = 1.0e-2f;  // MMP_PPO.cu's NORM_EPS (rsl_rl's EmpiricalNormalization)
var<workgroup> xs: array<f32, 256>;   // [world][k]
var<workgroup> ws: array<f32, 256>;   // [output][k]

// expm1f (as hand_common.wgsl's: the series on [-1/2, 1/2], Cephes' expf - 1 beyond)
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
fn expm1f_(x: f32) -> f32 {
  if (abs(x) > 0.5f) { return expf_(x) - 1.0f; }
  return x * (1.0f + x * (0.5f + x * (1.6666667163e-1f + x * (4.1666667908e-2f + x * (8.3333337680e-3f +
         x * (1.3888889225e-3f + x * (1.9841270114e-4f + x * (2.4801587642e-5f + x * 2.7557319e-6f))))))));
}

@compute @workgroup_size(16, 16)
fn act_layer(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let tx = i32(lid.x); let ty = i32(lid.y);
  let w = i32(wid.y) * TS + ty;    // this thread's world
  let j = i32(wid.x) * TS + tx;    // this thread's output
  let jl = i32(wid.x) * TS + ty;   // the weight row this thread loads
  var s = 0.0f;
  for (var k0 = 0; k0 < A.ni; k0 += TS) {
    let k = k0 + tx;
    var x = 0.0f;
    if (w < A.N && k < A.ni) {
      x = xin[A.x_off + w * A.x_stride + k];
      if (A.first != 0) { x = (x - wts[A.mean_off + k]) / (wts[A.std_off + k] + NORM_EPS); }
    }
    xs[ty * TS + tx] = x;
    var wv = 0.0f;
    if (jl < A.nout && k < A.ni) { wv = wts[A.w_off + jl * A.ni + k]; }
    ws[ty * TS + tx] = wv;
    workgroupBarrier();
    for (var kk = 0; kk < TS; kk++) { s += xs[ty * TS + kk] * ws[tx * TS + kk]; }  // (past ni: + 0 * 0)
    workgroupBarrier();
  }
  if (w < A.N && j < A.ncols) {
    var y = 0.0f;
    if (j < A.nout) {
      let h = s + wts[A.b_off + j];
      y = select(select(expm1f_(h), h, h > 0.0f), h, A.last != 0);
    }
    yout[A.y_off + w * A.y_stride + j] = y;
  }
}

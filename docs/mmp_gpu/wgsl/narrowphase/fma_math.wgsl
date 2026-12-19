// The narrowphase's vector and quaternion math (shared/MMP_CudaMath.h, MMP_Float4Utils.h, MMP_Quat.h and
// MMP_NarrowphasePrelude.h's) with CUDA's contraction of a product and a sum into one fused multiply-add made
// explicit. Both CUDA builds contract a*b + c (nvcc by default, the CPU engine's GCC with -ffp-contract=fast and
// -march=x86-64-v3); the fma calls here follow the CPU engine's build, which the tests compare with: in a*b + c and
// a*b - c the product is fused, in a sum of products the first, the others rounded first:
//   a.x*b.x + a.y*b.y + a.z*b.z  ->  fma(a.z, b.z, fma(a.x, b.x, a.y*b.y))
// A GPU compiler left to contract the WGSL as it likes rounds these sums differently, which a separating axis test,
// a contact's depth (a difference of world coordinates) or MPR's refinement shows. (common.wgsl's versions leave it
// to the compiler.)
// And CUDA's x / y and sqrtf are IEEE's, correctly rounded (nvcc's defaults, -prec-div=true -prec-sqrt=true, and
// the CPU's); WGSL's are approximations (off by an ulp for a fifth to a third of the values on NVIDIA's Vulkan):
// divcr and sqrtcr round them correctly, with a step of Newton's method through fma.

fn isFinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }

// a / b, correctly rounded
fn divcr(a: f32, b: f32) -> f32 {
  let q = a / b;
  if (!isFinite(q) || q == 0.0) {
    return q;
  }
  let r = fma(-q, b, a);
  return fma(r, 1.0 / b, q);
}
fn div4cr(a: vec4<f32>, b: f32) -> vec4<f32> {
  return vec4<f32>(divcr(a.x, b), divcr(a.y, b), divcr(a.z, b), divcr(a.w, b));
}

// sqrtf, correctly rounded
fn sqrtcr(x: f32) -> f32 {
  let s = sqrt(x);
  if (!(x > 0.0) || !isFinite(x)) {
    return s;
  }
  let r = fma(-s, s, x);
  return fma(r, 0.5 / s, s);
}

// a product rounded on its own, kept out of a contraction with the sum it goes into (the CPU engine's build leaves a
// product unfused where another block of the kernel uses it too: see mprFindPos)
fn mulr(a: f32, b: f32) -> f32 { return fma(a, b, -0.0); }

// dot(): OpenCL's, with w
fn dot4c(a: vec4<f32>, b: vec4<f32>) -> f32 {
  return fma(a.w, b.w, fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)));
}
// dot3F4: dot() of (x, y, z, 0): its 0*0 is folded, the + 0 stays
fn dot3c(a: vec4<f32>, b: vec4<f32>) -> f32 {
  return fma(a.z, b.z, fma(a.x, b.x, a.y * b.y)) + 0.0;
}
// cross() (w 0)
fn cross3c(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(fma(a.y, b.z, -(a.z * b.y)), fma(a.z, b.x, -(a.x * b.z)), fma(a.x, b.y, -(a.y * b.x)), 0.0);
}
// cross() of products rounded on their own (mulr)
fn cross3u(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(mulr(a.y, b.z) - mulr(a.z, b.y), mulr(a.z, b.x) - mulr(a.x, b.z), mulr(a.x, b.y) - mulr(a.y, b.x), 0.0);
}
// qtMul / MMP_cuQuatMul: ans = cross3(a, b); ans += a.w * b + b.w * a; ans.w = a.w * b.w - dot3F4(a, b)
fn quatMulc(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let c = cross3c(a, b);
  return vec4<f32>(c.x + fma(b.x, a.w, a.x * b.w), c.y + fma(b.y, a.w, a.y * b.w), c.z + fma(b.z, a.w, a.z * b.w),
                   fma(a.w, b.w, -dot3c(a, b)));
}
// qtRotate / MMP_cuQuatRotate
fn quatRotatec(q: vec4<f32>, vec: vec4<f32>) -> vec4<f32> {
  var vcpy = vec;
  vcpy.w = 0.0;
  return quatMulc(quatMulc(q, vcpy), quatInvert(q));
}
fn quatInvRotatec(q: vec4<f32>, vec: vec4<f32>) -> vec4<f32> { return quatRotatec(quatInvert(q), vec); }
// transform / MMP_cuTransformPoint
fn transformPointc(point: vec4<f32>, translation: vec4<f32>, orientation: vec4<f32>) -> vec4<f32> {
  return quatRotatec(orientation, point) + translation;
}

// fast_normalize of (x, y, z, 0) (normalize3, MMP_cuFastNormalize4): the CPU's a * (1.f / sqrtf(dot(a, a))) - on the
// GPU CUDA's is a * rsqrtf(...), an approximation
fn normalize3c(a: vec4<f32>) -> vec4<f32> {
  let n = vec4<f32>(a.x, a.y, a.z, 0.0);
  return n * divcr(1.0, sqrtcr(dot3c(n, n)));
}

// lerp3: a + (b - a) * t (w 0)
fn lerp3c(a: vec4<f32>, b: vec4<f32>, t: f32) -> vec4<f32> {
  return vec4<f32>(fma(b.x - a.x, t, a.x), fma(b.y - a.y, t, a.y), fma(b.z - a.z, t, a.z), 0.0);
}

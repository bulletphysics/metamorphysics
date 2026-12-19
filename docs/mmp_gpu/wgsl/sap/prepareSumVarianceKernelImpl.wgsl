// MMP_SapKernelsCUDA.cu: prepareSumVarianceKernelImpl - each small AABB's centre, and its square
// (CUDA's float4 w here is the AABB's int w's added as floats, which nothing reads; 0 here)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.numAabbs) {
    return;
  }
  let smallAabb = allAabbs[smallAabbMapping[i]];
  let s = vec4<f32>((smallAabb.mx + smallAabb.mn) * 0.5, 0.0);
  sum[i] = s;
  sum2[i] = s * s;
}

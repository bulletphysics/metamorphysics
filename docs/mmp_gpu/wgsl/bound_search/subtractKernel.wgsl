// MMP_BoundSearchKernelsCUDA.cu: subtractKernel - C = A - B, nDst entries
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gIdx = i32(gid.x);

  if (u32(gIdx) < P.nDst) {
    C[gIdx] = A[gIdx] - B[gIdx];
  }
}

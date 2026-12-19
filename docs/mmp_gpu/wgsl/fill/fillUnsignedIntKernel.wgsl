// MMP_FillKernelsCUDA.cu: fillUnsignedIntKernel
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gIdx = i32(gid.x);
  if (gIdx < P.num) {
    dstInt[P.offset + gIdx] = P.value;
  }
}

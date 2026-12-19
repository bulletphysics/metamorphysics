// MMP_SolverSetup2CUDA.cu: copyConstraintKernelImpl - gOut[i] = gIn[i] for i below the count
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Launch grids are sized from a reserved capacity so they stay fixed across steps, and the real count is read
  // from device memory here.
  var cbx = P.cb.x;
  if (notNull(3u)) {
    cbx = gCount[0];
  }
  let gIdx = i32(gid.x);
  if (gIdx < cbx) {
    gOut[gIdx] = gIn[gIdx];
  }
}

// MMP_SolverSetup2CUDA.cu: reorderContactKernelImpl - out[i] = in[sortData[i].y] for i below the count
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Launch grids are sized from a reserved capacity so they stay fixed across steps, and the real count is read
  // from device memory here.
  var cbx = P.cb.x;
  if (notNull(4u)) {
    cbx = gCount[0];
  }
  let nContacts = cbx;
  let gIdx = i32(gid.x);
  if (gIdx < nContacts) {
    let srcIdx = sortData[gIdx].y;
    outContacts[gIdx] = inContacts[srcIdx];
  }
}

// MMP_SolverSetup2CUDA.cu: reorderContactsKernel - out[i] = in[order[i]] for i below the count
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  var count = P.n;
  if (notNull(4u)) {
    count = gCount[0];
  }
  if (i < count) {
    outContacts[i] = inContacts[order[i]];
  }
}

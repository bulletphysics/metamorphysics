// MMP_PgsManifoldKernelsCUDA.cu: stampSlotsKernel - each contact's position in the determinism-sorted order, carried
// through the batching in the otherwise unused field (m_unused1).

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.n;
  if (notNull(2u)) {
    n = min(n, gCount[0]);
  }
  let i = i32(gid.x);
  if (i < n) {
    contacts[i].unused1 = i;
  }
}

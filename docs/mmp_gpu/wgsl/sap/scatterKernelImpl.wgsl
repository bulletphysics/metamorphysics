// MMP_SapKernelsCUDA.cu: scatterKernelImpl - the small AABBs in their sorted order
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.numObjects) {
    return;
  }
  sortedAabbs[i] = allAabbs[smallAabbMapping[sortData[i].y]];
}

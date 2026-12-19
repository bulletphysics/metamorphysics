// MMP_SapKernelsCUDA.cu: flipFloatKernelImpl - the sort keys: each small AABB's minimum along the axis
#include "sap/floatFlip.wgsl"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var axis = P.axis;
  if (notNull(5u)) {
    axis = gAxis[0];
  }
  let i = i32(gid.x);
  if (i >= P.numObjects) {
    return;
  }
  sortData[i] = vec2<i32>(bitcast<i32>(floatFlip(allAabbs[smallAabbMapping[i]].mn[axis])), i);
}

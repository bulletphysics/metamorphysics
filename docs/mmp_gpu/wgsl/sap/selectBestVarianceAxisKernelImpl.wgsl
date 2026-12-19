// MMP_SapKernelsCUDA.cu: selectBestVarianceAxisKernelImpl - the sweep axis: the largest variance of the centres
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
  if (wid.x != 0u) {
    return;
  }
  let s = sumTotal[0];
  let s2 = sum2Total[0];
  let inv = 1.0 / f32(P.numAabbs);
  let vx = s2.x - (s.x * s.x) * inv;
  let vy = s2.y - (s.y * s.y) * inv;
  let vz = s2.z - (s.z * s.z) * inv;
  var axis = 0;
  var best = vx;
  if (vy > vx) {
    axis = 1;
    best = vy;
  }
  if (vz > best) {
    axis = 2;
  }
  axisOut[0] = axis;
}

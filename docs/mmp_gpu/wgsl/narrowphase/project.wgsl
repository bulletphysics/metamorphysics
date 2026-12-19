// MMP_SatCUDA.cu's (and MMP_MprCUDA.cu's) project, for the kernels with a `vertices` binding.
#include "narrowphase/fma_math.wgsl"

// A hull's extent along dir, in world space: project() of MMP_SatCUDA.cu (and MMP_MprCUDA.cu's, the same). dot() is
// OpenCL's, with w.
struct Interval { mn: f32, mx: f32 }
fn project(hull: ConvexPolyhedron, pos: vec4<f32>, orn: vec4<f32>, dir: vec4<f32>) -> Interval {
  var mn = FLT_MAX;
  var mx = -FLT_MAX;
  let numVerts = hull.numVertices;
  let localDir = quatInvRotatec(orn, dir);
  let offset = dot4c(pos, dir);
  for (var i = 0; i < numVerts; i++) {
    let dp = dot4c(vertices[hull.vertexOffset + i], localDir);
    if (dp < mn) {
      mn = dp;
    }
    if (dp > mx) {
      mx = dp;
    }
  }
  if (mn > mx) {
    let tmp = mn;
    mn = mx;
    mx = tmp;
  }
  mn += offset;
  mx += offset;
  return Interval(mn, mx);
}

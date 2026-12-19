// MMP_SapKernelsCUDA.cu: reduceVarianceSumsStage1Kernel - a block's sums of a float4 array (a grid-stride loop, then
// a tree in shared memory); launched over the data, then as one block over the partials
const WG: u32 = 64u;   // MMP_SAP_WG_SIZE
var<workgroup> lds: array<vec4<f32>, 64>;
var<workgroup> lds2: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  for (var i = i32(wid.x * WG + lid.x); i < P.n; i += i32(P.gridX * WG)) {
    a += sum[i];
    b += sum2[i];
  }
  lds[lid.x] = a;
  lds2[lid.x] = b;
  workgroupBarrier();
  for (var stride = WG / 2u; stride > 0u; stride >>= 1u) {
    if (lid.x < stride) {
      lds[lid.x] += lds[lid.x + stride];
      lds2[lid.x] += lds2[lid.x + stride];
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    partials[wid.x] = lds[0];
    partials2[wid.x] = lds2[0];
  }
}

// MMP_RadixSort32KernelsCUDA.cu: padSortDataKernel - entries *gN up to the next multiple of 256 (and capacity) get
// key and value 0xffffffff
#include "radix_sort32/radixSort32.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid3: vec3<u32>) {
  let blockSize = i32(ELEMENTS_PER_WORK_ITEM * WG_SIZE);
  let n = min(gN[0], P.capacity);
  let i = n + i32(lid3.x);
  if (i < min((n + blockSize - 1) / blockSize * blockSize, P.capacity)) {
    data[i].key = 0xffffffffu;
    data[i].value = 0xffffffffu;
  }
}

// MMP_RadixSort32KernelsCUDA.cu: what its passes' kernels share (included by them)
const WG_SIZE: u32 = 64u;
const ELEMENTS_PER_WORK_ITEM: u32 = 4u;   // 256 / WG_SIZE
const BITS_PER_PASS: u32 = 4u;
const NUM_BUCKET: u32 = 16u;              // 1 << BITS_PER_PASS

// With a count on the device: the count rounded up to whole blocks, and the blocks per group, for cb.y groups.
// (CUDA's deviceCount(cb, gN) reads *gN itself; here the caller passes whether gN is there and *gN, which it read
// for the whole group with workgroupUniformLoad, as the loops with barriers that these bound need.)
fn deviceCount(cb_: vec4<i32>, hasN: bool, gNValue: i32) -> vec4<i32> {
  var cb = cb_;
  if (hasN) {
    let blockSize = i32(ELEMENTS_PER_WORK_ITEM * WG_SIZE);
    let nBlocks = (min(gNValue, cb.x) + blockSize - 1) / blockSize;
    cb.x = nBlocks * blockSize;
    cb.w = max(1, (nBlocks + cb.y - 1) / cb.y);
  }
  return cb;
}

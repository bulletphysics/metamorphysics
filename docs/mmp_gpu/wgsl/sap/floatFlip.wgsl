// MMP_SapKernelsCUDA.cu's FloatFlip (http://stereopsis.com/radix.html): a float's bits as an unsigned int that
// orders as the float does
fn floatFlip(fl: f32) -> u32 {
  let f = bitcast<u32>(fl);
  let mask = u32(-i32(f >> 31u)) | 0x80000000u;
  return f ^ mask;
}

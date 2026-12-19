// MMP_CopyKernelsCUDA.cu: clampCountKernel - a count clamped to a capacity (failOnOverflow's assert: not here)
@compute @workgroup_size(1)
fn main() {
  outCount[0] = min(count[0], P.capacity);
}

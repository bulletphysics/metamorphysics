// The rollout and GAE use denormalized rewards and values. The clipped
// critic loss receives predictions normalized after the first merge, and
// targets normalized after the second. Use FP64 for the running moments.
// [count, mean, variance, old-value mean/std, return mean/std, scratch 4].
__device__ __forceinline__ float dex_value(float y, const double* moments) {
  if (!moments) return y;
  return fminf(5.f, fmaxf(-5.f, y)) * sqrtf(float(moments[2]) + 1.e-5f) + float(moments[1]);
}

__global__ void dex_moments(const float* v, const float* r, int n, double* stats) {
  int j = blockIdx.y;
  const float* src = j ? r : v;
  double s = 0, q = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    double x = src[i];
    s += x;
    q += x * x;
  }
  for (int k = 16; k; k >>= 1) {
    s += __shfl_down_sync(0xffffffff, s, k);
    q += __shfl_down_sync(0xffffffff, q, k);
  }
  if (!(threadIdx.x & 31)) {
    atomicAdd(stats + 7 + 2 * j, s);
    atomicAdd(stats + 8 + 2 * j, q);
  }
}

__global__ void dex_merge(int n, double* stats) {
  for (int j = 0; j < 2; j++) {
    double count = stats[0], total = count + n;
    double x = stats[7 + 2 * j] / n, var = fmax(0., stats[8 + 2 * j] / n - x * x);
    double d = x - stats[1];
    stats[1] += d * (n / total);
    stats[2] = (count * stats[2] + n * var + d * d * count * n / total) / total;
    stats[0] = total;
    stats[3 + 2 * j] = stats[1];
    stats[4 + 2 * j] = sqrt(stats[2] + 1.e-5);
    stats[7 + 2 * j] = stats[8 + 2 * j] = 0;
  }
}
__device__ __forceinline__ float dex_target(float x, const double* m) {
  return fminf(5.f, fmaxf(-5.f, (x - float(m[0])) / float(m[1])));
}

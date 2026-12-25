// Included inside the MMP PPO implementation after its BF16 helpers.
// Rollout states persist per world. We save only sequence boundaries for BPTT.
struct Rnn {
  int H = 0, K = 0, E = 0, O = 0;
  size_t w = 0;
  float *live = nullptr, *start = nullptr, *work = nullptr, *prev = nullptr, *gates = nullptr, *inv = nullptr,
        *dc = nullptr, *dx = nullptr;
  bf16_t *z = nullptr, *xhat = nullptr, *emb = nullptr, *de = nullptr, *dg = nullptr;
};

__device__ inline float row_sum256(float v) {
  __shared__ float partial[8];
  for (int j = 16; j; j >>= 1) v += __shfl_xor_sync(0xffffffff, v, j);
  __syncthreads();
  if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = threadIdx.x % 32 < 8 ? partial[threadIdx.x % 32] : 0.f;
  for (int j = 4; j; j >>= 1) t += __shfl_xor_sync(0xffffffff, t, j);
  return __shfl_sync(0xffffffff, t, 0);
}
__device__ inline float logistic(float x) { return 1.f / (1.f + expf(-x)); }

// A row contains [normalized obs, previous h] for the actor. The critic
// additionally appends obs to the MLP output before and after the LSTM.
__global__ void dex_pack(Rnn r, const bf16_t* x, const bf16_t* features, int first, int B,
                         const uint8_t* done, const float* history, const int* indices, int N, int snap,
                         int mode) {
  int i = blockIdx.x, row = first + i, H = r.H, K = r.K, extra = K - H - r.O;
  int slot = mode == 2 ? indices[row] : 0;
  bool clear = mode == 2 ? (first > 0 && history[slot - N] != 0) : done[i] != 0;
  const float* state =
      mode == 2 ? (first ? r.work : r.start + 2 * H * ((slot / N / 16) * N + slot % N)) : r.live;
  if (mode != 2 || first) state += i * 2 * H;
  auto z = r.z + row * K;
  for (int j = threadIdx.x; j < H; j += 256) {
    float h = clear ? 0.f : state[j], c = clear ? 0.f : state[j + H];
    stv(z, K - H + j, h);
    r.prev[row * H + j] = c;
    if (mode == 0 && snap >= 0) {
      auto cache = r.start + 2 * H * (snap * N + i);
      cache[j] = h;
      cache[H + j] = c;
    }
  }
  for (int j = threadIdx.x; j < extra; j += 256) {
    z[j] = features[row * extra + j];
#ifdef DEX_GROWTH_WIDTH
    r.emb[row * r.E + H + j] = z[j];
#endif
  }
  for (int j = threadIdx.x; j < r.O; j += 256) {
    z[extra + j] = x[row * r.O + j];
#ifdef DEX_GROWTH_WIDTH
    r.emb[row * r.E + H + extra + j] = x[row * r.O + j];
#else
    if (extra) r.emb[row * r.E + H + j] = x[row * r.O + j];
#endif
  }
}
template <int H>
__global__ void dex_cell(Rnn r, const float* b, int first, int mode) {
  int i = blockIdx.x, row = first + i;
  auto state = (mode == 0 ? r.live : r.work) + i * 2 * H;
  auto q = r.gates + row * 4 * H;
  float a = 0, s = 0, h[H / 256];
#pragma unroll
  for (int u = 0; u < H / 256; u++) {
    int j = threadIdx.x + 256 * u;
    float gate[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int t = k * H + j;
      float v = q[t] + b[t] + b[4 * H + t];
      gate[k] = k == 2 ? tanhf(v) : logistic(v);
      q[t] = gate[k];
    }
    float c = gate[1] * r.prev[row * H + j] + gate[0] * gate[2];
    float v = gate[3] * tanhf(c);
    state[j] = h[u] = v;
    state[j + H] = c;
    a += v;
    s += v * v;
  }
  float m = row_sum256(a) / H;
  float inv = rsqrtf(fmaxf(0.f, row_sum256(s) / H - m * m) + 1.e-5f);
  if (!threadIdx.x) r.inv[row] = inv;
#pragma unroll
  for (int u = 0; u < H / 256; u++) {
    int j = threadIdx.x + 256 * u;
    float v = (h[u] - m) * inv;
    stv(r.xhat, row * H + j, v);
    stv(r.emb, row * r.E + j, v * b[8 * H + j] + b[9 * H + j]);
  }
}

// dH and dC from t+1 must not propagate across the reset after t.
template <int H>
__global__ void dex_cell_grad(Rnn r, const float* gain, int first, bool last, const float* history,
                              const int* idx) {
  int i = blockIdx.x, row = first + i;
  auto q = r.gates + row * 4 * H;
  auto d = r.dg + row * 4 * H;
  bool next = !last && history[idx[row]] == 0.f;
  float sum = 0, prod = 0, dy[H / 256], z[H / 256];
#pragma unroll
  for (int u = 0; u < H / 256; u++) {
    int j = threadIdx.x + 256 * u;
    dy[u] = ldv(r.de, row * r.E + j) * gain[j];
    z[u] = ldv(r.xhat, row * H + j);
    sum += dy[u];
    prod += dy[u] * z[u];
  }
  float dm = row_sum256(sum) / H;
  float ds = row_sum256(prod) / H;
#pragma unroll
  for (int u = 0; u < H / 256; u++) {
    int j = threadIdx.x + 256 * u;
    float dh = (dy[u] - dm - z[u] * ds) * r.inv[row] + (next ? r.dx[(i + 1) * r.K - H + j] : 0.f);
    float a = q[j], f = q[H + j], v = q[2 * H + j], o = q[3 * H + j], c0 = r.prev[row * H + j];
    float tc = tanhf(f * c0 + a * v);
    float dc = dh * o * (1.f - tc * tc) + (next ? r.dc[i * H + j] : 0.f);
    r.dc[i * H + j] = dc * f;
    stv(d, j, dc * v * a * (1.f - a));
    stv(d, H + j, dc * c0 * f * (1.f - f));
    stv(d, 2 * H + j, dc * a * (1.f - v * v));
    stv(d, 3 * H + j, dh * tc * o * (1.f - o));
  }
}

__global__ void dex_ln_grad(Rnn r, int rows, float* g) {
  int j = blockIdx.x * 128 + threadIdx.x;
  float a = 0, b = 0;
  for (int i = blockIdx.y * 64; i < min(rows, int(blockIdx.y + 1) * 64); i++) {
    float d = ldv(r.de, i * r.E + j);
    a += d * ldv(r.xhat, i * r.H + j);
    b += d;
  }
  atomicAdd(g + j, a);
  atomicAdd(g + r.H + j, b);
}
__global__ void dex_elugrad(bf16_t* d, const bf16_t* y, const float* dx, int ld, int cols, int first,
                            int rows, const bf16_t* skip) {
  for (int k = blockIdx.x * 256 + threadIdx.x; k < rows * cols; k += gridDim.x * 256) {
    int j = first * cols + k;
    float v = dx ? dx[(k / cols) * ld + (k % cols)] : ldv(d, j);
    if (skip) v += ldv(skip, (k / cols) * ld + k % cols);
    stv(d, j, v * (1.f + fminf(ldv(y, j), 0.f)));
  }
}
__global__ void dex_sum_bias(const bf16_t* a, float* g, int rows, int cols, bool pair) {
  int j = blockIdx.x * 128 + threadIdx.x;
  float sum = 0;
  for (int i = blockIdx.y * 64; i < min(rows, int(blockIdx.y + 1) * 64); i++) sum += ldv(a, i * cols + j);
  atomicAdd(g + j, sum);
  if (pair) atomicAdd(g + cols + j, sum);
}

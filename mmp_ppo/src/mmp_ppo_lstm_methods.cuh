// Members of PPO. The PPO loss, GAE, observation/value statistics, Adam,
// and CUDA graph ownership are shared with the MMP feed-forward implementation.
Rnn actor_r, critic_r;
#ifdef DEX_GROWTH_WIDTH
static constexpr int actorWidth = DEX_GROWTH_WIDTH;
static constexpr bool keepMLP = true;
#else
static constexpr int actorWidth = 1024;
static constexpr bool keepMLP = false;
#endif
static constexpr int criticWidth = 2 * actorWidth;
void rlayout(Net& net, const int* s, int L, size_t& off) {
  bool ac = &net == &na.net;
  Rnn& r = ac ? actor_r : critic_r;
  int H = r.H = ac ? actorWidth : criticWidth;
  r.O = s[0];
  r.K = H + s[0] + (ac ? 0 : s[2]);
  // The growth path concatenates the original MLP inputs after the recurrent
  // features. A zero recurrent readout reproduces the entire feed-forward net.
  r.E = keepMLP ? r.K : H + (ac ? 0 : s[0]);
  net.L = L;
  for (int j = 0; j <= L; j++) net.sizes[j] = s[j];
  for (int j = 0; j < L; j++) {
    int k = (ac && j == 0) || (!ac && j == L - 1) ? r.E : s[j];
    net.w[j] = off;
    off += padded(size_t(k) * s[j + 1]);
    net.b[j] = off;
    off += padded(s[j + 1]);
  }
  r.w = off;
  off += padded(size_t(r.K) * 4 * H + 10 * H);
}
bool ralloc(Rnn& r) {
  size_t rows = std::max(S, N), H = r.H;
  auto b = [&](size_t n) { return reinterpret_cast<bf16_t*>(alloc((n + 1) / 2)); };
  r.live = alloc(2 * N * H);
  r.start = alloc(2 * N * H * ((T + 15) / 16));
  r.work = alloc(2 * N * H);
  r.prev = alloc(rows * H);
  r.gates = alloc(rows * 4 * H);
  r.inv = alloc(rows);
  r.dc = alloc(N * H);
  r.dx = alloc(size_t(N) * r.K);
  r.z = b(rows * r.K);
  r.xhat = b(rows * H);
  r.emb = b(rows * r.E);
  r.de = b(rows * r.E);
  r.dg = b(rows * 4 * H);
  return r.live && r.start && r.work && r.prev && r.gates && r.inv && r.dc && r.dx && r.z && r.xhat &&
         r.emb && r.de && r.dg;
}
// Row-major products. Forward, input derivative, parameter derivative.
bool rmul(const void* x, const void* y, void* out, int m, int k, int n, int trans = 0, bool b = false) {
  const float one = 1, zero = 0;
  CB(cublasGemmEx(blas, trans == 1 ? CUBLAS_OP_T : CUBLAS_OP_N, trans == 2 ? CUBLAS_OP_T : CUBLAS_OP_N, n, m,
                  k, &one, y, CUDA_R_16BF, trans == 1 ? k : n, x, CUDA_R_16BF, trans == 2 ? m : k, &zero, out,
                  b ? CUDA_R_16BF : CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return true;
}
bool rmlp(const Net& nt, Acts& a, const bf16_t* h, int rows, int width, cudaStream_t st) {
#ifdef MMP_PPO_CUTLASS
  for (int j = 0; j < 2; j++) {
    int n = nt.sizes[j + 1];
    mmpc::Problem q;
    q.M = rows;
    q.N = n;
    q.K = width;
    q.batch = 1;
    q.A = h;
    q.lda = width;
    q.sA = 0;
    q.B = pb + nt.w[j];
    q.ldb = n;
    q.sB = 0;
    q.C = pb + nt.b[j];
    q.ldc = 0;
    q.sC = 0;
    q.D = a.H[j];
    q.ldd = n;
    q.sD = 0;
    if (!cut_gemm(mmpc::kFwdEluB, q, st)) return false;
    h = reinterpret_cast<bf16_t*>(a.H[j]);
    width = n;
  }
  return true;
#else
  return false;
#endif
}
bool rforward(NetBuf& nb, const void* x, Acts& a, int rows, cudaStream_t st, int mode, int tick) {
  bool ac = &nb == &na;
  if (!ac && T == 1) return true;  // supervised updates have no value loss
  Rnn& r = ac ? actor_r : critic_r;
  const Net& nt = nb.net;
  const bf16_t* obs_x = static_cast<const bf16_t*>(x);
  if (!ac && !rmlp(nt, a, obs_x, rows, r.O, st)) return false;
  int B = mode == 2 ? rows / std::min(T, 16) : rows, H = r.H;
  const float* bias = p + r.w + r.K * 4 * H;
  for (int first = 0; first < rows; first += B) {
    dex_pack<<<B, 256, 0, st>>>(r, obs_x, reinterpret_cast<bf16_t*>(a.H[1]), first, B, env_done, buf_done,
                                mb_idx, N, tick % 16 == 0 ? tick / 16 : -1, mode);
    if (!rmul(r.z + first * r.K, pb + r.w, r.gates + first * 4 * H, B, r.K, 4 * H)) return false;
    if (ac)
      dex_cell<actorWidth><<<B, 256, 0, st>>>(r, bias, first, mode);
    else
      dex_cell<criticWidth><<<B, 256, 0, st>>>(r, bias, first, mode);
  }
  if (ac && !rmlp(nt, a, r.emb, rows, r.E, st)) return false;
  const void* last = ac ? static_cast<void*>(a.H[1]) : static_cast<void*>(r.emb);
  return rmul(last, pb + nt.w[2], a.out, rows, ac ? nt.sizes[2] : r.E, nt.sizes[3]);
}
bool rbackward(NetBuf& nb, const void* x, Acts& a, int rows, cudaStream_t st) {
  bool ac = &nb == &na;
  if (!ac && T == 1) return true;
  Rnn& r = ac ? actor_r : critic_r;
  const Net& nt = nb.net;
  int H = r.H, B = rows / std::min(T, 16);
  auto reduce = [&](bf16_t* d, int width, float* grad, bool pair = false) {
    dex_sum_bias<<<dim3(width / 128, (rows + 63) / 64), 128, 0, st>>>(d, grad, rows, width, pair);
  };
  auto elu = [&](int j, int first, int batch, const float* dx) {
    int n = nt.sizes[j + 1];
    dex_elugrad<<<std::min(8192, (n * batch + 255) / 256), 256, 0, st>>>(
        static_cast<bf16_t*>(nb.dz[j]), reinterpret_cast<bf16_t*>(a.H[j]), dx, r.K, n, first, batch,
        keepMLP && dx ? r.de + first * r.E + H : nullptr);
  };
  auto mlp = [&]() {
    for (int j = 1; j >= 0; j--) {
      int k = j == 0 && ac ? r.E : nt.sizes[j], n = nt.sizes[j + 1];
      auto d = static_cast<bf16_t*>(nb.dz[j]);
      const void* in = j ? static_cast<void*>(a.H[j - 1]) : ac ? r.emb : x;
      reduce(d, n, g + nt.b[j]);
      if (!rmul(in, d, g + nt.w[j], k, rows, n, 2)) return false;
      if (j || ac) {
        if (!rmul(d, pb + nt.w[j], j ? nb.dz[j - 1] : r.de, rows, n, k, 1, true)) return false;
        if (j) elu(j - 1, 0, rows, nullptr);
      }
    }
    return true;
  };
  const void* last = ac ? static_cast<void*>(a.H[1]) : static_cast<void*>(r.emb);
  int cols = ac ? nt.sizes[2] : r.E, outputs = nt.sizes[3];
  if (!rmul(last, nb.dout_b, g + nt.w[2], cols, rows, outputs, 2)) return false;
  if (!rmul(nb.dout_b, pb + nt.w[2], ac ? nb.dz[1] : r.de, rows, outputs, cols, 1, true)) return false;
  if (ac) {
    elu(1, 0, rows, nullptr);
    if (!mlp()) return false;
  }
  auto bias = r.w + r.K * 4 * H;
  dex_ln_grad<<<dim3(H / 128, (rows + 63) / 64), 128, 0, st>>>(r, rows, g + bias + 8 * H);
  for (int first = rows - B; first >= 0; first -= B) {
    bool end = first + B == rows;
    if (ac)
      dex_cell_grad<actorWidth><<<B, 256, 0, st>>>(r, p + bias + 8 * H, first, end, buf_done, mb_idx);
    else
      dex_cell_grad<criticWidth><<<B, 256, 0, st>>>(r, p + bias + 8 * H, first, end, buf_done, mb_idx);
    if (first || !ac) {
      if (!rmul(r.dg + first * 4 * H, pb + r.w, r.dx, B, 4 * H, r.K, 1)) return false;
      if (!ac) elu(1, first, B, r.dx);
    }
  }
  if (!rmul(r.z, r.dg, g + r.w, r.K, rows, 4 * H, 2)) return false;
  reduce(r.dg, 4 * H, g + bias, true);
  return ac || mlp();
}

// mmp_ppo_amp_methods.cuh: members of PPO (MMP_PPO.cu) for the AMP discriminator; kernels and the method: mmp_ppo_amp.cuh.
// The iteration: process(t) normalizes the step's discriminator rows into their minibatches (and the replay buffer gets
// them); returns() takes the demonstrations and replay rows into the minibatches, scores the rollout and adds the
// discriminator's reward before the advantages; update() trains the discriminator after the policy, then its normalizer
// learns from the iteration's rows (MimicKit's order).
bool amp_on = false;
MmpPpoAmpConfig amp_cfg = {};
int amp_D = 0, amp_DP = 0, amp_per = 0;
AmpRows amp_rows = {};
Net amp_net;  // sizes: DP, the hidden layers, 1
size_t amp_np = 0;
float *amp_p = nullptr, *amp_g = nullptr, *amp_m = nullptr, *amp_v = nullptr, *amp_stepc = nullptr, *amp_stats = nullptr;
bf16_t* amp_pb = nullptr;
float *amp_mean = nullptr, *amp_istd = nullptr;
double *amp_acc = nullptr, *amp_mom = nullptr, *amp_count = nullptr, *amp_seen = nullptr;
int* amp_learn = nullptr;
const float* amp_env_obs = nullptr;
float* amp_demo_raw = nullptr;
bf16_t* amp_X = nullptr;  // K minibatches of 3 B rows (DP): agent, replay, demonstrations
float* amp_replay = nullptr;
AmpReplay* amp_rp = nullptr;
bf16_t *amp_H[MAX_LAYERS] = {}, *amp_U[MAX_LAYERS] = {}, *amp_Dz[MAX_LAYERS] = {}, *amp_A[MAX_LAYERS] = {}, *amp_G = nullptr, *amp_E = nullptr;
float* amp_delta = nullptr;

bf16_t* amp_alloc_b(size_t n) { return reinterpret_cast<bf16_t*>(alloc((n + 1) / 2)); }
bf16_t* amp_slot_x(int k, int part) const { return amp_X + (size_t(k) * 3 + part) * amp_rows.B * amp_DP; }
int amp_hidden() const { return amp_net.L - 1; }  // (hidden layers; the output layer is amp_net.L - 1)

bool set_amp(const MmpPpoAmpConfig& c, const float* disc_obs) {
#if !defined(MMP_PPO_CUTLASS) || !defined(MMP_PPO_RELU)
  fprintf(stderr, "MMP_PPO: AMP needs the ReLU library with CUTLASS (its gradient penalty assumes ReLU)\n");
  return false;
#else
  const int K = c.minibatches;
  if (!bf || !epi) { fprintf(stderr, "MMP_PPO: AMP needs bf16 (and CUTLASS)\n"); return false; }
  if (c.obs_dim < 4 || c.obs_dim % 4 || K < 1 || N % K || world > 1 || c.num_hidden < 1 || c.num_hidden + 1 > MAX_LAYERS || c.epochs < 0) {
    fprintf(stderr, "MMP_PPO: AMP needs obs_dim a multiple of 4, num_envs a multiple of minibatches, 1 to %d hidden layers, one GPU\n", MAX_LAYERS - 1);
    return false;
  }
  amp_cfg = c;
  amp_D = c.obs_dim;
  amp_DP = round_up(amp_D, 8);
  amp_rows = {N, K, int(size_t(T) * N / K)};
  int s[MAX_LAYERS + 1];
  s[0] = amp_DP;
  for (int k = 0; k < c.num_hidden; ++k) {
    s[k + 1] = c.hidden[k];
    if (s[k + 1] % 8) { fprintf(stderr, "MMP_PPO: AMP hidden widths must be multiples of 8\n"); return false; }
  }
  s[c.num_hidden + 1] = 1;
  size_t off = 0;
  layout(amp_net, s, c.num_hidden + 1, off);
  amp_np = off;
  amp_p = alloc(amp_np); amp_g = alloc(amp_np); amp_m = alloc(amp_np); amp_v = alloc(amp_np); amp_pb = amp_alloc_b(amp_np);
  amp_stepc = alloc(1); amp_stats = alloc(A_N); amp_mean = alloc(amp_D); amp_istd = alloc(amp_D);
  void* q = nullptr;
  CK(cudaMalloc(&q, (4 * size_t(amp_D) + 2) * sizeof(double))); allocs.push_back(q);
  amp_acc = static_cast<double*>(q); amp_mom = amp_acc + 2 * amp_D; amp_count = amp_mom + 2 * amp_D; amp_seen = amp_count + 1;
  CK(cudaMemset(q, 0, (4 * size_t(amp_D) + 2) * sizeof(double)));
  amp_learn = reinterpret_cast<int*>(alloc(1));
  const int one = 1;
  CK(cudaMemcpy(amp_learn, &one, sizeof(int), cudaMemcpyHostToDevice));
  std::vector<float> ones(amp_D, 1.0f);
  CK(cudaMemcpy(amp_istd, ones.data(), amp_D * sizeof(float), cudaMemcpyHostToDevice));
  const size_t B = amp_rows.B, R = 3 * B;
  amp_X = amp_alloc_b(size_t(K) * R * amp_DP);
  amp_demo_raw = alloc(size_t(K) * B * amp_D);
  amp_replay = alloc(size_t(std::max(1, c.replay_size)) * amp_D);
  amp_rp = reinterpret_cast<AmpReplay*>(alloc(sizeof(AmpReplay) / sizeof(float)));
  amp_per = std::max(1, (c.replay_samples + T - 1) / T);
  for (int l = 0; l < amp_hidden(); ++l) {
    const size_t w = s[l + 1];
    amp_H[l] = amp_alloc_b(R * w); amp_U[l] = amp_alloc_b(R * w); amp_Dz[l] = amp_alloc_b(R * w); amp_A[l] = amp_alloc_b(R * w);
  }
  amp_G = amp_alloc_b(R * amp_DP);
  amp_E = amp_alloc_b(R * amp_DP);
  amp_delta = alloc(R);
  for (void* a : allocs) if (!a) { fprintf(stderr, "MMP_PPO: out of device memory (AMP)\n"); return false; }
  amp_env_obs = disc_obs;
  amp_on = true;
  CK(cudaDeviceSynchronize());
  return true;
#endif
}

#ifdef MMP_PPO_CUTLASS
// the hidden layers on rows of X (rows x DP): amp_H
bool amp_forward(const bf16_t* X, int rows, cudaStream_t st) {
  const Net& nt = amp_net;
  const void* h = X;
  int ldh = nt.sizes[0];
  for (int l = 0; l < amp_hidden(); ++l) {
    const int n = nt.sizes[l + 1];
    mmpc::Problem q;
    q.M = rows; q.N = n; q.K = nt.sizes[l]; q.batch = 1;
    q.A = h; q.lda = ldh; q.sA = 0;
    q.B = amp_pb + nt.w[l]; q.ldb = n; q.sB = 0;
    q.C = amp_pb + nt.b[l]; q.ldc = 0; q.sC = 0;
    q.D = amp_H[l]; q.ldd = n; q.sD = 0;
    if (!cut_gemm(mmpc::kFwdEluB, q, st)) return false;
    h = amp_H[l];
    ldh = n;
  }
  return true;
}
#endif

// process(t): the step's rows into their minibatches and the replay buffer
bool amp_process(int t, cudaStream_t st) {
  const dim3 grid((N + AMP_NROWS - 1) / AMP_NROWS, (amp_D / 4 + 127) / 128);
  k_amp_agent<<<grid, 128, 0, st>>>(amp_env_obs, amp_D, amp_DP, amp_rows, t, amp_mean, amp_istd, amp_cfg.obs_clip, amp_acc, amp_learn, amp_X);
  if (amp_cfg.replay_size > 0) k_amp_push<<<N, 128, 0, st>>>(amp_env_obs, amp_D, N, t, T, amp_replay, amp_cfg.replay_size, amp_rp, amp_per, iter);
  return true;
}

// returns(), before the advantages: demonstrations and replay rows into the minibatches; the rollout's discriminator reward
bool amp_returns(cudaStream_t st) {
#ifdef MMP_PPO_CUTLASS
  on_lane(0, st);
  const int K = amp_rows.K, B = amp_rows.B;
  if (amp_cfg.replay_size > 0) k_amp_push_done<<<1, 1, 0, st>>>(amp_rp, amp_cfg.replay_size, (long long)T * N, (long long)T * amp_per);
  const dim3 grid((K * B + AMP_NROWS - 1) / AMP_NROWS, (amp_D / 4 + 127) / 128);
  k_amp_demo<<<grid, 128, 0, st>>>(amp_demo_raw, amp_D, amp_DP, amp_rows, amp_mean, amp_istd, amp_cfg.obs_clip, amp_acc, amp_learn, amp_X);
  if (amp_cfg.replay_size > 0)
    k_amp_replay<<<grid, 128, 0, st>>>(amp_replay, amp_D, amp_DP, amp_rows, amp_cfg.replay_size, amp_rp, amp_mean, amp_istd, amp_cfg.obs_clip, iter, seed, amp_X);
  const int lo = amp_net.L - 1;
  for (int k = 0; k < K; ++k) {
    if (!amp_forward(amp_slot_x(k, 0), B, st)) return false;
    k_amp_head<<<(B + AMP_HEAD_ROWS - 1) / AMP_HEAD_ROWS, 32 * AMP_HEAD_WARPS, 0, st>>>(
        amp_H[lo - 1], B, amp_net.sizes[lo], amp_p + amp_net.w[lo], amp_p + amp_net.b[lo], 1, B, nullptr, nullptr, nullptr, nullptr, amp_stats, amp_rows, k,
        amp_cfg.reward_scale, amp_cfg.disc_weight, buf_rew);
  }
  return true;
#else
  return false;
#endif
}

// one step of the discriminator on minibatch k
bool amp_train_step(int k, bool last, cudaStream_t st) {
#ifdef MMP_PPO_CUTLASS
  const Net& nt = amp_net;
  const int B = amp_rows.B, R = 3 * B, lo = nt.L - 1, nh = amp_hidden();
  const bf16_t* X = amp_slot_x(k, 0);
  CK(cudaMemsetAsync(amp_g, 0, amp_np * sizeof(float), st));
  if (!amp_forward(X, R, st)) return false;
  const int HL = nt.sizes[lo];
  k_amp_head<<<(R + AMP_HEAD_ROWS - 1) / AMP_HEAD_ROWS, 32 * AMP_HEAD_WARPS, 0, st>>>(
      amp_H[nh - 1], R, HL, amp_p + nt.w[lo], amp_p + nt.b[lo], 0, B, amp_delta, amp_U[nh - 1], nullptr, amp_g + nt.b[lo], amp_stats, amp_rows, k, 0.0f, 0.0f,
      nullptr);
  auto wcolsum = [&](const bf16_t* M, int rows, int cols, float* out) {  // out += M^T delta
    const dim3 grid((rows + AMP_COL_ROWS - 1) / AMP_COL_ROWS, (cols + 127) / 128);
    k_amp_wcolsum<<<grid, 128, 0, st>>>(M, amp_delta, rows, cols, out);
  };
  wcolsum(amp_H[nh - 1], R, HL, amp_g + nt.w[lo]);  // the output weights: H_L^T delta
  // the U chain (all rows): U_l = (U_{l+1} W_{l+1}^T) * m_l
  for (int l = nh - 1; l >= 1; --l) {
    const int wl = nt.sizes[l + 1], wp = nt.sizes[l];
    mmpc::Problem q;
    q.M = R; q.N = wp; q.K = wl; q.batch = 1;
    q.A = amp_U[l]; q.lda = wl; q.sA = 0;
    q.B = amp_pb + nt.w[l]; q.ldb = wl; q.sB = 0;
    q.C = amp_H[l - 1]; q.ldc = wp; q.sC = 0;
    q.D = amp_U[l - 1]; q.ldd = wp; q.sD = 0;
    if (!cut_gemm(mmpc::kBwdEluGradB, q, st)) return false;
  }
  for (int l = 0; l < nh; ++l) wcolsum(amp_U[l], R, nt.sizes[l + 1], amp_g + nt.b[l]);  // the biases: sum delta U_l
  // the gradient penalty on rows [g0, R): Gh = 2 c U_1 W_1^T, A_l = (A_{l-1} W_l) * m_l
  const bool gp = amp_cfg.grad_penalty > 0.0f;
  const int g0 = amp_cfg.gp_agent ? 0 : 2 * B, rg = R - g0, DP = amp_DP;
  if (gp) {
    const int h1 = nt.sizes[1];
    const float c_a = amp_cfg.grad_penalty * 0.5f / (2.0f * B), c_d = amp_cfg.grad_penalty * 0.5f / B;
    for (int part = amp_cfg.gp_agent ? 0 : 1; part < 2; ++part) {  // the agent's rows, then the demonstrations'
      const int r0 = part ? 2 * B : 0, rows = part ? B : 2 * B;
      mmpc::Problem q;
      q.M = rows; q.N = DP; q.K = h1; q.batch = 1; q.alpha = 2.0f * (part ? c_d : c_a);
      q.A = amp_U[0] + size_t(r0) * h1; q.lda = h1; q.sA = 0;
      q.B = amp_pb + nt.w[0]; q.ldb = h1; q.sB = 0;
      q.C = amp_G + size_t(r0 - g0) * DP; q.ldc = DP; q.sC = 0;
      q.D = amp_G + size_t(r0 - g0) * DP; q.ldd = DP; q.sD = 0;
      if (!cut_gemm(mmpc::kLinB, q, st)) return false;
      if (last) {
        const float c = part ? c_d : c_a, scale = 0.5f / (4.0f * c * c * rows);  // 0.5 mean |G|^2 of the group
        k_amp_gp_value<<<(rows + 7) / 8, 256, 0, st>>>(amp_G + size_t(r0 - g0) * DP, rows, DP, scale, amp_stats + A_GP);
      }
    }
    for (int l = 0; l < nh; ++l) {
      const int n = nt.sizes[l + 1];
      mmpc::Problem q;
      q.M = rg; q.N = n; q.K = nt.sizes[l]; q.batch = 1;
      q.A = l == 0 ? static_cast<const void*>(amp_G) : static_cast<const void*>(amp_A[l - 1]); q.lda = nt.sizes[l]; q.sA = 0;
      q.B = amp_pb + nt.w[l]; q.ldb = n; q.sB = 0;
      q.C = amp_H[l] + size_t(g0) * n; q.ldc = n; q.sC = 0;
      q.D = amp_A[l]; q.ldd = n; q.sD = 0;
      if (!cut_gemm(mmpc::kFwdMaskB, q, st)) return false;
    }
    const dim3 grid((rg + BWD_ROWS_C - 1) / BWD_ROWS_C, (HL + 127) / 128);
    k_colsum<<<grid, 128, 0, st>>>(amp_A[nh - 1], amp_g + nt.w[lo], rg, HL);  // the output weights: colsum(A_L)
  }
  // the weight gradients, one GEMM a layer: E_l = delta * In_l + (Gh | A_{l-1}) (In_0 = X, In_l = H_{l-1}), dW_l = E_l^T U_l
  for (int l = 0; l < nh; ++l) {
    const int w = nt.sizes[l];
    const bf16_t* in = l == 0 ? X : amp_H[l - 1];
    const bf16_t* add = !gp ? nullptr : l == 0 ? amp_G : amp_A[l - 1];
    bf16_t* E = l == 0 ? amp_E : amp_Dz[l - 1];
    const size_t n8 = size_t(R) * w / 8;
    k_amp_combine<<<int(std::min<size_t>(8192, (n8 + 255) / 256)), 256, 0, st>>>(in, amp_delta, add, g0, R, w, E);
    if (!gemm_tn_ld(E, w, amp_U[l], nt.sizes[l + 1], amp_g + nt.w[l], R, w, nt.sizes[l + 1], 1)) return false;
  }
  k_amp_opt<<<std::min(4096, int((amp_np + 255) / 256)), 256, 0, st>>>(amp_p, amp_g, nullptr, amp_m, amp_v, int(amp_np), int(nt.w[lo]), int(nt.w[lo] + HL),
                                                                     amp_cfg.logit_reg, amp_cfg.optimizer == 0, amp_cfg.learning_rate, amp_cfg.weight_decay, amp_stepc, amp_pb);
  k_amp_step<<<1, 1, 0, st>>>(amp_stepc);
  return true;
#else
  return false;
#endif
}

// update(), after the policy: the discriminator's epochs, then its normalizer learns from the iteration's rows
bool amp_update(cudaStream_t st) {
  on_lane(0, st);
  for (int e = 0; e < amp_cfg.epochs; ++e)
    for (int k = 0; k < amp_rows.K; ++k)
      if (!amp_train_step(k, e == amp_cfg.epochs - 1 && k == amp_rows.K - 1, st)) return false;
  k_amp_norm_finish<<<1, 256, 0, st>>>(amp_acc, amp_mom, amp_mean, amp_istd, amp_D, amp_count, 2.0 * double(T) * N, amp_seen, double(T) * N, amp_cfg.norm_samples, amp_learn);
  return true;
}

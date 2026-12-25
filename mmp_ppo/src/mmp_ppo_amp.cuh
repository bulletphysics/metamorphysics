// mmp_ppo_amp.cuh: kernels of the AMP discriminator (Peng et al. 2021, "AMP: Adversarial Motion Priors"; MimicKit's AMPAgent),
// included by MMP_PPO.cu in its anonymous namespace. The members of PPO that use them: mmp_ppo_amp_methods.cuh.
//
// The discriminator is a ReLU MLP D(x) on normalized observations x of the motion (the environment's rows of `obs_dim`
// floats). Each iteration it scores the rollout's transitions: reward = task_weight * env reward + disc_weight * r_D,
// r_D = -log(max(1 - sigmoid(D(x)), 1e-4)) * reward_scale. Then it learns to tell the agent (its rollout and a replay buffer
// of older rollouts, label 0) from demonstrations (label 1) with
//   0.5 (BCE over agent rows + BCE over demonstrations) + grad_penalty 0.5 (mean_demo |dD/dx|^2 + mean_agent |dD/dx|^2)
//   + logit_reg |w_out|^2,
// and SGD with momentum (MimicKit) or Adam.
//
// The gradient penalty without a second autograd pass. For a ReLU network the masks m_l = 1[h_l > 0] are constant almost
// everywhere, so with U_L = m_L * w_out and U_l = (U_{l+1} W_{l+1}^T) * m_l (rows: samples; y = x W + b):
//   dD/dx = G = U_1 W_1^T,  and with Gh = 2 c G (c: the penalty's weight per row), A_1 = (Gh W_1) * m_1,
//   A_l = (A_{l-1} W_l) * m_l:   d/dW_1 = Gh^T U_1,  d/dW_l = A_{l-1}^T U_l,  d/dw_out = colsum(A_L); the biases get none.
// The cross-entropy's gradient is a row scaling of the same: with delta the loss's derivative by the logits,
//   D_l = delta * U_l:   d/dW_1 = X^T D_1,  d/dW_l = H_{l-1}^T D_l,  d/db_l = colsum(D_l),  d/dw_out = H_L^T delta.
// Both together, one GEMM a layer:  d/dW_1 = (delta * X + Gh)^T U_1,  d/dW_l = (delta * H_{l-1} + A_{l-1})^T U_l (E, F below),
// and d/db_l = sum_rows delta U_l. So one step is the forward pass, the U chain (all rows), the G and A chains (the
// penalty's rows) and one weight-gradient GEMM a layer: BF16 GEMMs (CUTLASS with the masks in their epilogues, cuBLASLt for
// the weight gradients) and a few passes over rows.
//
// Rows. Like the direct minibatches of the policy, every observation is normalized once into its final place: minibatch k
// is X_k = [agent rows (B) | replay rows (B) | demonstrations (B)], B = T N / K, the agent's step t of env i in minibatch
// (i + t) mod K. The replay buffer keeps raw rows (MimicKit: 200000, all rows of an iteration until full, then 1000).
#pragma once

enum { A_LOSS, A_GP, A_AGENT_ACC, A_DEMO_ACC, A_AGENT_LOGIT, A_DEMO_LOGIT, A_LOGIT_LOSS, A_REW, A_REW_SQ, A_STEPS, A_GP_STEPS, A_N = 16 };
constexpr float AMP_MIN_STD = 1.0e-4f;  // MimicKit's Normalizer: std >= min_std

struct AmpRows { int N, K, B; };  // envs, minibatches, agent rows a minibatch (T N / K); N a multiple of K
__host__ __device__ __forceinline__ void amp_slot(int t, int i, AmpRows a, int& k, int& j) { k = (i + t) % a.K; j = t * (a.N / a.K) + i / a.K; }
__host__ __device__ __forceinline__ int amp_src(int k, int j, AmpRows a) {  // the rollout's row t N + i of minibatch k's agent row j
  const int q = a.N / a.K, t = j / q;
  return t * a.N + (j - t * q) * a.K + ((k - t) % a.K + a.K) % a.K;
}

// replay buffer state (device): the next row's index (counting all rows ever written), the rows in it
struct AmpReplay { long long next, fill; };

// x -> clip((x - mean) / std) in BF16 (rows of DP: D values, then zeros), and the columns' sums (learn: the normalizer learns)
__device__ __forceinline__ unsigned short amp_norm1(float x, float m, float is, float clip) {
  const bf16_t h = __float2bfloat16(fminf(fmaxf((x - m) * is, -clip), clip));
  return *reinterpret_cast<const unsigned short*>(&h);
}
// a block: AMP_NROWS rows, a thread 4 columns (blockIdx.y: 512 columns a block). src(r): the raw row r (D floats), dst(r): its row
constexpr int AMP_NROWS = 64;
template <class Src, class Dst>
__device__ __forceinline__ void amp_norm_rows(Src src, Dst dst, int rows, int D, const float* __restrict__ mean, const float* __restrict__ istd, float clip,
                                              double* __restrict__ acc, bool learn) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x, r0 = blockIdx.x * AMP_NROWS, r1 = min(rows, r0 + AMP_NROWS);
  if (4 * c >= D) return;
  const float4 m = reinterpret_cast<const float4*>(mean)[c], s = reinterpret_cast<const float4*>(istd)[c];
  float4 s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0};
  for (int r = r0; r < r1; ++r) {
    const float* p = src(r);
    if (!p) continue;
    const float4 x = reinterpret_cast<const float4*>(p)[c];
    if (learn) {
      s1.x += x.x; s1.y += x.y; s1.z += x.z; s1.w += x.w;
      s2.x = fmaf(x.x, x.x, s2.x); s2.y = fmaf(x.y, x.y, s2.y); s2.z = fmaf(x.z, x.z, s2.z); s2.w = fmaf(x.w, x.w, s2.w);
    }
    const ushort4 o = {amp_norm1(x.x, m.x, s.x, clip), amp_norm1(x.y, m.y, s.y, clip), amp_norm1(x.z, m.z, s.z, clip), amp_norm1(x.w, m.w, s.w, clip)};
    *reinterpret_cast<ushort4*>(dst(r) + 4 * c) = o;  // (DP and D: multiples of 4 and 8)
  }
  if (learn && acc) {
    double *a = acc + 4 * c, *b = acc + D + 4 * c;
    atomicAdd(a, double(s1.x)); atomicAdd(a + 1, double(s1.y)); atomicAdd(a + 2, double(s1.z)); atomicAdd(a + 3, double(s1.w));
    atomicAdd(b, double(s2.x)); atomicAdd(b + 1, double(s2.y)); atomicAdd(b + 2, double(s2.z)); atomicAdd(b + 3, double(s2.w));
  }
}
// a rollout step's rows (N, D) into their minibatches' agent rows (X: K slots of 3 B rows of DP); the replay buffer gets them
// (all until it is full, then rows [off, off + per) of the step)
__global__ void k_amp_agent(const float* __restrict__ raw, int D, int DP, AmpRows a, int t, const float* __restrict__ mean, const float* __restrict__ istd,
                            float clip, double* __restrict__ acc, const int* __restrict__ learn, bf16_t* __restrict__ X) {
  amp_norm_rows([&](int r) { return raw + size_t(r) * D; },
                [&](int r) { int k, j; amp_slot(t, r, a, k, j); return X + (size_t(k) * 3 * a.B + j) * DP; }, a.N, D, mean, istd, clip, acc, *learn != 0);
}
__global__ void k_amp_push(const float* __restrict__ raw, int D, int N, int t, int T, float* __restrict__ replay, int size, const AmpReplay* __restrict__ rp,
                           int per, const unsigned* __restrict__ iter) {
  const bool full = rp->fill >= size;
  const int i = blockIdx.x;
  long long slot;
  if (!full) {
    slot = rp->next + (long long)t * N + i;
  } else {
    const int off = int(hash32(*iter * 0x9e3779b9u + 0x7f4a7c15u) % uint32_t(max(1, N - per + 1)));
    if (i < off || i >= off + per) return;
    slot = rp->next + (long long)t * per + (i - off);
  }
  const float4* s = reinterpret_cast<const float4*>(raw + size_t(i) * D);
  float4* d = reinterpret_cast<float4*>(replay + size_t(slot % size) * D);
  for (int c = threadIdx.x; c < D / 4; c += blockDim.x) d[c] = s[c];
}
__global__ void k_amp_push_done(AmpReplay* rp, int size, long long all, long long per) {  // after the rollout
  if (rp->fill >= size) { rp->next += per; return; }
  rp->next += all;
  rp->fill = min((long long)size, rp->fill + all);
}
// the demonstrations (K B rows, D floats) into their slots
__global__ void k_amp_demo(const float* __restrict__ raw, int D, int DP, AmpRows a, const float* __restrict__ mean, const float* __restrict__ istd,
                           float clip, double* __restrict__ acc, const int* __restrict__ learn, bf16_t* __restrict__ X) {
  amp_norm_rows([&](int r) { return raw + size_t(r) * D; }, [&](int r) { const int k = r / a.B, j = r - k * a.B; return X + (size_t(k) * 3 + 2) * a.B * DP + size_t(j) * DP; },
                a.K * a.B, D, mean, istd, clip, acc, *learn != 0);
}
// random rows of the replay buffer into the slots' replay rows (normalized with today's statistics, as MimicKit)
__global__ void k_amp_replay(const float* __restrict__ replay, int D, int DP, AmpRows a, int size, const AmpReplay* __restrict__ rp, const float* __restrict__ mean,
                             const float* __restrict__ istd, float clip, const unsigned* __restrict__ iter, unsigned long long seed, bf16_t* __restrict__ X) {
  const long long n = rp->fill < size ? rp->fill : size;
  const uint32_t key = hash32(uint32_t(seed) ^ hash32(*iter + 0x2545f491u));
  amp_norm_rows([&](int r) { return n > 0 ? replay + size_t(hash32(key + 0x9e3779b9u * uint32_t(r)) % uint32_t(n)) * D : nullptr; },
                [&](int r) { const int k = r / a.B, j = r - k * a.B; return X + (size_t(k) * 3 + 1) * a.B * DP + size_t(j) * DP; },
                a.K * a.B, D, mean, istd, clip, nullptr, false);
}
// the normalizer learns from the iteration's sums (MimicKit's Normalizer.update: means of x and x^2 weighted by counts); seen:
// the agent's rows so far, learn: whether the next iteration's rows count (seen < cap)
__global__ void k_amp_norm_finish(double* __restrict__ acc, double* __restrict__ mom, float* __restrict__ mean, float* __restrict__ istd, int D, double* count,
                                  double rows, double* seen, double agent_rows, double cap, int* learn) {
  if (!*learn) return;
  const double n = rows, total = *count + n, wo = *count / total, wn = n / total;
  __syncthreads();
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    const double m = wo * mom[c] + wn * acc[c] / n, sq = wo * mom[D + c] + wn * acc[D + c] / n;
    mom[c] = m; mom[D + c] = sq;
    mean[c] = float(m);
    istd[c] = 1.0f / fmaxf(sqrtf(float(fmax(sq - m * m, 0.0))), AMP_MIN_STD);
    acc[c] = 0.0; acc[D + c] = 0.0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *count = total;
    *seen += agent_rows;
    *learn = cap <= 0.0 || *seen < cap;
  }
}

// The output layer, a warp a row: the logit y = h w + b; then
//   mode 0 (training): delta (the BCE's derivative: agent rows [0, 2B) label 0, demonstrations [2B, 3B) label 1), U_L = m w and
//     D_L = delta U_L (BF16), the bias gradient of the output, the statistics;
//   mode 1 (reward): r_D into the rollout's rewards (rows: minibatch k's agent rows).
constexpr int AMP_HEAD_WARPS = 8, AMP_HEAD_ROWS = 64;  // rows a block
__global__ void __launch_bounds__(32 * AMP_HEAD_WARPS) k_amp_head(const bf16_t* __restrict__ H, int rows, int HL, const float* __restrict__ w, const float* __restrict__ b,
                                                                  int mode, int B, float* __restrict__ delta, bf16_t* __restrict__ U, bf16_t* __restrict__ Dz,
                                                                  float* __restrict__ gb_out, float* __restrict__ stats, AmpRows a, int k, float rscale,
                                                                  float rweight, float* __restrict__ buf_rew) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = blockIdx.x * AMP_HEAD_ROWS;
  const float inv_a = 0.5f / (2.0f * B), inv_d = 0.5f / B;
  float s_loss = 0.0f, s_acc_a = 0.0f, s_acc_d = 0.0f, s_lg_a = 0.0f, s_lg_d = 0.0f, s_db = 0.0f, s_r = 0.0f, s_r2 = 0.0f;
  for (int r = r0 + warp; r < min(rows, r0 + AMP_HEAD_ROWS); r += AMP_HEAD_WARPS) {
    const uint4* h = reinterpret_cast<const uint4*>(H + size_t(r) * HL);
    float y = 0.0f;
    for (int c = lane; c < HL / 8; c += 32) {
      const uint4 v = h[c];
      const bf16_t* e = reinterpret_cast<const bf16_t*>(&v);
      #pragma unroll
      for (int q = 0; q < 8; ++q) y = fmaf(__bfloat162float(e[q]), w[8 * c + q], y);
    }
    y = warp_sum(y) + b[0];
    if (mode == 1) {
      const float rd = fminf(fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y))), 9.21034037f) * rscale;  // -log(max(sigmoid(-y), 1e-4))
      if (lane == 0) {
        buf_rew[amp_src(k, r, a)] += rweight * rd;
        s_r += rd; s_r2 += rd * rd;
      }
      continue;
    }
    const bool demo = r >= 2 * B;
    const float p = 1.0f / (1.0f + expf(-y)), d = demo ? (p - 1.0f) * inv_d : p * inv_a;
    const float bce = demo ? fmaxf(-y, 0.0f) + log1pf(expf(-fabsf(y))) : fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)));
    if (lane == 0) {
      delta[r] = d;
      s_loss += bce * (demo ? inv_d : inv_a);
      if (demo) { s_acc_d += y > 0.0f; s_lg_d += y; } else { s_acc_a += y < 0.0f; s_lg_a += y; }
      s_db += d;
    }
    uint4* u = reinterpret_cast<uint4*>(U + size_t(r) * HL);
    uint4* dz = reinterpret_cast<uint4*>(Dz + size_t(r) * HL);
    for (int c = lane; c < HL / 8; c += 32) {
      const uint4 v = h[c];
      const bf16_t* e = reinterpret_cast<const bf16_t*>(&v);
      uint4 uo, dzo;
      bf16_t* ue = reinterpret_cast<bf16_t*>(&uo);
      bf16_t* de = reinterpret_cast<bf16_t*>(&dzo);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float m = __bfloat162float(e[q]) > 0.0f ? w[8 * c + q] : 0.0f;
        ue[q] = __float2bfloat16(m);
        de[q] = __float2bfloat16(d * m);
      }
      u[c] = uo;
      if (Dz) dz[c] = dzo;
    }
  }
  __shared__ float sh[AMP_HEAD_WARPS][8];
  if (lane == 0) { sh[warp][0] = s_loss; sh[warp][1] = s_acc_a; sh[warp][2] = s_acc_d; sh[warp][3] = s_lg_a; sh[warp][4] = s_lg_d; sh[warp][5] = s_db; sh[warp][6] = s_r; sh[warp][7] = s_r2; }
  __syncthreads();
  if (threadIdx.x < 8) {
    float t = 0.0f;
    for (int q = 0; q < AMP_HEAD_WARPS; ++q) t += sh[q][threadIdx.x];
    if (mode == 1) {
      if (threadIdx.x == 6) atomicAdd(&stats[A_REW], t);
      if (threadIdx.x == 7) atomicAdd(&stats[A_REW_SQ], t);
    } else {
      const int to[6] = {A_LOSS, A_AGENT_ACC, A_DEMO_ACC, A_AGENT_LOGIT, A_DEMO_LOGIT, -1};
      const float scale[6] = {1.0f, 1.0f / (2 * B), 1.0f / B, 1.0f / (2 * B), 1.0f / B, 1.0f};
      if (threadIdx.x < 5) atomicAdd(&stats[to[threadIdx.x]], t * scale[threadIdx.x]);
      if (threadIdx.x == 5) atomicAdd(gb_out, t);
    }
  }
}
// G[c] += sum_r delta[r] H[r][c] (the output weights' gradient), a thread a column
constexpr int AMP_COL_ROWS = 128;
__global__ void k_amp_wcolsum(const bf16_t* __restrict__ H, const float* __restrict__ delta, int rows, int cols, float* __restrict__ G) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  const int r0 = blockIdx.x * AMP_COL_ROWS, r1 = min(rows, r0 + AMP_COL_ROWS);
  float s = 0.0f;
  for (int r = r0; r < r1; ++r) s = fmaf(delta[r], __bfloat162float(H[size_t(r) * cols + c]), s);
  atomicAdd(&G[c], s);
}
// E = delta * In + Add (rows >= g0: Add's row r - g0; null: none), BF16 rows of cols (a multiple of 8), 8 columns a thread
__global__ void k_amp_combine(const bf16_t* __restrict__ In, const float* __restrict__ delta, const bf16_t* __restrict__ Add, int g0, int rows, int cols,
                              bf16_t* __restrict__ E) {
  const int c8 = cols / 8;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size_t(rows) * c8; i += size_t(gridDim.x) * blockDim.x) {
    const int r = int(i / c8);
    const float d = delta[r];
    const uint4 x = reinterpret_cast<const uint4*>(In)[i];
    uint4 a = {0, 0, 0, 0}, o;
    if (Add && r >= g0) a = reinterpret_cast<const uint4*>(Add)[i - size_t(g0) * c8];
    const bf16_t *xe = reinterpret_cast<const bf16_t*>(&x), *ae = reinterpret_cast<const bf16_t*>(&a);
    bf16_t* oe = reinterpret_cast<bf16_t*>(&o);
    #pragma unroll
    for (int q = 0; q < 8; ++q) oe[q] = __float2bfloat16(fmaf(d, __bfloat162float(xe[q]), __bfloat162float(ae[q])));
    reinterpret_cast<uint4*>(E)[i] = o;
  }
}
// the penalty's value for the statistics: sum over rows of |Gh|^2 / (2 c)^2, per group
__global__ void k_amp_gp_value(const bf16_t* __restrict__ Gh, int rows, int cols, float scale, float* __restrict__ out) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= rows) return;
  float s = 0.0f;
  for (int c = lane; c < cols; c += 32) { const float g = __bfloat162float(Gh[size_t(r) * cols + c]); s = fmaf(g, g, s); }
  s = warp_sum(s);
  if (lane == 0) atomicAdd(out, s * scale);
}
// SGD with momentum (torch.optim.SGD: d = g + wd p; m = mu m + d; p -= lr m) or Adam (decoupled weight decay); g2: the penalty's
// part of the gradient; the logit regularization 2 reg w_out on [out0, out1)
__global__ void k_amp_opt(float* __restrict__ p, const float* __restrict__ g, const float* __restrict__ g2, float* __restrict__ m, float* __restrict__ v, int n,
                          int out0, int out1, float logit_reg, int adam, float lr, float wd, float* step, bf16_t* __restrict__ pb) {
  const float t = *step + 1.0f;
  const float bc1 = 1.0f - powf(0.9f, t), bc2 = 1.0f - powf(0.999f, t);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float gi = g2 ? g[i] + g2[i] : g[i];
    if (i >= out0 && i < out1) gi += 2.0f * logit_reg * p[i];
    float pi = p[i];
    if (adam) {
      const float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
      m[i] = mi; v[i] = vi;
      pi -= lr * (wd * pi + (mi / bc1) / (sqrtf(vi / bc2) + 1.0e-8f));
    } else {
      const float mi = 0.9f * m[i] + gi + wd * pi;
      m[i] = mi;
      pi -= lr * mi;
    }
    p[i] = pi;
    if (pb) pb[i] = __float2bfloat16(pi);
  }
}
__global__ void k_amp_step(float* step) { *step += 1.0f; }
__global__ void k_amp_begin(float* stats) { if (threadIdx.x < A_N) stats[threadIdx.x] = 0.0f; }

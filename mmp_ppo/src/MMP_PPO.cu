// MMP_PPO: PPO for MLP actor-critic policies in plain CUDA (kernels, cuBLASLt and CUTLASS), with every step enqueued
// on a stream the caller gives, so that a whole training iteration - the rollout with the environment's own kernels in
// between, the returns and the minibatch updates - can be captured into one CUDA graph and replayed.
//
// This copy (Wuji-Hand2-Metamorphysics) is rsl_rl 5.4.2's PPO as wuji-isaaclab's WujiHand2ReorientPPORunnerCfg
// configures it:
//   - an actor and a critic of their own depths and widths (207 -> 512-256-128 -> 40 and 413 -> 512-512-256-128 -> 1,
//     ELU), each with its own observations (one raw row a robot: the actor's, then the critic's) normalized as
//     rsl_rl's EmpiricalNormalization (eps 1e-2) does, the statistics updated at every environment step from that
//     step's observations (rsl_rl 5.4's process_env_step; norm_per_step = 0: once an iteration from the rollout's rows,
//     as rsl_rl 5.5);
//   - the actor's output a HeteroscedasticGaussianDistribution with std_type "scalar": its last layer gives the means
//     and the standard deviations of the actions, std = clamp(output, std_min, std_max) (0.2, 50), its gradient zero
//     where clamped; log-probabilities, entropy and KL per sample;
//   - clipped surrogate, value loss (clipped or not), entropy bonus, GAE with time-out bootstrapping, global advantage
//     normalization, one random permutation per update shared by its epochs, per-network gradient-norm clipping (the
//     actor's and the critic's parameters separately), Adam, a fixed or the adaptive KL learning rate.
// Every scalar (learning rate, KL, Adam step, loss statistics, normalizers) stays on the device.
//
// The two networks are two chains of GEMMs: with CUTLASS (epi = 1) the hidden layers' GEMMs have bias + ELU
// (forward) and elu' with the bias gradients' column sums (backward) fused into their epilogues, the output layers
// are cuBLASLt GEMMs (each shape's algorithm chosen by timing); without, cuBLASLt GEMMs and separate bias/ELU kernels.
// GEMMs in TF32 on the tensor cores (default), FP32 (tf32 = 0, rsl_rl's precision), or BF16 with FP32 accumulation
// (bf16 = 1, CUTLASS path). With streams = 3 the actor's chain runs on one lane and the critic's on another,
// concurrently (forward passes, backward passes), joined before the loss and before the gradient norms; inside a
// capture the fork and join events become parallel branches of the graph.
//
// Layout: parameters, gradients and Adam moments are flat float arrays; each tensor starts at a multiple of 64 floats.
// A network's weights are (in, out) row-major, so that y = x W + b; the critic follows the actor. The actor's outputs
// are AO = 2 AP columns: the AP means (the Ar actions, padded to a multiple of 4), then the AP standard deviations.
// All batches are row-major (rows, features).
//
// Differences that change no result beyond rounding and random draws: the environment's buffers are read and written
// in place, elu'(z) is taken from h = elu(z), the advantages are normalized as the minibatches read them, the
// permutation is a keyed Feistel bijection evaluated per index (no sort), and the per-minibatch accumulators are
// zeroed together with the gradients by one memset.
#include "../include/mmp_ppo.h"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <curand_kernel.h>
#include <dlfcn.h>
#include <sys/stat.h>
#ifdef MMP_PPO_CUTLASS
#include "MMP_PPO_cutlass.cuh"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <initializer_list>
#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace {

#include "mmp_ppo_value.cuh"

constexpr int MAX_LAYERS = 8;
constexpr float LOG_SQRT_2PI = 0.91893853320467274178f;
constexpr int PAD = 64;

// float stats[]: per iteration (and the learning rate and Adam step, kept across iterations)
//   S_STD: the mean std of the update's last minibatch (rsl_rl's Policy/mean_std), S_STD_SUM: summed over the update's
//   minibatches; S_KL: the KL summed over the update's minibatches
enum { S_LR, S_SURR, S_VLOSS, S_ENT, S_STEP, S_STD, S_STD_SUM, S_KL, S_N = 16 };
// float ep[]: finished episodes since the host last read them: return sum, count, length sum
enum { E_RET, E_CNT, E_LEN, E_N = 4 };
// accumulators zeroed with the gradients before every minibatch, after the gradients
enum { M_KL, M_NORM_A, M_NORM_C, M_STD, M_N = 8 };

#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) {                                                                               \
      fprintf(stderr, "MMP_PPO: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
      return false;                                                                                        \
    }                                                                                                      \
  } while (0)
#define LT(x)                                                                                    \
  do {                                                                                           \
    cublasStatus_t s_ = (x);                                                                     \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                           \
      fprintf(stderr, "MMP_PPO: %s failed: cuBLASLt status %d (%s:%d)\n", #x, int(s_), __FILE__, __LINE__); \
      return false;                                                                              \
    }                                                                                            \
  } while (0)
#define CB(x)                                                                                    \
  do {                                                                                           \
    cublasStatus_t s_ = (x);                                                                     \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                           \
      fprintf(stderr, "MMP_PPO: %s failed: cuBLAS status %d (%s:%d)\n", #x, int(s_), __FILE__, __LINE__); \
      return false;                                                                              \
    }                                                                                            \
  } while (0)

// The hidden layers' activation: ELU, or ReLU in the library built with MMP_PPO_RELU (then "elu" reads "relu" everywhere)
#ifdef MMP_PPO_RELU
__device__ __forceinline__ float elu(float x) { return fmaxf(x, 0.0f); }
__device__ __forceinline__ float elu_grad_h(float h) { return h > 0.0f ? 1.0f : 0.0f; }
#else
__device__ __forceinline__ float elu(float x) { return x > 0.0f ? x : expm1f(x); }
// elu'(z) from h = elu(z): 1 for z > 0, exp(z) = h + 1 otherwise
__device__ __forceinline__ float elu_grad_h(float h) { return h > 0.0f ? 1.0f : h + 1.0f; }
#endif

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
  return x;
}

// A keyed bijection of [0, n): a 4-round balanced Feistel network on 2*half bits, cycle-walked into [0, n).
__device__ __forceinline__ uint32_t permute(uint32_t i, uint32_t n, int half, uint32_t key) {
  const uint32_t mask = (1u << half) - 1u;
  do {
    uint32_t l = i >> half, r = i & mask;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t f = hash32(r ^ hash32(key + 0x9e3779b9u * (k + 1))) & mask;
      uint32_t nl = r;
      r = l ^ f;
      l = nl;
    }
    i = (l << half) | r;
  } while (i >= n);
  return i;
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// float or BF16 elements (the BF16 path: activations, inputs and backward deltas in BF16)
using bf16_t = __nv_bfloat16;
__device__ __forceinline__ float ldv(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ldv(const bf16_t* p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ void stv(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void stv(bf16_t* p, size_t i, float v) { p[i] = __float2bfloat16(v); }

// The distribution and curriculum parameters passed by value to device kernels.
struct Dist {
  float std_min = 1.0e-6f;
  float std_max = 1.0e6f;
  int std_mode = MMP_PPO_STD_SCALAR;
  const float* labels = nullptr;
  int labels_stride = 32;
  double* moments = nullptr;
  int imitation = MMP_PPO_IMITATION_OFF;
  int warm_steps = 0;
  int schedule = 0;
  int per_update = 1;
  int ordered = 0;
  float critic_lr = 0.0f;
  float bounds = 0.0f, bounds_limit = 0.0f;
  float min_lr = 1.0e-5f;
  float max_lr = 1.0e-2f;
};
__device__ __forceinline__ float clamp_std(float s, const Dist& d) { return fminf(fmaxf(s, d.std_min), d.std_max); }
__device__ __forceinline__ float eval_std(float raw_o, float bias, const Dist& d) {
  if (d.std_mode == MMP_PPO_STD_HETEROSCEDASTIC) return clamp_std(raw_o + bias, d);
  if (d.std_mode == MMP_PPO_STD_LOG_STD) return clamp_std(expf(bias), d);
  return clamp_std(bias, d);
}

// ---------------------------------------------------------------------------------------------------------------
// kernels

// h = elu(h + b) in place, on a (rows, cols) GEMM output
__global__ void k_bias_elu(float* __restrict__ h, const float* __restrict__ b, int rows, int cols) {
  int n = rows * cols;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) h[i] = elu(h[i] + b[i % cols]);
}

__global__ void k_bias_elu4(float4* __restrict__ h, const float4* __restrict__ b, int rows, int cols4) {
  int n = rows * cols4;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 v = h[i], c = b[i % cols4];
    h[i] = make_float4(elu(v.x + c.x), elu(v.y + c.y), elu(v.z + c.z), elu(v.w + c.w));
  }
}

__global__ void k_begin_iter(float* stats, double* adv_acc, unsigned* iter) {
  if (threadIdx.x == 0) {
    stats[S_SURR] = 0.0f; stats[S_VLOSS] = 0.0f; stats[S_ENT] = 0.0f; stats[S_STD_SUM] = 0.0f; stats[S_KL] = 0.0f;
    adv_acc[0] = 0.0; adv_acc[1] = 0.0;
    *iter += 1u;
  }
}

// One policy step: the actions, sampled from the actor's Gaussian (or its means: deterministic), into the env's
// action rows (AR floats a row, the Ar actions first, zeros after); the rollout's row t. ACT_ROWS robots a block, a
// thread a robot; the block's rows move through shared memory in coalesced loads and stores.
constexpr int ACT_ROWS = 32;
template <int AP>
__global__ void __launch_bounds__(ACT_ROWS) k_act(const float* __restrict__ out_a, const float* __restrict__ b_a,
                                                  const float* __restrict__ out_c, const float* __restrict__ b_c,
                                                  const float* __restrict__ obs, const unsigned* __restrict__ iter,
                                                  int t, int T, int N, int O, int Ar, int AR, Dist dist,
                                                  int deterministic, unsigned long long seed,
                                                  float* __restrict__ actions, float* __restrict__ buf_obs,
                                                  float* __restrict__ buf_act, float* __restrict__ buf_mu,
                                                  float* __restrict__ buf_sig, float* __restrict__ buf_logp,
                                                  float* __restrict__ buf_val) {
  static_assert(AP % 4 == 0, "the actions in groups of four normal draws");
  constexpr int AO = 2 * AP, LD = AO + 1, LA = AP + 1;  // (padded rows: a warp's threads reading their own rows hit
                                                        // different banks)
  __shared__ float s_o[ACT_ROWS * LD];  // the outputs: the means, then the standard deviations
  __shared__ float s_a[ACT_ROWS * LA];  // the actions
  const int tid = threadIdx.x, i0 = blockIdx.x * ACT_ROWS, nr = min(ACT_ROWS, N - i0);
  #pragma unroll
  for (int q = 0; q < AO; ++q) {
    const int k = tid + q * ACT_ROWS, r = k / AO, j = k - r * AO;
    if (k < nr * AO) {
      const float o_val = (j < AP || dist.std_mode == MMP_PPO_STD_HETEROSCEDASTIC) ? out_a[size_t(i0) * AO + k] : 0.0f;
      s_o[r * LD + j] = o_val + b_a[j];
    }
  }
  __syncthreads();
  const size_t row0 = size_t(t) * N + i0;
  if (tid < nr) {
    const size_t row = row0 + tid;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, (unsigned long long)(*iter) * T * N + row, 0, &rng);
    float lp = 0.0f;
    float* o = s_o + tid * LD;
    float* a = s_a + tid * LA;
    #pragma unroll
    for (int j = 0; j < AP; j += 4) {
      float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (!deterministic) z = curand_normal4(&rng);
      const float e[4] = {z.x, z.y, z.z, z.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bool real = j + q < Ar;  // (the padding: mean 0, std 1, action 0, no log-probability)
        const float mu = real ? o[j + q] : 0.0f;
        const float raw_s = o[AP + j + q];
        const float s = real ? (dist.std_mode == MMP_PPO_STD_LOG_STD ? clamp_std(expf(raw_s), dist) : clamp_std(raw_s, dist)) : 1.0f;
        o[j + q] = mu;
        o[AP + j + q] = s;
        a[j + q] = real ? mu + s * e[q] : 0.0f;
        if (real) lp += -0.5f * e[q] * e[q] - logf(s) - LOG_SQRT_2PI;
      }
    }
    buf_logp[row] = lp;
    buf_val[row] = dex_value(out_c[i0 + tid] + b_c[0], dist.moments);
  }
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < AP; ++q) {
    const int k = tid + q * ACT_ROWS, r = k / AP, j = k - r * AP;
    if (k < nr * AP) {
      buf_act[row0 * AP + k] = s_a[r * LA + j];
      buf_mu[row0 * AP + k] = s_o[r * LD + j];
      buf_sig[row0 * AP + k] = s_o[r * LD + AP + j];
    }
  }
  // the env's rows (AR wide): the actions, zeros after them
  for (int k = tid; k < nr * AR; k += ACT_ROWS) {
    const int r = k / AR, j = k - r * AR;
    actions[size_t(i0) * AR + k] = j < AP ? s_a[r * LA + j] : 0.0f;
  }
  if (!buf_obs) return;  // (direct minibatches keep the normalized rows only)
  const float4* src = reinterpret_cast<const float4*>(obs + size_t(i0) * O);
  float4* dst = reinterpret_cast<float4*>(buf_obs + row0 * O);
  #pragma unroll 4
  for (int k = tid; k < nr * (O / 4); k += ACT_ROWS) dst[k] = src[k];
}

// After the env's step: the reward with time-outs bootstrapped from the value, the done flag, episode sums.
// (rw: the env reward's weight in the rollout's reward, AMP's task_weight; the episode sums keep the env's reward)
__global__ void k_process(const float* __restrict__ reward, const uint8_t* __restrict__ dones,
                          const uint8_t* __restrict__ time_outs, float gamma, float rw, int t, int N,
                          const float* __restrict__ buf_val, float* __restrict__ buf_rew, float* __restrict__ buf_done,
                          float* __restrict__ ep_ret, float* __restrict__ ep_len, float* __restrict__ ep) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float fin_r = 0.0f, fin_n = 0.0f, fin_c = 0.0f;
  if (i < N) {
    size_t row = size_t(t) * N + i;
    float r = reward[i];
    bool d = dones[i] != 0;
    buf_rew[row] = time_outs[i] ? rw * r + gamma * buf_val[row] : rw * r;
    buf_done[row] = d ? 1.0f : 0.0f;
    float er = ep_ret[i] + r, el = ep_len[i] + 1.0f;
    if (d) { fin_r = er; fin_n = el; fin_c = 1.0f; er = 0.0f; el = 0.0f; }
    ep_ret[i] = er;
    ep_len[i] = el;
  }
  fin_c = warp_sum(fin_c);
  if (fin_c > 0.0f) {
    fin_r = warp_sum(fin_r);
    fin_n = warp_sum(fin_n);
    if ((threadIdx.x & 31) == 0) {
      atomicAdd(&ep[E_RET], fin_r);
      atomicAdd(&ep[E_CNT], fin_c);
      atomicAdd(&ep[E_LEN], fin_n);
    }
  }
}

__global__ void k_gae(const float* __restrict__ buf_rew, const float* __restrict__ buf_done,
                      const float* __restrict__ buf_val, const float* __restrict__ last_out_c,
                      const float* __restrict__ b_c, const double* __restrict__ moments, int T, int N, float gamma,
                      float lam, float* __restrict__ buf_ret, float* __restrict__ buf_adv, double* adv_acc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float s = 0.0f, sq = 0.0f;
  if (i < N) {
    float adv = 0.0f, next_v = dex_value(last_out_c[i] + b_c[0], moments);
    for (int t = T - 1; t >= 0; --t) {
      size_t row = size_t(t) * N + i;
      float v = buf_val[row];
      float nt = 1.0f - buf_done[row];
      float delta = buf_rew[row] + nt * gamma * next_v - v;
      adv = delta + nt * gamma * lam * adv;
      buf_ret[row] = adv + v;
      buf_adv[row] = adv;
      s += adv;
      sq += adv * adv;
      next_v = v;
    }
  }
  s = warp_sum(s);
  sq = warp_sum(sq);
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&adv_acc[0], double(s));
    atomicAdd(&adv_acc[1], double(sq));
  }
}

struct Perm {
  uint32_t n, key;
  int half;
};

__device__ __forceinline__ uint32_t perm_key(unsigned long long seed, unsigned iter) {
  return hash32(uint32_t(seed) * 0x9e3779b1u ^ hash32(iter + 0x632be5abu));
}

// Observations. The environment writes one raw row of OR floats a robot: the actor's Oa observations, then the
// critic's Oc (Oc = 0: the critic reads the actor's). The networks read them normalized, each in input rows of its
// own width (OPa, OPc: whole float4s, zero-padded): x = (raw - mean) / (std + eps), rsl_rl's EmpiricalNormalization
// with the actor's and the critic's statistics side by side in one row of OR columns.
struct ObsMap {
  int OR, Oa, Oc, OPa, OPc, coff;  // coff: the critic's first raw column
  float obs_clip;                  // 0: disabled; >0: clamp normalized obs to [-obs_clip, +obs_clip]
};
constexpr float NORM_EPS = 1.0e-2f;

// element idx of the two input blocks (rows x OPa, then rows x OPc): its network, row and column
__device__ __forceinline__ void obs_slot(const ObsMap& m, int rows, int idx, int& net, int& i, int& k) {
  const int na = rows * m.OPa;
  if (idx < na) { net = 0; i = idx / m.OPa; k = idx - i * m.OPa; }
  else { net = 1; idx -= na; i = idx / m.OPc; k = idx - i * m.OPc; }
}

__device__ __forceinline__ float norm_obs(const float* __restrict__ row, const float* __restrict__ mean,
                                          const float* __restrict__ stdv, const ObsMap& m, int net, int k) {
  const int n = net ? m.Oc : m.Oa;
  if (k >= n) return 0.0f;
  const int c = net ? m.coff + k : k;
  float v = (row[c] - mean[c]) / (stdv[c] + NORM_EPS);
  if (m.obs_clip > 0.0f) v = fmaxf(-m.obs_clip, fminf(m.obs_clip, v));
  return v;
}

// the environment's rows, normalized, into Xa (rows, OPa) and Xc (rows, OPc)
template <class T>
__global__ void k_obs_in(const float* __restrict__ raw, const float* __restrict__ mean, const float* __restrict__ stdv,
                         ObsMap m, int rows, T* __restrict__ Xa, T* __restrict__ Xc) {
  const int n = rows * (m.OPa + m.OPc);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    int net, i, k;
    obs_slot(m, rows, idx, net, i, k);
    const float v = norm_obs(raw + size_t(i) * m.OR, mean, stdv, m, net, k);
    if (net) stv(Xc, size_t(i) * m.OPc + k, v); else stv(Xa, size_t(i) * m.OPa + k, v);
  }
}

// Direct minibatches: the rollout writes its normalized rows where the update reads them, so nothing is gathered. Step t
// of env i is in minibatch (i + t) mod M: with T a multiple of M, every minibatch has T / M rows of every env, and its rows
// come from all steps alike. (Minibatches of whole steps learn far worse.)
struct DirectRow { int minibatch, row; };
__host__ __device__ __forceinline__ DirectRow direct_row(int t, int i, int N, int M) { return {(i + t) % M, t / M * N + i}; }

// A rollout step's raw rows, normalized: into the networks' input X, and into their minibatches Y (S rows each; null outside
// the rollout). The columns' sums and sums of squares are added to acc (or null) for the normalizer.
// A thread has 4 columns, a block OBS_ROWS rows.
constexpr int OBS_ROWS = 32;
__global__ void k_obs_direct(const float4* __restrict__ raw, const float4* __restrict__ mean, const float4* __restrict__ stdv,
                             float clip, int rows, int cols4, bf16_t* __restrict__ X, double* __restrict__ acc,
                             bf16_t* __restrict__ Y, int t, int M, int S) {
  const int c = threadIdx.x, r0 = blockIdx.x * OBS_ROWS, r1 = min(rows, r0 + OBS_ROWS);
  if (c >= cols4) return;
  const float4 m = mean[c], d = stdv[c];
  const float4 q = {1.0f / (d.x + NORM_EPS), 1.0f / (d.y + NORM_EPS), 1.0f / (d.z + NORM_EPS), 1.0f / (d.w + NORM_EPS)};
  const float hi = clip > 0.0f ? clip : 3.0e38f;
  auto norm = [&](float v, float mean, float scale) {
    const bf16_t h = __float2bfloat16(fminf(fmaxf((v - mean) * scale, -hi), hi));
    return *reinterpret_cast<const unsigned short*>(&h);
  };
  float4 s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0};
  #pragma unroll 4
  for (int r = r0; r < r1; ++r) {
    const float4 x = raw[size_t(r) * cols4 + c];
    s1.x += x.x; s1.y += x.y; s1.z += x.z; s1.w += x.w;
    s2.x = fmaf(x.x, x.x, s2.x); s2.y = fmaf(x.y, x.y, s2.y); s2.z = fmaf(x.z, x.z, s2.z); s2.w = fmaf(x.w, x.w, s2.w);
    const ushort4 o = {norm(x.x, m.x, q.x), norm(x.y, m.y, q.y), norm(x.z, m.z, q.z), norm(x.w, m.w, q.w)};
    reinterpret_cast<ushort4*>(X)[size_t(r) * cols4 + c] = o;
    if (Y) {
      const DirectRow to = direct_row(t, r, rows, M);
      reinterpret_cast<ushort4*>(Y)[(size_t(to.minibatch) * S + to.row) * cols4 + c] = o;
    }
  }
  if (acc) {
    double *a = acc + 4 * c, *b = a + 4 * cols4;
    atomicAdd(a, double(s1.x)); atomicAdd(a + 1, double(s1.y)); atomicAdd(a + 2, double(s1.z)); atomicAdd(a + 3, double(s1.w));
    atomicAdd(b, double(s2.x)); atomicAdd(b + 1, double(s2.y)); atomicAdd(b + 2, double(s2.z)); atomicAdd(b + 3, double(s2.w));
  }
}

// the minibatch's rows of the rollout (the permutation's), normalized, into Xa, Xc; their indices into mb_idx
template <class T>
__global__ void k_gather_norm(const float* __restrict__ buf_obs, const float* __restrict__ mean,
                              const float* __restrict__ stdv, ObsMap m, T* __restrict__ Xa, T* __restrict__ Xc,
                              int* __restrict__ mb_idx, Perm p, unsigned long long seed,
                              const unsigned* __restrict__ iter, int offset, int S, int ordered) {
  const int n = S * (m.OPa + m.OPc);
  const uint32_t key = perm_key(seed, *iter);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    int net, i, k;
    obs_slot(m, S, idx, net, i, k);
    const uint32_t r = ordered ? uint32_t(offset + i) : permute(uint32_t(offset + i), p.n, p.half, key);
    if (net == 0 && k == 0) mb_idx[i] = int(r);
    const float v = norm_obs(buf_obs + size_t(r) * m.OR, mean, stdv, m, net, k);
    if (net) stv(Xc, size_t(i) * m.OPc + k, v); else stv(Xa, size_t(i) * m.OPa + k, v);
  }
}

// The normalizers' update: per column sums and sums of squares of `rows` raw rows, NORM_ROWS rows a block, tiled
// across wide observation rows (blockIdx.y) so vision/stereo obs > 1024 dims work cleanly.
constexpr int NORM_ROWS = 128;
__global__ void k_obs_acc(const float* __restrict__ obs, int rows, int OR, double* __restrict__ acc) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= OR) return;
  const int r0 = blockIdx.x * NORM_ROWS, r1 = min(rows, r0 + NORM_ROWS);
  float s = 0.0f, sq = 0.0f;
  for (int r = r0; r < r1; ++r) {
    const float x = obs[size_t(r) * OR + c];
    s += x;
    sq += x * x;
  }
  atomicAdd(&acc[c], double(s));
  atomicAdd(&acc[OR + c], double(sq));
}

// nrm: mean[OR], var[OR], std[OR]; count: the rows seen so far.
// If warm_steps > 0 and stats[S_STEP] < warm_steps, actor normalizer columns [0, actor_dim) stay frozen (Stage B).
__global__ void k_obs_finish(double* __restrict__ acc, float* __restrict__ nrm, double* __restrict__ count, int rows,
                             int OR, int actor_dim, const float* __restrict__ stats, int warm_steps) {
  const double n = double(rows), total = *count + n, rate = n / total;
  const bool freeze_actor = warm_steps > 0 && stats[S_STEP] < float(warm_steps);
  __syncthreads();
  for (int c = threadIdx.x; c < OR; c += blockDim.x) {
    if (freeze_actor && c < actor_dim) {
      acc[c] = 0.0;
      acc[OR + c] = 0.0;
      continue;
    }
    const double mx = acc[c] / n, vx = fmax(acc[OR + c] / n - mx * mx, 0.0);
    const float mean_x = float(mx), var_x = float(vx), r = float(rate);
    float mean = nrm[c], var = nrm[OR + c];
    const float delta = mean_x - mean;
    mean += r * delta;
    var += r * (var_x - var + delta * (mean_x - mean));
    nrm[c] = mean;
    nrm[OR + c] = var;
    nrm[2 * OR + c] = sqrtf(var);
    acc[c] = 0.0;
    acc[OR + c] = 0.0;
  }
  __syncthreads();
  if (threadIdx.x == 0) *count = total;
}

// The losses and their gradients with respect to the actor's outputs (the means and the standard deviations, per
// sample) and the critic's value; the output layers' bias gradients; the minibatch's KL, mean std and entropy; the
// iteration's loss sums. LOSS_ROWS minibatch rows a block, a thread a row: the rows' outputs come in, and their
// gradients go out, through shared memory in coalesced loads and stores; each warp's sums go to shared memory.
//   log p = sum_j -(a_j - mu_j)^2 / (2 s_j^2) - log s_j - log sqrt(2 pi), s_j = clamp(o_j, std_min, std_max)
//   d log p / d mu_j = (a_j - mu_j) / s_j^2,  d log p / d s_j = ((a_j - mu_j)^2 / s_j^2 - 1) / s_j
//   entropy = sum_j 1/2 + log sqrt(2 pi) + log s_j (the loss: - ecoef mean(entropy)),  d / d s_j = 1 / s_j
//   KL(old || new) = sum_j log(s_j / so_j) + (so_j^2 + (mo_j - mu_j)^2) / (2 s_j^2) - 1/2
constexpr int LOSS_ROWS = 128;
template <int AP>
__global__ void __launch_bounds__(LOSS_ROWS) k_loss(
    const float* __restrict__ out_a, const float* __restrict__ b_a, const float* __restrict__ out_c,
    const float* __restrict__ b_c, const float* __restrict__ buf_act, const float* __restrict__ buf_mu,
    const float* __restrict__ buf_sig, const float* __restrict__ buf_logp, const float* __restrict__ buf_val,
    const float* __restrict__ buf_ret, const float* __restrict__ buf_adv, const double* __restrict__ adv_acc,
    const int* __restrict__ mb_idx, uint32_t n_rollout, int S, int Ar, Dist dist, float clip, float vcoef, float ecoef,
    int clipped_value, float* __restrict__ dout, float* __restrict__ dv, float* __restrict__ gb_a,
    float* __restrict__ gb_c, float* __restrict__ macc, float* __restrict__ stats, bf16_t* __restrict__ dout_b,
    bf16_t* __restrict__ dv_b) {
  static_assert(AP % 4 == 0, "rows of whole float4s");
  constexpr int AO = 2 * AP, LD = AO + 1, NW = LOSS_ROWS / 32;
  // sums: surrogate, value loss, KL, d v, entropy, mean std; then d out_j (the output layer's bias gradient)
  constexpr int NB = 6, NS = NB + AO;
  static_assert(LOSS_ROWS % 32 == 0 && LOSS_ROWS >= NS, "a thread per sum");
  __shared__ float s_t[LOSS_ROWS * LD];  // the rows' outputs, then their gradients
  __shared__ float s_w[NW][NS];          // each warp's sums
  __shared__ float c_b[AO];
  const int tid = threadIdx.x, lane = tid & 31, i0 = blockIdx.x * LOSS_ROWS, nr = min(LOSS_ROWS, S - i0), i = i0 + tid;
  // the row's rollout data first (its index, then the gathers), so that their latency overlaps the tile's loads
  float act[AP], mu_old[AP], sig_old[AP], adv = 0.0f, logp_old = 0.0f, vo = 0.0f, R = 0.0f;
  #pragma unroll
  for (int j = 0; j < AP; ++j) { act[j] = 0.0f; mu_old[j] = 0.0f; sig_old[j] = 1.0f; }
  if (i < S) {
    const uint32_t r = uint32_t(mb_idx[i]);
    #pragma unroll
    for (int j = 0; j < AP; j += 4) {
      const float4 x = reinterpret_cast<const float4*>(buf_act + size_t(r) * AP)[j / 4];
      const float4 y = reinterpret_cast<const float4*>(buf_mu + size_t(r) * AP)[j / 4];
      const float4 z = reinterpret_cast<const float4*>(buf_sig + size_t(r) * AP)[j / 4];
      act[j] = x.x; act[j + 1] = x.y; act[j + 2] = x.z; act[j + 3] = x.w;
      mu_old[j] = y.x; mu_old[j + 1] = y.y; mu_old[j + 2] = y.z; mu_old[j + 3] = y.w;
      sig_old[j] = z.x; sig_old[j + 1] = z.y; sig_old[j + 2] = z.z; sig_old[j + 3] = z.w;
    }
    adv = buf_adv[r]; logp_old = buf_logp[r]; vo = buf_val[r]; R = buf_ret[r];
    if (dist.moments) {
      vo = dex_target(vo, dist.moments + 3);
      R = dex_target(R, dist.moments + 5);
    }
  }
  #pragma unroll
  for (int q = 0; q < AO; ++q) {
    const int k = tid + q * LOSS_ROWS, r = k / AO, j = k - r * AO;
    if (k < nr * AO) s_t[r * LD + j] = out_a[size_t(i0) * AO + k];
  }
  if (tid < AO) c_b[tid] = b_a[tid];
  // the advantages' mean and standard deviation, in FP64 once a warp
  float adv_mean = 0.0f, adv_std = 0.0f;
  if (lane == 0) {
    const double n = double(n_rollout), mean = adv_acc[0] / n;
    adv_mean = float(mean);
    adv_std = float(sqrt(fmax((adv_acc[1] - n * mean * mean) / (n - 1.0), 0.0)));
  }
  adv_mean = __shfl_sync(0xffffffffu, adv_mean, 0);
  adv_std = __shfl_sync(0xffffffffu, adv_std, 0);
  __syncthreads();
  const float inv_n = 1.0f / S;
  float sum[NS];
  #pragma unroll
  for (int k = 0; k < NS; ++k) sum[k] = 0.0f;
  if (i < S) {
    const float a = (adv - adv_mean) / (adv_std + 1.0e-8f);
    float* o = s_t + tid * LD;
    float lp = 0.0f, kl = 0.0f, ent = 0.0f, ssum = 0.0f;
    float d[AP], s[AP];
    #pragma unroll
    for (int j = 0; j < AP; ++j) {
      const bool real = j < Ar;
      const float mu = o[j] + c_b[j];
      s[j] = real ? eval_std(o[AP + j], c_b[AP + j], dist) : 1.0f;
      d[j] = real ? act[j] - mu : 0.0f;
      if (real) {
        const float iv = 1.0f / (s[j] * s[j]), ls = logf(s[j]), dm = mu_old[j] - mu;
        lp -= 0.5f * d[j] * d[j] * iv + ls + LOG_SQRT_2PI;
        kl += logf(s[j] / sig_old[j]) + 0.5f * (sig_old[j] * sig_old[j] + dm * dm) * iv - 0.5f;
        ent += 0.5f + LOG_SQRT_2PI + ls;
        ssum += s[j];
      }
    }
    const float ratio = expf(lp - logp_old);
    const float s1 = -a * ratio, s2 = -a * fminf(fmaxf(ratio, 1.0f - clip), 1.0f + clip);
    float surr, g_lp = 0.0f;
    if (s1 >= s2) { surr = s1; g_lp = -a * ratio * inv_n; } else { surr = s2; }
    const float v = out_c[i] + b_c[0], e1 = v - R;
    float vloss, gv;
    if (clipped_value) {
      const float dvv = fminf(fmaxf(v - vo, -clip), clip), e2 = vo + dvv - R;
      if (e1 * e1 >= e2 * e2) { vloss = e1 * e1; gv = 2.0f * e1 * vcoef * inv_n; }
      else { vloss = e2 * e2; gv = (v - vo > -clip && v - vo < clip) ? 2.0f * e2 * vcoef * inv_n : 0.0f; }
    } else {
      vloss = e1 * e1; gv = 2.0f * e1 * vcoef * inv_n;
    }
    if (dist.imitation != MMP_PPO_IMITATION_OFF) { gv = 0.0f; vloss = 0.0f; surr = 0.0f; }
    dv[i] = gv;
    if (dv_b) dv_b[i] = __float2bfloat16(gv);
    sum[0] = surr; sum[1] = vloss; sum[2] = kl; sum[3] = gv; sum[4] = ent; sum[5] = Ar > 0 ? ssum / Ar : 0.0f;
    #pragma unroll
    for (int j = 0; j < AP; ++j) {
      const bool real = j < Ar;
      const float iv = 1.0f / (s[j] * s[j]);
      float gm = real ? g_lp * d[j] * iv : 0.0f;
      float gs = 0.0f;
      if (real) {
        const float mu = o[j] + c_b[j];
        if (dist.imitation != MMP_PPO_IMITATION_OFF && dist.labels) {
          const float err = mu - dist.labels[size_t(mb_idx[i]) * dist.labels_stride + j];
          const bool huber = (dist.imitation == MMP_PPO_IMITATION_HUBER);
          sum[0] += (huber ? (fabsf(err) < 1.0f ? 0.5f * err * err : fabsf(err) - 0.5f) : err * err) / Ar;
          gm = inv_n * (huber ? fminf(1.0f, fmaxf(-1.0f, err)) : 2.0f * err) / Ar;
          gs = 0.0f;
        } else {
          if (dist.bounds > 0.0f) gm += 2.0f * dist.bounds * (mu - fminf(fmaxf(mu, -dist.bounds_limit), dist.bounds_limit)) * inv_n;
          if (dist.std_mode == MMP_PPO_STD_LOG_STD) {
            const float raw = expf(c_b[AP + j]);
            const bool inside = raw >= dist.std_min && raw <= dist.std_max;
            gs = inside ? (g_lp * (d[j] * d[j] * iv - 1.0f) - ecoef * inv_n) : 0.0f;
          } else {
            const float raw = (dist.std_mode == MMP_PPO_STD_HETEROSCEDASTIC) ? (o[AP + j] + c_b[AP + j]) : c_b[AP + j];
            const bool inside = raw >= dist.std_min && raw <= dist.std_max;
            gs = inside ? (g_lp * (d[j] * d[j] * iv - 1.0f) - ecoef * inv_n) / s[j] : 0.0f;
          }
        }
      }
      sum[NB + j] = gm;
      sum[NB + AP + j] = gs;
      o[j] = gm;  // (only this thread reads its row of s_t)
      o[AP + j] = (dist.std_mode == MMP_PPO_STD_HETEROSCEDASTIC) ? gs : 0.0f;
    }
  }
  // the warp's sums by shuffles (independent chains), into shared memory
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    #pragma unroll
    for (int k = 0; k < NS; ++k) sum[k] += __shfl_xor_sync(0xffffffffu, sum[k], off);
  }
  if (lane == 0) {
    #pragma unroll
    for (int k = 0; k < NS; ++k) s_w[tid >> 5][k] = sum[k];
  }
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < AO; ++q) {
    const int k = tid + q * LOSS_ROWS, r = k / AO, j = k - r * AO;
    if (k < nr * AO) {
      dout[size_t(i0) * AO + k] = s_t[r * LD + j];
      if (dout_b) dout_b[size_t(i0) * AO + k] = __float2bfloat16(s_t[r * LD + j]);
    }
  }
  if (tid < NS) {
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) t += s_w[w][tid];
    if (tid == 0) atomicAdd(&stats[S_SURR], t * inv_n);
    else if (tid == 1) atomicAdd(&stats[S_VLOSS], t * inv_n);
    else if (tid == 2) atomicAdd(&macc[M_KL], t * inv_n);
    else if (tid == 3) atomicAdd(&gb_c[0], t);
    else if (tid == 4) atomicAdd(&stats[S_ENT], t * inv_n);
    else if (tid == 5) atomicAdd(&macc[M_STD], t * inv_n);
    else atomicAdd(&gb_a[tid - NB], t);
  }
}

// The same for a policy with a fixed standard deviation (std_min = std_max, no entropy bonus, no value clipping, no value
// normalization, no imitation, BF16): few enough registers for no spills, small blocks. The log ratio from the means alone:
//   log pi / pi_old = sum_j ((a_j - mo_j)^2 - (a_j - mu_j)^2) / (2 s^2)
constexpr int FIX_ROWS = 64;
template <int AP>
__global__ void __launch_bounds__(FIX_ROWS) k_loss_fixed(
    const float* __restrict__ out_a, const float* __restrict__ b_a, const float* __restrict__ out_c, const float* __restrict__ b_c,
    const float* __restrict__ buf_act, const float* __restrict__ buf_mu, const float* __restrict__ buf_ret, const float* __restrict__ buf_adv,
    const double* __restrict__ adv_acc, const int* __restrict__ mb_idx, uint32_t n_rollout, int S, int Ar, float sd, float bounds, float limit,
    float clip, float vcoef, float* __restrict__ dv, bf16_t* __restrict__ dv_b, bf16_t* __restrict__ dout_b, float* __restrict__ gb_a,
    float* __restrict__ gb_c, float* __restrict__ macc, float* __restrict__ stats) {
  static_assert(AP % 4 == 0 && AP <= 32, "rows of whole float4s");
  __shared__ float s_g[FIX_ROWS][AP + 4];  // the rows' d out, then surrogate, value loss, KL, d v
  __shared__ float s_b[AP], s_adv[2];
  const int tid = threadIdx.x, i = blockIdx.x * FIX_ROWS + tid;
  if (tid < AP) s_b[tid] = b_a[tid];
  if (tid == 0) {
    const double n = double(n_rollout), mean = adv_acc[0] / n;
    s_adv[0] = float(mean);
    s_adv[1] = 1.0f / (float(sqrt(fmax((adv_acc[1] - n * mean * mean) / (n - 1.0), 0.0))) + 1.0e-8f);
  }
  __syncthreads();
  const float inv_n = 1.0f / S, iv = 1.0f / (sd * sd);
  float* g = s_g[tid];
  if (i < S) {
    const size_t r = mb_idx[i];
    const float4 *pa = reinterpret_cast<const float4*>(buf_act + r * AP), *pm = reinterpret_cast<const float4*>(buf_mu + r * AP),
                 *po = reinterpret_cast<const float4*>(out_a + size_t(i) * 2 * AP);
    float mu[AP], d[AP], lr = 0.0f, kl = 0.0f;
    #pragma unroll
    for (int q = 0; q < AP / 4; ++q) {
      const float4 a = pa[q], m = pm[q], o = po[q];
      const float A[4] = {a.x, a.y, a.z, a.w}, M[4] = {m.x, m.y, m.z, m.w}, Q[4] = {o.x, o.y, o.z, o.w};
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int j = 4 * q + e;
        mu[j] = Q[e] + s_b[j];
        d[j] = j < Ar ? A[e] - mu[j] : 0.0f;
        const float dm = j < Ar ? M[e] - mu[j] : 0.0f;  // (a - mo)^2 - (a - mu)^2 = - dm (2 d - dm)
        lr = fmaf(-dm, d[j] + d[j] - dm, lr);
        kl = fmaf(dm, dm, kl);
      }
    }
    const float adv = (buf_adv[r] - s_adv[0]) * s_adv[1], ratio = expf(0.5f * iv * lr);
    const float s1 = -adv * ratio, s2 = -adv * fminf(fmaxf(ratio, 1.0f - clip), 1.0f + clip), k = s1 >= s2 ? s1 * inv_n * iv : 0.0f;
    const float e = out_c[i] + b_c[0] - buf_ret[r], gv = 2.0f * e * vcoef * inv_n;
    dv[i] = gv;
    dv_b[i] = __float2bfloat16(gv);
    float4* w = reinterpret_cast<float4*>(dout_b + size_t(i) * 2 * AP);  // (2 AP BF16: AP / 4 float4, the second half zeros)
    unsigned v[AP / 2];
    #pragma unroll
    for (int j = 0; j < AP; j += 2) {
      float x[2];
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float m = mu[j + c];
        x[c] = j + c < Ar ? fmaf(k, d[j + c], 2.0f * bounds * inv_n * (m - fminf(fmaxf(m, -limit), limit))) : 0.0f;
        g[j + c] = x[c];
      }
      const bf16_t h0 = __float2bfloat16(x[0]), h1 = __float2bfloat16(x[1]);
      v[j / 2] = unsigned(*reinterpret_cast<const unsigned short*>(&h0)) | unsigned(*reinterpret_cast<const unsigned short*>(&h1)) << 16;
    }
    unsigned* u = reinterpret_cast<unsigned*>(w);
    #pragma unroll
    for (int j = 0; j < AP / 2; ++j) { u[j] = v[j]; u[AP / 2 + j] = 0u; }
    g[AP] = fmaxf(s1, s2); g[AP + 1] = e * e; g[AP + 2] = 0.5f * iv * kl; g[AP + 3] = gv;
  } else {
    #pragma unroll
    for (int j = 0; j < AP + 4; ++j) g[j] = 0.0f;
  }
  __syncthreads();
  if (tid < AP + 4) {
    float t = 0.0f;
    #pragma unroll 8
    for (int q = 0; q < FIX_ROWS; ++q) t += s_g[q][tid];
    float* to = tid < AP ? gb_a + tid : tid == AP ? stats + S_SURR : tid == AP + 1 ? stats + S_VLOSS : tid == AP + 2 ? macc + M_KL : gb_c;
    atomicAdd(to, tid < AP || tid == AP + 3 ? t : t * inv_n);
    if (blockIdx.x == 0 && tid == 0) macc[M_STD] = sd;
  }
}

// The adaptive learning rate, the Adam step count and the statistics of the minibatch, after its loss.
// (first: the update's first minibatch when its parameters and normalizers are the rollout's: its KL is 0 in exact
// arithmetic, as rsl_rl's is in its bitwise-reproducible forward passes, and its `kl > 0` test leaves the rate; here the
// rollout's and the minibatch's GEMMs differ in shape, and their rounding would leave a KL of 1e-14 that raised the rate
// by 1.5)
__global__ void k_lr(float* stats, const float* macc, float desired_kl, int adaptive, int first, Dist cfg,
                     float start_lr) {
  if (threadIdx.x != 0) return;
  const float kl = macc[M_KL];
  if (cfg.schedule > 0) {
    const float progress = fminf(1.0f, (1.0f + floorf(stats[S_STEP] / float(cfg.per_update))) / float(cfg.schedule));
    stats[S_LR] = start_lr + (cfg.min_lr - start_lr) * progress;
  } else if (adaptive && !first) {
    float lr = stats[S_LR];
    if (kl > desired_kl * 2.0f) lr = fmaxf(cfg.min_lr, lr / 1.5f);
    else if (kl < desired_kl / 2.0f && kl > 0.0f) lr = fminf(cfg.max_lr, lr * 1.5f);
    stats[S_LR] = lr;
  }
  stats[S_STEP] += 1.0f;
  stats[S_STD] = macc[M_STD];
  stats[S_STD_SUM] += macc[M_STD];
  stats[S_KL] += kl;
}

// The output layer's backward pass: dz[i][k] = (sum_j dout[i][j] W[k][j]) * elu'(h[i][k]), W the output layer's
// (HID, nout) weights, h the last hidden layer's activations (rows, HID), dz (rows, HID); and the last hidden layer's
// bias gradient (dz's column sums). A thread per hidden unit, OUT_BWD_ROWS rows a block; at most MAX outputs.
constexpr int OUT_BWD_ROWS = 32;
constexpr int MAX_OUT = 64;
template <int MAX, class T>
__global__ void k_out_bwd(const float* __restrict__ dout, int nout, const float* __restrict__ W,
                          const T* __restrict__ h, T* __restrict__ dz, int rows, float* __restrict__ gb) {
  const int k = threadIdx.x, hid = blockDim.x;
  float w[MAX];
  #pragma unroll
  for (int j = 0; j < MAX; ++j) w[j] = j < nout ? W[k * nout + j] : 0.0f;
  const int r0 = blockIdx.x * OUT_BWD_ROWS, r1 = min(rows, r0 + OUT_BWD_ROWS);
  float col = 0.0f;
  for (int r = r0; r < r1; ++r) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < MAX; ++j)
      if (j < nout) s = fmaf(dout[size_t(r) * nout + j], w[j], s);
    const float hv = ldv(h, size_t(r) * hid + k);
    const float d = s * elu_grad_h(hv);
    stv(dz, size_t(r) * hid + k, d);
    col += d;
  }
  atomicAdd(&gb[k], col);
}

// a layer's bias gradient from its pre-activation gradients dz (rows, cols): column sums
constexpr int BWD_ROWS_C = 64;
template <class T>
__global__ void k_colsum(const T* __restrict__ dz, float* __restrict__ gb, int rows, int cols) {
  const int c = threadIdx.x + blockIdx.y * blockDim.x;
  if (c >= cols) return;
  const int r0 = blockIdx.x * BWD_ROWS_C, r1 = min(rows, r0 + BWD_ROWS_C);
  float s = 0.0f;
  for (int r = r0; r < r1; ++r) s += ldv(dz, size_t(r) * cols + c);
  atomicAdd(&gb[c], s);
}

// a layer's bias gradient from the per-tile column sums of the fused backward GEMM that produced its pre-activation
// gradients (MMP_PPO_cutlass.cuh's kBwdEluGradBias): part (tiles, cols); PART_TILES tiles a block
constexpr int PART_TILES = 16;
__global__ void k_bias_partials(const float* __restrict__ part, int tiles, int cols, float* __restrict__ gb) {
  const int c = threadIdx.x + blockIdx.y * blockDim.x;
  if (c >= cols) return;
  const int t0 = blockIdx.x * PART_TILES, t1 = min(tiles, t0 + PART_TILES);
  float s = 0.0f;
  #pragma unroll 4
  for (int t = t0; t < t1; ++t) s += part[size_t(t) * cols + c];
  atomicAdd(&gb[c], s);
}

// dh <- dh * elu'(h) in place, and gb[c] += its column sums (the bias gradient of the layer that produced h)
constexpr int BWD_ROWS = 64;
__global__ void k_elu_bwd_bias(float* __restrict__ dh, const float* __restrict__ h, float* __restrict__ gb, int rows,
                               int cols) {
  const int c = threadIdx.x + blockIdx.y * blockDim.x;
  if (c >= cols) return;
  const int r0 = blockIdx.x * BWD_ROWS, r1 = min(rows, r0 + BWD_ROWS);
  float s = 0.0f;
  for (int r = r0; r < r1; ++r) {
    size_t k = size_t(r) * cols + c;
    float g = dh[k] * elu_grad_h(h[k]);
    dh[k] = g;
    s += g;
  }
  atomicAdd(&gb[c], s);
}

// squared gradient norms of the actor ([0, split)) and the critic ([split, n))
__global__ void k_grad_sq(const float* __restrict__ g, int n, int split, float* macc_norm) {
  float a = 0.0f, c = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = g[i] * g[i];
    if (i < split) a += v; else c += v;
  }
  a = warp_sum(a);
  c = warp_sum(c);
  __shared__ float sa[32], sc[32];
  int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { sa[w] = a; sc[w] = c; }
  __syncthreads();
  if (threadIdx.x < 32) {
    int nw = blockDim.x >> 5;
    a = threadIdx.x < nw ? sa[threadIdx.x] : 0.0f;
    c = threadIdx.x < nw ? sc[threadIdx.x] : 0.0f;
    a = warp_sum(a);
    c = warp_sum(c);
    if (threadIdx.x == 0) { atomicAdd(&macc_norm[0], a); atomicAdd(&macc_norm[1], c); }
  }
}

// Adam, with each network's gradient clipped to max_norm (rsl_rl: clip_grad_norm_ of the actor, then of the critic).
// Supports critic-only warmup (warm_steps freezes actor weights while adjusting actor Adam step offset) and
// imitation mode (freezes critic weights).
__global__ void k_adam(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                       int n, int split, const float* __restrict__ stats, const float* __restrict__ macc_norm,
                       float max_norm, float b1, float b2, float eps, bf16_t* __restrict__ pb, Dist cfg) {
  const float na = sqrtf(macc_norm[0]), nc = sqrtf(macc_norm[1]);
  const float ca = fminf(max_norm / (na + 1.0e-6f), 1.0f), cc = fminf(max_norm / (nc + 1.0e-6f), 1.0f);
  const float step = stats[S_STEP];
  const float bc1 = 1.0f - powf(b1, step), inv_sqrt_bc2 = rsqrtf(1.0f - powf(b2, step));
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    if ((i < split && cfg.warm_steps > 0 && step <= float(cfg.warm_steps)) ||
        (i >= split && cfg.imitation != MMP_PPO_IMITATION_OFF))
      continue;
    const float lr = (i >= split && cfg.critic_lr > 0.0f) ? cfg.critic_lr : stats[S_LR];
    float gi = g[i] * (i < split ? ca : cc);
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const bool offset_actor = (i < split && cfg.warm_steps > 0);
    const float t = offset_actor ? (step - float(cfg.warm_steps)) : step;
    const float fix = offset_actor ? (1.0f - powf(b1, t)) : bc1;
    const float scale = offset_actor ? rsqrtf(1.0f - powf(b2, t)) : inv_sqrt_bc2;
    const float pi = p[i] - lr / fix * mi / (sqrtf(vi) * scale + eps);
    p[i] = pi;
    if (pb) pb[i] = __float2bfloat16(pi);
  }
}

__global__ void k_to_bf16(const float* __restrict__ p, bf16_t* __restrict__ pb, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) pb[i] = __float2bfloat16(p[i]);
}

#include "mmp_ppo_amp.cuh"

// host side

size_t padded(size_t n) { return (n + PAD - 1) / PAD * PAD; }

struct Net {
  int L = 0;
  int sizes[MAX_LAYERS + 1] = {};
  size_t w[MAX_LAYERS] = {}, b[MAX_LAYERS] = {};  // offsets (floats) into the parameter arrays
};

struct Acts {             // activations of one network for one batch size
  std::vector<float*> H;  // hidden layers' outputs, (rows, size) float or BF16
  float* out = nullptr;   // the output layer's x W, without its bias (float)
};

// a network's buffers: its layers, inputs and activations for the rollout's and the minibatches' rows, its backward
// scratch and the lane its chain runs on
struct NetBuf {
  Net net;
  int lane = 0;
  void* roll_x = nullptr;   // the rollout step's normalized inputs (N, sizes[0]), float or BF16
  void* mb_x = nullptr;     // the minibatch's (S, sizes[0])
  Acts roll, mb;
  void* dz[MAX_LAYERS] = {};          // the hidden layers' pre-activation gradients (S, sizes[l+1]), float or BF16 (BF16: the outputs' too)
  float* bias_part[MAX_LAYERS] = {};  // kBwdEluGradBias's per-tile column sums of dz[l]
  int bias_tiles[MAX_LAYERS] = {};
  float* dout = nullptr;              // d loss / d outputs (S, nout)
  bf16_t* dout_b = nullptr;
};

// Several GPUs, a process each: NCCL, loaded at run time (dlopen) so that one GPU needs no NCCL. NCCL takes the
// fastest path between the GPUs (NVLink / NVLS where there is NVLink, peer-to-peer over PCIe, else host memory), and
// its calls are captured in the iteration's CUDA graph like kernels. Each process runs its share of the environments;
// the update's gradients are averaged, and the normalizers' and the advantages' sums added, over the GPUs, so that the
// processes' parameters stay identical and the update is the one a single GPU would make on all their rows.
struct NcclId { char b[128]; };
struct NcclApi {
  void* lib = nullptr;
  int (*get_unique_id)(NcclId*) = nullptr;
  int (*comm_init_rank)(void**, int, NcclId, int) = nullptr;
  int (*all_reduce)(const void*, void*, size_t, int, int, void*, cudaStream_t) = nullptr;
  int (*broadcast)(const void*, void*, size_t, int, int, void*, cudaStream_t) = nullptr;
  int (*comm_destroy)(void*) = nullptr;
  const char* (*error_string)(int) = nullptr;
  int (*get_version)(int*) = nullptr;
  bool load(const char* path) {
    if (lib) return true;
    lib = dlopen(path && *path ? path : "libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "MMP_PPO: cannot load NCCL: %s\n", dlerror()); return false; }
    bool ok = true;
    auto sym = [&](auto& f, const char* name) {
      f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, name));
      if (!f) { fprintf(stderr, "MMP_PPO: NCCL has no %s\n", name); ok = false; }
    };
    sym(get_unique_id, "ncclGetUniqueId"); sym(comm_init_rank, "ncclCommInitRank"); sym(all_reduce, "ncclAllReduce");
    sym(broadcast, "ncclBroadcast"); sym(comm_destroy, "ncclCommDestroy"); sym(error_string, "ncclGetErrorString");
    sym(get_version, "ncclGetVersion");
    return ok;
  }
  bool ck(int r, const char* what) {
    if (r == 0) return true;
    fprintf(stderr, "MMP_PPO: %s: %s\n", what, error_string ? error_string(r) : "NCCL error");
    return false;
  }
};
NcclApi g_nccl;
constexpr int NCCL_F32 = 7, NCCL_F64 = 8, NCCL_SUM = 0, NCCL_AVG = 4;

struct PPO {
  // configuration
  int N = 0, T = 0, O = 0, epochs = 0, minibatches = 0, clipped_value = 0, adaptive = 0, tf32 = 1;
  int Ar = 0, AP = 0, AO = 0, AR = 0;  // the actions, padded to whole float4s, the actor's outputs (2 AP), the env's rows
  int obs_norm_mode = MMP_PPO_NORM_PER_STEP;  // 0: off, 1: per-iter (rsl_rl 5.5), 2: per-step (rsl_rl 5.4)
  int norm_per_step = 1;               // kept in sync with obs_norm_mode == MMP_PPO_NORM_PER_STEP
  int deterministic = 0;               // act(): the means, no draws (evaluation)
  int update_norm = 1;                 // the normalizers learn (training); 0: frozen (evaluation)
  ObsMap obs = {};
  Dist dist = {};
  float clip = 0.2f, gamma = 0.99f, lam = 0.95f, vcoef = 1.0f, ecoef = 0.0f, lr0 = 1e-3f, max_grad_norm = 1.0f,
        desired_kl = 0.01f;
  unsigned long long seed = 0;
  // several GPUs (mmp_ppo_dist_init): this process's rank among `world`, the NCCL communicator
  int rank = 0, world = 1;
  void* comm = nullptr;
  bool sum_gpus(double* x, size_t n, cudaStream_t st) {
    return world == 1 || g_nccl.ck(g_nccl.all_reduce(x, x, n, NCCL_F64, NCCL_SUM, comm, st), "ncclAllReduce");
  }
  bool mean_gpus(float* x, size_t n, cudaStream_t st) {
    return world == 1 || g_nccl.ck(g_nccl.all_reduce(x, x, n, NCCL_F32, NCCL_AVG, comm, st), "ncclAllReduce");
  }
  // the actions' draws: each GPU its own (the networks' seed is the same on every GPU)
  unsigned long long act_seed() const { return seed + 0x9E3779B97F4A7C15ull * (unsigned long long)rank; }
  // the environment's buffers
  const float* env_obs = nullptr;
  const float* env_rew = nullptr;
  const uint8_t* env_done = nullptr;
  const uint8_t* env_timeout = nullptr;
  float* env_actions = nullptr;
  // the networks
  NetBuf na, nc;  // the actor, the critic
  size_t n_params = 0, split = 0;
  float *p = nullptr, *g = nullptr, *m = nullptr, *v = nullptr;
  float* macc = nullptr;  // (after g): KL, norm_a, norm_c, mean std (zeroed with the gradients)
  float* stats = nullptr;
  float* ep = nullptr;
  float *ep_ret = nullptr, *ep_len = nullptr;
  double* adv_acc = nullptr;
  unsigned* iter = nullptr;
  // BF16 (bf = 1, the CUTLASS path): a BF16 copy of the parameters (refreshed by every Adam step), the networks' inputs,
  // activations and backward deltas in BF16; the output layers' results, the losses, the gradients and Adam in FP32
  int bf = 0;
  bf16_t* pb = nullptr;
  const void* wts(size_t off) const { return bf ? static_cast<const void*>(pb + off) : static_cast<const void*>(p + off); }
  // the normalizers: mean[O], var[O], std[O]; their sums; the rows seen
  float* nrm = nullptr;
  double* nrm_acc = nullptr;
  double* nrm_count = nullptr;
  // rollout
  float *buf_obs = nullptr, *buf_act = nullptr, *buf_mu = nullptr, *buf_sig = nullptr, *buf_logp = nullptr,
        *buf_val = nullptr, *buf_rew = nullptr, *buf_done = nullptr, *buf_ret = nullptr, *buf_adv = nullptr;
  int S = 0;
  int* mb_idx = nullptr;  // the minibatch rows' indices into the rollout
  Perm perm = {};
  // GEMMs: 0 cuBLAS (cublasSgemm, its own choice of kernel); 1 cuBLASLt, its heuristic's first algorithm;
  // 2 cuBLASLt, the fastest of the heuristic's candidates, timed on the real buffers when a shape is first used;
  // 3 as 2, the candidates also every algorithm's configurations (tiles, stages, split-K, reductions, swizzles)
  int gemm_api = 3;
  cublasHandle_t blas = nullptr;
  void* blas_ws = nullptr;
  size_t blas_ws_size = 0;
  cublasLtHandle_t lt = nullptr;
  // lanes (streams = 3): lane 0 is the caller's stream; the actor's chain runs on lane 1, the critic's on lane 2, each
  // with its own cuBLASLt workspace
  int streams = 1;
  cudaStream_t lane[3] = {};
  void* lane_ws[3] = {};
  cudaEvent_t ev_fork = nullptr, ev_join[3] = {};
  cudaStream_t cur = nullptr;
  void* cur_ws = nullptr;
  // the CUTLASS path (epi = 1): bias + ELU fused into the forward GEMMs, elu' (and the bias gradients' per-tile column
  // sums: epi_bias, FP32/TF32 only; MMP_PPO_EPI_BIAS=0 sums them in a separate pass) into the backward GEMMs
  int epi = 0, epi_bias = 1;
  std::map<std::array<long long, 17>, int> cut_cfg;  // the fastest tile configuration per fused GEMM
  std::vector<void*> allocs;

  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    int candidates = 0, chosen = 0;
    float us_first = 0.0f, us_best = 0.0f;  // the heuristic's first and the fastest algorithm, microseconds per call
    bool cached = false;                     // the algorithm came from the tuning cache
  };
  std::map<std::array<long long, 13>, LtPlan> plans;
  // Tuned algorithms kept on disk between runs, one file per GPU model and cuBLASLt version
  // ($MMP_PPO_CACHE or ~/.cache/mmp_ppo, cublaslt_<gpu>_sm<cc>_v<version>.txt), one line per precision and GEMM shape.
  // An entry is used if it was tuned at least as thoroughly as asked and cuBLASLt still accepts it for the shape;
  // MMP_PPO_TUNE_CACHE=0 turns the cache off.
  struct Tuned {
    cublasLtMatmulAlgo_t algo;
    int level, candidates, chosen;
    float us_first, us_best;
  };
  std::map<std::array<long long, 14>, Tuned> tuned;
  std::string tune_path;
  int n_cached = 0, n_tuned = 0;

  void load_tune_cache() {
    const char* off = getenv("MMP_PPO_TUNE_CACHE");
    if (off && strcmp(off, "0") == 0) return;
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return;
    std::string name = prop.name;
    for (char& ch : name)
      if (!isalnum((unsigned char)ch)) ch = '_';
    const char* root = getenv("MMP_PPO_CACHE");
    const char* home = getenv("HOME");
    const std::string dir = root ? std::string(root) : std::string(home ? home : ".") + "/.cache/mmp_ppo";
    ::mkdir(dir.c_str(), 0755);
    tune_path = dir + "/cublaslt2_" + name + "_sm" + std::to_string(prop.major) + std::to_string(prop.minor) + "_v" +
                std::to_string(cublasLtGetVersion()) + ".txt";  // (2: keys with the epilogue)
    FILE* f = fopen(tune_path.c_str(), "r");
    if (!f) return;
    char line[1024], hex[2 * sizeof(cublasLtMatmulAlgo_t) + 8];
    while (fgets(line, sizeof(line), f)) {
      std::array<long long, 14> key;
      Tuned t = {};
      int used = 0;
      if (sscanf(line, "%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %d %d %d %f %f %n", &key[0],
                 &key[1], &key[2], &key[3], &key[4], &key[5], &key[6], &key[7], &key[8], &key[9], &key[10], &key[11],
                 &key[12], &key[13], &t.level, &t.candidates, &t.chosen, &t.us_first, &t.us_best, &used) != 19)
        continue;
      if (sscanf(line + used, "%140s", hex) != 1 || strlen(hex) != 2 * sizeof(t.algo)) continue;
      unsigned char* bytes = reinterpret_cast<unsigned char*>(&t.algo);
      bool ok = true;
      for (size_t i = 0; i < sizeof(t.algo) && ok; ++i) {
        unsigned v = 0;
        ok = sscanf(hex + 2 * i, "%2x", &v) == 1;
        bytes[i] = (unsigned char)v;
      }
      auto it = tuned.find(key);
      if (ok && (it == tuned.end() || it->second.level <= t.level)) tuned[key] = t;
    }
    fclose(f);
  }

  void save_tuned(const std::array<long long, 14>& key, const Tuned& t) {
    tuned[key] = t;
    if (tune_path.empty()) return;
    FILE* f = fopen(tune_path.c_str(), "a");  // (one short line per write: appends from several processes stay whole)
    if (!f) return;
    std::string line;
    char num[64];
    for (long long v : key) { snprintf(num, sizeof(num), "%lld ", v); line += num; }
    snprintf(num, sizeof(num), "%d %d %d %.3f %.3f ", t.level, t.candidates, t.chosen, t.us_first, t.us_best);
    line += num;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&t.algo);
    for (size_t i = 0; i < sizeof(t.algo); ++i) { snprintf(num, sizeof(num), "%02x", bytes[i]); line += num; }
    line += "\n";
    fputs(line.c_str(), f);
    fclose(f);
  }

  // A column-major C(m, n) = op(A) op(B) (batch of them at the given strides) through cuBLASLt, with one plan per
  // shape: the algorithm is chosen the first time the shape is used, outside a capture, by timing the heuristic's
  // candidates on these very buffers (every run overwrites C with the same result).
  // (dt 1: A and B in BF16, C in FP32, FP32 accumulation)
  bool make_plan(LtPlan& pl, const std::array<long long, 13>& key, cublasOperation_t ta, cublasOperation_t tb, int m,
                 int n, int k, const void* A, int lda, long long sA, const void* B, int ldb, long long sB, float* C,
                 int ldc, long long sC, int batch, int epilogue, void* bias, int dt) {
    const cublasComputeType_t ct = dt ? CUBLAS_COMPUTE_32F : tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cudaDataType_t tab = dt ? CUDA_R_16BF : CUDA_R_32F;
    LT(cublasLtMatmulDescCreate(&pl.op, ct, CUDA_R_32F));
    LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (epilogue) {
      const cublasLtEpilogue_t ep = cublasLtEpilogue_t(epilogue);
      LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
      LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    auto layout = [&](cublasLtMatrixLayout_t* l, int rows, int cols, int ld, long long stride,
                      cudaDataType_t type) -> bool {
      LT(cublasLtMatrixLayoutCreate(l, type, rows, cols, ld));
      if (batch > 1) {
        const int32_t bc = batch;
        const int64_t st = stride;
        LT(cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
        LT(cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)));
      }
      return true;
    };
    if (!layout(&pl.a, ta == CUBLAS_OP_N ? m : k, ta == CUBLAS_OP_N ? k : m, lda, sA, tab) ||
        !layout(&pl.b, tb == CUBLAS_OP_N ? k : n, tb == CUBLAS_OP_N ? n : k, ldb, sB, tab) ||
        !layout(&pl.c, m, n, ldc, sC, CUDA_R_32F))
      return false;
    std::array<long long, 14> ck;
    ck[0] = tf32 + 2 * dt;  // (the FP32 keys as before)
    for (int i = 0; i < 13; ++i) ck[i + 1] = key[i];
    if (gemm_api >= 2) {
      auto it = tuned.find(ck);
      cublasLtMatmulHeuristicResult_t r;
      if (it != tuned.end() && it->second.level >= gemm_api &&
          cublasLtMatmulAlgoCheck(lt, pl.op, pl.a, pl.b, pl.c, pl.c, &it->second.algo, &r) == CUBLAS_STATUS_SUCCESS &&
          r.workspaceSize <= blas_ws_size) {
        const Tuned& t = it->second;
        pl.algo = t.algo;
        pl.candidates = t.candidates;
        pl.chosen = t.chosen;
        pl.us_first = t.us_first;
        pl.us_best = t.us_best;
        pl.cached = true;
        ++n_cached;
        return true;
      }
    }
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t ws = blas_ws_size;
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[32];
    int found = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 32, res, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
      fprintf(stderr, "MMP_PPO: cuBLASLt has no algorithm for a %dx%dx%d GEMM (batch %d)\n", m, n, k, batch);
      return false;
    }
    pl.algo = res[0].algo;
    pl.candidates = found;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(cur, &cs));
    if (gemm_api < 2 || cs != cudaStreamCaptureStatusNone) return true;
    std::vector<cublasLtMatmulAlgo_t> cand;
    for (int i = 0; i < found; ++i)
      if (res[i].state == CUBLAS_STATUS_SUCCESS) cand.push_back(res[i].algo);
    if (gemm_api >= 3) enumerate(pl, ct, tab, cand, 400);
    pl.candidates = int(cand.size());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const float one = 1.0f, zero = 0.0f;
    float best = 1e30f;
    for (size_t i = 0; i < cand.size(); ++i) {
      const int reps = gemm_api >= 3 ? 4 : 10;
      if (cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &zero, C, pl.c, C, pl.c, &cand[i], cur_ws, blas_ws_size,
                         cur) != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        continue;
      }
      cudaEventRecord(e0, cur);
      for (int r = 0; r < reps; ++r)
        cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &zero, C, pl.c, C, pl.c, &cand[i], cur_ws, blas_ws_size, cur);
      cudaEventRecord(e1, cur);
      if (cudaEventSynchronize(e1) != cudaSuccess) { cudaGetLastError(); continue; }
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      const float us = ms * 1000.0f / reps;
      if (i == 0) pl.us_first = us;
      if (us < best) { best = us; pl.algo = cand[i]; pl.chosen = int(i); }
    }
    // the winner once more, so that C holds its result
    cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &zero, C, pl.c, C, pl.c, &pl.algo, cur_ws, blas_ws_size, cur);
    pl.us_best = best;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (best < 1e29f) {
      ++n_tuned;
      save_tuned(ck, Tuned{pl.algo, gemm_api, pl.candidates, pl.chosen, pl.us_first, pl.us_best});
    }
    return true;
  }

  // Every algorithm's configurations that cuBLASLt accepts for this plan (up to cap in all, a third of it per
  // algorithm): tiles x stages x custom options x swizzles x split-K (1..32) x reduction schemes.
  void enumerate(const LtPlan& pl, cublasComputeType_t ct, cudaDataType_t tab, std::vector<cublasLtMatmulAlgo_t>& out,
                 size_t cap) {
    int ids[128];
    int nids = 0;
    if (cublasLtMatmulAlgoGetIds(lt, ct, CUDA_R_32F, tab, tab, CUDA_R_32F, CUDA_R_32F, 128, ids, &nids) !=
        CUBLAS_STATUS_SUCCESS)
      return;
    for (int a = 0; a < nids && out.size() < cap; ++a) {
      cublasLtMatmulAlgo_t algo;
      if (cublasLtMatmulAlgoInit(lt, ct, CUDA_R_32F, tab, tab, CUDA_R_32F, CUDA_R_32F, ids[a], &algo) !=
          CUBLAS_STATUS_SUCCESS)
        continue;
      auto ids_of = [&](cublasLtMatmulAlgoCapAttributes_t attr) {
        size_t sz = 0;
        cublasLtMatmulAlgoCapGetAttribute(&algo, attr, nullptr, 0, &sz);
        std::vector<uint32_t> v(sz / sizeof(uint32_t));
        if (!v.empty()) cublasLtMatmulAlgoCapGetAttribute(&algo, attr, v.data(), sz, &sz);
        if (v.empty()) v.push_back(0);  // (undefined: the algorithm's default)
        return v;
      };
      const std::vector<uint32_t> tiles = ids_of(CUBLASLT_ALGO_CAP_TILE_IDS), stages = ids_of(CUBLASLT_ALGO_CAP_STAGES_IDS);
      int32_t splitk = 0, cmax = 0;
      uint32_t red = 0, swz = 0;
      size_t sz = 0;
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitk, sizeof(splitk), &sz);
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &red, sizeof(red), &sz);
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swz, sizeof(swz), &sz);
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &cmax, sizeof(cmax), &sz);
      const uint32_t splits[] = {1, 2, 4, 8, 16, 32};
      size_t per_algo = 0;
      for (uint32_t tile : tiles)
        for (uint32_t stage : stages)
          for (int32_t custom = 0; custom <= std::min(cmax, 7); ++custom)
            for (uint32_t sw = 0; sw <= (swz ? 1u : 0u); ++sw)
              for (uint32_t split : splits) {
                if (split > 1 && !splitk) continue;
                for (uint32_t scheme = 0; scheme <= CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE; scheme = scheme ? scheme << 1 : 1) {
                  if ((split == 1) != (scheme == 0)) continue;
                  if (scheme && !(red & scheme)) continue;
                  if (out.size() >= cap || per_algo >= cap / 3) goto next_algo;
                  cublasLtMatmulAlgo_t c = algo;
                  const uint32_t cu = uint32_t(custom);
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage));
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split));
                  cublasLtMatmulAlgoConfigSetAttribute(&c, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme));
                  cublasLtMatmulHeuristicResult_t r;
                  if (cublasLtMatmulAlgoCheck(lt, pl.op, pl.a, pl.b, pl.c, pl.c, &c, &r) == CUBLAS_STATUS_SUCCESS &&
                      r.workspaceSize <= blas_ws_size) {
                    out.push_back(c);
                    ++per_algo;
                  }
                }
              }
    next_algo:;
    }
  }

  // epilogue: 0, or a cuBLASLt epilogue with an auxiliary vector (CUBLASLT_EPILOGUE_BGRADA: the bias gradient, A's
  // sums over k, written to bias)
  bool lt_gemm(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void* A, int lda, long long sA,
               const void* B, int ldb, long long sB, float* C, int ldc, long long sC, int batch, int epilogue = 0,
               void* bias = nullptr, int dt = 0) {
    const std::array<long long, 13> key = {(long long)ta, (long long)tb, m, n, k, lda, ldb, ldc, batch, sA, sB, sC,
                                           epilogue + (long long)dt * 65536};
    auto it = plans.find(key);
    if (it == plans.end()) {
      LtPlan pl;
      if (!make_plan(pl, key, ta, tb, m, n, k, A, lda, sA, B, ldb, sB, C, ldc, sC, batch, epilogue, bias, dt))
        return false;
      it = plans.emplace(key, pl).first;
    }
    const LtPlan& pl = it->second;
    if (epilogue) LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    const float one = 1.0f, zero = 0.0f;
    LT(cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &zero, C, pl.c, C, pl.c, &pl.algo, cur_ws, blas_ws_size, cur));
    return true;
  }

#ifdef MMP_PPO_CUTLASS
  // a fused GEMM, with the tile configuration timed on these buffers the first time its shape is used
  bool cut_gemm(int kind, const mmpc::Problem& q, cudaStream_t st, int* config = nullptr) {
    const std::array<long long, 17> key = {kind, q.M, q.N, q.K, q.batch, q.lda, q.sA, q.ldb, q.sB, q.ldc, q.sC, q.ldd,
                                           q.sD, (long long)(uintptr_t(q.A) % 256), (long long)(uintptr_t(q.C) % 256),
                                           (long long)(uintptr_t(q.D) % 256), 0};
    auto it = cut_cfg.find(key);
    if (it == cut_cfg.end()) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(st, &cs));
      int best = -1;
      float best_ms = 1e30f;
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      for (int c = 0; c < mmpc::kConfigs; ++c) {
        if (mmpc::run(kind, c, q, st) != cudaSuccess) { cudaGetLastError(); continue; }
        if (cs != cudaStreamCaptureStatusNone) { best = c; break; }  // (no timing inside a capture)
        cudaEventRecord(e0, st);
        for (int r = 0; r < 5; ++r) mmpc::run(kind, c, q, st);
        cudaEventRecord(e1, st);
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best_ms) { best_ms = ms; best = c; }
      }
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      if (best < 0) {
        fprintf(stderr, "MMP_PPO: no CUTLASS configuration runs a %dx%dx%d GEMM (batch %d, kind %d)\n", q.M, q.N, q.K,
                q.batch, kind);
        return false;
      }
      it = cut_cfg.emplace(key, best).first;
    }
    if (config) *config = it->second;
    const cudaError_t e = mmpc::run(kind, it->second, q, st);
    if (e != cudaSuccess) {
      fprintf(stderr, "MMP_PPO: CUTLASS GEMM failed: %s\n", cudaGetErrorString(e));
      return false;
    }
    return true;
  }
#endif

  float* alloc(size_t n) {
    void* q = nullptr;
    if (cudaMalloc(&q, std::max<size_t>(n, 1) * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemset(q, 0, std::max<size_t>(n, 1) * sizeof(float));
    allocs.push_back(q);
    return static_cast<float*>(q);
  }

  ~PPO() {
    if (comm) g_nccl.comm_destroy(comm);
    if (blas) cublasDestroy(blas);
    for (auto& kv : plans) {
      cublasLtMatmulDescDestroy(kv.second.op);
      cublasLtMatrixLayoutDestroy(kv.second.a);
      cublasLtMatrixLayoutDestroy(kv.second.b);
      cublasLtMatrixLayoutDestroy(kv.second.c);
    }
    if (lt) cublasLtDestroy(lt);
    for (int i = 1; i < 3; ++i)
      if (lane[i]) cudaStreamDestroy(lane[i]);
    if (ev_fork) cudaEventDestroy(ev_fork);
    for (int i = 0; i < 3; ++i)
      if (ev_join[i]) cudaEventDestroy(ev_join[i]);
    for (void* q : allocs) cudaFree(q);
  }

  void layout(Net& net, const int* sizes, int L, size_t& off) {
    net.L = L;
    for (int l = 0; l <= L; ++l) net.sizes[l] = sizes[l];
    for (int l = 0; l < L; ++l) {
      net.w[l] = off; off += padded(size_t(sizes[l]) * sizes[l + 1]);
      net.b[l] = off; off += padded(size_t(sizes[l + 1]));
    }
  }

  bool acts(const Net& net, int rows, Acts& a) {
    a = Acts();
    for (int l = 0; l < net.L - 1; ++l) {
      float* h = alloc(size_t(rows) * net.sizes[l + 1]);  // (BF16 uses half of it)
      if (!h) return false;
      a.H.push_back(h);
    }
    a.out = alloc(size_t(rows) * net.sizes[net.L]);
    return a.out != nullptr;
  }

  bool netbuf(NetBuf& nb, int lane_index) {
    const Net& nt = nb.net;
    nb.lane = lane_index;
    nb.roll_x = alloc(size_t(N) * nt.sizes[0]);
    nb.mb_x = alloc(size_t(S) * nt.sizes[0]);
    if (!nb.roll_x || !nb.mb_x || !acts(nt, N, nb.roll) || !acts(nt, S, nb.mb)) return false;
    for (int l = 0; l < nt.L - 1; ++l) {
      nb.dz[l] = alloc(size_t(S) * nt.sizes[l + 1]);
      nb.bias_part[l] = alloc(size_t((S + 63) / 64) * nt.sizes[l + 1]);  // (the most tiles: 64-row tiles)
      if (!nb.dz[l] || !nb.bias_part[l]) return false;
    }
    nb.dout = alloc(size_t(S) * nt.sizes[nt.L]);
    nb.dout_b = reinterpret_cast<bf16_t*>(alloc((size_t(S) * nt.sizes[nt.L] + 1) / 2));
    if (bf) nb.dz[nt.L - 1] = nb.dout_b;
    return nb.dout && nb.dout_b;
  }

  // the GEMMs run on lane i (0: the caller's stream st)
  void on_lane(int i, cudaStream_t st) {
    cur = i == 0 ? st : lane[i];
    cur_ws = i == 0 ? blas_ws : lane_ws[i];
    if (blas) cublasSetStream(blas, cur);
  }
  cudaStream_t stream_of(const NetBuf& nb, cudaStream_t st) const { return streams > 1 ? lane[nb.lane] : st; }

  // fa(actor's stream) and fc(critic's stream): concurrently on lanes 1 and 2 (streams = 3), joined back into st
  template <class FA, class FC>
  bool both(cudaStream_t st, FA fa, FC fc) {
    if (streams > 1) {
      CK(cudaEventRecord(ev_fork, st));
      for (int i = 1; i < 3; ++i) CK(cudaStreamWaitEvent(lane[i], ev_fork, 0));
    }
    on_lane(streams > 1 ? na.lane : 0, st);
    if (!fa(stream_of(na, st))) return false;
    on_lane(streams > 1 ? nc.lane : 0, st);
    if (!fc(stream_of(nc, st))) return false;
    on_lane(0, st);
    if (streams > 1) {
      for (int i = 1; i < 3; ++i) {
        CK(cudaEventRecord(ev_join[i], lane[i]));
        CK(cudaStreamWaitEvent(st, ev_join[i], 0));
      }
    }
    return true;
  }

  // row-major Y(rows, n) = X(rows, k; row stride ldx) W(k, n) (dt 1: X and W in BF16, Y float)
  bool gemm_nn_ld(const void* X, int ldx, const void* W, float* Y, int rows, int k, int n, int dt = 0) {
    if (gemm_api) return lt_gemm(CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, W, n, 0, X, ldx, 0, Y, n, 0, 1, 0, nullptr, dt);
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &one, static_cast<const float*>(W), n,
                   static_cast<const float*>(X), ldx, &zero, Y, n));
    return true;
  }
  // row-major G(k, n) = X(rows, k; row stride ldx)^T D(rows, n; row stride ldd)
  bool gemm_tn_ld(const void* X, int ldx, const void* D, int ldd, float* G, int rows, int k, int n, int dt = 0) {
    if (gemm_api) return lt_gemm(CUBLAS_OP_N, CUBLAS_OP_T, n, k, rows, D, ldd, 0, X, ldx, 0, G, n, 0, 1, 0, nullptr, dt);
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, k, rows, &one, static_cast<const float*>(D), ldd,
                   static_cast<const float*>(X), ldx, &zero, G, n));
    return true;
  }
  // row-major DX(rows, k) = D(rows, n) W(k, n)^T
  bool gemm_nt(const float* D, const float* W, float* DX, int rows, int k, int n) {
    if (gemm_api) return lt_gemm(CUBLAS_OP_T, CUBLAS_OP_N, k, rows, n, W, n, 0, D, n, 0, DX, k, 0, 1);
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, k, rows, n, &one, W, n, D, n, &zero, DX, k));
    return true;
  }

  void bias_elu(float* y, const float* b, int rows, int n, cudaStream_t st) {
    const int threads = 256, per = n % 4 == 0 ? 4 : 1;
    const int grid = std::max(1, std::min(4096, (rows * n / per + threads - 1) / threads));
    if (per == 4)
      k_bias_elu4<<<grid, threads, 0, st>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(b), rows,
                                            n / 4);
    else
      k_bias_elu<<<grid, threads, 0, st>>>(y, b, rows, n);
  }

  // a network's forward pass on its input rows x (rows, sizes[0]): the hidden layers' activations and the output
  // layer's x W (without its bias) into a
  bool forward(const NetBuf& nb, const void* x, Acts& a, int rows, cudaStream_t st) {
    const Net& nt = nb.net;
    const int L = nt.L;
    if (epi) {
#ifdef MMP_PPO_CUTLASS
      const void* h = x;
      int ldh = nt.sizes[0];
      const int kind = bf ? mmpc::kFwdEluB : mmpc::kFwdElu;
      for (int l = 0; l < L - 1; ++l) {
        const int n = nt.sizes[l + 1];
        mmpc::Problem q;
        q.M = rows; q.N = n; q.K = nt.sizes[l]; q.batch = 1;
        q.A = h; q.lda = ldh; q.sA = 0;
        q.B = wts(nt.w[l]); q.ldb = n; q.sB = 0;
        q.C = wts(nt.b[l]); q.ldc = 0; q.sC = 0;
        q.D = a.H[l]; q.ldd = n; q.sD = 0;
        if (!cut_gemm(kind, q, st)) return false;
        h = a.H[l];
        ldh = n;
      }
      // (the output layers stay cuBLASLt GEMMs)
      return gemm_nn_ld(h, ldh, wts(nt.w[L - 1]), a.out, rows, ldh, nt.sizes[L], bf);
#else
      return false;
#endif
    }
    const float* h = static_cast<const float*>(x);
    for (int l = 0; l < L; ++l) {
      const int k = nt.sizes[l], n = nt.sizes[l + 1];
      float* y = l < L - 1 ? a.H[l] : a.out;
      if (!gemm_nn_ld(h, k, p + nt.w[l], y, rows, k, n)) return false;
      if (l < L - 1) {
        bias_elu(y, p + nt.b[l], rows, n, st);
        h = y;
      }
    }
    return true;
  }

  // a network's parameter gradients, biases included, from d loss / d outputs (nb.dout; the output layer's bias
  // gradient is the loss kernel's), on input rows x and the activations a of its forward pass
  bool backward(NetBuf& nb, const void* x, Acts& a, int rows, cudaStream_t st) {
    const Net& nt = nb.net;
    const int lo = nt.L - 1, k = nt.sizes[lo], nout = nt.sizes[nt.L];
    if (lo < 1) return false;
    if (epi) {
#ifdef MMP_PPO_CUTLASS
      int top = lo - 1;  // the last layer of the loop below
      if (bf && nout > 1) {
        top = lo;  // the outputs (2 AP, a multiple of 8) like a hidden layer
      } else {     // their weight gradient, and the last hidden layer's pre-activation gradient and bias gradient
        if (!gemm_tn_ld(a.H[lo - 1], k, bf ? nb.dz[lo] : nb.dout, nout, g + nt.w[lo], rows, k, nout, bf)) return false;
        auto out_bwd = [&](auto* h, auto* dz) {
          const int ob = (rows + OUT_BWD_ROWS - 1) / OUT_BWD_ROWS;
          if (nout == 1) k_out_bwd<1><<<ob, k, 0, st>>>(nb.dout, nout, p + nt.w[lo], h, dz, rows, g + nt.b[lo - 1]);
          else k_out_bwd<MAX_OUT><<<ob, k, 0, st>>>(nb.dout, nout, p + nt.w[lo], h, dz, rows, g + nt.b[lo - 1]);
        };
        if (bf) out_bwd(reinterpret_cast<const bf16_t*>(a.H[lo - 1]), static_cast<bf16_t*>(nb.dz[lo - 1]));
        else out_bwd(static_cast<const float*>(a.H[lo - 1]), static_cast<float*>(nb.dz[lo - 1]));
      }
      for (int l = top; l >= 0; --l) {
        const int wl = nt.sizes[l + 1], wp = nt.sizes[l];  // (dZ_l's width, its inputs')
        const void* in = l == 0 ? x : static_cast<const void*>(a.H[l - 1]);
        if (!gemm_tn_ld(in, wp, nb.dz[l], wl, g + nt.w[l], rows, wp, wl, bf)) return false;
        if (l < top) {  // layer l's bias gradient: dZ_l's column sums (the top's is there already)
          if (epi_bias && !bf) {
            dim3 grid((nb.bias_tiles[l] + PART_TILES - 1) / PART_TILES, (wl + 127) / 128);
            k_bias_partials<<<grid, 128, 0, st>>>(nb.bias_part[l], nb.bias_tiles[l], wl, g + nt.b[l]);
          } else {
            dim3 grid((rows + BWD_ROWS_C - 1) / BWD_ROWS_C, (wl + 127) / 128);
            if (bf)
              k_colsum<<<grid, 128, 0, st>>>(static_cast<const bf16_t*>(nb.dz[l]), g + nt.b[l], rows, wl);
            else
              k_colsum<<<grid, 128, 0, st>>>(static_cast<const float*>(nb.dz[l]), g + nt.b[l], rows, wl);
          }
        }
        if (l > 0) {  // dZ_{l-1} = (dZ_l W_l^T) * elu'(H_{l-1})
          mmpc::Problem q;
          q.M = rows; q.N = wp; q.K = wl; q.batch = 1;
          q.A = nb.dz[l]; q.lda = wl; q.sA = 0;
          q.B = wts(nt.w[l]); q.ldb = wl; q.sB = 0;
          q.C = a.H[l - 1]; q.ldc = wp; q.sC = 0;
          q.D = nb.dz[l - 1]; q.ldd = wp; q.sD = 0;
          if (bf) {
            if (!cut_gemm(mmpc::kBwdEluGradB, q, st)) return false;
          } else if (epi_bias) {  // (and the per-tile column sums of dZ_{l-1}: layer l-1's bias gradient)
            q.T = a.H[l - 1]; q.ldt = wp; q.sT = 0;
            q.V = nb.bias_part[l - 1]; q.ldr = wp; q.sV = 0;
            int cfg = 0;
            if (!cut_gemm(mmpc::kBwdEluGradBias, q, st, &cfg)) return false;
            nb.bias_tiles[l - 1] = (rows + mmpc::tile_m(cfg) - 1) / mmpc::tile_m(cfg);
          } else if (!cut_gemm(mmpc::kBwdEluGrad, q, st)) {
            return false;
          }
        }
      }
      return true;
#else
      return false;
#endif
    }
    float* dz[MAX_LAYERS] = {};
    for (int l = 0; l < lo; ++l) dz[l] = static_cast<float*>(nb.dz[l]);
    if (!gemm_tn_ld(a.H[lo - 1], k, nb.dout, nout, g + nt.w[lo], rows, k, nout) ||
        !gemm_nt(nb.dout, p + nt.w[lo], dz[lo - 1], rows, k, nout))
      return false;
    {
      dim3 grid((rows + BWD_ROWS - 1) / BWD_ROWS, (k + 127) / 128);
      k_elu_bwd_bias<<<grid, std::min(k, 128), 0, st>>>(dz[lo - 1], a.H[lo - 1], g + nt.b[lo - 1], rows, k);
    }
    for (int l = lo - 1; l >= 0; --l) {
      const int wl = nt.sizes[l + 1], wp = nt.sizes[l];
      const float* in = l == 0 ? static_cast<const float*>(x) : a.H[l - 1];
      if (!gemm_tn_ld(in, wp, dz[l], wl, g + nt.w[l], rows, wp, wl)) return false;
      if (l > 0) {
        if (!gemm_nt(dz[l], p + nt.w[l], dz[l - 1], rows, wp, wl)) return false;
        dim3 grid((rows + BWD_ROWS - 1) / BWD_ROWS, (wp + 127) / 128);
        k_elu_bwd_bias<<<grid, std::min(wp, 128), 0, st>>>(dz[l - 1], a.H[l - 1], g + nt.b[l - 1], rows, wp);
      }
    }
    return true;
  }

  static int round_up(int x, int m) { return (x + m - 1) / m * m; }

  // Structured initialization (from MmpPpoConfig).
  bool init_cfg(const MmpPpoConfig& cfg) {
    N = cfg.num_envs; T = cfg.num_steps_per_env;
    obs.Oa = cfg.obs_actor_dim; obs.Oc = cfg.obs_critic_dim; Ar = cfg.act_dim;
    obs.obs_clip = cfg.obs_clip;
    obs.coff = obs.Oc ? obs.Oa : 0;
    if (!obs.Oc) obs.Oc = obs.Oa;
    obs.OR = round_up(obs.coff + obs.Oc, 4);
    // (the networks' input rows in whole 8-element groups: CUTLASS's BF16 alignment)
    obs.OPa = round_up(obs.Oa, 8);
    obs.OPc = round_up(obs.Oc, 8);
    O = obs.OR;
    AP = round_up(Ar, 4);
    AO = 2 * AP;
    AR = Ar <= 12 ? 12 : 32;
    const int na_ = cfg.num_actor_hidden;
    const int nc_ = cfg.num_critic_hidden;
    if (Ar < 1 || Ar > 32) { fprintf(stderr, "MMP_PPO: 1 to 32 actions (got %d)\n", Ar); return false; }
    if (na_ < 1 || nc_ < 1 || na_ + 1 > MAX_LAYERS || nc_ + 1 > MAX_LAYERS) {
      fprintf(stderr, "MMP_PPO: 1 to %d hidden layers a network\n", MAX_LAYERS - 1);
      return false;
    }
    int sa[MAX_LAYERS + 1];
    sa[0] = obs.OPa;
    for (int k = 0; k < na_; ++k) sa[k + 1] = cfg.actor_hidden[k];
    sa[na_ + 1] = AO;
    int sc[MAX_LAYERS + 1];
    sc[0] = obs.OPc;
    for (int k = 0; k < nc_; ++k) sc[k + 1] = cfg.critic_hidden[k];
    sc[nc_ + 1] = 1;
    epochs = cfg.epochs; minibatches = cfg.minibatches; clipped_value = cfg.clipped_value;
    adaptive = cfg.adaptive_lr; tf32 = cfg.tf32; gemm_api = cfg.gemm_api;
    streams = cfg.streams; epi = cfg.epi; bf = cfg.bf16;
    obs_norm_mode = cfg.obs_norm_mode;
    norm_per_step = (obs_norm_mode == MMP_PPO_NORM_PER_STEP) ? 1 : 0;
    clip = cfg.clip_param; gamma = cfg.gamma; lam = cfg.lam; vcoef = cfg.value_loss_coef; ecoef = cfg.entropy_coef;
    lr0 = cfg.learning_rate; max_grad_norm = cfg.max_grad_norm; desired_kl = cfg.desired_kl;
    dist = Dist{};
    dist.std_min = std::max(cfg.std_min, 1.0e-6f);
    dist.std_max = cfg.std_max > dist.std_min ? cfg.std_max : 1.0e6f;
    dist.std_mode = cfg.std_mode;
    dist.per_update = std::max(1, epochs * minibatches);
    dist.min_lr = cfg.min_lr > 0.0f ? cfg.min_lr : 1.0e-5f;
    dist.max_lr = cfg.max_lr > dist.min_lr ? cfg.max_lr : 1.0e-2f;
    if ((size_t(T) * N) % minibatches) { fprintf(stderr, "MMP_PPO: T*N not divisible by minibatches\n"); return false; }

    size_t off = 0;
    layout(na.net, sa, na_ + 1, off);
    split = off;
    layout(nc.net, sc, nc_ + 1, off);
    n_params = off;
    p = alloc(n_params); m = alloc(n_params); v = alloc(n_params);
    g = alloc(n_params + M_N);
    macc = g + n_params;  // KL, norms, mean std (zeroed with the gradients)
    stats = alloc(S_N); ep = alloc(E_N); ep_ret = alloc(N); ep_len = alloc(N);
    void* q2 = nullptr;
    CK(cudaMalloc(&q2, 2 * sizeof(double))); allocs.push_back(q2); adv_acc = static_cast<double*>(q2);
    CK(cudaMalloc(&q2, sizeof(unsigned))); allocs.push_back(q2); iter = static_cast<unsigned*>(q2);
    CK(cudaMemset(iter, 0, sizeof(unsigned)));
    float st[S_N] = {};
    st[S_LR] = lr0;
    CK(cudaMemcpy(stats, st, sizeof(st), cudaMemcpyHostToDevice));

    const size_t TN = size_t(T) * N;
    buf_obs = alloc(TN * O); buf_act = alloc(TN * AP); buf_mu = alloc(TN * AP); buf_sig = alloc(TN * AP);
    buf_logp = alloc(TN); buf_val = alloc(TN); buf_rew = alloc(TN); buf_done = alloc(TN); buf_ret = alloc(TN);
    buf_adv = alloc(TN);
    S = int(TN / minibatches);
    nrm = alloc(3 * size_t(O));
    {
      std::vector<float> host(3 * size_t(O), 1.0f);  // mean 0, var 1, std 1 (rsl_rl's initial statistics)
      std::fill(host.begin(), host.begin() + O, 0.0f);
      if (obs_norm_mode == MMP_PPO_NORM_OFF) {
        std::fill(host.begin() + 2 * size_t(O), host.end(), 1.0f - NORM_EPS);  // exact identity: (x - 0) / 1
      }
      if (nrm) CK(cudaMemcpy(nrm, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&q2, (2 * size_t(O) + 1) * sizeof(double))); allocs.push_back(q2);
    nrm_acc = static_cast<double*>(q2);
    nrm_count = nrm_acc + 2 * O;
    CK(cudaMemset(nrm_acc, 0, (2 * size_t(O) + 1) * sizeof(double)));
    CK(cudaMalloc(&q2, size_t(S) * sizeof(int))); allocs.push_back(q2); mb_idx = static_cast<int*>(q2);
    if (!netbuf(na, 1) || !netbuf(nc, 2)) { fprintf(stderr, "MMP_PPO: out of device memory\n"); return false; }
    for (void* a : allocs) if (!a) { fprintf(stderr, "MMP_PPO: out of device memory\n"); return false; }

    perm.n = uint32_t(TN);
    int bits = 1;
    while ((1ull << bits) < TN) ++bits;
    perm.half = (bits + 1) / 2;
    perm.key = 0;

    CB(cublasCreate(&blas));
    CB(cublasSetMathMode(blas, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    const size_t ws = 32u << 20;  // a workspace of our own, so that cuBLAS allocates nothing while captured
    CK(cudaMalloc(&blas_ws, ws)); allocs.push_back(blas_ws);
    CB(cublasSetWorkspace(blas, blas_ws, ws));
    blas_ws_size = ws;
    LT(cublasLtCreate(&lt));
    load_tune_cache();
    cur_ws = blas_ws;
#ifndef MMP_PPO_CUTLASS
    epi = 0;
#endif
    if (epi) {  // (TF32 GEMMs, CUTLASS alignment: widths in whole 8-element groups; k_out_bwd: a thread a last unit)
      bool ok = tf32 && gemm_api >= 1;
      for (const Net* nt : {&na.net, &nc.net}) {
        ok = ok && nt->L >= 2 && nt->sizes[nt->L - 1] <= 1024 && nt->sizes[nt->L] <= MAX_OUT;
        for (int l = 0; l < nt->L; ++l) ok = ok && nt->sizes[l] % 8 == 0;
      }
      if (!ok) epi = 0;
    }
    if (bf && !epi) {
      fprintf(stderr, "MMP_PPO: BF16 needs the CUTLASS path (epi, TF32 enabled, CUTLASS at build time)\n");
      return false;
    }
    if (!epi && na.net.sizes[na.net.L] > MAX_OUT) { fprintf(stderr, "MMP_PPO: too many outputs\n"); return false; }
    if (bf) {
      pb = reinterpret_cast<bf16_t*>(alloc((n_params + 1) / 2));
      if (!pb) { fprintf(stderr, "MMP_PPO: out of device memory\n"); return false; }
    }
    const char* eb = getenv("MMP_PPO_EPI_BIAS");
    epi_bias = !(eb && eb[0] == '0');
    if (streams > 1 && gemm_api == 0) streams = 1;  // (lanes: cuBLASLt workspaces of their own)
    if (streams > 1) {
      streams = 3;
      for (int i = 1; i < 3; ++i) {
        CK(cudaStreamCreateWithFlags(&lane[i], cudaStreamNonBlocking));
        CK(cudaMalloc(&lane_ws[i], ws)); allocs.push_back(lane_ws[i]);
      }
      CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
      for (int i = 0; i < 3; ++i) CK(cudaEventCreateWithFlags(&ev_join[i], cudaEventDisableTiming));
    }
    CK(cudaDeviceSynchronize());
    return true;
  }

  bool begin_iter(cudaStream_t st) {
    k_begin_iter<<<1, 32, 0, st>>>(stats, adv_acc, iter);
    if (amp_on) k_amp_begin<<<1, 32, 0, st>>>(amp_stats);
    return true;
  }

#include "mmp_ppo_amp_methods.cuh"


  const float* nrm_mean() const { return nrm; }
  const float* nrm_std() const { return nrm + 2 * O; }

  // direct minibatches (direct_row): the update's normalized inputs (minibatches, S, O), and their rows' indices into the rollout
  bf16_t* direct_x = nullptr;
  int* direct_idx = nullptr;
  bool direct() const { return dist.ordered == MMP_PPO_DIRECT; }
  bool alloc_direct() {
    if (direct_x) return true;
    const char* need = !bf || !epi                                 ? "bf16 (and CUTLASS)"
                       : obs_norm_mode == MMP_PPO_NORM_PER_STEP    ? "a normalizer that is off or learns once an iteration"
                       : obs.coff || O > 1024                      ? "one observation for actor and critic, of at most 1024 floats"
                       : T % minibatches                           ? "a rollout of a multiple of num_mini_batches steps"
                       : world > 1                                 ? "a single GPU"
                                                                   : nullptr;
    if (need) { fprintf(stderr, "MMP_PPO: direct minibatches need %s\n", need); return false; }
    std::vector<int> idx(size_t(T) * N);
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < N; ++i) {
        const DirectRow to = direct_row(t, i, N, minibatches);
        idx[size_t(to.minibatch) * S + to.row] = t * N + i;
      }
    direct_idx = reinterpret_cast<int*>(alloc(idx.size()));
    direct_x = reinterpret_cast<bf16_t*>(alloc(idx.size() * O / 2));
    if (!direct_idx || !direct_x) return false;
    CK(cudaMemcpy(direct_idx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    return true;
  }

  // the environment's current observations, normalized, into the networks' rollout inputs (t: the rollout's step, T after it)
  void obs_in(int t, cudaStream_t st) {
    if (direct()) {
      const bool learn = t < T && update_norm;  // (not in evaluations)
      const int threads = std::max(32, (O / 4 + 31) / 32 * 32);
      k_obs_direct<<<(N + OBS_ROWS - 1) / OBS_ROWS, threads, 0, st>>>(
          reinterpret_cast<const float4*>(env_obs), reinterpret_cast<const float4*>(nrm_mean()),
          reinterpret_cast<const float4*>(nrm_std()), obs.obs_clip, N, O / 4, static_cast<bf16_t*>(na.roll_x),
          learn && obs_norm_mode != MMP_PPO_NORM_OFF ? nrm_acc : nullptr, t < T ? direct_x : nullptr, t, minibatches, S);
      return;
    }
    const int n = N * (obs.OPa + obs.OPc), blocks = std::min(8192, (n + 255) / 256);
    if (bf)
      k_obs_in<<<blocks, 256, 0, st>>>(env_obs, nrm_mean(), nrm_std(), obs, N, static_cast<bf16_t*>(na.roll_x),
                                       static_cast<bf16_t*>(nc.roll_x));
    else
      k_obs_in<<<blocks, 256, 0, st>>>(env_obs, nrm_mean(), nrm_std(), obs, N, static_cast<float*>(na.roll_x),
                                       static_cast<float*>(nc.roll_x));
  }

  const void* critic_x() const { return direct() ? na.roll_x : nc.roll_x; }  // (direct: the actor's input)

  // the normalizers learn from `rows` raw rows (tiled for wide obs > 1024; summed across GPUs).
  bool norm_update(const float* rows_ptr, int rows, cudaStream_t st) {
    if (obs_norm_mode == MMP_PPO_NORM_OFF) return true;
    dim3 grid((rows + NORM_ROWS - 1) / NORM_ROWS, (O + 255) / 256);
    if (!direct()) k_obs_acc<<<grid, 256, 0, st>>>(rows_ptr, rows, O, nrm_acc);  // (k_obs_direct has summed its rows)
    if (!sum_gpus(nrm_acc, 2 * size_t(O), st)) return false;
    k_obs_finish<<<1, 256, 0, st>>>(nrm_acc, nrm, nrm_count, rows * world, O, obs.Oa, stats, dist.warm_steps);
    return true;
  }

  template <int AP_>
  void launch_act(int t, cudaStream_t st) {
    const dim3 grid((N + ACT_ROWS - 1) / ACT_ROWS);
    k_act<AP_><<<grid, ACT_ROWS, 0, st>>>(na.roll.out, p + na.net.b[na.net.L - 1], nc.roll.out,
                                          p + nc.net.b[nc.net.L - 1], env_obs, iter, t, T, N, O, Ar, AR, dist,
                                          deterministic, act_seed(), env_actions, direct() ? nullptr : buf_obs, buf_act,
                                          buf_mu, buf_sig, buf_logp, buf_val);
  }

  // the compact loss kernel applies: a fixed std, no entropy bonus, no value clipping or normalization, no imitation, BF16
  bool fixed_loss() const {
    return bf && dist.std_mode == MMP_PPO_STD_SCALAR && dist.std_max <= dist.std_min * 1.0001f && ecoef == 0.0f && !clipped_value &&
           !dist.moments && dist.imitation == MMP_PPO_IMITATION_OFF && AP <= 28;
  }
  template <int AP_>
  void launch_loss(Acts& ma, Acts& mc, const int* idx, cudaStream_t st) {
    if (fixed_loss()) {
      k_loss_fixed<AP_><<<(S + FIX_ROWS - 1) / FIX_ROWS, FIX_ROWS, 0, st>>>(
          ma.out, p + na.net.b[na.net.L - 1], mc.out, p + nc.net.b[nc.net.L - 1], buf_act, buf_mu, buf_ret, buf_adv, adv_acc, idx,
          perm.n * uint32_t(world), S, Ar, dist.std_min, dist.bounds, dist.bounds_limit, clip, vcoef, nc.dout, nc.dout_b, na.dout_b,
          g + na.net.b[na.net.L - 1], g + nc.net.b[nc.net.L - 1], macc, stats);
      return;
    }
    k_loss<AP_><<<(S + LOSS_ROWS - 1) / LOSS_ROWS, LOSS_ROWS, 0, st>>>(
        ma.out, p + na.net.b[na.net.L - 1], mc.out, p + nc.net.b[nc.net.L - 1], buf_act, buf_mu, buf_sig, buf_logp,
        buf_val, buf_ret, buf_adv, adv_acc, idx, perm.n * uint32_t(world), S, Ar, dist, clip, vcoef, ecoef,
        clipped_value, na.dout,
        nc.dout, g + na.net.b[na.net.L - 1], g + nc.net.b[nc.net.L - 1], macc, stats, bf ? na.dout_b : nullptr,
        bf ? nc.dout_b : nullptr);
  }

#define MMP_PPO_DISPATCH_AP(F, ...)                       \
  switch (AP) {                                           \
    case 4: F<4>(__VA_ARGS__); break;                     \
    case 8: F<8>(__VA_ARGS__); break;                     \
    case 12: F<12>(__VA_ARGS__); break;                   \
    case 16: F<16>(__VA_ARGS__); break;                   \
    case 20: F<20>(__VA_ARGS__); break;                   \
    case 24: F<24>(__VA_ARGS__); break;                   \
    case 28: F<28>(__VA_ARGS__); break;                   \
    default: F<32>(__VA_ARGS__); break;                   \
  }

  bool act(int t, cudaStream_t st) {
    // (the rollout's inference in the update's precision: the stored means and stds match the update's forward pass)
    obs_in(t, st);
    if (!both(st, [&](cudaStream_t s) { return forward(na, na.roll_x, na.roll, N, s); },
              [&](cudaStream_t s) { return forward(nc, critic_x(), nc.roll, N, s); }))
      return false;
    MMP_PPO_DISPATCH_AP(launch_act, t, st);
    return true;
  }

  bool process(int t, cudaStream_t st) {
    k_process<<<(N + 255) / 256, 256, 0, st>>>(env_rew, env_done, env_timeout, gamma, amp_on ? amp_cfg.task_weight : 1.0f, t, N, buf_val,
                                              buf_rew, buf_done, ep_ret, ep_len, ep);
    if (amp_on && update_norm && !amp_process(t, st)) return false;
    // rsl_rl 5.4's process_env_step: the normalizers learn from the step's new observations
    if (obs_norm_mode == MMP_PPO_NORM_PER_STEP && update_norm && !norm_update(env_obs, N, st)) return false;
    return true;
  }

  bool returns(cudaStream_t st) {
    if (amp_on && update_norm && !amp_returns(st)) return false;  // (the discriminator's reward before the advantages)
    obs_in(T, st);
    on_lane(0, st);
    if (!forward(nc, critic_x(), nc.roll, N, st)) return false;
    k_gae<<<(N + 255) / 256, 256, 0, st>>>(buf_rew, buf_done, buf_val, nc.roll.out, p + nc.net.b[nc.net.L - 1],
                                          dist.moments, T, N, gamma, lam, buf_ret, buf_adv, adv_acc);
    if (dist.moments) {
      dex_moments<<<dim3(128, 2), 256, 0, st>>>(buf_val, buf_ret, N * T, dist.moments);
      if (!sum_gpus(dist.moments + 7, 4, st)) return false;
      dex_merge<<<1, 1, 0, st>>>(N * T * world, dist.moments);
    }
    // (several GPUs: the advantages are normalized with the mean and standard deviation of all their rows)
    return sum_gpus(adv_acc, 2, st);
  }

  bool update(cudaStream_t st) {
    on_lane(0, st);
    const size_t g_bytes = (n_params + M_N) * sizeof(float);
    const int nx = S * (obs.OPa + obs.OPc);
    for (int e = 0; e < epochs; ++e) {
      for (int k = 0; k < minibatches; ++k) {
        const int offset = k * S;
        const int gb = std::min(8192, (nx + 255) / 256);
        const void *xa = na.mb_x, *xc = nc.mb_x;
        const int* idx = mb_idx;
        CK(cudaMemsetAsync(g, 0, g_bytes, st));
        if (direct()) {
          xa = xc = direct_x + size_t(offset) * O;
          idx = direct_idx + offset;
        } else if (bf) {
          k_gather_norm<<<gb, 256, 0, st>>>(buf_obs, nrm_mean(), nrm_std(), obs, static_cast<bf16_t*>(na.mb_x),
                                            static_cast<bf16_t*>(nc.mb_x), mb_idx, perm, seed, iter, offset, S,
                                            dist.ordered);
        } else {
          k_gather_norm<<<gb, 256, 0, st>>>(buf_obs, nrm_mean(), nrm_std(), obs, static_cast<float*>(na.mb_x),
                                            static_cast<float*>(nc.mb_x), mb_idx, perm, seed, iter, offset, S,
                                            dist.ordered);
        }
        if (!both(st, [&](cudaStream_t s) { return forward(na, xa, na.mb, S, s); },
                  [&](cudaStream_t s) { return forward(nc, xc, nc.mb, S, s); }))
          return false;
        MMP_PPO_DISPATCH_AP(launch_loss, na.mb, nc.mb, idx, st);
        // On multi-GPU runs with adaptive LR, average KL across ranks so every rank updates LR identically.
        if (adaptive && world > 1 && !mean_gpus(macc + M_KL, 1, st)) return false;
        // (the first minibatch's KL is 0 in exact arithmetic only when the normalizers did not move since the rollout)
        k_lr<<<1, 32, 0, st>>>(stats, macc, desired_kl, adaptive,
                               e == 0 && k == 0 && !(obs_norm_mode == MMP_PPO_NORM_PER_STEP && update_norm), dist, lr0);
        if (!both(st, [&](cudaStream_t s) { return backward(na, xa, na.mb, S, s); },
                  [&](cudaStream_t s) { return backward(nc, xc, nc.mb, S, s); }))
          return false;
        // (several GPUs: the mean of their gradients, before the norm clipping, so every GPU takes the same step)
        if (!mean_gpus(g, n_params, st)) return false;
        k_grad_sq<<<128, 256, 0, st>>>(g, int(n_params), int(split), macc + M_NORM_A);
        // (several GPUs: the norms' atomic sums differ in their last bits from GPU to GPU; their mean is one value on
        // every GPU, so every GPU clips by the same factor and the parameters stay bit-identical)
        if (!mean_gpus(macc + M_NORM_A, 2, st)) return false;
        k_adam<<<(int(n_params) + 255) / 256, 256, 0, st>>>(p, g, m, v, int(n_params), int(split), stats,
                                                           macc + M_NORM_A, max_grad_norm, 0.9f, 0.999f, 1.0e-8f, pb,
                                                           dist);
      }
    }
    if (amp_on && update_norm && !amp_update(st)) return false;
    // (rsl_rl 5.5: the normalizers learn from this rollout's observations, after the updates)
    if (obs_norm_mode == MMP_PPO_NORM_PER_ITER && update_norm && !norm_update(buf_obs, T * N, st)) return false;
    return true;
  }
};

}  // namespace

extern "C" {

MmpPpoConfig mmp_ppo_config_default(void) {
  MmpPpoConfig c = {};
  c.num_envs = 4096;
  c.num_steps_per_env = 24;
  c.obs_actor_dim = 48;
  c.obs_critic_dim = 0;
  c.act_dim = 12;
  c.num_actor_hidden = 3;
  c.actor_hidden[0] = 512; c.actor_hidden[1] = 256; c.actor_hidden[2] = 128;
  c.num_critic_hidden = 3;
  c.critic_hidden[0] = 512; c.critic_hidden[1] = 256; c.critic_hidden[2] = 128;
  c.epochs = 5;
  c.minibatches = 4;
  c.clipped_value = 1;
  c.adaptive_lr = 1;
  c.tf32 = 1;
  c.gemm_api = 3;
  c.streams = 3;
  c.epi = 1;
  c.bf16 = 0;
  c.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  c.std_mode = MMP_PPO_STD_SCALAR;
  c.clip_param = 0.2f;
  c.gamma = 0.99f;
  c.lam = 0.95f;
  c.value_loss_coef = 1.0f;
  c.entropy_coef = 0.01f;
  c.learning_rate = 1.0e-3f;
  c.max_grad_norm = 1.0f;
  c.desired_kl = 0.01f;
  c.std_min = 1.0e-6f;
  c.std_max = 1.0e6f;
  c.obs_clip = 0.0f;
  c.min_lr = 1.0e-5f;
  c.max_lr = 1.0e-2f;
  return c;
}

MmpPpoCurriculum mmp_ppo_curriculum_default(void) {
  MmpPpoCurriculum c = {};
  c.imitation_mode = MMP_PPO_IMITATION_OFF;
  c.labels = nullptr;
  c.labels_stride = 32;
  c.critic_warmup_iters = 0;
  c.lr_decay_iters = 0;
  c.critic_lr = 0.0f;
  c.bounds_coef = 0.0f;
  c.ordered_minibatches = MMP_PPO_SHUFFLED;
  c.value_moments = nullptr;
  return c;
}

MmpPpoBufferDims mmp_ppo_buffer_dims(int obs_actor_dim, int obs_critic_dim, int act_dim) {
  const int row = obs_actor_dim + obs_critic_dim;
  MmpPpoBufferDims d;
  d.obs_row = (row + 3) / 4 * 4;
  d.act_row = act_dim <= 12 ? 12 : 32;
  return d;
}

void* mmp_ppo_create_cfg(const MmpPpoConfig* cfg, unsigned long long seed, const void* obs, const void* rewards,
                         const void* dones, const void* time_outs, void* actions) {
  if (!cfg) return nullptr;
  PPO* ppo = new PPO();
  ppo->seed = seed;
  ppo->env_obs = static_cast<const float*>(obs);
  ppo->env_rew = static_cast<const float*>(rewards);
  ppo->env_done = static_cast<const uint8_t*>(dones);
  ppo->env_timeout = static_cast<const uint8_t*>(time_outs);
  ppo->env_actions = static_cast<float*>(actions);
  if (!ppo->init_cfg(*cfg)) { delete ppo; return nullptr; }
  return ppo;
}

// Legacy flat-array entrypoint (compatible with Wuji/mjlab/MicroDuck callers; defaults to heteroscedastic std).
void* mmp_ppo_create(const int* ints, const float* floats, unsigned long long seed, const void* obs,
                     const void* rewards, const void* dones, const void* time_outs, void* actions) {
  MmpPpoConfig c = mmp_ppo_config_default();
  int q = 0;
  c.num_envs = ints[q++];
  c.num_steps_per_env = ints[q++];
  c.obs_actor_dim = ints[q++];
  c.obs_critic_dim = ints[q++];
  c.act_dim = ints[q++];
  c.num_actor_hidden = ints[q++];
  for (int k = 0; k < c.num_actor_hidden && k < MMP_PPO_MAX_HIDDEN; ++k) c.actor_hidden[k] = ints[q++];
  c.num_critic_hidden = ints[q++];
  for (int k = 0; k < c.num_critic_hidden && k < MMP_PPO_MAX_HIDDEN; ++k) c.critic_hidden[k] = ints[q++];
  c.epochs = ints[q++];
  c.minibatches = ints[q++];
  c.clipped_value = ints[q++];
  c.adaptive_lr = ints[q++];
  c.tf32 = ints[q++];
  c.gemm_api = ints[q++];
  c.streams = ints[q++];
  c.epi = ints[q++];
  c.bf16 = ints[q++];
  int nps = ints[q++];
  c.obs_norm_mode = nps ? MMP_PPO_NORM_PER_STEP : MMP_PPO_NORM_PER_ITER;
  c.std_mode = MMP_PPO_STD_HETEROSCEDASTIC;
  int f = 0;
  c.clip_param = floats[f++]; c.gamma = floats[f++]; c.lam = floats[f++];
  c.value_loss_coef = floats[f++]; c.entropy_coef = floats[f++]; c.learning_rate = floats[f++];
  c.max_grad_norm = floats[f++]; c.desired_kl = floats[f++];
  c.std_min = floats[f++]; c.std_max = floats[f++];
  return mmp_ppo_create_cfg(&c, seed, obs, rewards, dones, time_outs, actions);
}

int mmp_ppo_set_curriculum(void* h, const MmpPpoCurriculum* cur) {
  if (!h || !cur) return 0;
  PPO* q = static_cast<PPO*>(h);
  q->dist.imitation = cur->imitation_mode;
  q->dist.labels = cur->labels;
  q->dist.labels_stride = cur->labels_stride > 0 ? cur->labels_stride : 32;
  q->dist.per_update = std::max(1, q->epochs * q->minibatches);
  q->dist.warm_steps = std::max(0, cur->critic_warmup_iters) * q->dist.per_update;
  q->dist.schedule = std::max(0, cur->lr_decay_iters);
  q->dist.critic_lr = cur->critic_lr;
  q->dist.bounds = cur->bounds_coef;
  q->dist.bounds_limit = cur->bounds_limit;
  q->dist.ordered = cur->ordered_minibatches;
  q->dist.moments = cur->value_moments;
  if (q->direct() && !q->alloc_direct()) {
    q->dist.ordered = MMP_PPO_SHUFFLED;
    return 0;
  }
  return 1;
}

void mmp_ppo_destroy(void* h) { delete static_cast<PPO*>(h); }

// Several GPUs, a process each. The first process makes the communicator's id (128 bytes, NCCL from `nccl_lib`, a
// path or null for libnccl.so.2) and hands it to the others; every process then calls mmp_ppo_dist_init with it (each
// waits there for the others). Its parameters, Adam moments and normalizers are then rank 0's. Returns NCCL's version,
// or 0 on failure.
int mmp_ppo_nccl_unique_id(const char* nccl_lib, char* id128) {
  if (!g_nccl.load(nccl_lib)) return 0;
  NcclId id;
  if (!g_nccl.ck(g_nccl.get_unique_id(&id), "ncclGetUniqueId")) return 0;
  memcpy(id128, id.b, sizeof id.b);
  int v = 0;
  g_nccl.get_version(&v);
  return v;
}

int mmp_ppo_dist_init(void* h, int rank, int world, const char* id128, const char* nccl_lib, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  if (world < 2) return 1;
  if (!g_nccl.load(nccl_lib)) return 0;
  NcclId id;
  memcpy(id.b, id128, sizeof id.b);
  if (!g_nccl.ck(g_nccl.comm_init_rank(&q->comm, world, id, rank), "ncclCommInitRank")) return 0;
  q->rank = rank;
  q->world = world;
  cudaStream_t st = cudaStream_t(stream);
  const size_t n = q->n_params;
  bool ok = g_nccl.ck(g_nccl.broadcast(q->p, q->p, n, NCCL_F32, 0, q->comm, st), "ncclBroadcast") &&
            g_nccl.ck(g_nccl.broadcast(q->m, q->m, n, NCCL_F32, 0, q->comm, st), "ncclBroadcast") &&
            g_nccl.ck(g_nccl.broadcast(q->v, q->v, n, NCCL_F32, 0, q->comm, st), "ncclBroadcast") &&
            g_nccl.ck(g_nccl.broadcast(q->nrm, q->nrm, 3 * size_t(q->O), NCCL_F32, 0, q->comm, st), "ncclBroadcast") &&
            g_nccl.ck(g_nccl.broadcast(q->nrm_count, q->nrm_count, 1, NCCL_F64, 0, q->comm, st), "ncclBroadcast") &&
            g_nccl.ck(g_nccl.broadcast(q->stats, q->stats, S_N, NCCL_F32, 0, q->comm, st), "ncclBroadcast");
  if (ok && q->pb) k_to_bf16<<<256, 256, 0, st>>>(q->p, q->pb, int(n));
  return ok && cudaStreamSynchronize(st) == cudaSuccess ? 1 : 0;
}

int mmp_ppo_num_params(void* h) { return int(static_cast<PPO*>(h)->n_params); }

// offsets (floats) of every tensor: actor W0, b0, ..., critic W0, b0, ...; returns how many were written
int mmp_ppo_layout(void* h, long long* out) {
  PPO* q = static_cast<PPO*>(h);
  int k = 0;
  for (int l = 0; l < q->na.net.L; ++l) { out[k++] = q->na.net.w[l]; out[k++] = q->na.net.b[l]; }
  for (int l = 0; l < q->nc.net.L; ++l) { out[k++] = q->nc.net.w[l]; out[k++] = q->nc.net.b[l]; }
  return k;
}

int mmp_ppo_set_params(void* h, const float* host) {
  PPO* q = static_cast<PPO*>(h);
  if (cudaMemcpy(q->p, host, q->n_params * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
  if (q->pb) k_to_bf16<<<256, 256>>>(q->p, q->pb, int(q->n_params));
  return cudaDeviceSynchronize() == cudaSuccess;
}

int mmp_ppo_get_params(void* h, float* host) {
  PPO* q = static_cast<PPO*>(h);
  return cudaMemcpy(host, q->p, q->n_params * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// the optimizer's state: Adam's moments (n_params each) and step count, the learning rate
int mmp_ppo_get_optim(void* h, float* m, float* v, float* step_lr) {
  PPO* q = static_cast<PPO*>(h);
  float st[S_N];
  if (cudaMemcpy(m, q->m, q->n_params * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  if (cudaMemcpy(v, q->v, q->n_params * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  if (cudaMemcpy(st, q->stats, sizeof(st), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  step_lr[0] = st[S_STEP];
  step_lr[1] = st[S_LR];
  return 1;
}

int mmp_ppo_get_moments(void* h, float* m, float* v) {
  PPO* q = static_cast<PPO*>(h);
  const size_t bytes = q->n_params * sizeof(float);
  return cudaMemcpy(m, q->m, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(v, q->v, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

int mmp_ppo_set_optim(void* h, const float* m, const float* v, const float* step_lr) {
  PPO* q = static_cast<PPO*>(h);
  float st[S_N];
  if (cudaMemcpy(q->m, m, q->n_params * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
  if (cudaMemcpy(q->v, v, q->n_params * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
  if (cudaMemcpy(st, q->stats, sizeof(st), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  st[S_STEP] = step_lr[0];
  st[S_LR] = step_lr[1];
  return cudaMemcpy(q->stats, st, sizeof(st), cudaMemcpyHostToDevice) == cudaSuccess;
}

// stats (16 floats: lr, surrogate sum, value-loss sum, entropy sum, Adam step, the last minibatch's mean std, the
// mean std summed over the update's minibatches, the KL sum) and the episode sums (4 floats: return sum, count, length
// sum), which are then zeroed; synchronizes the device
int mmp_ppo_read(void* h, float* stats16, float* ep4) {
  PPO* q = static_cast<PPO*>(h);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  if (cudaMemcpy(stats16, q->stats, S_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  if (cudaMemcpy(ep4, q->ep, E_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  return cudaMemset(q->ep, 0, E_N * sizeof(float)) == cudaSuccess;
}

// evaluation: deterministic 1: act() writes the means (no draws); update_norm 0: process() leaves the normalizers
int mmp_ppo_set_mode(void* h, int deterministic, int update_norm) {
  PPO* q = static_cast<PPO*>(h);
  q->deterministic = deterministic;
  q->update_norm = update_norm;
  return 1;
}

// a rollout buffer to the host (tests): 0 observations (T N, O), 1 actions (T N, AP), 2 means (T N, AP), 3 log-probs,
// 4 values, 5 rewards (time-outs bootstrapped), 6 dones, 7 returns, 8 advantages (T N each), 9 stds (T N, AP);
// returns the floats copied
long long mmp_ppo_read_buf(void* h, int which, float* host) {
  PPO* q = static_cast<PPO*>(h);
  const size_t TN = size_t(q->T) * q->N;
  const float* src[10] = {q->buf_obs, q->buf_act, q->buf_mu, q->buf_logp, q->buf_val, q->buf_rew, q->buf_done,
                          q->buf_ret, q->buf_adv, q->buf_sig};
  const size_t n[10] = {TN * q->O, TN * q->AP, TN * q->AP, TN, TN, TN, TN, TN, TN, TN * q->AP};
  if (which < 0 || which > 9 || (which == 0 && q->direct())) return 0;  // (direct minibatches keep no raw observations)
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  if (cudaMemcpy(host, src[which], n[which] * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  return (long long)n[which];
}

// the normalizers (3 O floats: mean, var, std of the raw observation row) and the rows they have seen
int mmp_ppo_get_norm(void* h, float* host, double* count) {
  PPO* q = static_cast<PPO*>(h);
  if (cudaMemcpy(host, q->nrm, 3 * size_t(q->O) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  return cudaMemcpy(count, q->nrm_count, sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess;
}

int mmp_ppo_set_norm(void* h, const float* host, const double* count) {
  PPO* q = static_cast<PPO*>(h);
  if (cudaMemcpy(q->nrm, host, 3 * size_t(q->O) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
  return cudaMemcpy(q->nrm_count, count, sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
}

// the dimensions: O (the raw observation row), OPa, OPc (the networks' input rows), AP (the padded actions), Ar,
// epi, streams, bf16, AR (the env's action rows), AO (the actor's outputs)
int mmp_ppo_dims(void* h, int* out) {
  PPO* q = static_cast<PPO*>(h);
  out[0] = q->O; out[1] = q->obs.OPa; out[2] = q->obs.OPc; out[3] = q->AP; out[4] = q->Ar; out[5] = q->epi;
  out[6] = q->streams; out[7] = q->bf; out[8] = q->AR; out[9] = q->AO;
  return 10;
}

// The GEMM plans as text: shape, candidates, the heuristic's first algorithm's and the chosen one's microseconds.
int mmp_ppo_plans(void* h, char* buf, int len) {
  PPO* q = static_cast<PPO*>(h);
  std::string s;
  char line[512];
  snprintf(line, sizeof(line), "cuBLASLt: %zu GEMM shapes, %d tuned now, %d from the tuning cache %s; CUTLASS: %zu "
           "fused GEMM shapes\n", q->plans.size(), q->n_tuned, q->n_cached,
           q->tune_path.empty() ? "(off)" : q->tune_path.c_str(), q->cut_cfg.size());
  s += line;
  for (auto& kv : q->plans) {
    const auto& k = kv.first;
    const auto& pl = kv.second;
    snprintf(line, sizeof(line), "%s%s m=%lld n=%lld k=%lld batch=%lld: %d candidates, first %.1f us, chosen #%d %.1f us%s\n",
             k[0] == CUBLAS_OP_T ? "T" : "N", k[1] == CUBLAS_OP_T ? "T" : "N", k[2], k[3], k[4], k[8], pl.candidates,
             pl.us_first, pl.chosen, pl.us_best, pl.cached ? " (cached)" : "");
    s += line;
  }
#ifdef MMP_PPO_CUTLASS
  for (auto& kv : q->cut_cfg) {
    const auto& k = kv.first;
    snprintf(line, sizeof(line), "CUTLASS kind %lld M=%lld N=%lld K=%lld: %s\n", k[0], k[1], k[2], k[3],
             mmpc::config_name(kv.second));
    s += line;
  }
#endif
  snprintf(buf, len, "%s", s.c_str());
  return int(s.size());
}

// the device pointer of the stats (16 floats, see mmp_ppo_read), for snapshots inside a captured iteration
void* mmp_ppo_stats_ptr(void* h) { return static_cast<PPO*>(h)->stats; }
// ... and of the episode sums since the last read (4 floats: return, count, length)
void* mmp_ppo_ep_ptr(void* h) { return static_cast<PPO*>(h)->ep; }

int mmp_ppo_begin_iter(void* h, void* stream) { return static_cast<PPO*>(h)->begin_iter(cudaStream_t(stream)); }

// ---- AMP (mmp_ppo_amp.cuh)
MmpPpoAmpConfig mmp_ppo_amp_default(void) {
  MmpPpoAmpConfig c;
  memset(&c, 0, sizeof(c));
  c.obs_dim = 0; c.num_hidden = 2; c.hidden[0] = 1024; c.hidden[1] = 512;  // MimicKit's amp_task_humanoid_agent.yaml
  c.minibatches = 16; c.epochs = 2; c.optimizer = 1; c.learning_rate = 2.5e-4f; c.weight_decay = 1.0e-4f;
  c.grad_penalty = 5.0f; c.gp_agent = 1; c.logit_reg = 0.01f; c.reward_scale = 2.0f; c.task_weight = 0.5f; c.disc_weight = 0.5f;
  c.obs_clip = 10.0f; c.norm_samples = 1.0e8; c.replay_size = 200000; c.replay_samples = 1000;
  return c;
}
int mmp_ppo_set_amp(void* h, const MmpPpoAmpConfig* cfg, const void* disc_obs) {
  PPO* q = static_cast<PPO*>(h);
  if (!cfg || !disc_obs || q->amp_on) return 0;
  return q->set_amp(*cfg, static_cast<const float*>(disc_obs)) ? 1 : 0;
}
void* mmp_ppo_amp_demo_ptr(void* h) { return static_cast<PPO*>(h)->amp_demo_raw; }
void* mmp_ppo_amp_stats_ptr(void* h) { return static_cast<PPO*>(h)->amp_stats; }
int mmp_ppo_amp_num_params(void* h) { return int(static_cast<PPO*>(h)->amp_np); }
int mmp_ppo_amp_layout(void* h, long long* out) {  // per layer: the weights' and the bias' offsets
  const Net& nt = static_cast<PPO*>(h)->amp_net;
  for (int l = 0; l < nt.L; ++l) { out[2 * l] = (long long)nt.w[l]; out[2 * l + 1] = (long long)nt.b[l]; }
  return 2 * nt.L;
}
int mmp_ppo_amp_set_params(void* h, const float* host) {
  PPO* q = static_cast<PPO*>(h);
  if (!q->amp_on || cudaMemcpy(q->amp_p, host, q->amp_np * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 0;
  k_to_bf16<<<std::min(4096, int((q->amp_np + 255) / 256)), 256>>>(q->amp_p, q->amp_pb, int(q->amp_np));
  return cudaDeviceSynchronize() == cudaSuccess;
}
int mmp_ppo_amp_get_params(void* h, float* host) {
  PPO* q = static_cast<PPO*>(h);
  return q->amp_on && cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(host, q->amp_p, q->amp_np * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}
// the optimizer's moments (SGD: m only) and step count
int mmp_ppo_amp_get_optim(void* h, float* m, float* v, float* step) {
  PPO* q = static_cast<PPO*>(h);
  const size_t b = q->amp_np * sizeof(float);
  return q->amp_on && cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(m, q->amp_m, b, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(v, q->amp_v, b, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(step, q->amp_stepc, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}
int mmp_ppo_amp_set_optim(void* h, const float* m, const float* v, const float* step) {
  PPO* q = static_cast<PPO*>(h);
  const size_t b = q->amp_np * sizeof(float);
  return q->amp_on && cudaMemcpy(q->amp_m, m, b, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(q->amp_v, v, b, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->amp_stepc, step, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}
// the normalizer: mean[obs_dim], std[obs_dim] (MimicKit's Normalizer), the rows it learned from
int mmp_ppo_amp_get_norm(void* h, float* mean, float* stdv, double* count) {
  PPO* q = static_cast<PPO*>(h);
  if (!q->amp_on || cudaDeviceSynchronize() != cudaSuccess) return 0;
  std::vector<float> is(q->amp_D);
  if (cudaMemcpy(mean, q->amp_mean, q->amp_D * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(is.data(), q->amp_istd, q->amp_D * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(count, q->amp_count, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
    return 0;
  for (int c = 0; c < q->amp_D; ++c) stdv[c] = 1.0f / is[c];
  return 1;
}
int mmp_ppo_amp_set_norm(void* h, const float* mean, const float* stdv, const double* count) {
  PPO* q = static_cast<PPO*>(h);
  if (!q->amp_on) return 0;
  const int D = q->amp_D;
  std::vector<float> is(D);
  std::vector<double> mom(2 * D);
  for (int c = 0; c < D; ++c) { is[c] = 1.0f / std::max(stdv[c], AMP_MIN_STD); mom[c] = mean[c]; mom[D + c] = double(mean[c]) * mean[c] + double(stdv[c]) * stdv[c]; }
  return cudaMemcpy(q->amp_mean, mean, D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->amp_istd, is.data(), D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->amp_mom, mom.data(), 2 * D * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->amp_count, count, sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
}
// another learner's (same obs_dim and replay size) normalizer, its sample counts and replay buffer: a stage that goes on
int mmp_ppo_amp_copy_data(void* dst, void* src) {
  PPO *d = static_cast<PPO*>(dst), *s = static_cast<PPO*>(src);
  if (!d->amp_on || !s->amp_on || d->amp_D != s->amp_D || d->amp_cfg.replay_size != s->amp_cfg.replay_size || cudaDeviceSynchronize() != cudaSuccess) return 0;
  const size_t D = d->amp_D;
  auto cp = [](void* a, const void* b, size_t n) { return cudaMemcpy(a, b, n, cudaMemcpyDeviceToDevice) == cudaSuccess; };
  return cp(d->amp_mean, s->amp_mean, D * 4) && cp(d->amp_istd, s->amp_istd, D * 4) && cp(d->amp_acc, s->amp_acc, (4 * D + 2) * 8) &&
         cp(d->amp_learn, s->amp_learn, 4) && cp(d->amp_rp, s->amp_rp, sizeof(AmpReplay)) &&
         cp(d->amp_replay, s->amp_replay, size_t(std::max(1, d->amp_cfg.replay_size)) * D * 4) && cudaDeviceSynchronize() == cudaSuccess;
}
int mmp_ppo_act(void* h, int t, void* stream) { return static_cast<PPO*>(h)->act(t, cudaStream_t(stream)); }
int mmp_ppo_process(void* h, int t, void* stream) { return static_cast<PPO*>(h)->process(t, cudaStream_t(stream)); }
int mmp_ppo_returns(void* h, void* stream) { return static_cast<PPO*>(h)->returns(cudaStream_t(stream)); }
int mmp_ppo_update(void* h, void* stream) { return static_cast<PPO*>(h)->update(cudaStream_t(stream)); }

}  // extern "C"

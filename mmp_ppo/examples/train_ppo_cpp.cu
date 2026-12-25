// train_ppo_cpp.cu: Pure C++/CUDA single-CUDA-graph PPO training example (zero Python, zero PyTorch).
//
// Demonstrates how to pair a custom GPU physics/task kernel directly with `libmmp_ppo` (`mmp::Ppo`),
// capture an entire PPO iteration (rollout + env steps + GAE + minibatch updates) in one CUDA graph,
// and train 4,096 parallel environments in milliseconds per iteration.
//
// Task: 4,096 2D damped point-mass agents tracking randomized target velocities with quadratic torque cost.
#include "mmp_ppo.h"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CK(x)                                                                              \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,                   \
              cudaGetErrorString(e_));                                                          \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

struct EnvState {
  float* pos;     // (N, 2)
  float* vel;     // (N, 2)
  float* target;  // (N, 2)
  int* step_cnt;  // (N)
};

__device__ __forceinline__ uint32_t wang_hash(uint32_t x) {
  x = (x ^ 61u) ^ (x >> 16);
  x *= 9u;
  x ^= x >> 4;
  x *= 0x27d4eb2du;
  x ^= x >> 15;
  return x;
}

__device__ __forceinline__ float rand_u(uint32_t& s) {
  s = wang_hash(s);
  return float(s & 0x00ffffffu) * (1.0f / 16777216.0f);
}

__global__ void k_env_reset_all(EnvState st, float* obs, int N, int obs_row, uint32_t seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  uint32_t rng = seed ^ uint32_t(i * 747796405u + 2891336453u);
  st.pos[2 * i + 0] = 0.0f;
  st.pos[2 * i + 1] = 0.0f;
  st.vel[2 * i + 0] = (rand_u(rng) * 2.0f - 1.0f) * 0.5f;
  st.vel[2 * i + 1] = (rand_u(rng) * 2.0f - 1.0f) * 0.5f;
  st.target[2 * i + 0] = (rand_u(rng) * 2.0f - 1.0f) * 1.5f;
  st.target[2 * i + 1] = (rand_u(rng) * 2.0f - 1.0f) * 1.5f;
  st.step_cnt[i] = 0;

  float* o = obs + size_t(i) * obs_row;
  o[0] = st.vel[2 * i + 0];
  o[1] = st.vel[2 * i + 1];
  o[2] = st.target[2 * i + 0];
  o[3] = st.target[2 * i + 1];
  o[4] = st.target[2 * i + 0] - st.vel[2 * i + 0];
  o[5] = st.target[2 * i + 1] - st.vel[2 * i + 1];
  o[6] = 0.0f;
  o[7] = 0.0f;
}

__global__ void k_env_step(EnvState st, const float* actions, float* obs, float* rewards, uint8_t* dones,
                           uint8_t* time_outs, int N, int obs_row, int act_row, uint32_t seed, int max_steps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;

  const float* act = actions + size_t(i) * act_row;
  const float ax = fminf(fmaxf(act[0], -2.0f), 2.0f);
  const float ay = fminf(fmaxf(act[1], -2.0f), 2.0f);

  float vx = st.vel[2 * i + 0];
  float vy = st.vel[2 * i + 1];
  const float tx = st.target[2 * i + 0];
  const float ty = st.target[2 * i + 1];

  // 4 physics substeps at dt = 0.01 s (drag + bounded force)
  constexpr float dt = 0.01f;
  constexpr float drag = 0.5f;
  for (int s = 0; s < 4; ++s) {
    vx += (ax * 4.0f - drag * vx) * dt;
    vy += (ay * 4.0f - drag * vy) * dt;
  }
  st.pos[2 * i + 0] += vx * (4.0f * dt);
  st.pos[2 * i + 1] += vy * (4.0f * dt);

  const float ex = tx - vx;
  const float ey = ty - vy;
  const float err2 = ex * ex + ey * ey;
  const float rew = expf(-err2 / 0.5f) - 0.02f * (ax * ax + ay * ay);

  int cnt = st.step_cnt[i] + 1;
  bool to = (cnt >= max_steps);
  if (to) {
    uint32_t rng = seed ^ uint32_t(i * 277803737u + cnt * 1664525u);
    vx = (rand_u(rng) * 2.0f - 1.0f) * 0.5f;
    vy = (rand_u(rng) * 2.0f - 1.0f) * 0.5f;
    st.target[2 * i + 0] = (rand_u(rng) * 2.0f - 1.0f) * 1.5f;
    st.target[2 * i + 1] = (rand_u(rng) * 2.0f - 1.0f) * 1.5f;
    st.pos[2 * i + 0] = 0.0f;
    st.pos[2 * i + 1] = 0.0f;
    cnt = 0;
  }
  st.vel[2 * i + 0] = vx;
  st.vel[2 * i + 1] = vy;
  st.step_cnt[i] = cnt;

  rewards[i] = rew;
  dones[i] = to ? 1u : 0u;
  time_outs[i] = to ? 1u : 0u;

  float* o = obs + size_t(i) * obs_row;
  o[0] = vx;
  o[1] = vy;
  o[2] = st.target[2 * i + 0];
  o[3] = st.target[2 * i + 1];
  o[4] = st.target[2 * i + 0] - vx;
  o[5] = st.target[2 * i + 1] - vy;
  o[6] = ax;
  o[7] = ay;
}

static void init_ppo_params(mmp::Ppo& ppo, const MmpPpoConfig& cfg, uint64_t seed) {
  int d[16] = {};
  mmp_ppo_dims(ppo.handle(), d);
  const int OPa = d[1], OPc = d[2], AP = d[3], AO = d[9];

  long long offs[64] = {};
  mmp_ppo_layout(ppo.handle(), offs);

  std::vector<int> actor_sizes = {OPa};
  for (int i = 0; i < cfg.num_actor_hidden; ++i) actor_sizes.push_back(cfg.actor_hidden[i]);
  actor_sizes.push_back(AO);
  std::vector<int> critic_sizes = {OPc};
  for (int i = 0; i < cfg.num_critic_hidden; ++i) critic_sizes.push_back(cfg.critic_hidden[i]);
  critic_sizes.push_back(1);

  std::vector<float> flat(static_cast<size_t>(ppo.num_params()), 0.0f);
  std::mt19937 rng(static_cast<uint32_t>(seed));

  auto init_net = [&](const std::vector<int>& sizes, int off_base, bool is_actor) {
    const int L = static_cast<int>(sizes.size()) - 1;
    for (int l = 0; l < L; ++l) {
      const int in_d = sizes[l], out_d = sizes[l + 1];
      const int real_in = (l == 0) ? (is_actor ? cfg.obs_actor_dim : (cfg.obs_critic_dim ? cfg.obs_critic_dim : cfg.obs_actor_dim)) : in_d;
      const float bound = 1.0f / std::sqrt(static_cast<float>(real_in));
      std::uniform_real_distribution<float> dist(-bound, bound);
      const long long wo = offs[off_base + 2 * l];
      const long long bo = offs[off_base + 2 * l + 1];
      const bool last_actor = is_actor && (l == L - 1);
      const int w_cols = last_actor ? cfg.act_dim : out_d;
      for (int r = 0; r < real_in; ++r) {
        for (int c = 0; c < w_cols; ++c) flat[wo + size_t(r) * out_d + c] = dist(rng);
      }
      for (int c = 0; c < w_cols; ++c) flat[bo + c] = dist(rng);
      if (last_actor) {
        for (int c = 0; c < AP; ++c) flat[bo + AP + c] = (c < cfg.act_dim) ? 0.5f : 1.0f;
      }
    }
  };

  init_net(actor_sizes, 0, true);
  init_net(critic_sizes, 2 * (static_cast<int>(actor_sizes.size()) - 1), false);
  ppo.set_params(flat);
}

int main(int argc, char** argv) {
  const int N = 4096;
  const int T = 24;
  const int iters = (argc > 1) ? std::atoi(argv[1]) : 120;
  const int bf16 = (argc > 2) ? std::atoi(argv[2]) : 0;

  MmpPpoConfig cfg = mmp_ppo_config_default();
  cfg.num_envs = N;
  cfg.num_steps_per_env = T;
  cfg.obs_actor_dim = 8;
  cfg.obs_critic_dim = 0;
  cfg.act_dim = 2;
  cfg.num_actor_hidden = 2;
  cfg.actor_hidden[0] = 128;
  cfg.actor_hidden[1] = 128;
  cfg.num_critic_hidden = 2;
  cfg.critic_hidden[0] = 128;
  cfg.critic_hidden[1] = 128;
  cfg.epochs = 4;
  cfg.minibatches = 4;
  cfg.learning_rate = 3e-3f;
  cfg.entropy_coef = 0.005f;
  cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
  cfg.std_mode = MMP_PPO_STD_SCALAR;
  cfg.bf16 = bf16;

  MmpPpoBufferDims bd = mmp_ppo_buffer_dims(cfg.obs_actor_dim, cfg.obs_critic_dim, cfg.act_dim);

  float *d_obs = nullptr, *d_rew = nullptr, *d_act = nullptr;
  uint8_t *d_done = nullptr, *d_to = nullptr;
  EnvState st = {};
  CUDA_CK(cudaMalloc(&d_obs, size_t(N) * bd.obs_row * sizeof(float)));
  CUDA_CK(cudaMalloc(&d_rew, size_t(N) * sizeof(float)));
  CUDA_CK(cudaMalloc(&d_act, size_t(N) * bd.act_row * sizeof(float)));
  CUDA_CK(cudaMalloc(&d_done, size_t(N)));
  CUDA_CK(cudaMalloc(&d_to, size_t(N)));
  CUDA_CK(cudaMalloc(&st.pos, size_t(N) * 2 * sizeof(float)));
  CUDA_CK(cudaMalloc(&st.vel, size_t(N) * 2 * sizeof(float)));
  CUDA_CK(cudaMalloc(&st.target, size_t(N) * 2 * sizeof(float)));
  CUDA_CK(cudaMalloc(&st.step_cnt, size_t(N) * sizeof(int)));

  cudaStream_t stream = nullptr;
  CUDA_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  k_env_reset_all<<<(N + 255) / 256, 256, 0, stream>>>(st, d_obs, N, bd.obs_row, 42u);
  CUDA_CK(cudaStreamSynchronize(stream));

  mmp::Ppo ppo(cfg, 42ull, d_obs, d_rew, d_done, d_to, d_act);
  init_ppo_params(ppo, cfg, 42ull);

  auto enqueue_iteration = [&](cudaStream_t s) {
    ppo.begin_iter(s);
    for (int t = 0; t < T; ++t) {
      ppo.act(t, s);
      k_env_step<<<(N + 255) / 256, 256, 0, s>>>(st, d_act, d_obs, d_rew, d_done, d_to, N, bd.obs_row, bd.act_row,
                                                 1337u + uint32_t(t), 100);
      ppo.process(t, s);
    }
    ppo.returns(s);
    ppo.update(s);
  };

  // Warmup one eager iteration before CUDA graph capture (autotunes cuBLASLt / CUTLASS plans).
  enqueue_iteration(stream);
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  enqueue_iteration(stream);
  CUDA_CK(cudaStreamEndCapture(stream, &graph));
  CUDA_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  float stats[16] = {}, ep[4] = {};
  ppo.read(stats, ep);  // clear warmup counters

  const auto t0 = std::chrono::steady_clock::now();
  float first_ep_ret = -1e9f, last_ep_ret = -1e9f;
  for (int it = 1; it <= iters; ++it) {
    CUDA_CK(cudaGraphLaunch(exec, stream));
    if (it == 10 || it % 20 == 0 || it == iters) {
      CUDA_CK(cudaStreamSynchronize(stream));
      ppo.read(stats, ep);
      const float mean_ret = ep[1] > 0.0f ? (ep[0] / ep[1]) : 0.0f;
      if (first_ep_ret < -1e8f && ep[1] > 0.0f) first_ep_ret = mean_ret;
      if (ep[1] > 0.0f) last_ep_ret = mean_ret;
      printf("iter %3d | mean_ep_ret %7.2f (eps=%5.0f) | lr %.2e | std %.3f\n", it, mean_ret, ep[1], stats[0],
             stats[5]);
    }
  }
  CUDA_CK(cudaStreamSynchronize(stream));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Pure C++/CUDA single-graph PPO: %d iters (%d envs x %d steps) in %.3f s (%.2f ms/iter, %.2fM steps/s) | "
         "ret %.2f -> %.2f\n",
         iters, N, T, sec, 1000.0 * sec / iters, (double(iters) * N * T) / (sec * 1e6), first_ep_ret, last_ep_ret);

  CUDA_CK(cudaGraphExecDestroy(exec));
  CUDA_CK(cudaGraphDestroy(graph));
  CUDA_CK(cudaStreamDestroy(stream));
  cudaFree(d_obs); cudaFree(d_rew); cudaFree(d_act); cudaFree(d_done); cudaFree(d_to);
  cudaFree(st.pos); cudaFree(st.vel); cudaFree(st.target); cudaFree(st.step_cnt);
  return (last_ep_ret > first_ep_ret + 10.0f) ? 0 : 1;
}

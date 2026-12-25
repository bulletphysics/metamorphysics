// mmp_ppo.h: Unified C/C++ public API for MMP_PPO (plain-CUDA PPO with cuBLASLt / CUTLASS / NCCL).
// Zero Python or PyTorch dependencies. Every rollout and update call enqueues on a caller-supplied
// CUDA stream so that an entire PPO iteration (env + physics + rollout + GAE + minibatch updates)
// can be captured into one CUDA graph and replayed with zero host synchronization.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MMP_PPO_MAX_HIDDEN 7

typedef enum MmpPpoStdMode {
  MMP_PPO_STD_SCALAR = 0,           // State-independent std vector (rsl_rl GaussianDistribution; Go2, MicroDuck, G1)
  MMP_PPO_STD_HETEROSCEDASTIC = 1,  // State-dependent linear std head (rsl_rl HeteroscedasticGaussianDistribution; Wuji)
  MMP_PPO_STD_LOG_STD = 2           // State-independent log_std via exp(bias) (MMP_Dex)
} MmpPpoStdMode;

typedef enum MmpPpoObsNormMode {
  MMP_PPO_NORM_OFF = 0,       // Identity normalization (rsl_rl obs_normalization=False; Go2)
  MMP_PPO_NORM_PER_ITER = 1,  // EmpiricalNormalization updated once per rollout (rsl_rl 5.5; MicroDuck, G1)
  MMP_PPO_NORM_PER_STEP = 2   // EmpiricalNormalization updated every env step (rsl_rl 5.4; Wuji, Dex)
} MmpPpoObsNormMode;

typedef enum MmpPpoImitationMode {
  MMP_PPO_IMITATION_OFF = 0,   // Standard PPO
  MMP_PPO_IMITATION_MSE = 1,   // Supervised MSE imitation on actor means vs labels
  MMP_PPO_IMITATION_HUBER = 2  // Supervised Smooth-L1 / Huber imitation on actor means vs labels
} MmpPpoImitationMode;

typedef enum MmpPpoMinibatches {
  MMP_PPO_SHUFFLED = 0,  // A new permutation every iteration (rsl_rl)
  MMP_PPO_ORDERED = 1,   // The rollout's order
  MMP_PPO_DIRECT = 2     // The rollout writes its normalized rows into fixed minibatches with rows of every env and of all
                         // steps: no gathering. Needs bf16, one observation for actor and critic (<= 1024 floats), a multiple of
                         // `minibatches` steps, one GPU, and no per-step normalizer. MmpPpoCurriculum is refused otherwise.
} MmpPpoMinibatches;

typedef struct MmpPpoConfig {
  int num_envs;
  int num_steps_per_env;
  int obs_actor_dim;
  int obs_critic_dim;  // 0: critic shares actor observations
  int act_dim;         // 1..32

  int num_actor_hidden;
  int actor_hidden[MMP_PPO_MAX_HIDDEN];
  int num_critic_hidden;
  int critic_hidden[MMP_PPO_MAX_HIDDEN];

  int epochs;
  int minibatches;
  int clipped_value;
  int adaptive_lr;
  int tf32;
  int gemm_api;      // 0: cuBLAS, 1: cuBLASLt heuristic, 2: autotune heuristic, 3: autotune all
  int streams;       // 1: single stream, 3: concurrent actor/critic lanes
  int epi;           // 1: CUTLASS fused bias+ELU / elu' epilogues (if compiled with CUTLASS)
  int bf16;          // 1: BF16 tensor-core GEMMs with FP32 master weights/accumulators (requires epi)
  int obs_norm_mode; // MmpPpoObsNormMode (0: off, 1: per-iter, 2: per-step)
  int std_mode;      // MmpPpoStdMode (0: scalar, 1: heteroscedastic, 2: log_std)

  float clip_param;
  float gamma;
  float lam;
  float value_loss_coef;
  float entropy_coef;
  float learning_rate;
  float max_grad_norm;
  float desired_kl;
  float std_min;
  float std_max;
  float obs_clip;    // 0: no clamping; >0: clamp normalized obs to [-obs_clip, +obs_clip]
  float min_lr;      // floor for adaptive/linear LR schedules (default 1e-5f)
  float max_lr;      // ceiling for adaptive LR schedule (default 1e-2f)
} MmpPpoConfig;

typedef struct MmpPpoCurriculum {
  int imitation_mode;      // MmpPpoImitationMode (0: PPO, 1: MSE, 2: Huber)
  const float* labels;     // Device pointer (T*N, act_row) or (N, act_row) for imitation targets
  int labels_stride;       // Row width of labels in floats (0 -> defaults to 32)
  int critic_warmup_iters; // Freeze actor weights & actor normalizer for first N PPO iterations (Stage B)
  int lr_decay_iters;      // >0: linearly decay actor LR from learning_rate to min_lr over N iterations
  float critic_lr;         // >0: separate critic learning rate; 0: share actor LR
  float bounds_coef;       // >0: L2 action-mean bound regularization penalty
  int ordered_minibatches; // MmpPpoMinibatches (0: shuffled, 1: rollout order, 2: direct)
  double* value_moments;   // Optional device buffer of 11 doubles for running value/return normalization
  float bounds_limit;      // The bound penalty applies to the means' part outside [-bounds_limit, bounds_limit]
} MmpPpoCurriculum;

typedef struct MmpPpoBufferDims {
  int obs_row;  // Raw observation row stride in floats (multiple of 4)
  int act_row;  // Action row stride in floats (12 for <=12 actions, else 32)
} MmpPpoBufferDims;

MmpPpoConfig mmp_ppo_config_default(void);
MmpPpoCurriculum mmp_ppo_curriculum_default(void);
MmpPpoBufferDims mmp_ppo_buffer_dims(int obs_actor_dim, int obs_critic_dim, int act_dim);

// Create from structured config (recommended for C/C++ and unified Python callers).
void* mmp_ppo_create_cfg(const MmpPpoConfig* cfg, unsigned long long seed, const void* obs, const void* rewards,
                         const void* dones, const void* time_outs, void* actions);

// Legacy flat-array creation entrypoint (kept for backward compatibility with existing Python callers).
void* mmp_ppo_create(const int* ints, const float* floats, unsigned long long seed, const void* obs,
                     const void* rewards, const void* dones, const void* time_outs, void* actions);

void mmp_ppo_destroy(void* h);

// Configure optional curriculum / distillation / regularization hooks (call before graph capture).
int mmp_ppo_set_curriculum(void* h, const MmpPpoCurriculum* cur);

// Evaluation / inference mode toggles: deterministic=1 outputs means without noise; update_norm=0 freezes normalizers.
int mmp_ppo_set_mode(void* h, int deterministic, int update_norm);

// Multi-GPU NCCL helpers (loaded dynamically via dlopen; single-GPU runs need no NCCL).
int mmp_ppo_nccl_unique_id(const char* nccl_lib, char* id128);
int mmp_ppo_dist_init(void* h, int rank, int world, const char* id128, const char* nccl_lib, void* stream);

// Parameter, optimizer, normalizer, and dimension inspection / serialization.
int mmp_ppo_num_params(void* h);
int mmp_ppo_layout(void* h, long long* out);
int mmp_ppo_dims(void* h, int* out);
int mmp_ppo_set_params(void* h, const float* host);
int mmp_ppo_get_params(void* h, float* host);
int mmp_ppo_get_optim(void* h, float* m, float* v, float* step_lr);
int mmp_ppo_set_optim(void* h, const float* m, const float* v, const float* step_lr);
int mmp_ppo_get_moments(void* h, float* m, float* v);
int mmp_ppo_get_norm(void* h, float* host, double* count);
int mmp_ppo_set_norm(void* h, const float* host, const double* count);
int mmp_ppo_plans(void* h, char* buf, int len);
void* mmp_ppo_stats_ptr(void* h);
void* mmp_ppo_ep_ptr(void* h);

// Capturable iteration primitives (enqueue on `stream` = cudaStream_t cast to void*).
int mmp_ppo_begin_iter(void* h, void* stream);
int mmp_ppo_act(void* h, int t, void* stream);
int mmp_ppo_process(void* h, int t, void* stream);
int mmp_ppo_returns(void* h, void* stream);
int mmp_ppo_update(void* h, void* stream);

// ---- Adversarial motion priors (Peng et al. 2021; MimicKit's AMPAgent): a discriminator learns to tell the environment's
// motion (disc_obs rows) from demonstrations, and its score becomes part of the reward:
//   reward = task_weight * env reward + disc_weight * reward_scale * -log(max(1 - sigmoid(D(x)), 1e-4)).
// The env writes the transition's rows (num_envs, obs_dim floats; before a reset, like the reward) at every step, and
// T * num_envs demonstration rows into mmp_ppo_amp_demo_ptr() before mmp_ppo_returns. Needs the ReLU library with CUTLASS
// and bf16 (its gradient penalty is exact for ReLU networks), one GPU, num_envs a multiple of minibatches.
typedef struct MmpPpoAmpConfig {
  int obs_dim;             // the discriminator's observation (a multiple of 4)
  int num_hidden;
  int hidden[MMP_PPO_MAX_HIDDEN];  // ReLU layers (multiples of 8)
  int minibatches;         // a minibatch: T * num_envs / minibatches rows of the rollout, as many replay rows and demonstrations
  int epochs;              // passes over the minibatches an iteration (0: the discriminator does not learn)
  int optimizer;           // 0: Adam (decoupled weight decay), 1: SGD with momentum 0.9 (MimicKit)
  float learning_rate;
  float weight_decay;
  float grad_penalty;      // weight of 0.5 (mean_demo |dD/dx|^2 + mean_agent |dD/dx|^2)
  int gp_agent;            // 1: the penalty on the agent's (and replay) rows too (MimicKit); 0: demonstrations only
  float logit_reg;         // weight of |w_out|^2
  float reward_scale;
  float task_weight, disc_weight;
  float obs_clip;          // normalized observations are clipped to +- obs_clip
  double norm_samples;     // the normalizer learns until this many rollout rows were seen (0: always)
  int replay_size;         // rollout rows kept (0: none)
  int replay_samples;      // rows added an iteration once it is full
} MmpPpoAmpConfig;

MmpPpoAmpConfig mmp_ppo_amp_default(void);  // MimicKit's amp_task_humanoid_agent.yaml (obs_dim 0: set it)
int mmp_ppo_set_amp(void* h, const MmpPpoAmpConfig* cfg, const void* disc_obs);  // before the first iteration
void* mmp_ppo_amp_demo_ptr(void* h);   // device (T * num_envs, obs_dim) floats
void* mmp_ppo_amp_stats_ptr(void* h);  // device floats, an iteration's: loss, grad penalty, agent acc, demo acc, agent logit,
                                       // demo logit, -, reward sum, reward sum of squares, ... (the first five summed over steps)
int mmp_ppo_amp_num_params(void* h);
int mmp_ppo_amp_layout(void* h, long long* out);  // per layer: weight and bias offsets (weights (in, out), in padded to 8)
int mmp_ppo_amp_get_params(void* h, float* host);
int mmp_ppo_amp_set_params(void* h, const float* host);
int mmp_ppo_amp_get_optim(void* h, float* m, float* v, float* step);
int mmp_ppo_amp_set_optim(void* h, const float* m, const float* v, const float* step);
int mmp_ppo_amp_get_norm(void* h, float* mean, float* stdv, double* count);
int mmp_ppo_amp_set_norm(void* h, const float* mean, const float* stdv, const double* count);
int mmp_ppo_amp_copy_data(void* dst, void* src);  // normalizer, sample counts, replay buffer of another learner

// Synchronize and read per-iteration stats (16 floats) and episode sums since last read (4 floats: ret, cnt, len).
int mmp_ppo_read(void* h, float* stats16, float* ep4);

// Read a rollout buffer to host memory (tests/debugging):
// 0:obs, 1:actions, 2:mu, 3:logp, 4:values, 5:rewards, 6:dones, 7:returns, 8:advantages, 9:sigma.
long long mmp_ppo_read_buf(void* h, int which, float* host);

#ifdef __cplusplus
}  // extern "C"

#include <stdexcept>
#include <string>
#include <vector>

namespace mmp {

// Thin header-only C++ RAII wrapper around the C ABI.
class Ppo {
 public:
  Ppo(const MmpPpoConfig& cfg, uint64_t seed, const void* obs, const void* rewards, const void* dones,
      const void* time_outs, void* actions)
      : h_(mmp_ppo_create_cfg(&cfg, seed, obs, rewards, dones, time_outs, actions)) {
    if (!h_) throw std::runtime_error("mmp::Ppo: mmp_ppo_create_cfg failed");
  }
  ~Ppo() {
    if (h_) mmp_ppo_destroy(h_);
  }
  Ppo(const Ppo&) = delete;
  Ppo& operator=(const Ppo&) = delete;
  Ppo(Ppo&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
  Ppo& operator=(Ppo&& o) noexcept {
    if (this != &o) {
      if (h_) mmp_ppo_destroy(h_);
      h_ = o.h_;
      o.h_ = nullptr;
    }
    return *this;
  }

  void* handle() const { return h_; }
  int num_params() const { return mmp_ppo_num_params(h_); }

  void set_curriculum(const MmpPpoCurriculum& c) { check(mmp_ppo_set_curriculum(h_, &c), "set_curriculum"); }
  void set_mode(bool deterministic, bool update_norm) {
    check(mmp_ppo_set_mode(h_, deterministic ? 1 : 0, update_norm ? 1 : 0), "set_mode");
  }
  void set_params(const std::vector<float>& flat) { check(mmp_ppo_set_params(h_, flat.data()), "set_params"); }
  std::vector<float> get_params() const {
    std::vector<float> out(static_cast<size_t>(num_params()));
    check(mmp_ppo_get_params(h_, out.data()), "get_params");
    return out;
  }

  void begin_iter(void* stream) { check(mmp_ppo_begin_iter(h_, stream), "begin_iter"); }
  void act(int t, void* stream) { check(mmp_ppo_act(h_, t, stream), "act"); }
  void process(int t, void* stream) { check(mmp_ppo_process(h_, t, stream), "process"); }
  void returns(void* stream) { check(mmp_ppo_returns(h_, stream), "returns"); }
  void update(void* stream) { check(mmp_ppo_update(h_, stream), "update"); }
  void read(float stats16[16], float ep4[4]) { check(mmp_ppo_read(h_, stats16, ep4), "read"); }

  std::string plans() const {
    std::vector<char> buf(65536, 0);
    mmp_ppo_plans(h_, buf.data(), static_cast<int>(buf.size()));
    return std::string(buf.data());
  }

 private:
  static void check(int ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("mmp::Ppo: ") + what + " failed");
  }
  void* h_ = nullptr;
};

}  // namespace mmp
#endif

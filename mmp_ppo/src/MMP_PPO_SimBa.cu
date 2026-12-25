// MMP_PPO_SimBa: PPO in plain CUDA (kernels and cuBLASLt) for the assembly policy's SimBa actor-critic
// (assembly-nist, assembly_policy/rl/nets.py): MMP_PPO.cu's sibling for that network and that trainer's PPO
// (assembly_policy/train.py). Every step is enqueued on a stream the caller gives (torch's current stream), so the
// learner orders with the caller's own work without synchronizing.
//
// Network (each of the actor and the critic, separate parameters):
//   points (P = 3 n_pts) -> Linear ENC0 -> ELU -> Linear ENC1 -> ELU          (point encoder)
//   proprio (D) -> running normalization (shared statistics, clipped)
//   concat (ENC1 + D) -> Linear HID -> NB x [x + Linear(SiLU(Linear(LN(x), EXP)), HID)] -> LN -> head
// The actor's head is the Gaussian's mean (A outputs; a state-independent log-std, clamped to its bounds); the critic's
// is the value. HID is 256 (the LayerNorm kernels hold a row in a warp, 8 columns a lane); the others are runtime.
//
// The loss is train.py's PPO update: valid transitions only, the advantages normalized over them (unbiased std), a
// fresh permutation per epoch, minibatches of B / minibatches rows (the remainder unused), clipped surrogate, clipped
// value loss max((v-R)^2, (v_clip-R)^2), entropy of the clamped std, the analytic KL(old || new) against the means
// stored by the rollout and the std at the update's start, the adaptive learning rate (rsl_rl's schedule, clamped to
// [lr_min, lr_max]) set before the step, one gradient-norm clip over all parameters together, torch.optim.Adam's
// arithmetic, and the log-std projected into its bounds after the step. Micro-batches (train.py's gradient
// accumulation) are chunks of a minibatch whose gradients add up (the per-row loss scale is 1 / minibatch rows), which
// is the same sum torch's weighted chunks compute.
//
// Layout: parameters, gradients and Adam moments are flat float arrays, each tensor starting at a multiple of 64 floats,
// weights as torch keeps them, (out, in) row-major, so that y = x W^T + b; the input layer's weight rows are padded to
// a multiple of 4 floats (CATP; the pad columns stay zero). The actor's tensors come first, the critic's at a constant
// offset (sP) after them, then the log-std. Batches are row-major (rows, features); the actor's and the critic's
// activations of a layer sit in one allocation, the critic's sA floats after the actor's, so that both networks' matching
// layers are one strided-batched GEMM.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <sys/stat.h>
#ifdef MMP_PPO_CUTLASS
#include "MMP_PPO_SimBa_cutlass.cuh"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int HID = 256;
constexpr int MAXA = 8;
constexpr int MAXB = 4;     // most residual blocks
constexpr int PAD = 64;
constexpr float LOG_SQRT_2PI = 0.91893853320467274178f;

// float stats[] (device): kept across updates (lr, step) and the last update's sums (pi, vf, ent, kl over its
// minibatches); S_SS: Adam's step size lr / (1 - b1^t), S_BC2: sqrt(1 - b2^t), set before each step
enum { S_LR, S_PI, S_VF, S_ENT, S_KL, S_STEP, S_SS, S_BC2, S_GNORM, S_NMB, S_N = 16 };
// the last update's trace, per minibatch: KL, learning rate (after its adaptation), surrogate, value loss, gradient norm
constexpr int TR_N = 5;
// per-minibatch accumulators, zeroed with the gradients: d loss / d sigma sums (pre-mask), KL, squared gradient norm
enum { M_GLS = 0, M_KL = MAXA, M_NORM, M_SURR, M_VF, M_N = MAXA + 8 };

#define CK(x)                                                                                                    \
  do {                                                                                                           \
    cudaError_t e_ = (x);                                                                                        \
    if (e_ != cudaSuccess) {                                                                                     \
      fprintf(stderr, "MMP_PPO_SimBa: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
      return false;                                                                                              \
    }                                                                                                            \
  } while (0)
#define LT(x)                                                                                                    \
  do {                                                                                                           \
    cublasStatus_t s_ = (x);                                                                                     \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                           \
      fprintf(stderr, "MMP_PPO_SimBa: %s failed: cuBLASLt status %d (%s:%d)\n", #x, int(s_), __FILE__, __LINE__); \
      return false;                                                                                              \
    }                                                                                                            \
  } while (0)

typedef long long ll;

__device__ __forceinline__ float elu(float x) { return x > 0.0f ? x : expm1f(x); }
__device__ __forceinline__ float elu_grad_h(float h) { return h > 0.0f ? 1.0f : h + 1.0f; }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }
__device__ __forceinline__ float silu_grad(float x) {
  const float s = sigm(x);
  return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__host__ __device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
  return x;
}

// A keyed bijection of [0, n): a 4-round balanced Feistel network on 2*half bits, cycle-walked into [0, n) (MMP_PPO's).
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

// a lane's 8 of a 256-float row: columns [4 lane, 4 lane + 4) and [128 + 4 lane, ...), as two coalesced float4 loads
struct Row8 {
  float v[8];
};
__device__ __forceinline__ Row8 load_row(const float* __restrict__ row, int lane) {
  const float4 a = reinterpret_cast<const float4*>(row)[lane], b = reinterpret_cast<const float4*>(row)[32 + lane];
  Row8 r;
  r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w; r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
  return r;
}
__device__ __forceinline__ void store_row(float* __restrict__ row, int lane, const Row8& r) {
  reinterpret_cast<float4*>(row)[lane] = make_float4(r.v[0], r.v[1], r.v[2], r.v[3]);
  reinterpret_cast<float4*>(row)[32 + lane] = make_float4(r.v[4], r.v[5], r.v[6], r.v[7]);
}
__device__ __forceinline__ int col_of(int lane, int q) { return q < 4 ? 4 * lane + q : 128 + 4 * lane + q - 4; }

// adds a block's per-lane column sums (n arrays of 8 per lane, a warp each row group) into global sums: shared
// memory first, then one atomic a column and block
template <int NS>
__device__ __forceinline__ void flush_colsums(float (&acc)[NS][8], float* const (&dst)[NS], float* smem) {
  const int lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < NS * HID; i += blockDim.x) smem[i] = 0.0f;
  __syncthreads();
  #pragma unroll
  for (int s = 0; s < NS; ++s)
    #pragma unroll
    for (int q = 0; q < 8; ++q) atomicAdd(&smem[s * HID + col_of(lane, q)], acc[s][q]);
  __syncthreads();
  for (int i = threadIdx.x; i < NS * HID; i += blockDim.x)
    if (dst[i / HID]) atomicAdd(&dst[i / HID][i % HID], smem[i]);
}

// ---------------------------------------------------------------------------------------------------------------
// kernels

// running normalization's batch sums: s[0][c] += x[r][c], s[1][c] += x^2 (doubles), s[2][0] += rows (mask: uint8 or
// null); ROWS_PER rows a block
constexpr int NS_ROWS = 256;
__global__ void k_norm_sums(const float* __restrict__ x, const uint8_t* __restrict__ mask, int rows, int D,
                            double* __restrict__ s) {
  const int r0 = blockIdx.x * NS_ROWS, r1 = min(rows, r0 + NS_ROWS);
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    float a = 0.0f, b = 0.0f;
    for (int r = r0; r < r1; ++r) {
      if (mask && !mask[r]) continue;
      const float v = x[size_t(r) * D + c];
      a += v;
      b += v * v;
    }
    atomicAdd(&s[c], double(a));
    atomicAdd(&s[D + c], double(b));
  }
  if (threadIdx.x == 0) {
    int n = 0;
    for (int r = r0; r < r1; ++r) n += mask ? (mask[r] != 0) : 1;
    atomicAdd(&s[2 * D], double(n));
  }
}

// RunningNorm.update's arithmetic (float32, torch's order of operations) from the batch sums
__global__ void k_norm_finish(const double* __restrict__ s, int D, float* __restrict__ mean, float* __restrict__ var,
                              float* __restrict__ count) {
  const float n = float(s[2 * D]);
  if (n == 0.0f) return;
  const float cnt = *count, tot = cnt + n;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    const float bm = float(s[c]) / n, bv = fmaxf(float(s[D + c]) / n - bm * bm, 0.0f);
    const float delta = bm - mean[c];
    mean[c] = mean[c] + delta * n / tot;
    var[c] = (var[c] * cnt + bv * n + delta * delta * cnt * n / tot) / tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) *count = tot;
}

// the encoder output's neighbours in the input layer: the normalized proprio into columns [ENC1, ENC1 + D) of both
// networks' concat buffers (row stride ldc, the critic's sC floats on). Rows: the source rows directly, or gathered
// through idx (with the gathered point rows copied too)
__global__ void k_prop(const float* __restrict__ prop, const int* __restrict__ idx, int rows, int D,
                       const float* __restrict__ mean, const float* __restrict__ var, float eps, float clip,
                       float* __restrict__ cat, int ldc, ll sC, int col0, int nets) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * D; e += gridDim.x * blockDim.x) {
    const int r = e / D, c = e - r * D;
    const int src = idx ? idx[r] : r;
    const float x = prop[size_t(src) * D + c];
    const float y = fminf(fmaxf((x - mean[c]) / sqrtf(var[c] + eps), -clip), clip);
    float* d = cat + size_t(r) * ldc + col0 + c;
    d[0] = y;
    if (nets == 2) d[sC] = y;
  }
}

// gathered point rows: dst[i] = src[idx[i]] (P floats, P % 4 == 0)
__global__ void k_gather_rows(const float* __restrict__ src, const int* __restrict__ idx, int rows, int P4,
                              float* __restrict__ dst) {
  const float4* s = reinterpret_cast<const float4*>(src);
  float4* d = reinterpret_cast<float4*>(dst);
  for (ll e = blockIdx.x * (ll)blockDim.x + threadIdx.x; e < (ll)rows * P4; e += (ll)gridDim.x * blockDim.x) {
    const int r = int(e / P4), c = int(e - (ll)r * P4);
    d[e] = s[size_t(idx[r]) * P4 + c];
  }
}

// the minibatch's rows of the rollout: idx[i] = keep[perm[offset + i]] (keep: the valid rows, or none)
__global__ void k_mb_index(const int* __restrict__ perm, const int* __restrict__ keep, int offset, int rows,
                           int* __restrict__ idx) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  const int k = perm[offset + i];
  idx[i] = keep ? keep[k] : k;
}

// an epoch's permutation of [0, n): a keyed bijection
__global__ void k_perm(int* __restrict__ perm, uint32_t n, int half, uint32_t key) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) perm[i] = int(permute(i, n, half, key));
}

// y = elu(y + b) on columns [0, cols) of rows of stride ld (blockIdx.y: the network; y's critic part sY on, b's sB)
__global__ void k_bias_elu(float* __restrict__ y, int ld, ll sY, const float* __restrict__ b, ll sB, int rows,
                           int cols) {
  y += blockIdx.y * sY;
  b += blockIdx.y * sB;
  const int c4 = cols / 4;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * c4; e += gridDim.x * blockDim.x) {
    const int r = e / c4, c = e - r * c4;
    float4* p = reinterpret_cast<float4*>(y + size_t(r) * ld) + c;
    const float4 bb = reinterpret_cast<const float4*>(b)[c];
    float4 v = *p;
    v.x = elu(v.x + bb.x); v.y = elu(v.y + bb.y); v.z = elu(v.z + bb.z); v.w = elu(v.w + bb.w);
    *p = v;
  }
}

// u += b (in place: the pre-activation, kept for the backward pass) and s = silu(u); (rows, cols) contiguous
__global__ void k_bias_silu(float* __restrict__ u, float* __restrict__ s, ll sU, const float* __restrict__ b, ll sB,
                            int rows, int cols) {
  u += blockIdx.y * sU;
  s += blockIdx.y * sU;
  b += blockIdx.y * sB;
  const int c4 = cols / 4;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * c4; e += gridDim.x * blockDim.x) {
    const int c = e % c4;
    const float4 bb = reinterpret_cast<const float4*>(b)[c];
    float4 v = reinterpret_cast<float4*>(u)[e];
    v.x += bb.x; v.y += bb.y; v.z += bb.z; v.w += bb.w;
    reinterpret_cast<float4*>(u)[e] = v;
    reinterpret_cast<float4*>(s)[e] = make_float4(silu(v.x), silu(v.y), silu(v.z), silu(v.w));
  }
}

// LayerNorm forward over HID columns, a warp a row: x += bias first (in place: the residual stream; bias may be null),
// y = (x - mean) rstd gamma + beta, the row's (mean, rstd) kept
__global__ void __launch_bounds__(256) k_ln_fwd(float* __restrict__ X, ll sX, const float* __restrict__ bias,
                                                const float* __restrict__ gamma, const float* __restrict__ beta, ll sP,
                                                float* __restrict__ Y, ll sY, float2* __restrict__ st, ll sS, int rows,
                                                float eps) {
  const int net = blockIdx.y, lane = threadIdx.x & 31;
  X += net * sX; Y += net * sY; st += net * sS;
  if (bias) bias += net * sP;
  gamma += net * sP; beta += net * sP;
  const Row8 g = load_row(gamma, lane), bt = load_row(beta, lane);
  Row8 bb;
  if (bias) bb = load_row(bias, lane);
  const int warps = gridDim.x * (blockDim.x >> 5);
  for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < rows; r += warps) {
    Row8 x = load_row(X + size_t(r) * HID, lane);
    if (bias) {
      #pragma unroll
      for (int q = 0; q < 8; ++q) x.v[q] += bb.v[q];
      store_row(X + size_t(r) * HID, lane, x);
    }
    float s = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) s += x.v[q];
    const float mean = warp_sum(s) * (1.0f / HID);
    float s2 = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) { const float d = x.v[q] - mean; s2 += d * d; }
    const float rstd = rsqrtf(warp_sum(s2) * (1.0f / HID) + eps);
    Row8 y;
    #pragma unroll
    for (int q = 0; q < 8; ++q) y.v[q] = (x.v[q] - mean) * rstd * g.v[q] + bt.v[q];
    store_row(Y + size_t(r) * HID, lane, y);
    if (lane == 0) st[r] = make_float2(mean, rstd);
  }
}

// The final LayerNorm and the head, a warp a row (blockIdx.y: net0 + y; the actor's head has A outputs, the critic's
// 1): x += the last block's bias (in place), out[r][j] = LN(x) . W_h[j] + b_h[j], the row's (mean, rstd) kept.
struct HeadArgs {
  float* X; ll sX;               // the residual stream after the last block
  const float* bias; ll sP;      // the last block's fc2 bias (the critic's sP on)
  const float* gamma; const float* beta;
  const float* W[2]; const float* b[2];   // the heads (out, HID) and their biases, actor and critic
  float* out[2];                 // (rows, nout)
  float2* st; ll sS;
  int rows, A, net0;
  float eps;
};
__global__ void __launch_bounds__(256) k_head_fwd(HeadArgs a) {
  __shared__ float sW[MAXA * HID];
  const int net = a.net0 + blockIdx.y, lane = threadIdx.x & 31, nout = net ? 1 : a.A;
  const int k = net - a.net0;
  float* X = a.X + k * a.sX;
  float2* st = a.st + k * a.sS;
  const ll po = net * a.sP;
  for (int i = threadIdx.x; i < nout * HID; i += blockDim.x) sW[i] = a.W[net][i];
  __syncthreads();
  const Row8 g = load_row(a.gamma + po, lane), bt = load_row(a.beta + po, lane), bb = load_row(a.bias + po, lane);
  float hb[MAXA];
  #pragma unroll
  for (int j = 0; j < MAXA; ++j) hb[j] = j < nout ? a.b[net][j] : 0.0f;
  const int warps = gridDim.x * (blockDim.x >> 5);
  for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < a.rows; r += warps) {
    Row8 x = load_row(X + size_t(r) * HID, lane);
    #pragma unroll
    for (int q = 0; q < 8; ++q) x.v[q] += bb.v[q];
    store_row(X + size_t(r) * HID, lane, x);
    float s = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) s += x.v[q];
    const float mean = warp_sum(s) * (1.0f / HID);
    float s2 = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) { const float d = x.v[q] - mean; s2 += d * d; }
    const float rstd = rsqrtf(warp_sum(s2) * (1.0f / HID) + a.eps);
    float y[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) y[q] = (x.v[q] - mean) * rstd * g.v[q] + bt.v[q];
    float o = 0.0f;
    #pragma unroll
    for (int j = 0; j < MAXA; ++j) {
      if (j < nout) {
        float d = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) d = fmaf(y[q], sW[j * HID + col_of(lane, q)], d);
        d = warp_sum(d);
        if (lane == j) o = d + hb[j];
      }
    }
    if (lane < nout) a.out[net][size_t(r) * nout + lane] = o;
    if (lane == 0) st[r] = make_float2(mean, rstd);
  }
}

// The head's and the final LayerNorm's backward pass, a warp a row (blockIdx.y: the network): dy = dout W_h, and
// dX = LN'(dy) into dX (rows, HID); the gradients of W_h, b_h, gamma, beta and of the last block's fc2 bias (dX's
// column sums).
struct HeadBwdArgs {
  const float* X; ll sX;
  const float* gamma; const float* beta; ll sP;
  const float* W[2];
  const float* dout[2];          // d loss / d out: (rows, A) for the actor, (rows) for the critic
  const float2* st; ll sS;
  float* dX; ll sdX;
  float* gW[2]; float* gb[2];     // the heads' gradients
  float* g_gamma; float* g_beta; float* g_bias;   // (the actor's; the critic's sP on)
  int rows, A;
};
__global__ void __launch_bounds__(256) k_head_bwd(HeadBwdArgs a) {
  __shared__ float sW[MAXA * HID];
  __shared__ float red[3 * HID];
  const int net = blockIdx.y, lane = threadIdx.x & 31, nout = net ? 1 : a.A;
  const float* X = a.X + net * a.sX;
  const float2* st = a.st + net * a.sS;
  float* dX = a.dX + net * a.sdX;
  const ll po = net * a.sP;
  for (int i = threadIdx.x; i < nout * HID; i += blockDim.x) sW[i] = a.W[net][i];
  __syncthreads();
  const Row8 g = load_row(a.gamma + po, lane), bt = load_row(a.beta + po, lane);
  float gw[MAXA][8], gbh[MAXA], acc[3][8];
  #pragma unroll
  for (int j = 0; j < MAXA; ++j) {
    gbh[j] = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) gw[j][q] = 0.0f;
  }
  #pragma unroll
  for (int s = 0; s < 3; ++s)
    #pragma unroll
    for (int q = 0; q < 8; ++q) acc[s][q] = 0.0f;
  const int warps = gridDim.x * (blockDim.x >> 5);
  for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < a.rows; r += warps) {
    const Row8 x = load_row(X + size_t(r) * HID, lane);
    const float2 mr = st[r];
    float d[MAXA];
    #pragma unroll
    for (int j = 0; j < MAXA; ++j) d[j] = j < nout ? a.dout[net][size_t(r) * nout + j] : 0.0f;
    float xh[8], dy[8], sg = 0.0f, sgx = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      xh[q] = (x.v[q] - mr.x) * mr.y;
      const float y = xh[q] * g.v[q] + bt.v[q];
      float t = 0.0f;
      #pragma unroll
      for (int j = 0; j < MAXA; ++j)
        if (j < nout) { t = fmaf(d[j], sW[j * HID + col_of(lane, q)], t); gw[j][q] = fmaf(d[j], y, gw[j][q]); }
      dy[q] = t;
      acc[0][q] += t * xh[q];   // gamma
      acc[1][q] += t;           // beta
      const float gg = t * g.v[q];
      sg += gg;
      sgx += gg * xh[q];
    }
    #pragma unroll
    for (int j = 0; j < MAXA; ++j) gbh[j] += d[j];
    sg = warp_sum(sg) * (1.0f / HID);
    sgx = warp_sum(sgx) * (1.0f / HID);
    Row8 dx;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      dx.v[q] = mr.y * (dy[q] * g.v[q] - sg - xh[q] * sgx);
      acc[2][q] += dx.v[q];
    }
    store_row(dX + size_t(r) * HID, lane, dx);
  }
  float* const dst[3] = {a.g_gamma + po, a.g_beta + po, a.g_bias + po};
  flush_colsums<3>(acc, dst, red);
  // the head's weight gradient: per lane its 8 columns of each output row; its bias: lane 0's (every lane has it)
  #pragma unroll
  for (int j = 0; j < MAXA; ++j) {
    if (j < nout) {
      __syncthreads();
      for (int i = threadIdx.x; i <= HID; i += blockDim.x) red[i] = 0.0f;
      __syncthreads();
      #pragma unroll
      for (int q = 0; q < 8; ++q) atomicAdd(&red[col_of(lane, q)], gw[j][q]);
      if (lane == 0) atomicAdd(&red[HID], gbh[j]);
      __syncthreads();
      for (int i = threadIdx.x; i < HID; i += blockDim.x) atomicAdd(&a.gW[net][j * HID + i], red[i]);
      if (threadIdx.x == 0) atomicAdd(&a.gb[net][j], red[HID]);
    }
  }
}

// LayerNorm backward of a residual block, a warp a row: dX = dXin + LN'(dY) (dXin: the gradient of the block's
// output, the residual path's share; dX may be dXin), and the column sums: gamma's, beta's and dX's (the bias gradient
// of the layer that produced X: the previous block's fc2, or the input layer)
__global__ void __launch_bounds__(256) k_ln_bwd(const float* __restrict__ dY, ll sdY, const float* __restrict__ X,
                                                ll sX, const float2* __restrict__ st, ll sS,
                                                const float* __restrict__ gamma, ll sP, const float* dXin, float* dX,
                                                ll sdX, float* g_gamma, float* g_beta, float* g_bias, int rows) {
  __shared__ float red[3 * HID];
  const int net = blockIdx.y, lane = threadIdx.x & 31;
  dY += net * sdY; X += net * sX; st += net * sS; dX += net * sdX; dXin += net * sdX;
  const Row8 g = load_row(gamma + net * sP, lane);
  float acc[3][8];
  #pragma unroll
  for (int s = 0; s < 3; ++s)
    #pragma unroll
    for (int q = 0; q < 8; ++q) acc[s][q] = 0.0f;
  const int warps = gridDim.x * (blockDim.x >> 5);
  for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < rows; r += warps) {
    const Row8 x = load_row(X + size_t(r) * HID, lane), dy = load_row(dY + size_t(r) * HID, lane);
    Row8 dx = load_row(dXin + size_t(r) * HID, lane);
    const float2 mr = st[r];
    float xh[8], sg = 0.0f, sgx = 0.0f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      xh[q] = (x.v[q] - mr.x) * mr.y;
      acc[0][q] += dy.v[q] * xh[q];
      acc[1][q] += dy.v[q];
      const float gg = dy.v[q] * g.v[q];
      sg += gg;
      sgx += gg * xh[q];
    }
    sg = warp_sum(sg) * (1.0f / HID);
    sgx = warp_sum(sgx) * (1.0f / HID);
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      dx.v[q] += mr.y * (dy.v[q] * g.v[q] - sg - xh[q] * sgx);
      acc[2][q] += dx.v[q];
    }
    store_row(dX + size_t(r) * HID, lane, dx);
  }
  float* const dst[3] = {g_gamma + net * sP, g_beta + net * sP, g_bias + net * sP};
  flush_colsums<3>(acc, dst, red);
}

// d <- d * silu'(u) in place on (rows, cols) and the column sums of d (the fc1 bias gradient); COLS_PER threads cover
// the columns, a block BWD_ROWS rows (blockIdx.z: the network)
constexpr int BWD_ROWS = 64;
__global__ void k_silu_bwd(float* __restrict__ d, const float* __restrict__ u, ll sD, float* __restrict__ gb, ll sP,
                           int rows, int cols) {
  const int c = threadIdx.x + blockIdx.y * blockDim.x;
  if (c >= cols) return;
  d += blockIdx.z * sD;
  u += blockIdx.z * sD;
  const int r0 = blockIdx.x * BWD_ROWS, r1 = min(rows, r0 + BWD_ROWS);
  float s = 0.0f;
  for (int r = r0; r < r1; ++r) {
    const size_t k = size_t(r) * cols + c;
    const float v = d[k] * silu_grad(u[k]);
    d[k] = v;
    s += v;
  }
  atomicAdd(&gb[blockIdx.z * sP + c], s);
}

// d <- d * elu'(h) in place (d (rows, cols) contiguous; h of row stride ldh) and d's column sums (the bias gradient)
__global__ void k_elu_bwd(float* __restrict__ d, ll sD, const float* __restrict__ h, int ldh, ll sH,
                          float* __restrict__ gb, ll sP, int rows, int cols) {
  const int c = threadIdx.x + blockIdx.y * blockDim.x;
  if (c >= cols) return;
  d += blockIdx.z * sD;
  h += blockIdx.z * sH;
  const int r0 = blockIdx.x * BWD_ROWS, r1 = min(rows, r0 + BWD_ROWS);
  float s = 0.0f;
  for (int r = r0; r < r1; ++r) {
    const size_t k = size_t(r) * cols + c;
    const float v = d[k] * elu_grad_h(h[size_t(r) * ldh + c]);
    d[k] = v;
    s += v;
  }
  atomicAdd(&gb[blockIdx.z * sP + c], s);
}

// both networks' bias gradients from a fused backward GEMM's per-tile column sums (part: (tiles, cols) a network, the
// critic's s_part on); PART_TILES tiles a block
constexpr int PART_TILES = 16;
__global__ void k_bias_partials(const float* __restrict__ part, ll s_part, int tiles, int cols, float* __restrict__ gb,
                                ll sP) {
  const int c = threadIdx.x + blockIdx.z * blockDim.x;
  if (c >= cols) return;
  const float* q = part + blockIdx.y * s_part;
  const int t0 = blockIdx.x * PART_TILES, t1 = min(tiles, t0 + PART_TILES);
  float s = 0.0f;
  for (int t = t0; t < t1; ++t) s += q[size_t(t) * cols + c];
  atomicAdd(&gb[blockIdx.y * sP + c], s);
}

// One policy step: actions sampled from the actor's Gaussian (Philox normals, keyed by seed, iteration and row), and
// the rollout's row t: actions, means, log-probabilities (torch's Normal.log_prob of the sampled action), values
__global__ void k_act(const float* __restrict__ mu_out, const float* __restrict__ v_out,
                      const float* __restrict__ log_std, float lo, float hi, int N, int A, int t,
                      unsigned long long seed, const unsigned* __restrict__ iter, float* __restrict__ act_out,
                      float* __restrict__ buf_act, float* __restrict__ buf_mu, float* __restrict__ buf_logp,
                      float* __restrict__ buf_val) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const size_t row = size_t(t) * N + i;
  curandStatePhilox4_32_10_t rng;
  curand_init(seed, (unsigned long long)(*iter) * 0x100000000ull + row, 0, &rng);
  float lp = 0.0f;
  float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = 0; j < A; ++j) {
    if ((j & 3) == 0) z = curand_normal4(&rng);
    const float e = (j & 3) == 0 ? z.x : (j & 3) == 1 ? z.y : (j & 3) == 2 ? z.z : z.w;
    const float s = expf(fminf(fmaxf(log_std[j], lo), hi));
    const float m = mu_out[size_t(i) * A + j];
    const float a = m + s * e;
    const float d = a - m;
    lp += -(d * d) / (2.0f * (s * s)) - logf(s) - LOG_SQRT_2PI;
    act_out[size_t(i) * A + j] = a;
    buf_act[row * A + j] = a;
    buf_mu[row * A + j] = m;
  }
  buf_logp[row] = lp;
  buf_val[row] = v_out[i];
}

// GAE over the rollout (train.py's: lost transitions end the trace and get a zero advantage), a thread an environment;
// sums of the valid advantages and their squares (doubles) for the normalization
__global__ void k_gae(const float* __restrict__ rew, const float* __restrict__ done, const uint8_t* __restrict__ valid,
                      const float* __restrict__ val, const float* __restrict__ last_v, int T, int N, float gamma,
                      float lam, float* __restrict__ ret, float* __restrict__ adv, double* __restrict__ acc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double s = 0.0, sq = 0.0;
  if (i < N) {
    float gae = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
      const size_t row = size_t(t) * N + i;
      const float nv = t == T - 1 ? last_v[i] : val[row + N];
      const float nd = 1.0f - done[row];
      const float delta = rew[row] + gamma * nv * nd - val[row];
      gae = delta + gamma * lam * nd * gae;
      if (!valid[row]) gae = 0.0f;
      adv[row] = gae;
      ret[row] = gae + val[row];
      if (valid[row]) { s += gae; sq += double(gae) * gae; }
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    sq += __shfl_xor_sync(0xffffffffu, sq, o);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&acc[0], s);
    atomicAdd(&acc[1], sq);
  }
}

// the valid advantages' sums and sums of squares (doubles), for advantages written into the rollout directly
__global__ void k_adv_sums(const float* __restrict__ adv, const uint8_t* __restrict__ valid, ll n,
                           double* __restrict__ acc) {
  double s = 0.0, sq = 0.0;
  for (ll i = blockIdx.x * (ll)blockDim.x + threadIdx.x; i < n; i += (ll)gridDim.x * blockDim.x)
    if (valid[i]) { const double a = adv[i]; s += a; sq += a * a; }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    sq += __shfl_xor_sync(0xffffffffu, sq, o);
  }
  if ((threadIdx.x & 31) == 0) { atomicAdd(&acc[0], s); atomicAdd(&acc[1], sq); }
}

// the update's start: the std the KL compares against, the advantages' mean and 1 / (std + 1e-8) over the B valid
// rows (unbiased variance, as torch.std), the log sums zeroed
__global__ void k_begin_update(const float* __restrict__ log_std, float lo, float hi, int A, float* __restrict__ std_old,
                               const double* __restrict__ acc, int B, float* __restrict__ adv_norm,
                               float* __restrict__ stats) {
  const int j = threadIdx.x;
  if (j < A) std_old[j] = expf(fminf(fmaxf(log_std[j], lo), hi));
  if (j == 0) {
    const double n = double(B), mean = acc[0] / n;
    const double var = fmax((acc[1] - n * mean * mean) / (n - 1.0), 0.0);
    adv_norm[0] = float(mean);
    adv_norm[1] = float(sqrt(var));
    stats[S_PI] = stats[S_VF] = stats[S_ENT] = stats[S_KL] = 0.0f;
    stats[S_NMB] = 0.0f;
  }
}

// The losses for a chunk of a minibatch, a thread a row: d loss / d mu (rows, A) and d loss / d v (rows), each scaled by
// 1 / mb (the minibatch's rows: the minibatch mean); sums of the surrogate, the value loss, the KL and the log-std
// gradient's pre-mask terms into macc.
constexpr int LOSS_ROWS = 128;
struct LossArgs {
  const float* mu; const float* v;           // the chunk's network outputs (rows, A), (rows)
  const int* idx;                            // the chunk's rollout rows
  const float* buf_act; const float* buf_mu; const float* buf_logp; const float* buf_val; const float* buf_ret;
  const float* buf_adv;
  const float* adv_norm;                     // mean, std
  const float* log_std; const float* std_old;
  float lo, hi, clip, vf_coef, inv_mb;
  int rows, A;
  float* dmu; float* dv; float* macc;
};
__global__ void __launch_bounds__(LOSS_ROWS) k_loss(LossArgs a) {
  constexpr int NS = 3 + MAXA;  // pi, vf, kl, then d/d sigma_j terms
  __shared__ float s_w[LOSS_ROWS / 32][NS];
  __shared__ float c_s[MAXA], c_iv[MAXA], c_ls[MAXA], c_so[MAXA];
  const int tid = threadIdx.x, lane = tid & 31, i = blockIdx.x * LOSS_ROWS + tid;
  if (tid < a.A) {
    const float s = expf(fminf(fmaxf(a.log_std[tid], a.lo), a.hi));
    c_s[tid] = s;
    c_iv[tid] = 1.0f / (2.0f * (s * s));   // (log_prob's 1 / (2 var))
    c_ls[tid] = logf(s);
    c_so[tid] = a.std_old[tid];
  }
  __syncthreads();
  float sum[NS];
  #pragma unroll
  for (int k = 0; k < NS; ++k) sum[k] = 0.0f;
  if (i < a.rows) {
    const int r = a.idx[i];
    const float A_ = (a.buf_adv[r] - a.adv_norm[0]) / (a.adv_norm[1] + 1.0e-8f);
    float lp = 0.0f, kl = 0.0f, d[MAXA];
    for (int j = 0; j < a.A; ++j) {
      const float mu = a.mu[size_t(i) * a.A + j], act = a.buf_act[size_t(r) * a.A + j];
      d[j] = act - mu;
      lp += -(d[j] * d[j]) * c_iv[j] - c_ls[j] - LOG_SQRT_2PI;
      const float so = c_so[j], sn = c_s[j], dm = a.buf_mu[size_t(r) * a.A + j] - mu;
      kl += logf(sn / so) + (so * so + dm * dm) / (2.0f * sn * sn) - 0.5f;
    }
    const float ratio = expf(lp - a.buf_logp[r]);
    const float rc = fminf(fmaxf(ratio, 1.0f - a.clip), 1.0f + a.clip);
    const float s1 = ratio * A_, s2 = rc * A_;
    // -min(s1, s2): its gradient through ratio is -A where s1 is the minimum (ties: ratio inside the clip range, where
    // torch's halves add up to the same), else 0
    const bool active = s1 <= s2;
    sum[0] = -fminf(s1, s2);
    const float gl = active ? -A_ * ratio * a.inv_mb : 0.0f;    // d loss / d logp
    for (int j = 0; j < a.A; ++j) {
      a.dmu[size_t(i) * a.A + j] = gl * d[j] / (c_s[j] * c_s[j]);
      sum[3 + j] = gl * (d[j] * d[j] / (c_s[j] * c_s[j]) - 1.0f);   // d loss / d log sigma_j
    }
    sum[2] = kl;
    const float v = a.v[i], vo = a.buf_val[r], R = a.buf_ret[r];
    const float dvc = fminf(fmaxf(v - vo, -a.clip), a.clip), vc = vo + dvc;
    const float e1 = v - R, e2 = vc - R;
    float gv;
    if (e1 * e1 >= e2 * e2) { sum[1] = e1 * e1; gv = 2.0f * e1; }
    else { sum[1] = e2 * e2; gv = (v - vo > -a.clip && v - vo < a.clip) ? 2.0f * e2 : 0.0f; }
    a.dv[i] = gv * a.vf_coef * a.inv_mb;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    #pragma unroll
    for (int k = 0; k < NS; ++k) sum[k] += __shfl_xor_sync(0xffffffffu, sum[k], o);
  if (lane == 0)
    #pragma unroll
    for (int k = 0; k < NS; ++k) s_w[tid >> 5][k] = sum[k];
  __syncthreads();
  if (tid < NS) {
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < LOSS_ROWS / 32; ++w) t += s_w[w][tid];
    if (tid == 0) atomicAdd(&a.macc[M_SURR], t * a.inv_mb);
    else if (tid == 1) atomicAdd(&a.macc[M_VF], t * a.inv_mb);
    else if (tid == 2) atomicAdd(&a.macc[M_KL], t * a.inv_mb);
    else if (tid - 3 < a.A) atomicAdd(&a.macc[M_GLS + tid - 3], t);
  }
}

// after a minibatch's loss: the log-std's gradient (clamp mask, entropy term), the adaptive learning rate, Adam's step
// scalars, the log sums
__global__ void k_lr(float* __restrict__ stats, const float* __restrict__ macc, const float* __restrict__ log_std,
                     float* __restrict__ g_log_std, int A, float lo, float hi, float ent_coef, float desired_kl,
                     float lr_min, float lr_max, int adaptive, double b1, double b2, float* __restrict__ trace,
                     int trace_n) {
  const int j = threadIdx.x;
  if (j < A) {
    const float ls = log_std[j];
    // (torch's clamp passes no gradient at its bounds either: a log-std projected onto a bound gets none)
    g_log_std[j] = (ls > lo && ls < hi) ? macc[M_GLS + j] - ent_coef : 0.0f;
  }
  if (j == 0) {
    float ent = 0.0f;
    for (int k = 0; k < A; ++k) ent += 0.5f + LOG_SQRT_2PI + logf(expf(fminf(fmaxf(log_std[k], lo), hi)));
    const float kl = macc[M_KL];
    double lr = stats[S_LR];
    if (adaptive) {
      if (kl > desired_kl * 2.0f) lr = fmax(double(lr_min), lr / 1.5);
      else if (kl > 0.0f && kl < desired_kl / 2.0f) lr = fmin(double(lr_max), lr * 1.5);
    }
    stats[S_LR] = float(lr);
    stats[S_PI] += macc[M_SURR];
    stats[S_VF] += macc[M_VF];
    stats[S_ENT] += ent;
    stats[S_KL] += kl;
    const int k = int(stats[S_NMB]);
    if (k < trace_n) {
      trace[k * TR_N + 0] = kl; trace[k * TR_N + 1] = float(lr);
      trace[k * TR_N + 2] = macc[M_SURR]; trace[k * TR_N + 3] = macc[M_VF];
    }
    stats[S_NMB] = float(k + 1);
    const float step = stats[S_STEP] + 1.0f;
    stats[S_STEP] = step;
    stats[S_SS] = float(lr / (1.0 - pow(b1, double(step))));
    stats[S_BC2] = float(sqrt(1.0 - pow(b2, double(step))));
  }
}

// the squared gradient norm over all parameters
__global__ void k_grad_sq(const float* __restrict__ g, int n, float* __restrict__ out) {
  float a = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a = fmaf(g[i], g[i], a);
  a = warp_sum(a);
  __shared__ float sa[32];
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) sa[w] = a;
  __syncthreads();
  if (threadIdx.x < 32) {
    a = threadIdx.x < (blockDim.x >> 5) ? sa[threadIdx.x] : 0.0f;
    a = warp_sum(a);
    if (threadIdx.x == 0) atomicAdd(out, a);
  }
}

// clip_grad_norm_ (one norm over all parameters) and torch.optim.Adam's step; the log-std projected into its bounds
__global__ void k_adam(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                       int n, const float* __restrict__ stats, const float* __restrict__ macc, float max_norm,
                       float omb1, float b2, float omb2, float eps, int ls_off, int A, float lo, float hi) {
  const float clip = fminf(max_norm / (sqrtf(macc[M_NORM]) + 1.0e-6f), 1.0f);
  const float ss = stats[S_SS], bc2 = stats[S_BC2];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float gi = g[i] * clip;
    const float mi = m[i] + omb1 * (gi - m[i]);    // (torch: exp_avg.lerp_(grad, 1 - beta1))
    const float vi = v[i] * b2 + omb2 * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float pi = p[i] - ss * (mi / (sqrtf(vi) / bc2 + eps));
    if (i >= ls_off && i < ls_off + A) pi = fminf(fmaxf(pi, lo), hi);
    p[i] = pi;
  }
}

__global__ void k_stats_norm(float* stats, const float* macc, float* trace, int trace_n) {
  stats[S_GNORM] = sqrtf(macc[M_NORM]);
  const int k = int(stats[S_NMB]) - 1;
  if (k >= 0 && k < trace_n) trace[k * TR_N + 4] = stats[S_GNORM];
}

// The policy's point clouds from compact poses (assembly-nist rl/obs.py PointTables.__call__): a block a row, a thread a
// point. Per task, n_part points on the part (its frame), n_fix on the mating geometry (world; a pick-up task's in its
// tray's frame), the fingers' n_half each; all expressed in the TCP frame and scaled. fix_off (dx, dy, dz, yaw: the
// perception's error on the fixture, turned about the points' centre) and tray ((x, y, yaw, base_z) poses) are optional.
struct PointsArgs {
  const float* part; const float* fix; const float* fix_c; const float* left; const float* right;
  const uint8_t* tray_frame;
  int n_part, n_fix, n_half;
  const long long* task; const float* tcp_p; const float* tcp_R; const float* part_p; const float* part_q;
  const float* finger; const float* fix_off; const float* tray;
  int rows;
  float scale;
  float* out;
};
__global__ void k_points(PointsArgs a) {
  __shared__ float Rt[9], Rp[9], tp[3], pp[3], fo[4], tr[4], fc[2], fin[2];
  __shared__ int tk, on;
  const int r = blockIdx.x;
  if (r >= a.rows) return;
  if (threadIdx.x == 0) {
    tk = int(a.task[r]);
    for (int i = 0; i < 9; ++i) Rt[i] = a.tcp_R[size_t(r) * 9 + i];
    for (int i = 0; i < 3; ++i) { tp[i] = a.tcp_p[size_t(r) * 3 + i]; pp[i] = a.part_p[size_t(r) * 3 + i]; }
    float q[4];
    for (int i = 0; i < 4; ++i) q[i] = a.part_q[size_t(r) * 4 + i];
    const float nq = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const float w = q[0] / nq, x = q[1] / nq, y = q[2] / nq, z = q[3] / nq;
    Rp[0] = 1 - 2 * (y * y + z * z); Rp[1] = 2 * (x * y - w * z); Rp[2] = 2 * (x * z + w * y);
    Rp[3] = 2 * (x * y + w * z); Rp[4] = 1 - 2 * (x * x + z * z); Rp[5] = 2 * (y * z - w * x);
    Rp[6] = 2 * (x * z - w * y); Rp[7] = 2 * (y * z + w * x); Rp[8] = 1 - 2 * (x * x + y * y);
    fin[0] = a.finger[size_t(r) * 2]; fin[1] = a.finger[size_t(r) * 2 + 1];
    on = a.tray && a.tray_frame && a.tray_frame[tk];
    for (int i = 0; i < 4; ++i) {
      fo[i] = a.fix_off ? a.fix_off[size_t(r) * 4 + i] : 0.0f;
      tr[i] = a.tray ? a.tray[size_t(r) * 4 + i] : 0.0f;
    }
    float cx = a.fix_c[tk * 3], cy = a.fix_c[tk * 3 + 1];
    if (on) {   // (the centre of the moved points: the moved centre)
      const float c = cosf(tr[2]), s = sinf(tr[2]);
      const float mx = tr[0] + c * cx - s * cy, my = tr[1] + s * cx + c * cy;
      cx = mx; cy = my;
    }
    fc[0] = cx; fc[1] = cy;
  }
  __syncthreads();
  const int n_pts = a.n_part + a.n_fix + 2 * a.n_half;
  for (int k = threadIdx.x; k < n_pts; k += blockDim.x) {
    float v[3];
    if (k < a.n_part) {
      const float* q = a.part + (size_t(tk) * a.n_part + k) * 3;
      float d[3];
      for (int i = 0; i < 3; ++i) d[i] = Rp[i * 3] * q[0] + Rp[i * 3 + 1] * q[1] + Rp[i * 3 + 2] * q[2] + pp[i] - tp[i];
      for (int i = 0; i < 3; ++i) v[i] = Rt[i] * d[0] + Rt[3 + i] * d[1] + Rt[6 + i] * d[2];
    } else if (k < a.n_part + a.n_fix) {
      const float* q = a.fix + (size_t(tk) * a.n_fix + (k - a.n_part)) * 3;
      float f0 = q[0], f1 = q[1], f2 = q[2];
      if (on) {
        const float c = cosf(tr[2]), s = sinf(tr[2]);
        const float x = tr[0] + c * f0 - s * f1, y = tr[1] + s * f0 + c * f1;
        f0 = x; f1 = y; f2 = f2 + tr[3];
      }
      if (a.fix_off) {
        const float c = cosf(fo[3]), s = sinf(fo[3]), dx = f0 - fc[0], dy = f1 - fc[1];
        f0 = fc[0] + c * dx - s * dy + fo[0];
        f1 = fc[1] + s * dx + c * dy + fo[1];
        f2 = f2 + fo[2];
      }
      const float d[3] = {f0 - tp[0], f1 - tp[1], f2 - tp[2]};
      for (int i = 0; i < 3; ++i) v[i] = Rt[i] * d[0] + Rt[3 + i] * d[1] + Rt[6 + i] * d[2];
    } else {
      const int j = k - a.n_part - a.n_fix;
      const bool lft = j < a.n_half;
      const float* q = (lft ? a.left : a.right) + size_t(lft ? j : j - a.n_half) * 3;
      v[0] = q[0]; v[1] = lft ? q[1] + fin[0] : q[1] - fin[1]; v[2] = q[2];
    }
    float* o = a.out + size_t(r) * (3 * n_pts) + 3 * k;
    o[0] = v[0] * a.scale; o[1] = v[1] * a.scale; o[2] = v[2] * a.scale;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// host side

size_t padded(size_t n) { return (n + PAD - 1) / PAD * PAD; }

// offsets (floats) of one network's tensors in the parameter arrays
struct Net {
  size_t e0w, e0b, e1w, e1b, inw, inb;
  size_t lnw[MAXB], lnb[MAXB], f1w[MAXB], f1b[MAXB], f2w[MAXB], f2b[MAXB];
  size_t lfw, lfb, hw, hb;
};

// the activations of both networks for up to `cap` rows (each layer's critic part sA floats after the actor's)
struct Ctx {
  int cap = 0;
  float* pts = nullptr;          // (cap, P): gathered point rows (update), or a copy of the caller's (value)
  float* H1 = nullptr;           // (cap, ENC0)
  float* CAT = nullptr;          // (cap, CATP): encoder output, normalized proprio, zero pad
  float* X[MAXB + 1] = {};       // (cap, HID): the residual stream
  float* LN[MAXB] = {};          // (cap, HID)
  float2* ST[MAXB + 1] = {};     // (cap): LayerNorm (mean, rstd); [NB]: the final LayerNorm's
  float* U[MAXB] = {};           // (cap, EXP): fc1's pre-activation
  float* S[MAXB] = {};           // (cap, EXP): silu(U)
  float* mu = nullptr;           // (cap, A)
  float* v = nullptr;            // (cap)
  // backward scratch (update)
  float* dX = nullptr;           // (cap, HID)
  float* dU = nullptr;           // (cap, EXP)
  float* dXl[MAXB + 1] = {};     // the residual stream's gradients per level (with lanes; else all dX)
  float* dUl[MAXB] = {};         // fc1's pre-activation gradients per block (with lanes; else all dU)
  float* dLN = nullptr;          // (cap, HID)
  float* dH2 = nullptr;          // (cap, ENC1)
  float* dH1 = nullptr;          // (cap, ENC0)
  float* dmu = nullptr;          // (cap, A)
  float* dv = nullptr;           // (cap)
};

struct PPO {
  // configuration
  int N, T, P, D, A, NB, EXP, ENC0, ENC1, CATP, epochs, minibatches, micro, tf32, gemm_api, adaptive, device, epi;
  float clip, gamma, lam, vf_coef, ent_coef, lr0, max_grad, desired_kl, lr_min, lr_max, ls_lo, ls_hi, norm_eps,
      norm_clip, b1, b2, adam_eps, ln_eps;
  double b1d = 0.9, b2d = 0.999;   // (Adam's betas as torch has them: Python floats)
  unsigned long long seed;
  // parameters
  Net net[2];
  size_t sP = 0, ls_off = 0, n_params = 0;
  float *p = nullptr, *g = nullptr, *m = nullptr, *v = nullptr, *macc = nullptr, *stats = nullptr;
  float *nmean = nullptr, *nvar = nullptr, *ncount = nullptr;
  double* nsums = nullptr;
  double* adv_acc = nullptr;
  float* adv_norm = nullptr;
  float* std_old = nullptr;
  float* trace = nullptr;
  unsigned* iter = nullptr;
  // rollout
  float *buf_pts, *buf_prop, *buf_act, *buf_mu, *buf_logp, *buf_val, *buf_rew, *buf_done, *buf_ret, *buf_adv;
  uint8_t* buf_valid;
  int* perm = nullptr;
  Ctx roll, upd;
  // cuBLASLt
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t ws_size = 32u << 20;
  float* scratch = nullptr;
  size_t scratch_n = 0;
  cudaStream_t cur = nullptr;
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    int candidates = 0, chosen = 0;
    float us_first = 0.0f, us_best = 0.0f;
    bool cached = false;
  };
  std::map<std::array<ll, 14>, LtPlan> plans;
  struct Tuned {
    cublasLtMatmulAlgo_t algo;
    int level, candidates, chosen;
    float us_first, us_best;
  };
  std::map<std::array<ll, 15>, Tuned> tuned;
  std::string tune_path;
  int n_cached = 0, n_tuned = 0;
  std::vector<void*> allocs;
  int sms = 1;
  // the CUTLASS path (epi): the fastest tile configuration per fused GEMM shape; the backward GEMMs' per-tile column
  // sums (2 networks x tiles x columns)
  std::map<std::array<ll, 16>, int> cut_cfg;
  // Concurrent lanes for the backward pass (streams = 3): lane 0 is the caller's stream with the input-gradient chain;
  // lanes 1 and 2 compute the actor's and the critic's weight gradients as soon as a level's gradient is ready, each
  // with its own cuBLASLt workspace (MMP_PPO's scheme)
  int streams = 3;
  cudaStream_t lane[3] = {};
  void* lane_ws[3] = {};
  cudaEvent_t ev_fork = nullptr, ev_join[3] = {};
  void* cur_ws = nullptr;
  void on_lane(int i, cudaStream_t st) {
    cur = i == 0 ? st : lane[i];
    cur_ws = i == 0 ? ws : lane_ws[i];
  }
  float* bpart = nullptr;
  ll bpart_stride = 0;

  template <class Tp = float>
  Tp* alloc(size_t n) {
    void* q = nullptr;
    if (cudaMalloc(&q, n * sizeof(Tp)) != cudaSuccess) return nullptr;
    cudaMemset(q, 0, n * sizeof(Tp));
    allocs.push_back(q);
    return static_cast<Tp*>(q);
  }

  ~PPO() {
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
    if (scratch) cudaFree(scratch);
  }

  // ------------------------------------------------------------------------------------------------- GEMMs
  void load_tune_cache() {
    const char* off = getenv("MMP_PPO_TUNE_CACHE");
    if (off && strcmp(off, "0") == 0) return;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;
    std::string name = prop.name;
    for (char& ch : name)
      if (!isalnum((unsigned char)ch)) ch = '_';
    const char* root = getenv("MMP_PPO_CACHE");
    const char* home = getenv("HOME");
    const std::string dir = root ? std::string(root) : std::string(home ? home : ".") + "/.cache/mmp_ppo";
    ::mkdir(dir.c_str(), 0755);
    tune_path = dir + "/cublaslt_simba_" + name + "_sm" + std::to_string(prop.major) + std::to_string(prop.minor) +
                "_v" + std::to_string(cublasLtGetVersion()) + ".txt";
    FILE* f = fopen(tune_path.c_str(), "r");
    if (!f) return;
    char line[1024], hex[2 * sizeof(cublasLtMatmulAlgo_t) + 8];
    while (fgets(line, sizeof(line), f)) {
      std::array<ll, 15> key;
      Tuned t = {};
      int used = 0, pos = 0, k = 0;
      bool ok = true;
      for (k = 0; k < 15 && ok; ++k) ok = sscanf(line + pos, "%lld %n", &key[k], &used) == 1, pos += used;
      if (!ok || sscanf(line + pos, "%d %d %d %f %f %n", &t.level, &t.candidates, &t.chosen, &t.us_first, &t.us_best,
                        &used) != 5)
        continue;
      pos += used;
      if (sscanf(line + pos, "%140s", hex) != 1 || strlen(hex) != 2 * sizeof(t.algo)) continue;
      unsigned char* bytes = reinterpret_cast<unsigned char*>(&t.algo);
      for (size_t i = 0; i < sizeof(t.algo) && ok; ++i) {
        unsigned vv = 0;
        ok = sscanf(hex + 2 * i, "%2x", &vv) == 1;
        bytes[i] = (unsigned char)vv;
      }
      auto it = tuned.find(key);
      if (ok && (it == tuned.end() || it->second.level <= t.level)) tuned[key] = t;
    }
    fclose(f);
  }

  void save_tuned(const std::array<ll, 15>& key, const Tuned& t) {
    tuned[key] = t;
    if (tune_path.empty()) return;
    FILE* f = fopen(tune_path.c_str(), "a");
    if (!f) return;
    std::string line;
    char num[64];
    for (ll x : key) { snprintf(num, sizeof(num), "%lld ", x); line += num; }
    snprintf(num, sizeof(num), "%d %d %d %.3f %.3f ", t.level, t.candidates, t.chosen, t.us_first, t.us_best);
    line += num;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&t.algo);
    for (size_t i = 0; i < sizeof(t.algo); ++i) { snprintf(num, sizeof(num), "%02x", bytes[i]); line += num; }
    line += "\n";
    fputs(line.c_str(), f);
    fclose(f);
  }

  bool ensure_scratch(size_t n) {
    if (n <= scratch_n) return true;
    if (scratch) { CK(cudaStreamSynchronize(cur)); cudaFree(scratch); scratch = nullptr; }
    CK(cudaMalloc(&scratch, n * sizeof(float)));
    scratch_n = n;
    return true;
  }

  // Every algorithm's configurations that cuBLASLt accepts for this plan (MMP_PPO's search, up to cap in all)
  void enumerate(const LtPlan& pl, cublasComputeType_t ct, std::vector<cublasLtMatmulAlgo_t>& out, size_t cap) {
    int ids[128];
    int nids = 0;
    if (cublasLtMatmulAlgoGetIds(lt, ct, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 128, ids, &nids) !=
        CUBLAS_STATUS_SUCCESS)
      return;
    for (int a = 0; a < nids && out.size() < cap; ++a) {
      cublasLtMatmulAlgo_t algo;
      if (cublasLtMatmulAlgoInit(lt, ct, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, ids[a], &algo) !=
          CUBLAS_STATUS_SUCCESS)
        continue;
      auto ids_of = [&](cublasLtMatmulAlgoCapAttributes_t attr) {
        size_t sz = 0;
        cublasLtMatmulAlgoCapGetAttribute(&algo, attr, nullptr, 0, &sz);
        std::vector<uint32_t> vv(sz / sizeof(uint32_t));
        if (!vv.empty()) cublasLtMatmulAlgoCapGetAttribute(&algo, attr, vv.data(), sz, &sz);
        if (vv.empty()) vv.push_back(0);
        return vv;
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
                      r.workspaceSize <= ws_size) {
                    out.push_back(c);
                    ++per_algo;
                  }
                }
              }
    next_algo:;
    }
  }

  // A column-major D(m, n) = op(A) op(B) + beta C (C = D's layout; batch of them at the given strides) through
  // cuBLASLt, one plan per shape, its algorithm timed (gemm_api >= 2) on a scratch output the first time the shape is
  // used outside a capture
  bool make_plan(LtPlan& pl, const std::array<ll, 14>& key, cublasOperation_t ta, cublasOperation_t tb, int mm, int nn,
                 int kk, const float* A, int lda, ll sA, const float* B, int ldb, ll sB, int ldd, ll sD, int batch,
                 float beta) {
    const cublasComputeType_t ct = tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    LT(cublasLtMatmulDescCreate(&pl.op, ct, CUDA_R_32F));
    LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    auto layout = [&](cublasLtMatrixLayout_t* l, int rows, int cols, int ld, ll stride) -> bool {
      LT(cublasLtMatrixLayoutCreate(l, CUDA_R_32F, rows, cols, ld));
      if (batch > 1) {
        const int32_t bc = batch;
        const int64_t st = stride;
        LT(cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
        LT(cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)));
      }
      return true;
    };
    if (!layout(&pl.a, ta == CUBLAS_OP_N ? mm : kk, ta == CUBLAS_OP_N ? kk : mm, lda, sA) ||
        !layout(&pl.b, tb == CUBLAS_OP_N ? kk : nn, tb == CUBLAS_OP_N ? nn : kk, ldb, sB) ||
        !layout(&pl.c, mm, nn, ldd, sD))
      return false;
    std::array<ll, 15> ck;
    ck[0] = tf32;
    for (int i = 0; i < 14; ++i) ck[i + 1] = key[i];
    if (gemm_api >= 2) {
      auto it = tuned.find(ck);
      cublasLtMatmulHeuristicResult_t r;
      if (it != tuned.end() && it->second.level >= gemm_api &&
          cublasLtMatmulAlgoCheck(lt, pl.op, pl.a, pl.b, pl.c, pl.c, &it->second.algo, &r) == CUBLAS_STATUS_SUCCESS &&
          r.workspaceSize <= ws_size) {
        const Tuned& t = it->second;
        pl.algo = t.algo; pl.candidates = t.candidates; pl.chosen = t.chosen;
        pl.us_first = t.us_first; pl.us_best = t.us_best; pl.cached = true;
        ++n_cached;
        return true;
      }
    }
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t wsz = ws_size;
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t res[32];
    int found = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 32, res, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
      fprintf(stderr, "MMP_PPO_SimBa: cuBLASLt has no algorithm for a %dx%dx%d GEMM (batch %d)\n", mm, nn, kk, batch);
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
    if (gemm_api >= 3) enumerate(pl, ct, cand, 400);
    pl.candidates = int(cand.size());
    // (timed into a scratch output: accumulating GEMMs must not add up the trial runs in the real one)
    const size_t need = size_t(ldd) * (nn - 1) + mm + size_t(sD) * (batch - 1);
    if (!ensure_scratch(need)) return false;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const float one = 1.0f;
    float best = 1e30f;
    for (size_t i = 0; i < cand.size(); ++i) {
      const int reps = gemm_api >= 3 ? 4 : 10;
      if (cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &beta, scratch, pl.c, scratch, pl.c, &cand[i], cur_ws, ws_size,
                         cur) != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        continue;
      }
      cudaEventRecord(e0, cur);
      for (int r = 0; r < reps; ++r)
        cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &beta, scratch, pl.c, scratch, pl.c, &cand[i], cur_ws, ws_size, cur);
      cudaEventRecord(e1, cur);
      if (cudaEventSynchronize(e1) != cudaSuccess) { cudaGetLastError(); continue; }
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      const float us = ms * 1000.0f / reps;
      if (i == 0) pl.us_first = us;
      if (us < best) { best = us; pl.algo = cand[i]; pl.chosen = int(i); }
    }
    pl.us_best = best;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (best < 1e29f) {
      ++n_tuned;
      save_tuned(ck, Tuned{pl.algo, gemm_api, pl.candidates, pl.chosen, pl.us_first, pl.us_best});
    }
    return true;
  }

  bool lt_gemm(cublasOperation_t ta, cublasOperation_t tb, int mm, int nn, int kk, const float* A, int lda, ll sA,
               const float* B, int ldb, ll sB, const float* C, float* D, int ldd, ll sD, int batch, float beta) {
    const std::array<ll, 14> key = {(ll)ta, (ll)tb, mm, nn, kk, lda, ldb, ldd, batch, sA, sB, sD, beta != 0.0f, 0};
    auto it = plans.find(key);
    if (it == plans.end()) {
      LtPlan pl;
      if (!make_plan(pl, key, ta, tb, mm, nn, kk, A, lda, sA, B, ldb, sB, ldd, sD, batch, beta)) return false;
      it = plans.emplace(key, pl).first;
    }
    const LtPlan& pl = it->second;
    const float one = 1.0f;
    LT(cublasLtMatmul(lt, pl.op, &one, A, pl.a, B, pl.b, &beta, C ? C : D, pl.c, D, pl.c, &pl.algo, cur_ws, ws_size, cur));
    return true;
  }

  // row-major Y(rows, out; ldy) = X(rows, in; ldx) W(out, in; ldw)^T [+ C (Y's layout)]
  bool fwd(const float* X, int ldx, ll sX, const float* W, int ldw, ll sW, float* Y, int ldy, ll sY, int rows, int in,
           int out, int batch, const float* C = nullptr) {
    return lt_gemm(CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, W, ldw, sW, X, ldx, sX, C, Y, ldy, sY, batch,
                   C ? 1.0f : 0.0f);
  }
  // row-major dX(rows, in; lddx) = dY(rows, out; lddy) W(out, in; ldw), `in` the first columns of W
  bool dgrad(const float* dY, int lddy, ll sdY, const float* W, int ldw, ll sW, float* dX, int lddx, ll sdX, int rows,
             int in, int out, int batch) {
    return lt_gemm(CUBLAS_OP_N, CUBLAS_OP_N, in, rows, out, W, ldw, sW, dY, lddy, sdY, nullptr, dX, lddx, sdX, batch,
                   0.0f);
  }
  // row-major dW(out, in; ldw) += dY(rows, out; lddy)^T X(rows, in; ldx)
  bool wgrad(const float* X, int ldx, ll sX, const float* dY, int lddy, ll sdY, float* dW, int ldw, ll sW, int rows,
             int in, int out, int batch) {
    return lt_gemm(CUBLAS_OP_N, CUBLAS_OP_T, in, out, rows, X, ldx, sX, dY, lddy, sdY, nullptr, dW, ldw, sW, batch,
                   1.0f);
  }

#ifdef MMP_PPO_CUTLASS
  // a fused GEMM, its tile configuration timed on these buffers the first time its shape is used (outside a capture)
  bool cut_gemm(int kind, const mmps::Problem& q, cudaStream_t st, int* config = nullptr) {
    const std::array<ll, 16> key = {kind, q.M, q.N, q.K, q.batch, q.lda, q.sA, q.ldb, q.sB, q.ldc, q.sC, q.ldd, q.sD,
                                    q.ldt, (ll)(uintptr_t(q.A) % 256), (ll)(uintptr_t(q.D) % 256)};
    auto it = cut_cfg.find(key);
    if (it == cut_cfg.end()) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(st, &cs));
      int best = -1;
      float best_ms = 1e30f;
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      for (int c = 0; c < mmps::kConfigs; ++c) {
        if (mmps::run(kind, c, q, st) != cudaSuccess) { cudaGetLastError(); continue; }
        if (cs != cudaStreamCaptureStatusNone) { best = c; break; }
        cudaEventRecord(e0, st);
        for (int r = 0; r < 5; ++r) mmps::run(kind, c, q, st);
        cudaEventRecord(e1, st);
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best_ms) { best_ms = ms; best = c; }
      }
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      if (best < 0) {
        fprintf(stderr, "MMP_PPO_SimBa: no CUTLASS configuration runs a %dx%dx%d GEMM (batch %d, kind %d)\n", q.M, q.N,
                q.K, q.batch, kind);
        return false;
      }
      it = cut_cfg.emplace(key, best).first;
    }
    if (config) *config = it->second;
    const cudaError_t e = mmps::run(kind, it->second, q, st);
    if (e != cudaSuccess) {
      fprintf(stderr, "MMP_PPO_SimBa: CUTLASS GEMM failed: %s\n", cudaGetErrorString(e));
      return false;
    }
    return true;
  }

  // a backward GEMM with elu'/silu' fused (D = (A B) f'(T), rows x n), its per-tile column sums reduced into gb (both
  // networks, the critic's sP on)
  bool cut_bwd(int kind, int rows, int n, int k, const float* A_, int lda, ll sA, const float* B_, int ldb, float* D_,
               int ldd, ll sD, const float* T_, int ldt, ll sT, float* gb, cudaStream_t st) {
    mmps::Problem q;
    q.M = rows; q.N = n; q.K = k; q.batch = 2;
    q.A = A_; q.lda = lda; q.sA = sA;
    q.B = B_; q.ldb = ldb; q.sB = (ll)sP;
    q.D = D_; q.ldd = ldd; q.sD = sD;
    q.T = const_cast<float*>(T_); q.ldt = ldt; q.sT = sT;
    q.V = bpart; q.ldr = n; q.sV = bpart_stride;
    int cfg = 0;
    if (!cut_gemm(kind, q, st, &cfg)) return false;
    const int tiles = (rows + mmps::tile_m(cfg) - 1) / mmps::tile_m(cfg);
    dim3 grid((tiles + PART_TILES - 1) / PART_TILES, 2, (n + 127) / 128);
    k_bias_partials<<<grid, 128, 0, st>>>(bpart, bpart_stride, tiles, n, gb, (ll)sP);
    return true;
  }
#endif

  // ------------------------------------------------------------------------------------------------- setup
  void layout_net(Net& n, int nout, size_t& off) {
    auto take = [&](size_t count) { size_t o = off; off += padded(count); return o; };
    n.e0w = take(size_t(ENC0) * P); n.e0b = take(ENC0);
    n.e1w = take(size_t(ENC1) * ENC0); n.e1b = take(ENC1);
    n.inw = take(size_t(HID) * CATP); n.inb = take(HID);
    for (int k = 0; k < NB; ++k) {
      n.lnw[k] = take(HID); n.lnb[k] = take(HID);
      n.f1w[k] = take(size_t(EXP) * HID); n.f1b[k] = take(EXP);
      n.f2w[k] = take(size_t(HID) * EXP); n.f2b[k] = take(HID);
    }
    n.lfw = take(HID); n.lfb = take(HID);
    n.hw = take(size_t(nout) * HID); n.hb = take(nout);
  }

  bool make_ctx(Ctx& c, int cap, bool train) {
    c.cap = cap;
    const size_t R = cap;
    c.pts = alloc(R * P);
    c.H1 = alloc(2 * R * ENC0);
    c.CAT = alloc(2 * R * CATP);
    for (int k = 0; k <= NB; ++k) { c.X[k] = alloc(2 * R * HID); c.ST[k] = alloc<float2>(2 * R); }
    for (int k = 0; k < NB; ++k) { c.LN[k] = alloc(2 * R * HID); c.U[k] = alloc(2 * R * EXP); c.S[k] = alloc(2 * R * EXP); }
    c.mu = alloc(R * A); c.v = alloc(R);
    if (train) {
      c.dX = alloc(2 * R * HID); c.dU = alloc(2 * R * EXP); c.dLN = alloc(2 * R * HID);
      c.dH2 = alloc(2 * R * ENC1); c.dH1 = alloc(2 * R * ENC0);
      c.dmu = alloc(R * A); c.dv = alloc(R);
      // (with lanes the weight gradients read a level's gradient while the next level's is computed: a buffer each)
      for (int k = 0; k <= NB; ++k) c.dXl[k] = streams > 1 && k < NB ? alloc(2 * R * HID) : c.dX;
      for (int k = 0; k < NB; ++k) c.dUl[k] = streams > 1 && k > 0 ? alloc(2 * R * EXP) : c.dU;
    }
    for (void* q : allocs)
      if (!q) { fprintf(stderr, "MMP_PPO_SimBa: out of device memory\n"); return false; }
    return true;
  }

  bool init(const int* ints, const double* floats) {
    int q = 0;
    N = ints[q++]; T = ints[q++]; P = ints[q++]; D = ints[q++]; A = ints[q++]; NB = ints[q++];
    const int hid = ints[q++];
    EXP = ints[q++]; ENC0 = ints[q++]; ENC1 = ints[q++];
    epochs = ints[q++]; minibatches = ints[q++]; micro = ints[q++]; tf32 = ints[q++]; gemm_api = ints[q++];
    adaptive = ints[q++]; device = ints[q++]; epi = ints[q++]; streams = ints[q++] > 1 ? 3 : 1;
    int f = 0;
    clip = floats[f++]; gamma = floats[f++]; lam = floats[f++]; vf_coef = floats[f++]; ent_coef = floats[f++];
    lr0 = floats[f++]; max_grad = floats[f++]; desired_kl = floats[f++]; lr_min = floats[f++]; lr_max = floats[f++];
    ls_lo = floats[f++]; ls_hi = floats[f++]; norm_eps = floats[f++]; norm_clip = floats[f++]; b1 = floats[f++];
    b2 = floats[f++]; adam_eps = floats[f++]; ln_eps = floats[f++];
    b1d = floats[f - 4]; b2d = floats[f - 3];
    if (hid != HID) { fprintf(stderr, "MMP_PPO_SimBa: built for a width of %d (got %d)\n", HID, hid); return false; }
    if (A < 1 || A > MAXA) { fprintf(stderr, "MMP_PPO_SimBa: 1 to %d actions (got %d)\n", MAXA, A); return false; }
    if (NB < 1 || NB > MAXB) { fprintf(stderr, "MMP_PPO_SimBa: 1 to %d blocks (got %d)\n", MAXB, NB); return false; }
    if (P % 4 || ENC0 % 4 || ENC1 % 4 || EXP % 4) {
      fprintf(stderr, "MMP_PPO_SimBa: the point, encoder and expansion widths must be multiples of 4\n");
      return false;
    }
    CK(cudaSetDevice(device));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CATP = (ENC1 + D + 3) / 4 * 4;
    size_t off = 0;
    layout_net(net[0], A, off);
    sP = off;
    layout_net(net[1], 1, off);
    ls_off = off; off += padded(A);
    n_params = off;
    // every critic tensor sits sP after the actor's (the heads too: they are last)
    p = alloc(n_params); m = alloc(n_params); v = alloc(n_params);
    g = alloc(n_params + M_N);
    macc = g + n_params;
    stats = alloc(S_N);
    nmean = alloc(D); nvar = alloc(D); ncount = alloc(1);
    nsums = alloc<double>(2 * D + 1);
    adv_acc = alloc<double>(2);
    adv_norm = alloc(2);
    std_old = alloc(A);
    trace = alloc(size_t(epochs) * minibatches * TR_N);
    iter = alloc<unsigned>(1);
    float st[S_N] = {};
    st[S_LR] = lr0;
    CK(cudaMemcpy(stats, st, sizeof(st), cudaMemcpyHostToDevice));
    std::vector<float> ones(D, 1.0f);
    CK(cudaMemcpy(nvar, ones.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    const float c0 = 1e-4f;
    CK(cudaMemcpy(ncount, &c0, sizeof(float), cudaMemcpyHostToDevice));
    const size_t TN = size_t(T) * N;
    buf_pts = alloc(TN * P); buf_prop = alloc(TN * D); buf_act = alloc(TN * A); buf_mu = alloc(TN * A);
    buf_logp = alloc(TN); buf_val = alloc(TN); buf_rew = alloc(TN); buf_done = alloc(TN); buf_ret = alloc(TN);
    buf_adv = alloc(TN); buf_valid = alloc<uint8_t>(TN);
    perm = alloc<int>(TN);
    for (void* a : allocs)
      if (!a) { fprintf(stderr, "MMP_PPO_SimBa: out of device memory\n"); return false; }
    if (streams > 1) {
      for (int i = 1; i < 3; ++i) {
        CK(cudaStreamCreateWithFlags(&lane[i], cudaStreamNonBlocking));
        CK(cudaMalloc(&lane_ws[i], ws_size)); allocs.push_back(lane_ws[i]);
      }
      CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
      for (int i = 0; i < 3; ++i) CK(cudaEventCreateWithFlags(&ev_join[i], cudaEventDisableTiming));
    }
    if (!make_ctx(roll, N, false)) return false;
    const int mb = int(TN / minibatches);
    if (!make_ctx(upd, std::min(mb, micro > 0 ? micro : mb), true)) return false;
    CK(cudaMalloc(&ws, ws_size)); allocs.push_back(ws);
    cur_ws = ws;
    LT(cublasLtCreate(&lt));
    load_tune_cache();
#ifndef MMP_PPO_CUTLASS
    epi = 0;
#endif
    if (epi && !tf32) epi = 0;   // (the fused GEMMs are TF32)
    if (epi) {
      bpart_stride = (ll)(upd.cap / 64 + 1) * std::max(EXP, std::max(ENC0, ENC1));
      bpart = alloc(2 * size_t(bpart_stride));
      if (!bpart) { fprintf(stderr, "MMP_PPO_SimBa: out of device memory\n"); return false; }
    }
    return true;
  }

  // ------------------------------------------------------------------------------------------------- passes
  // both networks (net0 = 0, nets = 2) or the critic (net0 = 1, nets = 1) on c's first `rows` rows of points pts (row
  // stride ldp; the normalized proprio is already in c.CAT's columns [ENC1, ENC1 + D))
  bool forward(Ctx& c, const float* pts, int ldp, int rows, int net0, int nets, cudaStream_t st) {
    on_lane(0, st);
    const ll R = c.cap;
    const Net& n = net[net0];
    const int k0 = net0;   // (the critic's activations are at the second half of each buffer)
    float* H1 = c.H1 + k0 * R * ENC0;
    float* CAT = c.CAT + k0 * R * CATP;
    const int blocks = 2 * sms;
    if (epi) {
#ifdef MMP_PPO_CUTLASS
      mmps::Problem q;
      q.M = rows; q.N = ENC0; q.K = P; q.batch = nets;
      q.A = pts; q.lda = ldp; q.sA = 0;
      q.B = p + n.e0w; q.ldb = P; q.sB = (ll)sP;
      q.C = p + n.e0b; q.ldc = 0; q.sC = (ll)sP;
      q.D = H1; q.ldd = ENC0; q.sD = R * ENC0;
      if (!cut_gemm(mmps::kFwdElu, q, st)) return false;
      q.N = ENC1; q.K = ENC0;
      q.A = H1; q.lda = ENC0; q.sA = R * ENC0;
      q.B = p + n.e1w; q.ldb = ENC0;
      q.C = p + n.e1b;
      q.D = CAT; q.ldd = CATP; q.sD = R * CATP;
      if (!cut_gemm(mmps::kFwdElu, q, st)) return false;
#endif
    } else {
      if (!fwd(pts, ldp, 0, p + n.e0w, P, sP, H1, ENC0, R * ENC0, rows, P, ENC0, nets)) return false;
      k_bias_elu<<<dim3(blocks, nets), 256, 0, st>>>(H1, ENC0, R * ENC0, p + n.e0b, sP, rows, ENC0);
      if (!fwd(H1, ENC0, R * ENC0, p + n.e1w, ENC0, sP, CAT, CATP, R * CATP, rows, ENC0, ENC1, nets)) return false;
      k_bias_elu<<<dim3(blocks, nets), 256, 0, st>>>(CAT, CATP, R * CATP, p + n.e1b, sP, rows, ENC1);
    }
    float* X0 = c.X[0] + k0 * R * HID;
    if (!fwd(CAT, CATP, R * CATP, p + n.inw, CATP, sP, X0, HID, R * HID, rows, CATP, HID, nets)) return false;
    for (int k = 0; k < NB; ++k) {
      float* Xk = c.X[k] + k0 * R * HID;
      float* LNk = c.LN[k] + k0 * R * HID;
      float* Uk = c.U[k] + k0 * R * EXP;
      float* Sk = c.S[k] + k0 * R * EXP;
      const float* bias = k == 0 ? p + n.inb : p + n.f2b[k - 1];
      k_ln_fwd<<<dim3(blocks, nets), 256, 0, st>>>(Xk, R * HID, bias, p + n.lnw[k], p + n.lnb[k], sP, LNk, R * HID,
                                                  c.ST[k] + k0 * R, R, rows, ln_eps);
      if (epi) {
#ifdef MMP_PPO_CUTLASS
        mmps::Problem q;
        q.M = rows; q.N = EXP; q.K = HID; q.batch = nets;
        q.A = LNk; q.lda = HID; q.sA = R * HID;
        q.B = p + n.f1w[k]; q.ldb = HID; q.sB = (ll)sP;
        q.C = p + n.f1b[k]; q.sC = (ll)sP;
        q.D = Sk; q.ldd = EXP; q.sD = R * EXP;
        q.T = Uk; q.ldt = EXP; q.sT = R * EXP;
        if (!cut_gemm(mmps::kFwdSilu, q, st)) return false;
#endif
      } else {
        if (!fwd(LNk, HID, R * HID, p + n.f1w[k], HID, sP, Uk, EXP, R * EXP, rows, HID, EXP, nets)) return false;
        k_bias_silu<<<dim3(blocks * 2, nets), 256, 0, st>>>(Uk, Sk, R * EXP, p + n.f1b[k], sP, rows, EXP);
      }
      if (!fwd(Sk, EXP, R * EXP, p + n.f2w[k], EXP, sP, c.X[k + 1] + k0 * R * HID, HID, R * HID, rows, EXP, HID, nets,
               Xk))
        return false;
    }
    HeadArgs h = {};
    h.X = c.X[NB] + k0 * R * HID; h.sX = R * HID;
    h.bias = p + net[0].f2b[NB - 1]; h.sP = sP;
    h.gamma = p + net[0].lfw; h.beta = p + net[0].lfb;
    h.W[0] = p + net[0].hw; h.W[1] = p + net[1].hw; h.b[0] = p + net[0].hb; h.b[1] = p + net[1].hb;
    h.out[0] = c.mu; h.out[1] = c.v;
    h.st = c.ST[NB] + k0 * R; h.sS = R;
    h.rows = rows; h.A = A; h.net0 = net0; h.eps = ln_eps;
    k_head_fwd<<<dim3(blocks, nets), 256, 0, st>>>(h);
    return true;
  }

  // both networks' parameter gradients (added to g) from c.dmu and c.dv, after forward(c, ...) on these rows
  bool backward(Ctx& c, const float* pts, int ldp, int rows, cudaStream_t st) {
    on_lane(0, st);
    const ll R = c.cap;
    const int blocks = 2 * sms;
    const bool lanes = streams > 1;
    // a level's gradient is ready on the caller's stream: the lanes may start on it
    auto fork = [&]() -> bool {
      if (!lanes) return true;
      CK(cudaEventRecord(ev_fork, st));
      for (int i = 1; i < 3; ++i) CK(cudaStreamWaitEvent(lane[i], ev_fork, 0));
      return true;
    };
    // both networks' weight gradients dW += dY^T X (the actor's on lane 1, the critic's on lane 2; one GEMM a network:
    // cuBLASLt splits their long reduction over the rows only for single GEMMs)
    auto wg2 = [&](const float* X, int ldx, ll sX, const float* dY, int lddy, ll sdY, size_t woff, int ldw, int in,
                   int out) -> bool {
      for (int w = 0; w < 2; ++w) {
        if (lanes) on_lane(1 + w, st);
        const bool ok = wgrad(X + w * sX, ldx, 0, dY + w * sdY, lddy, 0, g + woff + w * sP, ldw, 0, rows, in, out, 1);
        if (lanes) on_lane(0, st);
        if (!ok) return false;
      }
      return true;
    };
    HeadBwdArgs h = {};
    h.X = c.X[NB]; h.sX = R * HID;
    h.gamma = p + net[0].lfw; h.beta = p + net[0].lfb; h.sP = sP;
    h.W[0] = p + net[0].hw; h.W[1] = p + net[1].hw;
    h.dout[0] = c.dmu; h.dout[1] = c.dv;
    h.st = c.ST[NB]; h.sS = R;
    h.dX = c.dXl[NB]; h.sdX = R * HID;
    h.gW[0] = g + net[0].hw; h.gW[1] = g + net[1].hw; h.gb[0] = g + net[0].hb; h.gb[1] = g + net[1].hb;
    h.g_gamma = g + net[0].lfw; h.g_beta = g + net[0].lfb; h.g_bias = g + net[0].f2b[NB - 1];
    h.rows = rows; h.A = A;
    k_head_bwd<<<dim3(blocks, 2), 256, 0, st>>>(h);
    const Net& n = net[0];
    for (int k = NB - 1; k >= 0; --k) {
      float* dXo = c.dXl[k + 1];   // the gradient of the block's output
      float* dU = c.dUl[k];
      if (!fork() || !wg2(c.S[k], EXP, R * EXP, dXo, HID, R * HID, n.f2w[k], EXP, EXP, HID)) return false;
      if (epi) {
#ifdef MMP_PPO_CUTLASS
        if (!cut_bwd(mmps::kBwdSilu, rows, EXP, HID, dXo, HID, R * HID, p + n.f2w[k], EXP, dU, EXP, R * EXP, c.U[k], EXP,
                     R * EXP, g + n.f1b[k], st))
          return false;
#endif
      } else {
        if (!dgrad(dXo, HID, R * HID, p + n.f2w[k], EXP, sP, dU, EXP, R * EXP, rows, EXP, HID, 2)) return false;
        k_silu_bwd<<<dim3((rows + BWD_ROWS - 1) / BWD_ROWS, (EXP + 255) / 256, 2), 256, 0, st>>>(
            dU, c.U[k], R * EXP, g + n.f1b[k], sP, rows, EXP);
      }
      if (!fork() || !wg2(c.LN[k], HID, R * HID, dU, EXP, R * EXP, n.f1w[k], HID, HID, EXP)) return false;
      if (!dgrad(dU, EXP, R * EXP, p + n.f1w[k], HID, sP, c.dLN, HID, R * HID, rows, HID, EXP, 2)) return false;
      k_ln_bwd<<<dim3(blocks, 2), 256, 0, st>>>(c.dLN, R * HID, c.X[k], R * HID, c.ST[k], R, p + n.lnw[k], sP, dXo,
                                               c.dXl[k], R * HID, g + n.lnw[k], g + n.lnb[k],
                                               k == 0 ? g + n.inb : g + n.f2b[k - 1], rows);
    }
    float* dX0 = c.dXl[0];
    if (!fork() || !wg2(c.CAT, CATP, R * CATP, dX0, HID, R * HID, n.inw, CATP, CATP, HID)) return false;
    if (epi) {
#ifdef MMP_PPO_CUTLASS
      if (!cut_bwd(mmps::kBwdElu, rows, ENC1, HID, dX0, HID, R * HID, p + n.inw, CATP, c.dH2, ENC1, R * ENC1, c.CAT,
                   CATP, R * CATP, g + n.e1b, st))
        return false;
#endif
    } else {
      if (!dgrad(dX0, HID, R * HID, p + n.inw, CATP, sP, c.dH2, ENC1, R * ENC1, rows, ENC1, HID, 2)) return false;
      k_elu_bwd<<<dim3((rows + BWD_ROWS - 1) / BWD_ROWS, (ENC1 + 127) / 128, 2), 128, 0, st>>>(
          c.dH2, R * ENC1, c.CAT, CATP, R * CATP, g + n.e1b, sP, rows, ENC1);
    }
    if (!fork() || !wg2(c.H1, ENC0, R * ENC0, c.dH2, ENC1, R * ENC1, n.e1w, ENC0, ENC0, ENC1)) return false;
    if (epi) {
#ifdef MMP_PPO_CUTLASS
      if (!cut_bwd(mmps::kBwdElu, rows, ENC0, ENC1, c.dH2, ENC1, R * ENC1, p + n.e1w, ENC0, c.dH1, ENC0, R * ENC0, c.H1,
                   ENC0, R * ENC0, g + n.e0b, st))
        return false;
#endif
    } else {
      if (!dgrad(c.dH2, ENC1, R * ENC1, p + n.e1w, ENC0, sP, c.dH1, ENC0, R * ENC0, rows, ENC0, ENC1, 2)) return false;
      k_elu_bwd<<<dim3((rows + BWD_ROWS - 1) / BWD_ROWS, (ENC0 + 255) / 256, 2), 256, 0, st>>>(
          c.dH1, R * ENC0, c.H1, ENC0, R * ENC0, g + n.e0b, sP, rows, ENC0);
    }
    if (!fork() || !wg2(pts, ldp, 0, c.dH1, ENC0, R * ENC0, n.e0w, P, P, ENC0)) return false;
    if (lanes) {
      for (int i = 1; i < 3; ++i) {
        CK(cudaEventRecord(ev_join[i], lane[i]));
        CK(cudaStreamWaitEvent(st, ev_join[i], 0));
      }
    }
    return true;
  }

  void prop_into(Ctx& c, const float* prop, const int* idx, int rows, int nets, int net0, cudaStream_t st) {
    const ll R = c.cap;
    k_prop<<<std::min(4 * sms, (rows * D + 255) / 256), 256, 0, st>>>(prop, idx, rows, D, nmean, nvar, norm_eps,
                                                                       norm_clip, c.CAT + net0 * R * CATP, CATP,
                                                                       R * CATP, ENC1, nets);
  }

  // ------------------------------------------------------------------------------------------------- API
  bool norm_update(const float* prop, const uint8_t* mask, int rows, cudaStream_t st) {
    CK(cudaMemsetAsync(nsums, 0, (2 * D + 1) * sizeof(double), st));
    k_norm_sums<<<(rows + NS_ROWS - 1) / NS_ROWS, 160, 0, st>>>(prop, mask, rows, D, nsums);
    k_norm_finish<<<1, 256, 0, st>>>(nsums, D, nmean, nvar, ncount);
    return true;
  }

  // the policy at rollout step t on the N rows of pts and prop: actions into act_out, and the rollout's row t
  bool act(int t, const float* pts, const float* prop, float* act_out, cudaStream_t st) {
    if (t < 0 || t >= T) return false;
    const size_t off = size_t(t) * N;
    CK(cudaMemcpyAsync(buf_pts + off * P, pts, size_t(N) * P * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_prop + off * D, prop, size_t(N) * D * sizeof(float), cudaMemcpyDeviceToDevice, st));
    prop_into(roll, prop, nullptr, N, 2, 0, st);
    if (!forward(roll, pts, P, N, 0, 2, st)) return false;
    k_act<<<(N + 127) / 128, 128, 0, st>>>(roll.mu, roll.v, p + ls_off, ls_lo, ls_hi, N, A, t, seed, iter, act_out,
                                          buf_act, buf_mu, buf_logp, buf_val);
    return true;
  }

  // the critic's values of `rows` rows (any number up to N), into out
  bool value(const float* pts, const float* prop, int rows, float* out, cudaStream_t st) {
    if (rows <= 0) return true;
    if (rows > N) { fprintf(stderr, "MMP_PPO_SimBa: value() of %d rows (at most %d)\n", rows, N); return false; }
    // (the GEMMs run on a row count rounded up to a power of 2 (at least 256), so that few shapes get plans and tuning;
    // the extra rows are whatever the buffers hold)
    int padr = 256;
    while (padr < rows) padr *= 2;
    padr = std::min(N, padr);
    CK(cudaMemcpyAsync(roll.pts, pts, size_t(rows) * P * sizeof(float), cudaMemcpyDeviceToDevice, st));
    prop_into(roll, prop, nullptr, rows, 1, 1, st);
    if (!forward(roll, roll.pts, P, padr, 1, 1, st)) return false;
    CK(cudaMemcpyAsync(out, roll.v, size_t(rows) * sizeof(float), cudaMemcpyDeviceToDevice, st));
    return true;
  }

  // after env step t: rewards (with time-out bootstraps and penalties), done (done | ~valid) and valid flags (N each,
  // float, float and uint8 device arrays)
  bool store(int t, const float* rew, const float* done, const uint8_t* valid, cudaStream_t st) {
    const size_t off = size_t(t) * N;
    CK(cudaMemcpyAsync(buf_rew + off, rew, N * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_done + off, done, N * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_valid + off, valid, N, cudaMemcpyDeviceToDevice, st));
    return true;
  }

  bool returns(const float* last_v, cudaStream_t st) {
    CK(cudaMemsetAsync(adv_acc, 0, 2 * sizeof(double), st));
    k_gae<<<(N + 255) / 256, 256, 0, st>>>(buf_rew, buf_done, buf_valid, buf_val, last_v, T, N, gamma, lam, buf_ret,
                                          buf_adv, adv_acc);
    return true;
  }

  // (replays) the normalization sums of advantages written into the rollout's buffer (with its valid flags)
  bool adv_stats(cudaStream_t st) {
    CK(cudaMemsetAsync(adv_acc, 0, 2 * sizeof(double), st));
    k_adv_sums<<<4 * sms, 256, 0, st>>>(buf_adv, buf_valid, (ll)T * N, adv_acc);
    return true;
  }

  // the loss and its gradients for rows idx (into c), scaled 1 / mb
  bool chunk(Ctx& c, const int* idx_dev, int rows, int mb, cudaStream_t st) {
    k_gather_rows<<<std::min(8 * sms, (rows * (P / 4) + 255) / 256), 256, 0, st>>>(buf_pts, idx_dev, rows, P / 4, c.pts);
    prop_into(c, buf_prop, idx_dev, rows, 2, 0, st);
    if (!forward(c, c.pts, P, rows, 0, 2, st)) return false;
    LossArgs la = {};
    la.mu = c.mu; la.v = c.v; la.idx = idx_dev;
    la.buf_act = buf_act; la.buf_mu = buf_mu; la.buf_logp = buf_logp; la.buf_val = buf_val; la.buf_ret = buf_ret;
    la.buf_adv = buf_adv; la.adv_norm = adv_norm; la.log_std = p + ls_off; la.std_old = std_old;
    la.lo = ls_lo; la.hi = ls_hi; la.clip = clip; la.vf_coef = vf_coef; la.inv_mb = 1.0f / float(mb);
    la.rows = rows; la.A = A; la.dmu = c.dmu; la.dv = c.dv; la.macc = macc;
    k_loss<<<(rows + LOSS_ROWS - 1) / LOSS_ROWS, LOSS_ROWS, 0, st>>>(la);
    return backward(c, c.pts, P, rows, st);
  }

  // one minibatch: gradients over its rows (in chunks), then the learning rate, the clip and Adam
  bool minibatch(const int* rows_idx, int mb, cudaStream_t st) {
    CK(cudaMemsetAsync(g, 0, (n_params + M_N) * sizeof(float), st));
    for (int c0 = 0; c0 < mb; c0 += upd.cap) {
      const int rows = std::min(upd.cap, mb - c0);
      if (!chunk(upd, rows_idx + c0, rows, mb, st)) return false;
    }
    k_lr<<<1, 32, 0, st>>>(stats, macc, p + ls_off, g + ls_off, A, ls_lo, ls_hi, ent_coef, desired_kl, lr_min, lr_max,
                          adaptive, b1d, b2d, trace, epochs * minibatches);
    k_grad_sq<<<4 * sms, 256, 0, st>>>(g, int(n_params), macc + M_NORM);
    k_stats_norm<<<1, 1, 0, st>>>(stats, macc, trace, epochs * minibatches);
    k_adam<<<4 * sms, 256, 0, st>>>(p, g, m, v, int(n_params), stats, macc, max_grad, float(1.0 - b1d), b2,
                                    float(1.0 - b2d), adam_eps, int(ls_off), A, ls_lo, ls_hi);
    return true;
  }

  // the update on the rollout: B valid rows (keep: their indices, or null when all T*N are), perms (epochs x B, or
  // null: keyed permutations of the seed and the update's count)
  int n_updates = 0;
  bool update(int B, const int* keep, const int* perms, cudaStream_t st) {
    on_lane(0, st);
    if (B < minibatches || B > T * N) return false;
    const int mb = B / minibatches;
    k_begin_update<<<1, 32, 0, st>>>(p + ls_off, ls_lo, ls_hi, A, std_old, adv_acc, B, adv_norm, stats);
    int bits = 1;
    while ((1ll << bits) < B) ++bits;
    for (int e = 0; e < epochs; ++e) {
      const int* pe = perms ? perms + size_t(e) * B : perm;
      if (!perms) {
        const uint32_t key = hash32(uint32_t(seed) * 0x9e3779b1u ^ hash32(uint32_t(n_updates) * 0x85ebca6bu + e));
        k_perm<<<(B + 255) / 256, 256, 0, st>>>(perm, uint32_t(B), (bits + 1) / 2, key);
      }
      for (int k = 0; k < minibatches; ++k) {
        // (the minibatch's rollout rows)
        int* mbidx = rows_buffer(mb);
        if (!mbidx) return false;
        k_mb_index<<<(mb + 255) / 256, 256, 0, st>>>(pe, keep, k * mb, mb, mbidx);
        if (!minibatch(mbidx, mb, st)) return false;
      }
    }
    ++n_updates;
    return true;
  }
  int* mb_rows = nullptr;
  int mb_rows_n = 0;
  int* rows_buffer(int n) {
    if (n > mb_rows_n) {
      mb_rows = alloc<int>(n);
      mb_rows_n = mb_rows ? n : 0;
    }
    return mb_rows;
  }

  // (verification) the loss and gradients of one batch given directly: rows of pts, prop, act, mu_old, logp_old,
  // val, ret and adv (already normalized), with std_old; g holds the gradients, macc the sums, c.mu / c.v the outputs
  bool loss_grad(int rows, const float* pts, const float* prop, const float* act_, const float* mu_, const float* logp_,
                 const float* val_, const float* ret_, const float* adv_, cudaStream_t st) {
    on_lane(0, st);
    if (rows > upd.cap || rows > T * N) return false;
    const size_t n = rows;
    CK(cudaMemcpyAsync(buf_pts, pts, n * P * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_prop, prop, n * D * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_act, act_, n * A * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_mu, mu_, n * A * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_logp, logp_, n * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_val, val_, n * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_ret, ret_, n * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(buf_adv, adv_, n * 4, cudaMemcpyDeviceToDevice, st));
    const float an[2] = {0.0f, 1.0f - 1.0e-8f};   // (adv given normalized: (a - 0) / (1 - 1e-8 + 1e-8))
    CK(cudaMemcpyAsync(adv_norm, an, sizeof(an), cudaMemcpyHostToDevice, st));
    std::vector<int> id(rows);
    for (int i = 0; i < rows; ++i) id[i] = i;
    int* idx = rows_buffer(rows);
    CK(cudaMemcpyAsync(idx, id.data(), n * 4, cudaMemcpyHostToDevice, st));
    k_begin_update<<<1, 32, 0, st>>>(p + ls_off, ls_lo, ls_hi, A, std_old, adv_acc, 2, scratch_dummy(), stats);
    CK(cudaMemsetAsync(g, 0, (n_params + M_N) * sizeof(float), st));
    if (!chunk(upd, idx, rows, rows, st)) return false;
    k_lr<<<1, 32, 0, st>>>(stats, macc, p + ls_off, g + ls_off, A, ls_lo, ls_hi, ent_coef, desired_kl, lr_min, lr_max,
                          0, b1d, b2d, trace, 0);
    CK(cudaStreamSynchronize(st));
    return true;
  }
  float* dummy = nullptr;
  float* scratch_dummy() {
    if (!dummy) dummy = alloc(2);
    return dummy;
  }
};

}  // namespace

extern "C" {

// ints: N, T, P (3 n_pts), D (proprio), A, blocks, hidden (256), expansion, enc0, enc1, epochs, minibatches,
//       micro_batch (rows per chunk; 0: the minibatch), tf32, gemm_api (1 cuBLASLt heuristic, 2 autotuned among the
//       heuristic's candidates, 3 among all configurations), adaptive, device, epi (the CUTLASS fused GEMMs),
//       streams (1, or 3: the weight gradients on two more streams, concurrent with the input-gradient chain)
// doubles: clip, gamma, lam, vf_coef, ent_coef, lr, max_grad_norm, desired_kl, lr_min, lr_max, log_std_min,
//       log_std_max, norm_eps, norm_clip, adam_b1, adam_b2, adam_eps, ln_eps
void* simba_create(const int* ints, const double* floats, unsigned long long seed) {
  PPO* q = new PPO();
  q->seed = seed;
  if (!q->init(ints, floats)) { delete q; return nullptr; }
  return q;
}

void simba_destroy(void* h) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  delete q;
}

long long simba_num_params(void* h) { return (long long)static_cast<PPO*>(h)->n_params; }

// offsets (floats) of every tensor, net by net in torch's order (enc.0 w, b, enc.2 w, b, inp w, b, blocks (ln w, b,
// fc1 w, b, fc2 w, b), ln w, b, head w, b), then the log-std, then the input layer's row stride (CATP)
int simba_layout(void* h, long long* out) {
  PPO* q = static_cast<PPO*>(h);
  int k = 0;
  for (int w = 0; w < 2; ++w) {
    const Net& n = q->net[w];
    out[k++] = n.e0w; out[k++] = n.e0b; out[k++] = n.e1w; out[k++] = n.e1b; out[k++] = n.inw; out[k++] = n.inb;
    for (int b = 0; b < q->NB; ++b) {
      out[k++] = n.lnw[b]; out[k++] = n.lnb[b]; out[k++] = n.f1w[b]; out[k++] = n.f1b[b]; out[k++] = n.f2w[b];
      out[k++] = n.f2b[b];
    }
    out[k++] = n.lfw; out[k++] = n.lfb; out[k++] = n.hw; out[k++] = n.hb;
  }
  out[k++] = q->ls_off;
  out[k++] = q->CATP;
  return k;
}

// which: 0 parameters, 1 gradients, 2 Adam's first moments, 3 its second moments
int simba_get(void* h, int which, float* host) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  const float* src = which == 0 ? q->p : which == 1 ? q->g : which == 2 ? q->m : q->v;
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(host, src, q->n_params * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

// n floats from offset of the parameters (which 0), gradients, or Adam's moments; synchronizes the device
int simba_get_range(void* h, int which, long long offset, int n, float* host) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  const float* src = which == 0 ? q->p : which == 1 ? q->g : which == 2 ? q->m : q->v;
  if (offset < 0 || offset + n > (long long)q->n_params || cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(host, src + offset, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

int simba_set(void* h, int which, const float* host) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  float* dst = which == 0 ? q->p : which == 1 ? q->g : which == 2 ? q->m : q->v;
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(dst, host, q->n_params * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

// the running normalization's statistics: mean (D), var (D), count (1)
int simba_get_norm(void* h, float* mean, float* var, float* count) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(mean, q->nmean, q->D * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(var, q->nvar, q->D * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(count, q->ncount, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
}

int simba_set_norm(void* h, const float* mean, const float* var, const float* count) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(q->nmean, mean, q->D * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->nvar, var, q->D * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(q->ncount, count, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

// stats (16 floats: lr, pi, vf, ent and KL sums of the last update, Adam's step, ..., the last gradient norm);
// synchronizes the device
int simba_get_stats(void* h, float* out) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(out, q->stats, S_N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

int simba_set_stats(void* h, const float* in) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(q->stats, in, S_N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

// the minibatch accumulators of the last loss (verification): d/d log sigma sums, KL, grad norm^2, pi, vf
int simba_get_macc(void* h, float* out) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return 0;
  return cudaMemcpy(out, q->macc, M_N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

int simba_norm_update(void* h, const void* prop, const void* mask, int rows, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->norm_update(static_cast<const float*>(prop), static_cast<const uint8_t*>(mask), rows, cudaStream_t(stream));
}

// the iteration counter keys the action noise: set it before an iteration's first act()
int simba_set_iter(void* h, unsigned it) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return cudaMemcpy(q->iter, &it, sizeof(unsigned), cudaMemcpyHostToDevice) == cudaSuccess;
}

int simba_act(void* h, int t, const void* pts, const void* prop, void* act, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->act(t, static_cast<const float*>(pts), static_cast<const float*>(prop), static_cast<float*>(act),
                cudaStream_t(stream));
}

// the actor's means and the critic's values of the last act() or value() call's rows (device pointers, valid until
// the next call)
void* simba_roll_mu(void* h) { return static_cast<PPO*>(h)->roll.mu; }

int simba_value(void* h, const void* pts, const void* prop, int rows, void* out, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->value(static_cast<const float*>(pts), static_cast<const float*>(prop), rows, static_cast<float*>(out),
                  cudaStream_t(stream));
}

int simba_store(void* h, int t, const void* rew, const void* done, const void* valid, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->store(t, static_cast<const float*>(rew), static_cast<const float*>(done),
                  static_cast<const uint8_t*>(valid), cudaStream_t(stream));
}

int simba_returns(void* h, const void* last_v, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->returns(static_cast<const float*>(last_v), cudaStream_t(stream));
}

// after writing returns and advantages into the rollout (simba_fill_buffer 8, 9) instead of simba_returns
int simba_adv_stats(void* h, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->adv_stats(cudaStream_t(stream));
}

int simba_update(void* h, int B, const void* keep, const void* perms, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  return q->update(B, static_cast<const int*>(keep), static_cast<const int*>(perms), cudaStream_t(stream));
}

// the rollout's buffers (device pointers), for inspection: 0 pts, 1 prop, 2 act, 3 mu, 4 logp, 5 val, 6 rew, 7 done,
// 8 ret, 9 adv, 10 valid (uint8)
void* simba_buffer(void* h, int which) {
  PPO* q = static_cast<PPO*>(h);
  void* b[] = {q->buf_pts, q->buf_prop, q->buf_act, q->buf_mu, q->buf_logp, q->buf_val, q->buf_rew, q->buf_done,
               q->buf_ret, q->buf_adv, q->buf_valid};
  return which >= 0 && which < 11 ? b[which] : nullptr;
}

// copies `bytes` of a rollout buffer (simba_buffer's numbering) to dst on the stream
int simba_copy_buffer(void* h, int which, void* dst, long long bytes, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  void* src = simba_buffer(h, which);
  return src && cudaMemcpyAsync(dst, src, size_t(bytes), cudaMemcpyDeviceToDevice, cudaStream_t(stream)) == cudaSuccess;
}

// copies `bytes` from src into a rollout buffer (simba_buffer's numbering) on the stream
int simba_fill_buffer(void* h, int which, const void* src, long long bytes, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  void* dst = simba_buffer(h, which);
  return dst && cudaMemcpyAsync(dst, src, size_t(bytes), cudaMemcpyDeviceToDevice, cudaStream_t(stream)) == cudaSuccess;
}

int simba_loss_grad(void* h, int rows, const void* pts, const void* prop, const void* act, const void* mu,
                    const void* logp, const void* val, const void* ret, const void* adv, void* out_mu, void* out_v,
                    void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  cudaStream_t st = cudaStream_t(stream);
  if (!q->loss_grad(rows, static_cast<const float*>(pts), static_cast<const float*>(prop),
                    static_cast<const float*>(act), static_cast<const float*>(mu), static_cast<const float*>(logp),
                    static_cast<const float*>(val), static_cast<const float*>(ret), static_cast<const float*>(adv), st))
    return 0;
  if (cudaMemcpyAsync(out_mu, q->upd.mu, size_t(rows) * q->A * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return 0;
  if (cudaMemcpyAsync(out_v, q->upd.v, size_t(rows) * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return 0;
  return cudaStreamSynchronize(st) == cudaSuccess;
}

// the last update's per-minibatch trace (TR_N floats each: KL, lr, surrogate, value loss, gradient norm); returns
// the number of minibatches
int simba_get_trace(void* h, float* out) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (cudaDeviceSynchronize() != cudaSuccess) return -1;
  const int n = q->epochs * q->minibatches;
  if (cudaMemcpy(out, q->trace, size_t(n) * TR_N * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
  return n;
}

// the point clouds of `rows` rows (k_points; pointer arguments as PointsArgs, fix_off, tray and tray_frame may be null)
int simba_points(void* h, const void* part, const void* fix, const void* fix_c, const void* left, const void* right,
                 const void* tray_frame, int n_part, int n_fix, int n_half, const void* task, const void* tcp_p,
                 const void* tcp_R, const void* part_p, const void* part_q, const void* finger, const void* fix_off,
                 const void* tray, int rows, float scale, void* out, void* stream) {
  PPO* q = static_cast<PPO*>(h);
  cudaSetDevice(q->device);
  if (rows <= 0) return 1;
  PointsArgs a;
  a.part = (const float*)part; a.fix = (const float*)fix; a.fix_c = (const float*)fix_c;
  a.left = (const float*)left; a.right = (const float*)right; a.tray_frame = (const uint8_t*)tray_frame;
  a.n_part = n_part; a.n_fix = n_fix; a.n_half = n_half;
  a.task = (const long long*)task; a.tcp_p = (const float*)tcp_p; a.tcp_R = (const float*)tcp_R;
  a.part_p = (const float*)part_p; a.part_q = (const float*)part_q; a.finger = (const float*)finger;
  a.fix_off = (const float*)fix_off; a.tray = (const float*)tray;
  a.rows = rows; a.scale = scale; a.out = (float*)out;
  const int n_pts = n_part + n_fix + 2 * n_half;
  k_points<<<rows, std::min(1024, (n_pts + 31) / 32 * 32), 0, cudaStream_t(stream)>>>(a);
  return cudaGetLastError() == cudaSuccess;
}

// The GEMM plans as text
int simba_plans(void* h, char* buf, int len) {
  PPO* q = static_cast<PPO*>(h);
  std::string s;
  char line[512];
  snprintf(line, sizeof(line), "cuBLASLt: %zu GEMM shapes, %d tuned now, %d from the tuning cache %s\n", q->plans.size(),
           q->n_tuned, q->n_cached, q->tune_path.empty() ? "(off)" : q->tune_path.c_str());
  s += line;
  for (auto& kv : q->plans) {
    const auto& k = kv.first;
    const auto& pl = kv.second;
    snprintf(line, sizeof(line), "%s%s m=%lld n=%lld k=%lld batch=%lld beta=%lld: %d candidates, first %.1f us, chosen #%d %.1f us%s\n",
             k[0] == CUBLAS_OP_T ? "T" : "N", k[1] == CUBLAS_OP_T ? "T" : "N", k[2], k[3], k[4], k[8], k[12],
             pl.candidates, pl.us_first, pl.chosen, pl.us_best, pl.cached ? " (cached)" : "");
    s += line;
  }
#ifdef MMP_PPO_CUTLASS
  snprintf(line, sizeof(line), "CUTLASS fused GEMMs (%s): %zu shapes\n", q->epi ? "on" : "off", q->cut_cfg.size());
  s += line;
  static const char* kinds[] = {"fwd bias+silu", "fwd bias+elu", "bwd silu'+colsum", "bwd elu'+colsum"};
  for (auto& kv : q->cut_cfg) {
    const auto& k = kv.first;
    snprintf(line, sizeof(line), "  %s M=%lld N=%lld K=%lld batch=%lld: %s\n", kinds[k[0]], k[1], k[2], k[3], k[4],
             mmps::config_name(kv.second));
    s += line;
  }
#endif
  snprintf(buf, len, "%s", s.c_str());
  return int(s.size());
}

}  // extern "C"

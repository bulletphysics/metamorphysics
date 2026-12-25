// CUTLASS GEMMs with fused epilogues for MMP_PPO (TF32 on the tensor cores, FP32 accumulation and data):
//
//   kFwdElu:      D = elu(A B + C), C the bias broadcast over the rows (ldc = 0): a hidden layer's forward pass
//   kBwdEluGrad:  D = (A B) * elu'(C), elu' taken from C = the layer's stored activations h = elu(z):
//                 the pre-activation gradient of the layer below, from the one above
//   kBwdEluGradBias: the same D = (A B) * elu'(T) (T = h), and D's column sums over each threadblock's rows written
//                 to V (row = the tile's index along M, ldr apart): the partial sums of the layer's bias gradient,
//                 summed over the tiles by a small kernel instead of a second pass over D
//
// A is row-major (rows, K); B row-major (K, N) for the forward pass, column-major (the weights read transposed) for
// the backward pass; C and D row-major. Both networks' matching layers run as one batched GEMM (batch strides).
// A few tile configurations are compiled; MMP_PPO times them on the real buffers and keeps the fastest per shape.
//
// BF16 (mixed precision, as rsl_rl's bfloat16 autocast): kFwdEluB and kBwdEluGradB are kFwdElu and kBwdEluGrad with
// BF16 A, B, C and D and FP32 accumulation (the bias in BF16, as torch's autocast casts it).
// For the AMP discriminator's gradient penalty (mmp_ppo_amp.cuh), also BF16:
//   kFwdMaskB:  D = (A B) * elu'(C), B row-major (the weights as stored): the penalty's backward pass through a layer
//   kLinB:      D = alpha (A B), B column-major (the weights read transposed): the input gradient, scaled
#pragma once

#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_base.h"
#include "cutlass/gemm/kernel/default_gemm_with_reduction.h"

// the activation of z <= 0, and its derivative from h = elu(z): ELU, or ReLU with MMP_PPO_RELU
#ifdef MMP_PPO_RELU
#define MMPC_NEG(T, z) T(0)
#define MMPC_NEG_GRAD(h) 0.0f
#else
#define MMPC_NEG(T, z) T(expm1f(float(z)))
#define MMPC_NEG_GRAD(h) ((h) + 1.0f)
#endif

namespace mmpc {

template <typename T>
struct Elu {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE T operator()(T const& x) const { return x > T(0) ? x : MMPC_NEG(T, x); }
};

template <typename T, int N>
struct Elu<cutlass::Array<T, N>> {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(cutlass::Array<T, N> const& v) const {
    cutlass::Array<T, N> r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) r[i] = v[i] > T(0) ? v[i] : MMPC_NEG(T, v[i]);
    return r;
  }
};

// D = accumulator * elu'(source), with elu'(z) = 1 for z > 0 and h + 1 otherwise (h = elu(z), the source)
template <int Count>
class EluGrad {
 public:
  using ElementOutput = float;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementC = float;
  using ElementD = float;
  static int const kCount = Count;
  static bool const kIsHeavy = false;
  using FragmentOutput = cutlass::Array<float, kCount>;
  using FragmentAccumulator = cutlass::Array<float, kCount>;
  using FragmentSource = cutlass::Array<float, kCount>;
  using FragmentCompute = cutlass::Array<float, kCount>;
  static cutlass::FloatRoundStyle const kRound = cutlass::FloatRoundStyle::round_to_nearest;
  static cutlass::epilogue::thread::ScaleType::Kind const kScale = cutlass::epilogue::thread::ScaleType::Default;

  struct Params {
    CUTLASS_HOST_DEVICE Params() {}
  };

  CUTLASS_HOST_DEVICE explicit EluGrad(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const& h) const {
    FragmentOutput r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) r[i] = acc[i] * (h[i] > 0.0f ? 1.0f : MMPC_NEG_GRAD(h[i]));
    return r;
  }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc) const { return acc; }
};

// EluGrad's functor for the epilogue with a column reduction: elu' from the additional tensor T (no source C)
template <int Count>
class EluGradT {
 public:
  using ElementOutput = float;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementC = float;
  using ElementD = float;
  using ElementSource = float;
  using ElementTensor = float;
  static int const kCount = Count;
  static bool const kIsHeavy = false;
  using FragmentOutput = cutlass::Array<float, kCount>;
  using FragmentAccumulator = cutlass::Array<float, kCount>;
  using FragmentSource = cutlass::Array<float, kCount>;
  using FragmentTensor = cutlass::Array<float, kCount>;
  using FragmentCompute = cutlass::Array<float, kCount>;
  static cutlass::FloatRoundStyle const kRound = cutlass::FloatRoundStyle::round_to_nearest;
  static cutlass::epilogue::thread::ScaleType::Kind const kScale = cutlass::epilogue::thread::ScaleType::Default;

  struct Params {
    CUTLASS_HOST_DEVICE Params() {}
  };

  CUTLASS_HOST_DEVICE explicit EluGradT(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE bool participates_in_reduction() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentCompute operator()(FragmentAccumulator const& acc, FragmentTensor const& h) const {
    FragmentCompute r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) r[i] = acc[i] * (h[i] > 0.0f ? 1.0f : MMPC_NEG_GRAD(h[i]));
    return r;
  }
  CUTLASS_HOST_DEVICE FragmentCompute operator()(FragmentAccumulator const& acc, FragmentSource const&,
                                                 FragmentTensor const& h) const {
    return (*this)(acc, h);
  }
};

using bf16 = cutlass::bfloat16_t;

// D = acc * elu'(h), the source h and the output in BF16
template <int Count>
class EluGradB {
 public:
  using ElementOutput = bf16;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementC = bf16;
  using ElementD = bf16;
  static int const kCount = Count;
  static bool const kIsHeavy = false;
  using FragmentOutput = cutlass::Array<bf16, kCount>;
  using FragmentAccumulator = cutlass::Array<float, kCount>;
  using FragmentSource = cutlass::Array<bf16, kCount>;
  using FragmentCompute = cutlass::Array<float, kCount>;
  static cutlass::FloatRoundStyle const kRound = cutlass::FloatRoundStyle::round_to_nearest;
  static cutlass::epilogue::thread::ScaleType::Kind const kScale = cutlass::epilogue::thread::ScaleType::Default;

  struct Params {
    CUTLASS_HOST_DEVICE Params() {}
  };

  CUTLASS_HOST_DEVICE explicit EluGradB(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const& h) const {
    FragmentOutput r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      const float hv = float(h[i]);
      r[i] = bf16(acc[i] * (hv > 0.0f ? 1.0f : MMPC_NEG_GRAD(hv)));
    }
    return r;
  }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc) const {
    FragmentOutput r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) r[i] = bf16(acc[i]);
    return r;
  }
};

using RowMajor = cutlass::layout::RowMajor;
using ColMajor = cutlass::layout::ColumnMajor;
using EpiFwd = cutlass::epilogue::thread::LinearCombinationGeneric<Elu, float, 4, float, float>;
using EpiBwd = EluGrad<4>;
using EpiBwdT = EluGradT<4>;
using EpiFwdB = cutlass::epilogue::thread::LinearCombinationGeneric<Elu, bf16, 8, float, float>;
using EpiBwdB = EluGradB<8>;
using EpiLinB = cutlass::epilogue::thread::LinearCombination<bf16, 8, float, float>;

template <class LayoutB, class Epi, class TB, class WS, int Stages>
using Gemm = cutlass::gemm::device::GemmUniversal<
    float, RowMajor, float, LayoutB, float, RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB,
    WS, cutlass::gemm::GemmShape<16, 8, 8>, Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages,
    4, 4, cutlass::arch::OpMultiplyAdd>;

template <class LayoutB, class Epi, class TB, class WS, int Stages>
using GemmB = cutlass::gemm::device::GemmUniversal<
    bf16, RowMajor, bf16, LayoutB, bf16, RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB,
    WS, cutlass::gemm::GemmShape<16, 8, 16>, Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages,
    8, 8, cutlass::arch::OpMultiplyAdd>;

template <class TB, class WS, int Stages>
using GemmRed = cutlass::gemm::device::GemmUniversalBase<typename cutlass::gemm::kernel::DefaultGemmWithReduction<
    float, RowMajor, cutlass::ComplexTransform::kNone, 4, float, ColMajor, cutlass::ComplexTransform::kNone, 4, float,
    RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WS, cutlass::gemm::GemmShape<16, 8, 8>,
    EpiBwdT, cutlass::plus<float>, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages,
    cutlass::arch::OpMultiplyAdd>::GemmKernel>;

template <int M, int N, int K>
using Shape = cutlass::gemm::GemmShape<M, N, K>;

enum Kind { kFwdElu = 0, kBwdEluGrad = 1, kBwdEluGradBias = 2, kFwdEluB = 3, kBwdEluGradB = 4, kFwdMaskB = 5, kLinB = 6 };
constexpr int kConfigs = 4;
inline const char* config_name(int c) {
  static const char* names[kConfigs] = {"128x128x16/64x64 s4", "64x128x16/32x64 s4", "128x64x16/64x32 s4",
                                        "64x64x16/32x32 s5"};
  return c >= 0 && c < kConfigs ? names[c] : "?";
}
// the threadblock tile's rows: the tiles along M, and so the rows of a kBwdEluGradBias partial-sum output
inline int tile_m(int c) { return c == 0 || c == 2 ? 128 : 64; }

struct Problem {  // (elements: float, or bf16 for the B kinds)
  int M, N, K, batch;
  float alpha = 1.0f;  // (kLinB)
  const void* A; int lda; long long sA;
  const void* B; int ldb; long long sB;
  const void* C; int ldc; long long sC;
  void* D; int ldd; long long sD;
  const void* T = nullptr; int ldt = 0; long long sT = 0;  // (kBwdEluGradBias: the activations for elu')
  void* V = nullptr; int ldr = 0; long long sV = 0;        // (kBwdEluGradBias: the per-tile column sums)
};

template <class G, class Epi>
cudaError_t run_gemm(const Problem& p, typename Epi::Params const& epi, cudaStream_t st) {
  using EA = typename G::ElementA;
  using EB = typename G::ElementB;
  using EC = typename G::ElementC;
  typename G::Arguments args(p.batch > 1 ? cutlass::gemm::GemmUniversalMode::kBatched
                                         : cutlass::gemm::GemmUniversalMode::kGemm,
                             {p.M, p.N, p.K}, p.batch, epi, static_cast<const EA*>(p.A), static_cast<const EB*>(p.B),
                             static_cast<const EC*>(p.C), static_cast<EC*>(p.D), p.sA, p.sB, p.sC, p.sD, p.lda,
                             p.ldb, p.ldc, p.ldd);
  G op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return cudaErrorNotSupported;
  if (G::get_workspace_size(args) != 0) return cudaErrorNotSupported;
  if (op.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (op.run(st) != cutlass::Status::kSuccess) return cudaErrorLaunchFailure;
  return cudaGetLastError();
}

template <class G>
cudaError_t run_gemm_red(const Problem& p, cudaStream_t st) {
  typename G::Arguments args(p.batch > 1 ? cutlass::gemm::GemmUniversalMode::kBatched
                                         : cutlass::gemm::GemmUniversalMode::kGemm,
                             {p.M, p.N, p.K}, p.batch, EpiBwdT::Params(), static_cast<const float*>(p.A),
                             static_cast<const float*>(p.B), static_cast<float*>(p.D), static_cast<float*>(p.D),
                             static_cast<float*>(p.V), const_cast<float*>(static_cast<const float*>(p.T)), p.sA,
                             p.sB, p.sD, p.sD, p.sV, p.sT, p.lda, p.ldb, p.ldd, p.ldd, p.ldr, p.ldt);
  G op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return cudaErrorNotSupported;
  if (G::get_workspace_size(args) != 0) return cudaErrorNotSupported;
  if (op.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (op.run(st) != cutlass::Status::kSuccess) return cudaErrorLaunchFailure;
  return cudaGetLastError();
}

inline cudaError_t dispatch_red(int config, const Problem& p, cudaStream_t st) {
  switch (config) {
    case 0: return run_gemm_red<GemmRed<Shape<128, 128, 16>, Shape<64, 64, 16>, 4>>(p, st);
    case 1: return run_gemm_red<GemmRed<Shape<64, 128, 16>, Shape<32, 64, 16>, 4>>(p, st);
    case 2: return run_gemm_red<GemmRed<Shape<128, 64, 16>, Shape<64, 32, 16>, 4>>(p, st);
    case 3: return run_gemm_red<GemmRed<Shape<64, 64, 16>, Shape<32, 32, 16>, 5>>(p, st);
  }
  return cudaErrorInvalidValue;
}

template <class LayoutB, class Epi>
cudaError_t dispatch(int config, const Problem& p, typename Epi::Params const& epi, cudaStream_t st) {
  switch (config) {
    case 0: return run_gemm<Gemm<LayoutB, Epi, Shape<128, 128, 16>, Shape<64, 64, 16>, 4>, Epi>(p, epi, st);
    case 1: return run_gemm<Gemm<LayoutB, Epi, Shape<64, 128, 16>, Shape<32, 64, 16>, 4>, Epi>(p, epi, st);
    case 2: return run_gemm<Gemm<LayoutB, Epi, Shape<128, 64, 16>, Shape<64, 32, 16>, 4>, Epi>(p, epi, st);
    case 3: return run_gemm<Gemm<LayoutB, Epi, Shape<64, 64, 16>, Shape<32, 32, 16>, 5>, Epi>(p, epi, st);
  }
  return cudaErrorInvalidValue;
}

// one fused GEMM of the given kind and tile configuration
// BF16 tiles: K 32 deep (16 for TF32), the same M x N
template <class LayoutB, class Epi>
cudaError_t dispatch_b(int config, const Problem& p, typename Epi::Params const& epi, cudaStream_t st) {
  switch (config) {
    case 0: return run_gemm<GemmB<LayoutB, Epi, Shape<128, 128, 32>, Shape<64, 64, 32>, 4>, Epi>(p, epi, st);
    case 1: return run_gemm<GemmB<LayoutB, Epi, Shape<64, 128, 32>, Shape<32, 64, 32>, 4>, Epi>(p, epi, st);
    case 2: return run_gemm<GemmB<LayoutB, Epi, Shape<128, 64, 32>, Shape<64, 32, 32>, 4>, Epi>(p, epi, st);
    case 3: return run_gemm<GemmB<LayoutB, Epi, Shape<64, 64, 32>, Shape<32, 32, 32>, 5>, Epi>(p, epi, st);
  }
  return cudaErrorInvalidValue;
}

inline cudaError_t run(int kind, int config, const Problem& p, cudaStream_t st) {
  if (kind == kFwdEluB) return dispatch_b<RowMajor, EpiFwdB>(config, p, EpiFwdB::Params(1.0f, 1.0f), st);
  if (kind == kBwdEluGradB) return dispatch_b<ColMajor, EpiBwdB>(config, p, EpiBwdB::Params(), st);
  if (kind == kFwdMaskB) return dispatch_b<RowMajor, EpiBwdB>(config, p, EpiBwdB::Params(), st);
  if (kind == kLinB) return dispatch_b<ColMajor, EpiLinB>(config, p, EpiLinB::Params(p.alpha, 0.0f), st);
  if (kind == kFwdElu) return dispatch<RowMajor, EpiFwd>(config, p, EpiFwd::Params(1.0f, 1.0f), st);
  if (kind == kBwdEluGradBias) return dispatch_red(config, p, st);
  return dispatch<ColMajor, EpiBwd>(config, p, EpiBwd::Params(), st);
}

}  // namespace mmpc

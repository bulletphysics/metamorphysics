// CUTLASS GEMMs with fused epilogues for MMP_PPO_SimBa (TF32 on the tensor cores, FP32 accumulation and data), the
// SimBa networks' counterparts of MMP_PPO_cutlass.cuh's:
//
//   kFwdSilu:  Z = silu(A B + v), T = A B + v (v the bias, broadcast over the rows): a residual block's fc1, both its
//              activation (fc2's input) and its pre-activation (for silu') in one pass
//   kFwdElu:   D = elu(A B + C), C the bias broadcast over the rows (ldc = 0): the point encoder's layers
//   kBwdSilu:  D = (A B) * silu'(T), T the stored pre-activation, and D's column sums over each threadblock's rows into
//              V (row = the tile's index along M, ldr apart): fc1's pre-activation gradient and its bias gradient's
//              per-tile partial sums
//   kBwdElu:   D = (A B) * elu'(T), T the stored activations h = elu(z), with the same per-tile column sums
//
// A is row-major (rows, K). The weights are torch's (out, in) row-major: B is column-major (K = in, N = out) for the
// forward GEMMs and row-major (K = out, N = in) for the backward ones. C, D, T are row-major. Both networks' matching
// layers run as one batched GEMM (batch strides; the points input's stride is 0). A few tile configurations are
// compiled; MMP_PPO_SimBa times them on the real buffers and keeps the fastest per shape.
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_base.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/gemm/kernel/default_gemm_with_reduction.h"

namespace mmps {

// silu(x) as torch computes it: x / (1 + exp(-x))
template <typename T>
struct Silu {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE T operator()(T const& x) const { return T(float(x) / (1.0f + expf(-float(x)))); }
};
template <typename T, int N>
struct Silu<cutlass::Array<T, N>> {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(cutlass::Array<T, N> const& v) const {
    cutlass::Array<T, N> r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) r[i] = T(float(v[i]) / (1.0f + expf(-float(v[i]))));
    return r;
  }
};

template <typename T>
struct Elu {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE T operator()(T const& x) const { return x > T(0) ? x : T(expm1f(float(x))); }
};
template <typename T, int N>
struct Elu<cutlass::Array<T, N>> {
  static const bool kIsHeavy = true;
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(cutlass::Array<T, N> const& v) const {
    cutlass::Array<T, N> r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) r[i] = v[i] > T(0) ? v[i] : T(expm1f(float(v[i])));
    return r;
  }
};

// the activations' derivatives from the stored tensor: silu'(u) from the pre-activation u; elu'(z) from h = elu(z)
struct SiluGrad {
  CUTLASS_HOST_DEVICE static float apply(float u) {
    const float s = 1.0f / (1.0f + expf(-u));
    return s * (1.0f + u * (1.0f - s));
  }
};
struct EluGrad {
  CUTLASS_HOST_DEVICE static float apply(float h) { return h > 0.0f ? 1.0f : h + 1.0f; }
};

// D = accumulator * f'(T) for the epilogue with a column reduction (T the additional tensor, no source C)
template <class Grad, int Count>
class ActGradT {
 public:
  using ElementOutput = float;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementC = float;
  using ElementD = float;
  using ElementSource = float;
  using ElementTensor = float;
  static int const kCount = Count;
  static bool const kIsHeavy = true;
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

  CUTLASS_HOST_DEVICE explicit ActGradT(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE bool participates_in_reduction() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentCompute operator()(FragmentAccumulator const& acc, FragmentTensor const& t) const {
    FragmentCompute r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) r[i] = acc[i] * Grad::apply(t[i]);
    return r;
  }
  CUTLASS_HOST_DEVICE FragmentCompute operator()(FragmentAccumulator const& acc, FragmentSource const&,
                                                 FragmentTensor const& t) const {
    return (*this)(acc, t);
  }
};

using RowMajor = cutlass::layout::RowMajor;
using ColMajor = cutlass::layout::ColumnMajor;
using EpiSilu = cutlass::epilogue::thread::LinearCombinationBiasElementwise<float, float, float, float, float, 4, Silu<float>,
                                                                           cutlass::plus<float>, true, float>;
using EpiElu = cutlass::epilogue::thread::LinearCombinationGeneric<Elu, float, 4, float, float>;
template <class G>
using EpiGrad = ActGradT<G, 4>;

template <int M, int N, int K>
using Shape = cutlass::gemm::GemmShape<M, N, K>;
using Inst = cutlass::gemm::GemmShape<16, 8, 8>;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

template <class TB, class WS, int Stages>
using GemmElu = cutlass::gemm::device::GemmUniversal<float, RowMajor, float, ColMajor, float, RowMajor, float,
                                                     cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WS, Inst,
                                                     EpiElu, Swizzle, Stages, 4, 4, cutlass::arch::OpMultiplyAdd>;

template <class TB, class WS, int Stages>
using GemmSilu = cutlass::gemm::device::GemmUniversalWithBroadcast<float, RowMajor, float, ColMajor, float, RowMajor, float,
                                                                   cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB,
                                                                   WS, Inst, EpiSilu, Swizzle, Stages, 4, 4,
                                                                   cutlass::arch::OpMultiplyAdd>;

template <class G, class TB, class WS, int Stages>
using GemmRed = cutlass::gemm::device::GemmUniversalBase<typename cutlass::gemm::kernel::DefaultGemmWithReduction<
    float, RowMajor, cutlass::ComplexTransform::kNone, 4, float, RowMajor, cutlass::ComplexTransform::kNone, 4, float,
    RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WS, Inst, EpiGrad<G>, cutlass::plus<float>,
    Swizzle, Stages, cutlass::arch::OpMultiplyAdd>::GemmKernel>;

enum Kind { kFwdSilu = 0, kFwdElu = 1, kBwdSilu = 2, kBwdElu = 3 };
constexpr int kConfigs = 5;
inline const char* config_name(int c) {
  static const char* names[kConfigs] = {"128x128x16/64x64 s4", "128x256x16/64x64 s3", "256x128x16/64x64 s3",
                                        "64x128x16/32x64 s4", "128x64x16/64x32 s4"};
  return c >= 0 && c < kConfigs ? names[c] : "?";
}
// the threadblock tile's rows: the tiles along M, and so the rows of a backward GEMM's partial-sum output
inline int tile_m(int c) { return c == 2 ? 256 : c == 3 ? 64 : 128; }

struct Problem {
  int M, N, K, batch;
  const float* A; int lda; long long sA;
  const float* B; int ldb; long long sB;
  const float* C = nullptr; int ldc = 0; long long sC = 0;   // kFwdElu: the bias (ldc 0); kFwdSilu: the bias vector
  float* D; int ldd; long long sD;                          // kFwdSilu: Z = silu(...)
  float* T = nullptr; int ldt = 0; long long sT = 0;         // kFwdSilu: the pre-activation (out); kBwd*: the input
  float* V = nullptr; int ldr = 0; long long sV = 0;         // kBwd*: the per-tile column sums (out)
};

template <class G>
cudaError_t launch(G& op, typename G::Arguments const& args, cudaStream_t st) {
  if (op.can_implement(args) != cutlass::Status::kSuccess) return cudaErrorNotSupported;
  if (G::get_workspace_size(args) != 0) return cudaErrorNotSupported;
  if (op.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (op.run(st) != cutlass::Status::kSuccess) return cudaErrorLaunchFailure;
  return cudaGetLastError();
}

inline cutlass::gemm::GemmUniversalMode mode_of(const Problem& p) {
  return p.batch > 1 ? cutlass::gemm::GemmUniversalMode::kBatched : cutlass::gemm::GemmUniversalMode::kGemm;
}

template <class G>
cudaError_t run_elu(const Problem& p, cudaStream_t st) {
  typename G::Arguments args(mode_of(p), {p.M, p.N, p.K}, p.batch, EpiElu::Params(1.0f, 1.0f), p.A, p.B, p.C, p.D,
                             p.sA, p.sB, p.sC, p.sD, p.lda, p.ldb, p.ldc, p.ldd);
  G op;
  return launch(op, args, st);
}

template <class G>
cudaError_t run_silu(const Problem& p, cudaStream_t st) {
  typename G::Arguments args(mode_of(p), {p.M, p.N, p.K}, p.batch, typename EpiSilu::Params(1.0f, 0.0f), p.A, p.B,
                             nullptr, p.D, const_cast<float*>(p.C), p.T, p.sA, p.sB, 0, p.sD, p.sC, p.sT, p.lda, p.ldb,
                             0, p.ldd, 0, p.ldt);
  G op;
  return launch(op, args, st);
}

template <class G>
cudaError_t run_red(const Problem& p, cudaStream_t st) {
  typename G::Arguments args(mode_of(p), {p.M, p.N, p.K}, p.batch, typename G::EpilogueOutputOp::Params(), p.A, p.B, p.D,
                             p.D, p.V, p.T, p.sA, p.sB, p.sD, p.sD, p.sV, p.sT, p.lda, p.ldb, p.ldd, p.ldd, p.ldr, p.ldt);
  G op;
  return launch(op, args, st);
}

template <class TB_, class WS_, int S_>
struct Cfg {
  using TB = TB_;
  using WS = WS_;
  static constexpr int kStages = S_;
};

// f(Cfg<...>) for the tile configuration's index
template <class F>
cudaError_t dispatch(int config, F&& f) {
  switch (config) {
    case 0: return f(Cfg<Shape<128, 128, 16>, Shape<64, 64, 16>, 4>());
    case 1: return f(Cfg<Shape<128, 256, 16>, Shape<64, 64, 16>, 3>());
    case 2: return f(Cfg<Shape<256, 128, 16>, Shape<64, 64, 16>, 3>());
    case 3: return f(Cfg<Shape<64, 128, 16>, Shape<32, 64, 16>, 4>());
    case 4: return f(Cfg<Shape<128, 64, 16>, Shape<64, 32, 16>, 4>());
  }
  return cudaErrorInvalidValue;
}

// one fused GEMM of the given kind and tile configuration
inline cudaError_t run(int kind, int config, const Problem& p, cudaStream_t st) {
  switch (kind) {
    case kFwdSilu:
      return dispatch(config, [&](auto c) {
        using C = decltype(c);
        return run_silu<GemmSilu<typename C::TB, typename C::WS, C::kStages>>(p, st);
      });
    case kFwdElu:
      return dispatch(config, [&](auto c) {
        using C = decltype(c);
        return run_elu<GemmElu<typename C::TB, typename C::WS, C::kStages>>(p, st);
      });
    case kBwdSilu:
      return dispatch(config, [&](auto c) {
        using C = decltype(c);
        return run_red<GemmRed<SiluGrad, typename C::TB, typename C::WS, C::kStages>>(p, st);
      });
    case kBwdElu:
      return dispatch(config, [&](auto c) {
        using C = decltype(c);
        return run_red<GemmRed<EluGrad, typename C::TB, typename C::WS, C::kStages>>(p, st);
      });
  }
  return cudaErrorInvalidValue;
}

}  // namespace mmps

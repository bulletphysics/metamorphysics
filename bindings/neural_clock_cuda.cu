//	The neural clock's CUDA kernels (b4_NeuralClockCUDA.h). Each reproduces mechanical_clock_train.py's PyTorch
//	code of the same purpose, so a network trained there steps the same here: Features is Clock.features, Dense
//	one of Net's layers, Advance is advance with Model.mesh, and Poses is mechanical_clock_neural.py's poses.

#include "neural_clock_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <stdexcept>
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace neural_clock
{
namespace
{
constexpr int kThreads = 128;  // a block of the kernels that take a thread a clock
constexpr double kTwoPi = 6.28318530717958647692;

struct V3
{
	float x, y, z;
};

__device__ inline V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
__device__ inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

//	The rotation matrix of quaternion q (x, y, z, w), by rows.
__device__ inline void rotation(const float* q, float R[9])
{
	const float x = q[0], y = q[1], z = q[2], w = q[3];
	R[0] = 1 - 2 * (y * y + z * z), R[1] = 2 * (x * y - z * w), R[2] = 2 * (x * z + y * w);
	R[3] = 2 * (x * y + z * w), R[4] = 1 - 2 * (x * x + z * z), R[5] = 2 * (y * z - x * w);
	R[6] = 2 * (x * z - y * w), R[7] = 2 * (y * z + x * w), R[8] = 1 - 2 * (x * x + y * y);
}

__device__ inline V3 rotate(const float R[9], const float* p)
{
	return {R[0] * p[0] + R[1] * p[1] + R[2] * p[2], R[3] * p[0] + R[4] * p[1] + R[5] * p[2],
			R[6] * p[0] + R[7] * p[1] + R[8] * p[2]};
}

//	p turned by `angle` about z.
__device__ inline V3 rotz(float angle, V3 p)
{
	const float c = cosf(angle), s = sinf(angle);
	return {c * p.x - s * p.y, s * p.x + c * p.y, p.z};
}

__device__ inline double remainder2pi(double x)
{
	double r = fmod(x, kTwoPi);
	return r < 0 ? r + kTwoPi : r;
}

//	Walks the chain from the cord's tie on the hour arbor, its centers and velocities from the hour axle, as
//	Clock.chain: visit(j, R, center, velocity, angular velocity) for each of its bodies in turn.
template <class Visit>
__device__ void walkChain(const Layout& L, float hour, float spin, const float* q, const float* w, Visit visit)
{
	const V3 anchor = rotz(hour, v3(L.anchor));
	const V3 vAnchor = {-spin * anchor.y, spin * anchor.x, 0.f};  // spin z x anchor
	V3 center{}, velocity{}, rpa{}, wPrev{};
	float R[9];
	for (int j = 0; j < CHAIN; ++j)
	{
		rotation(q + 4 * j, R);
		const V3 wj = v3(w + 3 * j);
		const V3 rpb = rotate(R, L.pb[j]);
		if (j == 0)
		{
			center = anchor - rpb;
			velocity = vAnchor - cross(wj, rpb);
		}
		else
		{
			center = center + (rpa - rpb);
			velocity = velocity + (cross(wPrev, rpa) - cross(wj, rpb));
		}
		visit(j, R, center, velocity, wj);
		if (j < CHAIN - 1)
			rpa = rotate(R, L.pa[j]);
		wPrev = wj;
	}
}

//	Where Clock.features puts each part of a clock's inputs.
constexpr int kMesh = 2 * TOOTH, kPendulum = kMesh + MESHES, kRates = kPendulum + 1, kTurns = kRates + HINGES,
			  kSpins = kTurns + 6 * CHAIN, kCenters = kSpins + 3 * CHAIN, kVelocities = kCenters + 3 * CHAIN,
			  kGrab = kVelocities + 3 * CHAIN, kPull = kGrab + CANDIDATES;
static_assert(kPull + 3 == INPUTS, "the inputs' parts fill INPUTS");

__global__ void featuresKernel(Layout L, const double* __restrict__ theta, const float* __restrict__ omega,
							   const float* __restrict__ quat, const float* __restrict__ wvel,
							   const int* __restrict__ grab, const float* __restrict__ target,
							   const float* __restrict__ inMean, const float* __restrict__ inStd, float* __restrict__ x,
							   int n)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= n)
		return;
	const double* th = theta + c * HINGES;
	const float* om = omega + c * HINGES;
	float* out = x + static_cast<size_t>(c) * INPUTS;
	auto put = [&](int i, float value) { out[i] = (value - inMean[i]) / inStd[i]; };

	for (int k = 0; k < TOOTH; ++k)
	{
		//	each arbor's place within a tooth of its wheel, then of its pinion (the hour arbor has none)
		const double turned = k < 6 ? L.teeth[k] * th[k] : L.pinions[k - 5] * th[k - 5];
		const float place = static_cast<float>(remainder2pi(turned));
		put(k, sinf(place));
		put(TOOTH + k, cosf(place));
	}
	for (int k = 0; k < MESHES; ++k)
		put(kMesh + k, static_cast<float>(L.teeth[k] * th[k] + L.pinions[k + 1] * th[k + 1]));
	put(kPendulum, static_cast<float>(th[HINGES - 1]));
	for (int k = 0; k < HINGES; ++k)
		put(kRates + k, om[k]);

	const int g = grab[c];
	V3 point{};
	walkChain(L, static_cast<float>(th[0]), om[0], quat + c * CHAIN * 4, wvel + c * CHAIN * 3,
			  [&](int j, const float* R, V3 center, V3 velocity, V3 spin) {
				  const float columns[6] = {R[0], R[1], R[3], R[4], R[6], R[7]};  // the first two, by rows
				  for (int k = 0; k < 6; ++k)
					  put(kTurns + 6 * j + k, columns[k]);
				  const float values[3][3] = {{spin.x, spin.y, spin.z}, {center.x, center.y, center.z},
											  {velocity.x, velocity.y, velocity.z}};
				  for (int k = 0; k < 3; ++k)
				  {
					  put(kSpins + 3 * j + k, values[0][k]);
					  put(kCenters + 3 * j + k, values[1][k]);
					  put(kVelocities + 3 * j + k, values[2][k]);
				  }
				  if (g >= 0 && L.grabBodies[g] == HINGES + j)
					  point = center + rotate(R, L.grabPoints[g]);
			  });
	if (g >= 0 && L.grabBodies[g] < HINGES)
	{
		const int b = L.grabBodies[g];
		point = v3(L.axles[b]) + rotz(static_cast<float>(th[b]), v3(L.grabPoints[g]) - v3(L.hingePivots[b]));
	}
	for (int k = 0; k < CANDIDATES; ++k)
		put(kGrab + k, g == k ? 1.f : 0.f);
	const V3 pull = g >= 0 ? v3(target + 3 * c) - point : V3{};
	put(kPull + 0, pull.x);
	put(kPull + 1, pull.y);
	put(kPull + 2, pull.z);
}

//	Dense layers. Many clocks: tiles of 64 clocks by 64 outputs, a thread computing 4 x 4 of them. A few clocks:
//	a warp an output, its lanes splitting the sum.
constexpr int kTileRows = 64, kTileColumns = 64, kTileDepth = 16, kTileThreads = 256, kFewClocks = 32;

__device__ inline float activate(float v, int silu) { return silu ? v / (1.f + expf(-v)) : v; }

__global__ void __launch_bounds__(kTileThreads)
	denseTiles(const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias,
			   float* __restrict__ y, int n, int inputs, int outputs, int silu)
{
	__shared__ __align__(16) float xs[kTileDepth][kTileRows + 4];
	__shared__ __align__(16) float ws[kTileDepth][kTileColumns + 4];
	const int t = threadIdx.x, tx = t % 16, ty = t / 16;
	const int row0 = blockIdx.y * kTileRows, column0 = blockIdx.x * kTileColumns;
	float sum[4][4] = {};
	for (int k0 = 0; k0 < inputs; k0 += kTileDepth)
	{
		for (int i = t; i < kTileRows * kTileDepth; i += kTileThreads)
		{
			const int r = i / kTileDepth, k = i % kTileDepth, row = row0 + r, input = k0 + k;
			xs[k][r] = row < n && input < inputs ? x[static_cast<size_t>(row) * inputs + input] : 0.f;
		}
		for (int i = t; i < kTileColumns * kTileDepth; i += kTileThreads)
		{
			const int col = i / kTileDepth, k = i % kTileDepth, output = column0 + col, input = k0 + k;
			ws[k][col] = output < outputs && input < inputs ? weight[static_cast<size_t>(output) * inputs + input] : 0.f;
		}
		__syncthreads();
#pragma unroll
		for (int k = 0; k < kTileDepth; ++k)
		{
			const float4 a = *reinterpret_cast<const float4*>(&xs[k][ty * 4]);
			const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
			const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
			for (int i = 0; i < 4; ++i)
#pragma unroll
				for (int j = 0; j < 4; ++j)
					sum[i][j] = fmaf(av[i], bv[j], sum[i][j]);
		}
		__syncthreads();
	}
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
		{
			const int row = row0 + ty * 4 + i, output = column0 + tx * 4 + j;
			if (row < n && output < outputs)
				y[static_cast<size_t>(row) * outputs + output] = activate(sum[i][j] + bias[output], silu);
		}
}

__global__ void denseWarps(const float* __restrict__ x, const float* __restrict__ weight,
						   const float* __restrict__ bias, float* __restrict__ y, int n, int inputs, int outputs,
						   int silu)
{
	const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
	if (warp >= n * outputs)
		return;  // whole warps leave together: the block is a whole number of warps
	const int row = warp / outputs, output = warp % outputs;
	const float* xr = x + static_cast<size_t>(row) * inputs;
	const float* wr = weight + static_cast<size_t>(output) * inputs;
	float sum = 0.f;
	for (int k = lane; k < inputs; k += 32)
		sum = fmaf(xr[k], wr[k], sum);
	for (int offset = 16; offset; offset >>= 1)
		sum += __shfl_down_sync(0xffffffffu, sum, offset);
	if (lane == 0)
		y[static_cast<size_t>(row) * outputs + output] = activate(sum + bias[output], silu);
}

//	Dense layers on the tensor cores (WMMA): tiles of 64 clocks by 64 outputs, four warps each computing 32 x 32 of
//	them as 2 x 2 fragments of 16 x 16, a tile's inputs and weights in shared memory, the sums in float32.
constexpr int kTcRows = 64, kTcColumns = 64, kTcDepth = 32, kTcThreads = 128;

struct Fp16Traits
{
	using Storage = __half;
	using Element = __half;
	static constexpr int Step = 16;
	__device__ static Storage from(float v) { return __float2half(v); }
	__device__ static Storage from(__half v) { return v; }
	template <class Fragment>
	__device__ static void round(Fragment&)
	{
	}
};

struct Bf16Traits
{
	using Storage = __nv_bfloat16;
	using Element = __nv_bfloat16;
	static constexpr int Step = 16;
	__device__ static Storage from(float v) { return __float2bfloat16(v); }
	__device__ static Storage from(__nv_bfloat16 v) { return v; }
	template <class Fragment>
	__device__ static void round(Fragment&)
	{
	}
};

struct Tf32Traits
{
	using Storage = float;
	using Element = nvcuda::wmma::precision::tf32;
	static constexpr int Step = 8;
	__device__ static Storage from(float v) { return v; }
	template <class Fragment>
	__device__ static void round(Fragment& f)
	{
		for (int i = 0; i < f.num_elements; ++i)
			f.x[i] = nvcuda::wmma::__float_to_tf32(f.x[i]);
	}
};

__device__ inline void put(float* p, float v) { *p = v; }
__device__ inline void put(__half* p, float v) { *p = __float2half(v); }
__device__ inline void put(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <class Traits, class In, class Out>
__global__ void __launch_bounds__(kTcThreads)
	denseTensorCores(const In* __restrict__ x, const typename Traits::Storage* __restrict__ weight,
					 const float* __restrict__ bias, Out* __restrict__ y, int n, int inputs, int outputs, int silu)
{
	using namespace nvcuda;
	using Storage = typename Traits::Storage;
	constexpr int kStep = Traits::Step;
	constexpr int kLead = kTcDepth + 16 / static_cast<int>(sizeof(Storage));  // a row: a whole number of 16 bytes
	constexpr int kOutLead = kTcColumns + 4;
	__shared__ __align__(32) Storage xs[kTcRows][kLead];
	__shared__ __align__(32) Storage ws[kTcColumns][kLead];
	__shared__ __align__(32) float sums[kTcRows][kOutLead];
	const int t = threadIdx.x, warp = t / 32, wm = warp / 2, wn = warp % 2;
	const int row0 = blockIdx.y * kTcRows, column0 = blockIdx.x * kTcColumns;
	const Storage zero = Traits::from(0.f);
	wmma::fragment<wmma::accumulator, 16, 16, kStep, float> sum[2][2];
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 2; ++j)
			wmma::fill_fragment(sum[i][j], 0.f);
	for (int k0 = 0; k0 < inputs; k0 += kTcDepth)
	{
		for (int i = t; i < kTcRows * kTcDepth; i += kTcThreads)
		{
			const int r = i / kTcDepth, k = i % kTcDepth, row = row0 + r, input = k0 + k;
			xs[r][k] = row < n && input < inputs ? Traits::from(x[static_cast<size_t>(row) * inputs + input]) : zero;
		}
		for (int i = t; i < kTcColumns * kTcDepth; i += kTcThreads)
		{
			const int c = i / kTcDepth, k = i % kTcDepth, output = column0 + c, input = k0 + k;
			ws[c][k] = output < outputs && input < inputs ? weight[static_cast<size_t>(output) * inputs + input] : zero;
		}
		__syncthreads();
#pragma unroll
		for (int k = 0; k < kTcDepth; k += kStep)
		{
			wmma::fragment<wmma::matrix_a, 16, 16, kStep, typename Traits::Element, wmma::row_major> a[2];
			wmma::fragment<wmma::matrix_b, 16, 16, kStep, typename Traits::Element, wmma::col_major> b[2];
			for (int i = 0; i < 2; ++i)
			{
				wmma::load_matrix_sync(a[i], &xs[wm * 32 + i * 16][k], kLead);
				Traits::round(a[i]);
				wmma::load_matrix_sync(b[i], &ws[wn * 32 + i * 16][k], kLead);  // weight [outputs, inputs]: x W^T
				Traits::round(b[i]);
			}
			for (int i = 0; i < 2; ++i)
				for (int j = 0; j < 2; ++j)
					wmma::mma_sync(sum[i][j], a[i], b[j], sum[i][j]);
		}
		__syncthreads();
	}
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 2; ++j)
			wmma::store_matrix_sync(&sums[wm * 32 + i * 16][wn * 32 + j * 16], sum[i][j], kOutLead,
									wmma::mem_row_major);
	__syncthreads();
	for (int i = t; i < kTcRows * kTcColumns; i += kTcThreads)
	{
		const int r = i / kTcColumns, c = i % kTcColumns, row = row0 + r, output = column0 + c;
		if (row < n && output < outputs)
			put(&y[static_cast<size_t>(row) * outputs + output], activate(sums[r][c] + bias[output], silu));
	}
}

template <class Storage>
__global__ void toStorageKernel(const float* __restrict__ in, Storage* __restrict__ out, size_t count)
{
	const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < count)
		put(out + i, in[i]);
}

template <class Traits>
void denseTensorCoresAs(const void* x, bool xFloat, const void* weight, const float* bias, void* y, bool yFloat, int n,
						int inputs, int outputs, bool silu, cudaStream_t stream)
{
	using Storage = typename Traits::Storage;
	const dim3 grid((outputs + kTcColumns - 1) / kTcColumns, (n + kTcRows - 1) / kTcRows);
	const Storage* w = static_cast<const Storage*>(weight);
	if (xFloat && yFloat)
		B4_LAUNCH_COOP(denseTensorCores<Traits>, grid, kTcThreads, 0, stream)(static_cast<const float*>(x), w, bias,
																   static_cast<float*>(y), n, inputs, outputs, silu);
	else if (xFloat)
		B4_LAUNCH_COOP(denseTensorCores<Traits>, grid, kTcThreads, 0, stream)(static_cast<const float*>(x), w, bias,
																   static_cast<Storage*>(y), n, inputs, outputs, silu);
	else if (yFloat)
		B4_LAUNCH_COOP(denseTensorCores<Traits>, grid, kTcThreads, 0, stream)(static_cast<const Storage*>(x), w, bias,
																   static_cast<float*>(y), n, inputs, outputs, silu);
	else
		B4_LAUNCH_COOP(denseTensorCores<Traits>, grid, kTcThreads, 0, stream)(static_cast<const Storage*>(x), w, bias,
																   static_cast<Storage*>(y), n, inputs, outputs, silu);
}

__device__ inline void quatMul(const float* a, const float* b, float* out)
{
	const float ax = a[0], ay = a[1], az = a[2], aw = a[3], bx = b[0], by = b[1], bz = b[2], bw = b[3];
	out[0] = aw * bx + ax * bw + ay * bz - az * by;
	out[1] = aw * by - ax * bz + ay * bw + az * bx;
	out[2] = aw * bz + ax * by - ay * bx + az * bw;
	out[3] = aw * bw - ax * bx - ay * by - az * bz;
}

__global__ void advanceKernel(Layout L, const float* __restrict__ y, const float* __restrict__ outMean,
							  const float* __restrict__ outStd, double* __restrict__ theta, float* __restrict__ omega,
							  float* __restrict__ quat, float* __restrict__ wvel, int n)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= n)
		return;
	const float* yc = y + static_cast<size_t>(c) * OUTPUTS;
	auto change = [&](int k) { return yc[k] * outStd[k] + outMean[k]; };
	double* th = theta + c * HINGES;
	float* om = omega + c * HINGES;
	for (int k = 0; k < HINGES; ++k)
	{
		th[k] += static_cast<double>(change(k));
		om[k] += change(HINGES + k);
	}
	for (int j = 0; j < CHAIN; ++j)
	{
		const int base = 2 * HINGES + 3 * j;
		const float r[3] = {change(base), change(base + 1), change(base + 2)};
		const float angle = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
		const float s = angle > 0.f ? sinf(.5f * angle) / angle : .5f;
		const float turn[4] = {r[0] * s, r[1] * s, r[2] * s, cosf(.5f * angle)};
		float* q = quat + (static_cast<size_t>(c) * CHAIN + j) * 4;
		float moved[4];
		quatMul(turn, q, moved);
		const float norm = sqrtf(moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2] + moved[3] * moved[3]);
		for (int k = 0; k < 4; ++k)
			q[k] = moved[k] / norm;
		float* w = wvel + (static_cast<size_t>(c) * CHAIN + j) * 3;
		for (int k = 0; k < 3; ++k)
			w[k] += change(2 * HINGES + 3 * CHAIN + 3 * j + k);
	}
	if (!L.correct)
		return;
	//	Model.mesh: each mesh kept within its backlash, in order down the train, the wheel after it giving way
	for (int i = 0; i < MESHES; ++i)
	{
		const double b = L.teeth[i] * th[i] + L.pinions[i + 1] * th[i + 1];
		const double kept = fmin(fmax(b, L.meshLow[i]), L.meshHigh[i]);
		th[i + 1] += (kept - b) / L.pinions[i + 1];
		const double rate = L.teeth[i] * static_cast<double>(om[i]) + L.pinions[i + 1] * static_cast<double>(om[i + 1]);
		if ((b > L.meshHigh[i] && rate > 0) || (b < L.meshLow[i] && rate < 0))
			om[i + 1] = static_cast<float>(-L.teeth[i] * static_cast<double>(om[i]) / L.pinions[i + 1]);
	}
}

__global__ void posesKernel(Layout L, const double* __restrict__ theta, const float* __restrict__ omega,
							const float* __restrict__ quat, const float* __restrict__ wvel,
							const float* __restrict__ offsets, float* __restrict__ poses, int n)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= n)
		return;
	const double* th = theta + c * HINGES;
	const float* om = omega + c * HINGES;
	const V3 base = v3(L.axle) + v3(offsets + 3 * c);
	float* rows = poses + static_cast<size_t>(c) * L.perClock * STATE;
	for (int i = 0; i < HINGES; ++i)
	{
		//	a wheel's frame sits on its axle; the pendulum's at its center of mass below the pivot
		const float angle = static_cast<float>(th[i]);
		const V3 arm = rotz(angle, V3{0.f, 0.f, 0.f} - v3(L.hingePivots[i]));  // from the axle to the frame
		const V3 p = base + v3(L.axles[i]) + arm;
		const float spin = om[i];  // the frame moves at spin z x arm, which a solver taking over needs
		const float row[STATE] = {p.x, p.y, p.z, 0.f, 0.f, sinf(.5f * angle), cosf(.5f * angle),
								  -spin * arm.y, spin * arm.x, 0.f, 0.f, 0.f, spin};
		for (int k = 0; k < STATE; ++k)
			rows[L.hingeRows[i] * STATE + k] = row[k];
	}
	const float* q = quat + c * CHAIN * 4;
	walkChain(L, static_cast<float>(th[0]), om[0], q, wvel + c * CHAIN * 3,
			  [&](int j, const float*, V3 center, V3 velocity, V3 spin) {
				  const V3 p = base + center;
				  const float* qj = q + 4 * j;
				  const float row[STATE] = {p.x, p.y, p.z, qj[0], qj[1], qj[2], qj[3],
											velocity.x, velocity.y, velocity.z, spin.x, spin.y, spin.z};
				  for (int k = 0; k < STATE; ++k)
					  rows[L.chainRows[j] * STATE + k] = row[k];
			  });
}

inline int blocks(int count, int threads) { return (count + threads - 1) / threads; }
}  // namespace

void Features(const Layout& layout, const double* theta, const float* omega, const float* quat, const float* wvel,
			  const int* grab, const float* target, const float* inMean, const float* inStd, float* x, int n,
			  cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(featuresKernel, blocks(n, kThreads), kThreads, 0, stream)(layout, theta, omega, quat, wvel, grab, target,
																	  inMean, inStd, x, n);
}

void Dense(const float* x, const float* weight, const float* bias, float* y, int n, int inputs, int outputs,
		   bool silu, cudaStream_t stream)
{
	if (n <= 0)
		return;
	if (n <= kFewClocks)
	{
		const long long threads = static_cast<long long>(n) * outputs * 32;
		B4_LAUNCH_COOP(denseWarps, static_cast<int>((threads + 255) / 256), 256, 0, stream)(x, weight, bias, y, n, inputs,
																				 outputs, silu);
		return;
	}
	const dim3 grid(blocks(outputs, kTileColumns), blocks(n, kTileRows));
	B4_LAUNCH_COOP(denseTiles, grid, kTileThreads, 0, stream)(x, weight, bias, y, n, inputs, outputs, silu);
}

int StorageBytes(Precision precision)
{
	return precision == Precision::Fp16 || precision == Precision::Bf16 ? 2 : 4;
}

void ToStorage(Precision precision, const float* in, void* out, size_t count, cudaStream_t stream)
{
	if (!count)
		return;
	const unsigned grid = static_cast<unsigned>((count + 255) / 256);
	if (precision == Precision::Fp16)
		B4_LAUNCH(toStorageKernel, grid, 256, 0, stream)(in, static_cast<__half*>(out), count);
	else if (precision == Precision::Bf16)
		B4_LAUNCH(toStorageKernel, grid, 256, 0, stream)(in, static_cast<__nv_bfloat16*>(out), count);
	else
		B4_LAUNCH(toStorageKernel, grid, 256, 0, stream)(in, static_cast<float*>(out), count);
}

void DenseTensorCores(Precision precision, const void* x, bool xFloat, const void* weight, const float* bias, void* y,
					  bool yFloat, int n, int inputs, int outputs, bool silu, cudaStream_t stream)
{
	if (n <= 0)
		return;
	switch (precision)
	{
	case Precision::Tf32:  // float32 storage: x and y are float32 whatever the layer
		denseTensorCoresAs<Tf32Traits>(x, true, weight, bias, y, true, n, inputs, outputs, silu, stream);
		break;
	case Precision::Fp16:
		denseTensorCoresAs<Fp16Traits>(x, xFloat, weight, bias, y, yFloat, n, inputs, outputs, silu, stream);
		break;
	case Precision::Bf16:
		denseTensorCoresAs<Bf16Traits>(x, xFloat, weight, bias, y, yFloat, n, inputs, outputs, silu, stream);
		break;
	default:
		throw std::invalid_argument("DenseTensorCores takes Tf32, Fp16 or Bf16");
	}
}

void Advance(const Layout& layout, const float* y, const float* outMean, const float* outStd, double* theta,
			 float* omega, float* quat, float* wvel, int n, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(advanceKernel, blocks(n, kThreads), kThreads, 0, stream)(layout, y, outMean, outStd, theta, omega, quat,
																	 wvel, n);
}

void Poses(const Layout& layout, const double* theta, const float* omega, const float* quat, const float* wvel,
		   const float* offsets, float* poses, int n, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(posesKernel, blocks(n, kThreads), kThreads, 0, stream)(layout, theta, omega, quat, wvel, offsets, poses,
																   n);
}
}  // namespace neural_clock
}  // namespace b4_cuda

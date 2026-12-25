/*
See b4_RobotHaloCUDA.h.
*/
#include "robot_halo_cuda.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace
{
//	The array and the index in it of value j of a row.
__device__ __forceinline__ int arrayOf(const RobotRowArrays& a, int& j)
{
	int k = 0;
	while (k + 1 < a.numArrays && j >= a.per[k])
	{
		j -= a.per[k];
		++k;
	}
	return k;
}

__global__ void gatherRobotRowsKernel(RobotRowArrays a, const int* rows, int n, float* out)
{
	const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (long long)n * a.width)
		return;
	const int r = (int)(i / a.width);
	int j = (int)(i % a.width);
	const int k = arrayOf(a, j);
	out[i] = a.arrays[k][(long long)rows[r] * a.per[k] + j];
}

__global__ void scatterRobotRowsKernel(RobotRowArrays a, const int* rows, int n, const float* in)
{
	const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (long long)n * a.width)
		return;
	const int r = (int)(i / a.width);
	int j = (int)(i % a.width);
	const int k = arrayOf(a, j);
	a.arrays[k][(long long)rows[r] * a.per[k] + j] = in[i];
}

int blocksFor(long long n) { return (int)((n + 255) / 256); }
}  // namespace

void GatherRobotRows(const RobotRowArrays& arrays, const int* rows, int n, float* out, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(gatherRobotRowsKernel, blocksFor((long long)n * arrays.width), 256, 0, stream)(arrays, rows, n, out);
}

void ScatterRobotRows(const RobotRowArrays& arrays, const int* rows, int n, const float* in, cudaStream_t stream)
{
	if (n > 0)
		B4_LAUNCH(scatterRobotRowsKernel, blocksFor((long long)n * arrays.width), 256, 0, stream)(arrays, rows, n, in);
}
}  // namespace b4_cuda

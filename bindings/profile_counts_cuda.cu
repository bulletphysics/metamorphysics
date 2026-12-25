//	--profile's contact counts: the points of `n` contact manifolds (b4_Contact4, whose m_worldNormalOnB.w
//	is the point count) and how many have any (a stage may empty a manifold to disable it, as cloth.py
//	does), summed on the GPU so only 16 bytes come back. Called only while profiling, which synchronises
//	every stage anyway.
#include <cuda_runtime.h>
#include "bullet4/shared/launch.h"

namespace
{
__global__ void sumPointsKernel(int n, const char* contacts, int stride, int countOffset,
                               unsigned long long* sum, const int* liveCount)
{
	if (liveCount)
		n = min(n, *liveCount);
	unsigned long long points = 0, used = 0;
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
	{
		const int count = (int)fminf(fmaxf(*reinterpret_cast<const float*>(contacts + (size_t)i * stride + countOffset), 0.f), 4.f);
		points += count;
		used += count > 0;
	}
	for (int offset = 16; offset > 0; offset >>= 1)
	{
		points += __shfl_down_sync(0xffffffffu, points, offset);
		used += __shfl_down_sync(0xffffffffu, used, offset);
	}
	if ((threadIdx.x & 31) == 0)
	{
		if (points) atomicAdd(sum, points);
		if (used) atomicAdd(sum + 1, used);
	}
}
}  // namespace

///	The point total of `n` manifolds at device address `contacts` (`stride` bytes apart, the count a float
///	at `countOffset`), and in *usedManifolds those with at least one point. -1 on failure. Synchronises
///	`stream`.
long long b4_SumContactPointsCUDA(const void* contacts, int n, int stride, int countOffset, cudaStream_t stream,
								   long long* usedManifolds, const int* liveCount)
{
	*usedManifolds = 0;
	if (n <= 0 || !contacts)
		return 0;
	unsigned long long* sum = nullptr;
	if (cudaMallocAsync(reinterpret_cast<void**>(&sum), 2 * sizeof(*sum), stream) != cudaSuccess)
		return -1;
	cudaMemsetAsync(sum, 0, 2 * sizeof(*sum), stream);
	const int block = 256, blocks = (n + block - 1) / block < 1024 ? (n + block - 1) / block : 1024;
	B4_LAUNCH_COOP(sumPointsKernel, blocks, block, 0, stream)(n, static_cast<const char*>(contacts), stride, countOffset, sum, liveCount);
	unsigned long long host[2] = {0, 0};
	cudaMemcpyAsync(host, sum, sizeof(host), cudaMemcpyDeviceToHost, stream);
	cudaFreeAsync(sum, stream);
	cudaStreamSynchronize(stream);
	*usedManifolds = (long long)host[1];
	return (long long)host[0];
}

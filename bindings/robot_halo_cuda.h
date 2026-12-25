/*
The halo exchange of robots split across GPUs (world_split.py, split_step.inc's SplitStep): a robot near the cut of
its GPU's slab is also simulated by the neighbouring GPU, and after every step its owner's state replaces the
copy's. The owner gathers the rows its neighbours need (q and qd, contiguous per robot) into a send buffer; each
neighbour copies its part of that buffer to itself - over NVLink with peer access, staged by the driver otherwise
- and scatters it into its copies' rows. All of it is ordered on the worlds' streams by events: no host waits.
*/
#ifndef B4_ROBOT_HALO_CUDA_H
#define B4_ROBOT_HALO_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda
{
///	Up to four of a robot group's arrays (such as q and qd), each `per[k]` floats per robot, one robot after the
///	other; a row of the exchange is a robot's values of all of them, `width` floats.
struct RobotRowArrays
{
	enum { kMax = 4 };
	float* arrays[kMax];
	int per[kMax];
	int numArrays;
	int width;
};

///	out[i * width ...] = the values of robot rows[i], for i in [0, n).
void GatherRobotRows(const RobotRowArrays& arrays, const int* rows, int n, float* out, cudaStream_t stream);

///	The values of robot rows[i] = in[i * width ...], for i in [0, n).
void ScatterRobotRows(const RobotRowArrays& arrays, const int* rows, int n, const float* in, cudaStream_t stream);
}  // namespace b4_cuda

#endif

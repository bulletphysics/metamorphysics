// GPU stages for piper_pick.py. Arrays stay resident for the scene lifetime.
#ifndef B4_PIPER_CUDA_H
#define B4_PIPER_CUDA_H
#include <cuda_runtime.h>
namespace b4_cuda { namespace piper {
// yaw: radians added to every environment's first (base) joint target.
void motors(int count, float time, const float* trajectory, void* constraints, cudaStream_t stream, float yaw = 0.f, float scale = 1.f);
void filter(int count, void* contacts, const int* masks, cudaStream_t stream);
void transforms(int count, const void* bodies, const int* bodyIndices, void* positions, void* orientations, cudaStream_t stream);
}}
#endif

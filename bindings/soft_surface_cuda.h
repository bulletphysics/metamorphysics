#ifndef B4_SOFT_SURFACE_CUDA_H
#define B4_SOFT_SURFACE_CUDA_H

#include <cuda_runtime.h>

namespace b4_cuda { namespace cloth {

// For each vertex, topology holds three ints (body, begin, end). The tail of
// the same array holds pairs of body IDs, the other two corners of each
// incident triangle in winding order. begin and end are int offsets into topology.
void updateSoftSurface(int count, const int* topology, const void* bodies, float* vertices,
                       long long firstVertex, cudaStream_t stream);

}}
#endif

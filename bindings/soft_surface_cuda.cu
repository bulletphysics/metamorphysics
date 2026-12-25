#include "soft_surface_cuda.h"
#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda { namespace cloth {
namespace {

// Each thread owns both sides of one vertex. Gather incident faces in a fixed
// order, so normals require neither atomics nor a separate accumulation pass.
__global__ void updateSoftSurfaceKernel(int count, const int* topology,
                                        const b4_cuRigidBodyData* bodies, float* vertices)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto p = bodies[topology[3 * i]].m_pos;
    const int end = topology[3 * i + 2];
    float3 normal = make_float3(0.f, 0.f, 0.f);
    for (int j = topology[3 * i + 1]; j < end; j += 2)
    {
        const auto a = bodies[topology[j]].m_pos - p;
        const auto b = bodies[topology[j + 1]].m_pos - p;
        normal.x += a.y * b.z - a.z * b.y;
        normal.y += a.z * b.x - a.x * b.z;
        normal.z += a.x * b.y - a.y * b.x;
    }
    const float length2 = normal.x * normal.x + normal.y * normal.y + normal.z * normal.z;
    const float scale = length2 > 1e-24f ? rsqrtf(length2) : 1.f;
    if (length2 <= 1e-24f) normal = make_float3(0.f, 0.f, 1.f);
    for (int side = 0; side < 2; ++side)
    {
        float* row = vertices + 9 * (side * count + i);
        const float sign = side ? -scale : scale;
        row[0] = p.x; row[1] = p.y; row[2] = p.z; row[3] = 0.f;
        row[4] = sign * normal.x; row[5] = sign * normal.y; row[6] = sign * normal.z;
        row[7] = row[8] = 0.f;
    }
}

}

void updateSoftSurface(int count, const int* topology, const void* bodies, float* vertices,
                       long long firstVertex, cudaStream_t stream)
{
    B4_LAUNCH(updateSoftSurfaceKernel, (count + 127) / 128, 128, 0, stream)(
        count, topology, static_cast<const b4_cuRigidBodyData*>(bodies), vertices + 9 * firstVertex);
}

}}

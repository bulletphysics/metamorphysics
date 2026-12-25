#include "piper_cuda.h"
#include "bullet4/rigidbody/kernels/joint_solver_cuda.h"
#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda { namespace piper {
namespace {
__device__ float smooth(float x)
{
    x = fminf(1.f, fmaxf(0.f, x));
    return x*x*(3.f-2.f*x);
}
// The scene creates exactly six hinges then two sliders per replica. Topology
// is fixed after initialization. Gains/force limits/flags were enabled once.
__global__ void motorKernel(int count, float t, float yaw, float scale, const float* q, joint::b4_GpuGenericConstraint* joints)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    int axis = i % 8;
    float target;
    if (axis < 6)
    {
        float hover = q[axis], pick = q[6+axis];
        float value = t < 3.3f ? hover+(pick-hover)*smooth((t-.7f)/1.8f)
                              : pick+(hover-pick)*smooth((t-3.3f)/1.7f);
        target = value-hover;
        if (axis == 0) target += yaw;   // base rotation added on top of the pick script
    }
    else
    {
        float opening = .025f*scale*(1.f-smooth((t-2.5f)/.65f));
        target = axis == 6 ? opening : -opening;
    }
    joints[i].m_motor.x = target;
    joints[i].m_motor.y = 0.f;
}
__global__ void filterKernel(int count, b4_cuContact4Data* contacts, const int* masks)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto& c = contacts[i];
    int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
    if (!(masks[2*a] & masks[2*b+1]) || !(masks[2*b] & masks[2*a+1]))
        c.m_worldNormalOnB.w = 0.f;
}
__global__ void transformKernel(int count, const b4_cuRigidBodyData_t* bodies, const int* indices,
                                float4* positions, float4* orientations)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto& b = bodies[indices[i]];
    positions[i] = make_float4(b.m_pos.x, b.m_pos.y, b.m_pos.z, 1.f);
    orientations[i] = make_float4(b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w);
}
}
void motors(int n, float t, const float* q, void* joints, cudaStream_t stream, float yaw, float scale)
{
    if (n) B4_LAUNCH(motorKernel, (n+255)/256,256,0,stream)(n,t,yaw,scale,q,static_cast<joint::b4_GpuGenericConstraint*>(joints));
}
void filter(int n, void* contacts, const int* masks, cudaStream_t stream)
{
    if (n) B4_LAUNCH(filterKernel, (n+255)/256,256,0,stream)(n,static_cast<b4_cuContact4Data*>(contacts),masks);
}
void transforms(int n, const void* bodies, const int* indices, void* p, void* q, cudaStream_t stream)
{
    if (n) B4_LAUNCH(transformKernel, (n+255)/256,256,0,stream)(n,static_cast<const b4_cuRigidBodyData_t*>(bodies),indices,
                                                      static_cast<float4*>(p),static_cast<float4*>(q));
}
}}

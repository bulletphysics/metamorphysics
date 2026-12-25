#ifndef B4_CPU
#include <cub/device/device_select.cuh>
#endif
#include "cloth_cuda.h"
#include "bullet4/shared/narrowphase_prelude.h"
#include "bullet4/shared/contact4_data.h"
#include "bullet4/shared/solver_grid.h"
#include "bullet4/shared/rigid_body_data.h"
#include <climits>
#include <stdexcept>
#include "bullet4/shared/launch.h"

namespace b4_cuda { namespace cloth {
namespace {
using namespace narrowphase;

struct V3
{
    float x, y, z;
};
__host__ __device__ V3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ V3 xyzf(float4 f) { return {f.x, f.y, f.z}; }
__device__ float4 pf4(V3 a, float w = 0.f) { return make_float4(a.x, a.y, a.z, w); }
__device__ V3 operator+(V3 a, V3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ V3 operator-(V3 a, V3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ V3 operator*(V3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
__device__ float dot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ V3 cross(V3 a, V3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
__device__ V3 normalized(V3 a, V3 fallback)
{
    float l2 = dot(a, a);
    return l2 > 1e-24f ? a * rsqrtf(l2) : fallback;
}
__device__ V3 xyz(const b4_cuFloat4& f) { return {f.x, f.y, f.z}; }
__device__ b4_cuFloat4 f4(V3 a, float w = 0.f) { return b4_cuMakeFloat4(a.x, a.y, a.z, w); }

__global__ void updateHullsKernel(int count, const int4* triangles, const int* vertexMap, BodyData* bodies,
                                  const btCollidableGpu* collidables, ConvexPolyhedronCL* polyhedra,
                                  b4_cuFloat4* vertices, btGpuFace* faces, const int* indices, b4_cuFloat4* edges,
                                  btAabbCL* aabbs, float halfThickness)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int4 tri = triangles[t];
    const V3 corner[3] = {xyz(bodies[tri.x].m_pos), xyz(bodies[tri.y].m_pos), xyz(bodies[tri.z].m_pos)};
    const V3 centre = (corner[0] + corner[1] + corner[2]) * (1.f/3.f);
    const V3 n = normalized(cross(corner[1]-corner[0], corner[2]-corner[0]), v3(0.f, 1.f, 0.f));

    // The hull body follows the triangle: it is static, so it is only ever moved here.
    BodyData& body = bodies[tri.w];
    body.m_pos = f4(centre, body.m_pos.w);
    body.m_quat = b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f);
    body.m_linVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    body.m_angVel = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);

    const int collidable = body.m_collidableIdx;
    ConvexPolyhedronCL& poly = polyhedra[collidables[collidable].m_shapeIndex];
    b4_cuFloat4* local = vertices + poly.m_vertexOffset;
    V3 lo = v3(1e30f, 1e30f, 1e30f), hi = v3(-1e30f, -1e30f, -1e30f);
    for (int k = 0; k < poly.m_numVertices; ++k)
    {
        const int code = vertexMap[8*t + k];
        const V3 p = (corner[code >> 1] - centre) + n * ((code & 1) ? halfThickness : -halfThickness);
        local[k] = f4(p);
        lo = v3(fminf(lo.x, p.x), fminf(lo.y, p.y), fminf(lo.z, p.z));
        hi = v3(fmaxf(hi.x, p.x), fmaxf(hi.y, p.y), fmaxf(hi.z, p.z));
    }
    // Every face of the (fixed) topology: plane from the polygon's own vertices, oriented away from the centre
    // (the origin: the corners average to the centroid and the two sides cancel).
    for (int f = 0; f < poly.m_numFaces; ++f)
    {
        btGpuFace& face = faces[poly.m_faceOffset + f];
        const int* index = indices + face.m_indexOffset;
        V3 normal = v3(0.f, 0.f, 0.f), mean = v3(0.f, 0.f, 0.f);
        for (int i = 0; i < face.m_numIndices; ++i)
        {
            const V3 a = xyz(local[index[i]]), b = xyz(local[index[(i+1) % face.m_numIndices]]);
            normal = normal + v3((a.y-b.y)*(a.z+b.z), (a.z-b.z)*(a.x+b.x), (a.x-b.x)*(a.y+b.y));   // Newell
            mean = mean + a;
        }
        mean = mean * (1.f / face.m_numIndices);
        normal = normalized(normal, n);
        if (dot(normal, mean) < 0.f) normal = normal * -1.f;
        face.m_plane = b4_cuMakeFloat4(normal.x, normal.y, normal.z, -dot(normal, mean));
    }
    // Unique edge directions of the slab: the three triangle edges and the normal.
    const V3 direction[4] = {normalized(corner[1]-corner[0], n), normalized(corner[2]-corner[1], n),
                             normalized(corner[0]-corner[2], n), n};
    for (int e = 0; e < poly.m_numUniqueEdges; ++e) edges[poly.m_uniqueEdgesOffset + e] = f4(direction[e < 4 ? e : 3]);

    poly.m_localCenter = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    poly.mC = f4(hi + lo);
    poly.mE = f4(hi - lo);
    poly.m_extents = f4((hi - lo) * 0.5f);
    poly.m_radius = halfThickness;
    // Local AABB (xyz only: the w lanes hold indices).
    btAabbCL& box = aabbs[collidable];
    box.m_min.x = lo.x; box.m_min.y = lo.y; box.m_min.z = lo.z;
    box.m_max.x = hi.x; box.m_max.y = hi.y; box.m_max.z = hi.z;
}

__global__ void updateSurfaceKernel(int nx, int ny, const int* gridBodies, const BodyData* bodies, float* vertices,
                                    long long firstVertex)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nx*ny) return;
    const int i = k % nx, j = k / nx;
    auto at = [&](int ii, int jj) {
        return xyz(bodies[gridBodies[min(max(jj, 0), ny-1)*nx + min(max(ii, 0), nx-1)]].m_pos);
    };
    const V3 p = at(i, j);
    // Central differences along the grid; pointing up when the cloth lies flat with x to the right, z towards the viewer.
    const V3 n = normalized(cross(at(i, j+1) - at(i, j-1), at(i+1, j) - at(i-1, j)), v3(0.f, 1.f, 0.f));
    const float u = i / float(nx > 1 ? nx-1 : 1), w = j / float(ny > 1 ? ny-1 : 1);
    for (int side = 0; side < 2; ++side)
    {
        float* out = vertices + 9*(firstVertex + side*nx*ny + k);
        const float s = side ? -1.f : 1.f;
        out[0] = p.x; out[1] = p.y; out[2] = p.z; out[3] = 0.f;
        out[4] = s*n.x; out[5] = s*n.y; out[6] = s*n.z;
        out[7] = u; out[8] = w;
    }
}

// --- two-way sphere-triangle contacts --------------------------------------------------------------------------

__device__ bool isStatic(const BodyData* bodies, int b) { return bodies[b].m_invMass == 0.f; }

// Only a triangle's own three corners are incident. A different vertex of
// the very same sheet still has to collide with the triangle during a fold.
// A pair with an SDF body (owner SDF_BODY) is the SDF collider's: sdfPairs
// selects those (not with a triangle hull, which has no SDF shape), and the
// narrowphase's selection leaves them out.
__host__ __device__ bool keepRecord(int4 pair, const int4* owners, bool sdfPairs)
{
    // MMP pair filtering replaces rejected pairs with (skipBody, skipBody).
    // A sphere collides with itself in the primitive narrowphase. Discard
    // these tombstones here so they never consume manifold storage.
    if (pair.x == pair.y) return false;
    const int4 a = owners[pair.x], b = owners[pair.y];
    const bool sdf = a.x == SDF_BODY || b.x == SDF_BODY;
    if (sdfPairs) return sdf;
    if (sdf) return false;
    if (a.x >= 0 && b.x >= 0) return false;
    if (a.x >= 0) return pair.y != a.x && pair.y != a.y && pair.y != a.z;
    if (b.x >= 0) return pair.x != b.x && pair.x != b.y && pair.x != b.z;
    return true;
}
__host__ __device__ bool keepRecord(const b4_cuContact4Data& contact, const int4*, bool)
{
    return contact.m_worldNormalOnB.w > 0.f;
}

#ifndef B4_CPU
template<class T>
__global__ void markRecords(int slots, const int* liveCount, const T* input, const int4* owners, unsigned char* flags,
                            bool sdfPairs)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < slots) flags[i] = (!liveCount || i < *liveCount) && keepRecord(input[i], owners, sdfPairs);
}
#endif

template<class T>
size_t selectRecords(int slots, const int* liveCount, const void* input, void* output, int* selected,
                     const int* ownerTable, unsigned char* flags, void* scratch, size_t bytes, cudaStream_t stream,
                     bool sdfPairs = false)
{
    const auto* in = static_cast<const T*>(input);
    auto* out = static_cast<T*>(output);
    const auto* owners = reinterpret_cast<const int4*>(ownerTable);
#ifdef B4_CPU
    if (!scratch) return 1;
    int n = 0;
    const int count = liveCount ? *liveCount : slots;
    if (count > slots) throw std::runtime_error("Cloth record capacity exceeded");
    for (int i = 0; i < count; ++i)
        if (keepRecord(in[i], owners, sdfPairs)) out[n++] = in[i];
    *selected = n;
#else
    if (scratch)
        markRecords<<<(slots+255)/256, 256, 0, stream>>>(slots, liveCount, in, owners, flags, sdfPairs);
    auto status = cub::DeviceSelect::Flagged(scratch, bytes, in, flags, out, selected, slots, stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
    return bytes;
}

// Appends src[0, *srcCount) (srcCount null: srcSlots of them) to dst after its *dstCount records; one thread a
// source slot, so the launch covers srcSlots and no count leaves the device. The count is raised afterwards
// (appendCountKernel), in stream order, so every copy reads the old one.
__global__ void appendKernel(b4_cuContact4Data* dst, const int* dstCount, int dstCapacity,
                             const b4_cuContact4Data* src, const int* srcCount, int srcSlots)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int n = srcCount ? min(*srcCount, srcSlots) : srcSlots;
    if (i >= n) return;
    const int slot = *dstCount + i;
#ifndef B4_CPU
    if (slot >= dstCapacity) __trap();      // the merged contact buffer is too small
#endif
    if (slot < dstCapacity) dst[slot] = src[i];
}
__global__ void appendCountKernel(int* dstCount, int dstCapacity, const int* srcCount, int srcSlots)
{
    if (blockIdx.x*blockDim.x + threadIdx.x) return;
    const int n = srcCount ? min(*srcCount, srcSlots) : srcSlots;
    *dstCount = min(*dstCount + n, dstCapacity);
}

// (The SDF collider's contacts of an SDF object with a triangle hull - cloth.py's SdfObject - are collected too, after
// the narrowphase's: the object is a rigid body.)
// Every contact the narrowphase found that involves a triangle hull is taken out of the pipeline's solver: the
// ones that must not exist (a hull and its own vertex, two hulls) are dropped, and every sphere-hull contact is
// copied into the cloth contact list - with the contact point as barycentric weights on the triangle - to be
// solved against the sphere *and* the triangle's three vertex spheres. Two static bodies are dropped too.
__global__ void collectKernel(int count, b4_cuContact4Data* contacts, const BodyData* bodies, const int4* owners,
                              ClothContact* out, int* outCount, int capacity, const int* liveCount)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (liveCount)
    {
#ifndef B4_CPU
        if (!i && *liveCount > count) __trap(); // fixed capture capacity exceeded
#endif
        if (i >= *liveCount) return;
    }
    if (i >= count) return;
    b4_cuContact4Data& c = contacts[i];
    const int a = abs(c.m_bodyAPtrAndSignBit), b = abs(c.m_bodyBPtrAndSignBit);
    const int4 oa = owners[a], ob = owners[b];
    const bool hullA = oa.x >= 0, hullB = ob.x >= 0;
    bool drop = isStatic(bodies, a) && isStatic(bodies, b) && !(hullA != hullB);
    if (hullA || hullB)
    {
        drop = true;                                         // the cloth solver owns every hull contact
        const int sphere = hullA ? b : a;
        const int4 o = hullA ? oa : ob;
        const bool own = sphere == o.x || sphere == o.y || sphere == o.z;
        // Another cloth's vertex sphere is a point contact; any other body (owner x == -1) a rigid body, solved
        // with its rotation, one contact per manifold point.
        const int kind = hullA ? ob.x : oa.x;
        const bool rigid = (kind == -1 || kind == SDF_BODY) && !isStatic(bodies, sphere);
        const int points = rigid ? min(4, (int)c.m_worldNormalOnB.w) : 1;
        for (int pt = 0; !(hullA && hullB) && !own && c.m_worldNormalOnB.w > 0.f && pt < points; ++pt)
        {
            // worldNormalOnB is B's outward normal: out of the hull if B is the hull.
            V3 n = normalized(xyz(c.m_worldNormalOnB), v3(0.f, 1.f, 0.f));
            if (hullA) n = n * -1.f;
            const V3 q = xyz(c.m_worldPosB[pt]);
            const float depth = -c.m_worldPosB[pt].w;
            // Barycentric weights of the contact point, projected onto the triangle's plane and clamped inside.
            const V3 p0 = xyz(bodies[o.x].m_pos), p1 = xyz(bodies[o.y].m_pos), p2 = xyz(bodies[o.z].m_pos);
            const V3 e0 = p1 - p0, e1 = p2 - p0, d = q - p0;
            const float d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1), d20 = dot(d, e0), d21 = dot(d, e1);
            const float den = d00*d11 - d01*d01;
            float u = den > 1e-12f ? (d11*d20 - d01*d21) / den : 1.f/3.f;
            float v = den > 1e-12f ? (d00*d21 - d01*d20) / den : 1.f/3.f;
            float w0 = fmaxf(0.f, 1.f - u - v), w1 = fmaxf(0.f, u), w2 = fmaxf(0.f, v);
            const float sum = w0 + w1 + w2;
            w0 /= sum; w1 /= sum; w2 /= sum;
            const int slot = atomicAdd(outCount, 1);
            if (slot < capacity)
            {
                ClothContact& k = out[slot];
                k.sphere = sphere; k.v0 = o.x; k.v1 = o.y; k.v2 = o.z;
                k.color = -1;
                const V3 t1 = normalized(fabsf(n.x) < 0.7f ? cross(n, v3(1.f, 0.f, 0.f)) : cross(n, v3(0.f, 1.f, 0.f)), v3(1.f, 0.f, 0.f));
                const V3 t2 = cross(n, t1);
                k.normal = pf4(n, depth); k.tangent1 = pf4(t1); k.tangent2 = pf4(t2);
                k.weights = make_float4(w0, w1, w2, 0.f);
                k.impulse = make_float4(0.f, 0.f, 0.f, 0.f);
                k.lever = rigid ? pf4(q - xyz(bodies[sphere].m_pos), 1.f) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }
    if (drop)
    {
        // Disabled, and with nothing left that could poison the solver (a vertex sphere on its own triangle's
        // corner has a zero-length normal).
        c.m_worldNormalOnB = b4_cuMakeFloat4(0.f, 1.f, 0.f, 0.f);
        for (int k = 0; k < 4; ++k) c.m_worldPosB[k] = b4_cuMakeFloat4(0.f, 0.f, 0.f, 0.f);
    }
}

// Graph colouring by repeated maximal independent sets: in pass p every uncoloured contact claims its dynamic
// bodies with atomicMin on its index, and the contacts that hold all of their claims take colour p. A colour is
// then a set of contacts that share no dynamic body, solved in parallel without atomics.
__device__ int bodyOf(const ClothContact& k, int j) { return j == 0 ? k.sphere : j == 1 ? k.v0 : j == 2 ? k.v1 : k.v2; }

__global__ void claimKernel(const int* countPtr, int capacity, const ClothContact* cc, const BodyData* bodies, int* owner)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= min(*countPtr, capacity) || cc[i].color != -1) return;
    for (int j = 0; j < 4; ++j)
    {
        const int b = bodyOf(cc[i], j);
        if (!isStatic(bodies, b)) atomicMin(owner + b, i);
    }
}

__global__ void decideKernel(const int* countPtr, int capacity, ClothContact* cc, const BodyData* bodies,
                             const int* owner, int color)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= min(*countPtr, capacity) || cc[i].color != -1) return;
    for (int j = 0; j < 4; ++j)
    {
        const int b = bodyOf(cc[i], j);
        if (!isStatic(bodies, b) && owner[b] != i) return;
    }
    cc[i].color = color;
}

__device__ V3 velocity(const BodyData* bodies, int b, V3 gravityDt)
{
    // The pipeline adds gravity at the start of its step: solve against the velocity it will integrate.
    return isStatic(bodies, b) ? v3(0.f, 0.f, 0.f) : xyz(bodies[b].m_linVel) + gravityDt;
}

__device__ void push(BodyData* bodies, int b, V3 dv, bool atomic)
{
    if (isStatic(bodies, b)) return;
    float4* v = reinterpret_cast<float4*>(&bodies[b].m_linVel);
    if (atomic)
    {
        atomicAdd(&v->x, dv.x); atomicAdd(&v->y, dv.y); atomicAdd(&v->z, dv.z);
    }
    else
    {
        v->x += dv.x; v->y += dv.y; v->z += dv.z;
    }
}

// One sequential-impulse iteration over the contacts of one colour. The constraint is on the relative velocity of
// the sphere and the triangle point under it, v_s - sum(w_i v_i); its impulse goes to the sphere and, spread by
// the barycentric weights, the opposite way to the triangle's three vertices. Uncoloured leftovers (colour ==
// `leftover`) are solved with atomics.
__device__ V3 mulRows(const b4_cuFloat4* row, V3 v) { return v3(dot(xyz(row[0]), v), dot(xyz(row[1]), v), dot(xyz(row[2]), v)); }

__device__ void solveContact(ClothContact& k, BodyData* bodies, const ClothSolverParams& params, V3 gravityDt, float dt,
                             bool atomic)
{
    const int body[4] = {k.sphere, k.v0, k.v1, k.v2};
    const float weight[4] = {1.f, -k.weights.x, -k.weights.y, -k.weights.z};
    // A rigid body touches the triangle at a lever arm r: its point moves with v + w x r, and an impulse there also
    // turns it. Spheres and the triangle's vertices are points.
    const bool turns = k.lever.w > 0.f && params.inertias && !isStatic(bodies, k.sphere);
    const V3 r = xyzf(k.lever);
    const b4_cuFloat4* invI = turns ? static_cast<const b4_cuInertiaData*>(params.inertias)[k.sphere].m_invInertiaWorld.m_row : nullptr;
    float linear = 0.f;
    for (int j = 0; j < 4; ++j) linear += weight[j]*weight[j]*bodies[body[j]].m_invMass;
    auto mass = [&](V3 d) {                                   // effective mass along direction d
        float inv = linear;
        if (turns) { const V3 rd = cross(r, d); inv += dot(rd, mulRows(invI, rd)); }
        return inv > 0.f ? 1.f / inv : 0.f;
    };
    auto relative = [&]() {
        V3 v = v3(0.f, 0.f, 0.f);
        for (int j = 0; j < 4; ++j) v = v + velocity(bodies, body[j], gravityDt) * weight[j];
        if (turns) v = v + cross(xyz(bodies[k.sphere].m_angVel), r);
        return v;
    };
    auto apply = [&](V3 impulse) {
        for (int j = 0; j < 4; ++j) push(bodies, body[j], impulse * (weight[j]*bodies[body[j]].m_invMass), atomic);
        if (turns)
        {
            const V3 dw = mulRows(invI, cross(r, impulse));
            float4* w = reinterpret_cast<float4*>(&bodies[k.sphere].m_angVel);
            if (atomic) { atomicAdd(&w->x, dw.x); atomicAdd(&w->y, dw.y); atomicAdd(&w->z, dw.z); }
            else { w->x += dw.x; w->y += dw.y; w->z += dw.z; }
        }
    };
    const V3 n = xyzf(k.normal);
    const float Kn = mass(n);
    if (Kn <= 0.f) return;
    const float depth = k.normal.w;
    // Normal: no approach, plus a capped push-out of the penetration beyond the slop.
    const float target = fminf(params.maxPushSpeed, params.positionFactor * fmaxf(depth - params.slop, 0.f) / dt);
    const float lambda = fmaxf(k.impulse.x + (target - dot(relative(), n)) * Kn, 0.f);
    apply(n * (lambda - k.impulse.x));
    k.impulse.x = lambda;
    // Friction: both tangents, the accumulated impulse clamped to the Coulomb disc.
    const V3 t1 = xyzf(k.tangent1), t2 = xyzf(k.tangent2);
    const V3 v = relative();
    float f1 = k.impulse.y - dot(v, t1) * mass(t1), f2 = k.impulse.z - dot(v, t2) * mass(t2);
    const float limit = params.friction * lambda, length = sqrtf(f1*f1 + f2*f2);
    if (length > limit) { f1 *= limit / length; f2 *= limit / length; }
    apply(t1 * (f1 - k.impulse.y) + t2 * (f2 - k.impulse.z));
    k.impulse.y = f1; k.impulse.z = f2;
}

// One sequential-impulse iteration over the contacts of one colour. The constraint is on the relative velocity of
// the sphere and the triangle point under it, v_s - sum(w_i v_i); its impulse goes to the sphere and, spread by
// the barycentric weights, the opposite way to the triangle's three vertices. Uncoloured leftovers (colour ==
// `leftover`) are solved with atomics.
__global__ void solveKernel(const int* countPtr, int capacity, ClothContact* cc, BodyData* bodies, int color, int leftover,
                            ClothSolverParams params, V3 gravityDt, float dt)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= min(*countPtr, capacity)) return;
    ClothContact& k = cc[i];
    const bool atomic = k.color == -1 || k.color >= leftover;
    if (atomic ? color != leftover : k.color != color) return;
    solveContact(k, bodies, params, gravityDt, dt, atomic);
}

// --- the same contacts on the pipeline's cell batching ----------------------------------------------------------

// A scheduling record per contact for b4_SolverCUDA::sortAndBatch, as the joints use it: the four bodies (static ones
// as -1; the third and fourth in m_unused1/m_unused2, which the batcher reads with extraBodies), the contact index in
// m_childIndexA, and as sort key the cell of the lowest corner of its bodies' cells. A contact whose bodies are more
// than one cell apart on an axis goes to the extra overflow cell, solved on its own.
__global__ void cellKeysKernel(int sortSize, const int* countPtr, int capacity, const ClothContact* cc,
                               const BodyData* bodies, float scale, b4_cuInt4 split, b4_cuContact4Data* records,
                               b4_cuInt2* keys)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= sortSize) return;
    keys[i].x = -1; keys[i].y = i;
    if (i >= min(*countPtr, capacity)) return;
    const ClothContact& k = cc[i];
    const int body[4] = {k.sphere, k.v0, k.v1, k.v2};
    int id[4];
    int lo[3] = {INT_MAX, INT_MAX, INT_MAX}, hi[3] = {INT_MIN, INT_MIN, INT_MIN};
    for (int j = 0; j < 4; ++j)
    {
        const bool fixed = isStatic(bodies, body[j]);
        id[j] = fixed ? -1 : body[j];
        if (fixed) continue;
        const b4_cuInt4 c = b4_cuSolverGridCoordinates(bodies[body[j]].m_pos, scale);
        lo[0] = min(lo[0], c.x); lo[1] = min(lo[1], c.y); lo[2] = min(lo[2], c.z);
        hi[0] = max(hi[0], c.x); hi[1] = max(hi[1], c.y); hi[2] = max(hi[2], c.z);
    }
    b4_cuContact4Data record = {};
    record.m_bodyAPtrAndSignBit = id[0];
    record.m_bodyBPtrAndSignBit = id[1];
    record.m_unused1 = id[2];
    record.m_unused2 = id[3];
    record.m_childIndexA = i;
    records[i] = record;
    int cell = split.x * split.y * split.z;
    if (lo[0] == INT_MAX)
        cell = 0;                                                                   // all static: never solved anyway
    else if (hi[0] - lo[0] <= 1 && hi[1] - lo[1] <= 1 && hi[2] - lo[2] <= 1)
        cell = (lo[0] & (split.x-1)) + (lo[1] & (split.y-1)) * split.x + (lo[2] & (split.z-1)) * split.x * split.y;
    keys[i].x = cell;
}

// One warp per cell of a checkerboard colour (colour 8: the overflow cell), walking the cell's batches in order -
// the pipeline's joint/contact cell solve, with the cloth contact as the constraint.
__global__ void solveCellsKernel(ClothContact* cc, BodyData* bodies, const b4_cuContact4Data* records,
                                 const unsigned int* counts, const unsigned int* offsets, const int* batches,
                                 b4_cuInt4 split, int colour, ClothSolverParams params, V3 gravityDt, float dt)
{
    int cell = split.x * split.y * split.z;
    if (colour < 8)
    {
        const int group = blockIdx.x;
        const int z = (group / (split.x * split.y / 4)) * 2 + ((colour & 4) >> 2);
        const int rem = group % (split.x * split.y / 4);
        const int y = (rem / (split.x / 2)) * 2 + ((colour & 2) >> 1);
        const int x = (rem % (split.x / 2)) * 2 + (colour & 1);
        cell = x + y * split.x + z * split.x * split.y;
    }
    const int end = offsets[cell] + counts[cell];
    int index = offsets[cell] + threadIdx.x;
    for (int batch = 0; batch < batches[cell]; ++batch)
    {
        for (; index < end && records[index].m_batchIdx == batch; index += 32)
            solveContact(cc[records[index].m_childIndexA], bodies, params, gravityDt, dt, false);
        __syncwarp();
    }
}
}  // namespace

void updateHulls(int count, const int* triangles, const int* vertexMap, void* bodies, const ShapePools& pools,
                 float halfThickness, cudaStream_t stream)
{
    if (count <= 0) return;
    B4_LAUNCH(updateHullsKernel, (count+127)/128, 128, 0, stream)(
        count, reinterpret_cast<const int4*>(triangles), vertexMap, static_cast<BodyData*>(bodies),
        static_cast<const btCollidableGpu*>(pools.collidables), static_cast<ConvexPolyhedronCL*>(pools.polyhedra),
        static_cast<b4_cuFloat4*>(pools.vertices), static_cast<btGpuFace*>(pools.faces), pools.indices,
        static_cast<b4_cuFloat4*>(pools.edges), static_cast<btAabbCL*>(pools.aabbs), halfThickness);
}

size_t compact(int slots, const int* liveCount, const void* input, void* output, int* selected,
               const int* owners, unsigned char* flags, void* scratch, size_t bytes, cudaStream_t stream, bool sdfPairs)
{
    if (owners)
        return selectRecords<int4>(slots, liveCount, input, output, selected, owners, flags, scratch, bytes, stream,
                                   sdfPairs);
    return selectRecords<b4_cuContact4Data>(slots, liveCount, input, output, selected, nullptr, flags, scratch, bytes, stream);
}

void appendContacts(void* dst, int* dstCount, int dstCapacity, const void* src, const int* srcCount, int srcSlots,
                    cudaStream_t stream)
{
    if (srcSlots <= 0) return;
    B4_LAUNCH(appendKernel, (srcSlots+255)/256, 256, 0, stream)(static_cast<b4_cuContact4Data*>(dst), dstCount,
        dstCapacity, static_cast<const b4_cuContact4Data*>(src), srcCount, srcSlots);
    B4_LAUNCH(appendCountKernel, 1, 1, 0, stream)(dstCount, dstCapacity, srcCount, srcSlots);
}

void collectContacts(int count, void* contacts, const void* bodies, const int* owners, void* clothContacts,
                     int* clothCount, int capacity, cudaStream_t stream, const int* liveCount, bool append)
{
    if (!append) cudaMemsetAsync(clothCount, 0, sizeof(int), stream);
    if (count <= 0) return;
    B4_LAUNCH(collectKernel, (count+255)/256, 256, 0, stream)(count, static_cast<b4_cuContact4Data*>(contacts),
        static_cast<const BodyData*>(bodies), reinterpret_cast<const int4*>(owners),
        static_cast<ClothContact*>(clothContacts), clothCount, capacity, liveCount);
}

void solveContacts(void* clothContacts, const int* clothCount, int capacity, void* bodies, int numBodies, int* owner,
                   const ClothSolverParams& params, float gx, float gy, float gz, float dt, cudaStream_t stream)
{
    if (capacity <= 0) return;
    auto* cc = static_cast<ClothContact*>(clothContacts);
    auto* b = static_cast<BodyData*>(bodies);
    const int blocks = (capacity+127)/128;
    // The launches cover the capacity and read the real count on the device: no count leaves the GPU.
    for (int color = 0; color < params.colors; ++color)
    {
        cudaMemsetAsync(owner, 0x7f, sizeof(int)*numBodies, stream);
        B4_LAUNCH(claimKernel, blocks, 128, 0, stream)(clothCount, capacity, cc, b, owner);
        B4_LAUNCH(decideKernel, blocks, 128, 0, stream)(clothCount, capacity, cc, b, owner, color);
    }
    const V3 gravityDt = v3(gx*dt, gy*dt, gz*dt);
    for (int it = 0; it < params.iterations; ++it)
        for (int color = 0; color <= params.colors; ++color)
            B4_LAUNCH(solveKernel, blocks, 128, 0, stream)(clothCount, capacity, cc, b, color, params.colors, params, gravityDt, dt);
}

void cellKeys(int sortSize, const int* clothCount, int capacity, const void* clothContacts, const void* bodies,
              float cellSize, int4 split, void* records, void* keys, cudaStream_t stream)
{
    b4_cuInt4 g; g.x = split.x; g.y = split.y; g.z = split.z; g.w = 0;
    B4_LAUNCH(cellKeysKernel, (sortSize+127)/128, 128, 0, stream)(sortSize, clothCount, capacity,
        static_cast<const ClothContact*>(clothContacts), static_cast<const BodyData*>(bodies), 1.f / cellSize, g,
        static_cast<b4_cuContact4Data*>(records), static_cast<b4_cuInt2*>(keys));
}

void solveCells(void* clothContacts, void* bodies, const void* records, const unsigned int* counts,
                const unsigned int* offsets, const int* batches, int4 split, const ClothSolverParams& params,
                float gx, float gy, float gz, float dt, cudaStream_t stream)
{
    b4_cuInt4 g; g.x = split.x; g.y = split.y; g.z = split.z; g.w = 0;
    const int numCells = split.x * split.y * split.z;
    const V3 gravityDt = v3(gx*dt, gy*dt, gz*dt);
    for (int it = 0; it < params.iterations; ++it)
        for (int colour = 0; colour <= 8; ++colour)
            B4_LAUNCH_COOP(solveCellsKernel, colour == 8 ? 1 : numCells / 8, 32, 0, stream)(
                static_cast<ClothContact*>(clothContacts), static_cast<BodyData*>(bodies),
                static_cast<const b4_cuContact4Data*>(records), counts, offsets, batches, g, colour, params, gravityDt, dt);
}

void updateSurface(int nx, int ny, const int* gridBodies, const void* bodies, float* vertices, long long firstVertex,
                   cudaStream_t stream)
{
    const int n = nx*ny;
    if (n <= 0) return;
    B4_LAUNCH(updateSurfaceKernel, (n+127)/128, 128, 0, stream)(nx, ny, gridBodies, static_cast<const BodyData*>(bodies),
                                                          vertices, firstVertex);
}
}}

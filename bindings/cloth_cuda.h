// GPU stages for cloth.py: the convex triangle hulls that follow the cloth, the two-way sphere-triangle contact
// solver (graph-coloured), and the render surface. Nothing here reads data back.
#ifndef B4_CLOTH_CUDA_H
#define B4_CLOTH_CUDA_H
#include <cuda_runtime.h>
namespace b4_cuda { namespace cloth {

// Device pointers of the narrowphase's shape pools (World.narrowphase_ptrs).
struct ShapePools
{
	const void* collidables;   // b4_Collidable[]
	void* polyhedra;           // b4_ConvexPolyhedronData[]
	void* vertices;            // b4_Vector3[]  (float4)
	void* faces;               // b4_GpuFace[]
	const int* indices;        // int[]
	void* edges;               // b4_Vector3[]  (float4)
	void* aabbs;               // b4_Aabb[], local space, per collidable
};

// One thread per triangle. `triangles` is int4 (vertex body 0, 1, 2, hull body); `vertexMap` has 8 ints per
// triangle: for each of the hull's vertices, 2 * corner + (1 for the +normal side, 0 for the -normal side).
// Afterwards the hull body sits at the triangle's centroid and its shape is the triangle slab (corners
// +-halfThickness along the normal), with face planes, edge directions, centre, extents and local AABB.
void updateHulls(int count, const int* triangles, const int* vertexMap, void* bodies, const ShapePools& pools,
                 float halfThickness, cudaStream_t stream);

// A contact between a body and a cloth triangle, solved two-way (b4_ClothCUDA.cu). 112 bytes. The body is another
// cloth's vertex sphere (point contact, linear only) or any other rigid body (one entry per manifold point, with
// its lever arm, so the body also turns).
struct ClothContact
{
    int sphere, v0, v1, v2;     // the body (a sphere or a rigid body) and the triangle's three vertex spheres
    int color, pad0, pad1, pad2;
    float4 normal;              // out of the triangle, towards the sphere; w = penetration depth
    float4 tangent1, tangent2;
    float4 weights;             // barycentric weights of the contact point on the triangle
    float4 impulse;             // accumulated normal, tangent1, tangent2 impulse
    float4 lever;               // contact point relative to the body's centre; w = 1: include its rotation
};

struct ClothSolverParams
{
    int iterations = 4;         // sequential-impulse iterations per step
    int colors = 8;             // colouring passes; contacts left uncoloured are solved with atomics
    float positionFactor = 0.2f;  // fraction of the penetration (beyond slop) removed per step
    float slop = 0.005f;
    float maxPushSpeed = 2.f;
    float friction = 0.5f;
    const void* inertias = nullptr;   // b4_InertiaData[] (world inverse inertia), for rigid bodies that turn
};

// The owner code (owners[body].x) of a body the SDF collider collides (cloth.py's SdfObject): its pairs go to the
// collider, not to the narrowphase - with the triangle hulls too (TRIANGLE shapes), whose contacts collectContacts
// takes as it takes the narrowphase's. Other codes: a hull's first vertex sphere (>= 0), a cloth's vertex sphere
// (-2), any other body (-1).
constexpr int SDF_BODY = -3;

// Stable selection. With owners, filter the broadphase pairs: the narrowphase's (incident vertex-triangle pairs and
// pairs with an SDF body left out), or with sdfPairs the SDF collider's (the pairs with an SDF body). Without owners, keep only the active rigid manifolds left by collectContacts. A null scratch
// pointer queries the workspace size. liveCount is optional for exact counts.
size_t compact(int slots, const int* liveCount, const void* input, void* output, int* selected,
               const int* owners, unsigned char* flags, void* scratch, size_t bytes, cudaStream_t stream,
               bool sdfPairs = false);

// Appends the b4_Contact4 records src[0, *srcCount) to dst after its *dstCount ones and raises *dstCount (both
// counts on the device; srcCount null: srcSlots records). Traps if dst's dstCapacity would be exceeded.
void appendContacts(void* dst, int* dstCount, int dstCapacity, const void* src, const int* srcCount, int srcSlots,
                    cudaStream_t stream);

// Takes every hull contact out of the pipeline's contacts (see collectKernel) and appends the sphere-triangle ones
// to `clothContacts` (capacity entries; the count goes to *clothCount on the device). append: after the ones already
// there (the SDF collider's contacts, after the narrowphase's), instead of starting the list anew.
void collectContacts(int count, void* contacts, const void* bodies, const int* owners, void* clothContacts,
                     int* clothCount, int capacity, cudaStream_t stream, const int* liveCount = nullptr,
                     bool append = false);

// Colours the collected contacts (no two of a colour share a dynamic body) and runs the sequential-impulse
// iterations colour by colour, changing the linear velocities of spheres and triangle vertices before the
// pipeline's own step. `owner` is scratch, one int per body. Gravity is the pipeline's, dt its step.
void solveContacts(void* clothContacts, const int* clothCount, int capacity, void* bodies, int numBodies, int* owner,
                   const ClothSolverParams& params, float gx, float gy, float gz, float dt, cudaStream_t stream);

// The same contacts scheduled by the pipeline's own batching (b4_SolverCUDA::sortAndBatch): sorted into the solver
// grid's cells, graph-coloured inside each cell by CreateBatchesFast (with four bodies per record), and solved as
// eight checkerboard colours of cells plus an overflow cell, one warp per cell walking its batches.
class CellBatcher
{
public:
    CellBatcher(int capacity, int gridX, int gridY, int gridZ, float cellSize, cudaStream_t stream);
    ~CellBatcher();
    void solve(void* clothContacts, const int* clothCount, void* bodies, const ClothSolverParams& params,
               float gx, float gy, float gz, float dt);
private:
    struct Data;
    Data* m_data;
    cudaStream_t m_stream;
    CellBatcher(const CellBatcher&) = delete;
    CellBatcher& operator=(const CellBatcher&) = delete;
};

// Launches behind CellBatcher (cloth_cells.cpp): the scheduling records and cell keys, and the cell solve.
void cellKeys(int sortSize, const int* clothCount, int capacity, const void* clothContacts, const void* bodies,
              float cellSize, int4 split, void* records, void* keys, cudaStream_t stream);
void solveCells(void* clothContacts, void* bodies, const void* records, const unsigned int* counts,
                const unsigned int* offsets, const int* batches, int4 split, const ClothSolverParams& params,
                float gx, float gy, float gz, float dt, cudaStream_t stream);

// Writes a two-sided cloth surface into the renderer's shape vertex buffer: per grid vertex the position of its
// body and a smooth normal; the second layer (offset nx*ny) is the same surface with flipped normals.
void updateSurface(int nx, int ny, const int* gridBodies, const void* bodies, float* vertices,
                   long long firstVertex, cudaStream_t stream);
}}
#endif

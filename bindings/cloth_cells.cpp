// CellBatcher (b4_ClothCUDA.h): cloth contacts on the pipeline's own cell batching. Host code only - the Bullet host
// headers it needs do not mix with the CUDA device headers of b4_ClothCUDA.cu.
#include "cloth_cuda.h"
#include "bullet4/rigidbody/solver_cuda.h"
#include <stdexcept>

namespace b4_cuda { namespace cloth {

struct CellBatcher::Data
{
    b4_SolverCUDA solver;
    b4_CudaArray<b4_Contact4> records;
    float cellSize;
    int capacity;
    Data(int capacity, int x, int y, int z, float cellSize, cudaStream_t stream)
        : solver(capacity, stream), records(stream), cellSize(cellSize), capacity(capacity)
    {
        solver.setGridDimensions(x, y, z);
        solver.m_batchingMode = B4_BATCHING_PARALLEL;   // the in-cell colouring that takes four bodies
        solver.m_extraBodies = true;
    }
};

CellBatcher::CellBatcher(int capacity, int x, int y, int z, float cellSize, cudaStream_t stream)
    : m_data(nullptr), m_stream(stream)
{
    if (!(cellSize > 0.f) || capacity < 1) throw std::invalid_argument("positive capacity and cell size required");
    m_data = new Data(capacity, x, y, z, cellSize, stream);
}
CellBatcher::~CellBatcher() { delete m_data; }

void CellBatcher::solve(void* clothContacts, const int* clothCount, void* bodies, const ClothSolverParams& params,
                        float gx, float gy, float gz, float dt)
{
    Data& d = *m_data;
    b4_SolverCUDA& b = d.solver;
    const int capacity = d.capacity, numCells = b.getNumCells();
    const int sortSize = B4_NEXTMULTIPLEOF(capacity, 512);
    d.records.resize(capacity);
    b.m_sortDataBuffer->resize(sortSize);
    b.m_numConstraints->resize(numCells + 1);     // plus the overflow cell, as for joints
    b.m_offsets->resize(numCells + 1);
    const int4 split = make_int4(b.m_gridDimensions.x, b.m_gridDimensions.y, b.m_gridDimensions.z, 0);
    cellKeys(sortSize, clothCount, capacity, clothContacts, bodies, d.cellSize, split, d.records.getDeviceBuffer(),
             b.m_sortDataBuffer->getDeviceBuffer(), m_stream);
    // The pipeline's cell sort, prefix scan, reorder and in-cell graph colouring; the count stays on the device.
    b.sortAndBatch(&d.records, capacity, -1, clothCount, capacity);
    solveCells(clothContacts, bodies, b.m_contactBuffer2->getDeviceBuffer(), b.m_numConstraints->getDeviceBuffer(),
               b.m_offsets->getDeviceBuffer(), b.m_batchSizes.getDeviceBuffer(), split, params, gx, gy, gz, dt, m_stream);
}
}}

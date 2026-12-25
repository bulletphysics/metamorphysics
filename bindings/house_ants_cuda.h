/*
The kernels of house_ants.py, in CUDA: the default, --kernels cuda. The Warp
kernels in house_ants.py are the reference, kept as --kernels warp, and these
follow them line by line - the same formulas, in the same order, as Warp's
quat.h, mat.h and rand.h - so both run the same simulation.

Every function launches on the given stream and returns without waiting.
Arrays are device pointers in Warp's layouts: a vec3 is three floats, a quat
four, and 2D/3D arrays are row-major. Bodies are Bullet's b4_RigidBodyData
array, read and written in place.
*/
#ifndef B4_HOUSE_ANTS_CUDA_H
#define B4_HOUSE_ANTS_CUDA_H

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace b4_cuda
{
namespace ants
{
///	house_ants.py's constants, compiled in; the script checks they match.
struct Constants
{
	float scale;
	int tile, kSpots, exit, block, nb, reach, lookahead;
	float far;
	int bodyStride, bodyQuat, bodyLinVel, bodyAngVel, bodyInvMass;  // in floats
	int hingeRowsBytes;
};
Constants constants();

void relaxFields(int dim, const int* walkable, const float* cost, const float* src, float* dst, int* changed,
				 cudaStream_t stream);

void pdMotors(int numAnts, float* bodies, const int* parents, const int* children, const float* axes,
			  const float* refs, const float* moments, const float* targets, const float* velocities, float dt,
			  float kp, float kd, float limit, cudaStream_t stream);

void moverBounds(int n, const float* aabbs, int first, float* lowers, float* uppers, cudaStream_t stream);

///	Pairs of moving body first + i against the statics' BVH, then against the
///	movers after it. countPairs writes how many per mover; writePairs writes
///	them, b4_Int4 rows (a, b, -1, -1), from starts[i].
void countPairs(int n, int first, std::uintptr_t statics, std::uintptr_t movers, const float* lowers,
				const float* uppers, const int* owners, int* counts, cudaStream_t stream);
void writePairs(int n, int first, std::uintptr_t statics, std::uintptr_t movers, const float* lowers,
				const float* uppers, const int* owners, const int* starts, int* pairs, cudaStream_t stream);

void keepPairs(int n, const int* pairs, const int* owners, int* keep, cudaStream_t stream);
void compactPairs(int n, const int* pairs, const int* keep, const int* starts, int* kept, cudaStream_t stream);

///	starts = exclusive scan of counts[0, n); total[0] = their sum.
void scanTotal(const int* counts, int* starts, int* total, int n, cudaStream_t stream);

void navigate(int numAnts, const float* bodies, int firstAnt, const float* fields, const float* entry,
			  const float* spots, int dimX, int dimY, float roam, int flat, float dt, int* goalHouse, int* goalField,
			  const int* startHouse, unsigned* rng, float* pace, float* wander, float* stall, float* best,
			  int* bestField, int* visits, int* away, int* visited, float* lastXy, float* distance, float* minUp,
			  int* bad, float* speed, float* turn, cudaStream_t stream, float sceneScale = 1.f);

void gait(int numAnts, float t, float ramp, float dt, int first, const float* cadence, const float* phase,
		  const float* speed, const float* turn, const float* initial, float* last, float* targets, float* velocities,
		  int writeMotors, float* constraints, const int* constraint, int constraintStride, int motorLane, float gain,
		  float maxTorque, cudaStream_t stream);

void prepareAntJoints(int numJoints, const float* bodies, const int* parents, const int* children,
					  const float* pivotA, const float* pivotB, const float* axisA, const float* axisB,
					  const float* refs, const float* moments, const float* targets, const float* velocities,
					  float gain, float dt, float erp, void* rows, cudaStream_t stream);

void solveAntJoints(int numAnts, float* bodies, int first, const void* rows, int motors, float limit,
					int iterations, cudaStream_t stream);

void projectAntJoints(int numAnts, float* bodies, int first, const float* pivotA, const float* pivotB,
					  const float* axisA, const float* axisB, const float* moments, int iterations,
					  cudaStream_t stream);

void measure(int numJoints, const float* bodies, const int* parents, const int* children, const float* pivotA,
			 const float* pivotB, const float* axes, const float* refs, const float* last, int hasLast,
			 float* stats, cudaStream_t stream);

///	A linear BVH (Karras 2012) over n boxes, one per leaf, standing in for
///	wp.Bvh. Built on the GPU from Morton codes of the box centers; refit()
///	recomputes the bounds bottom-up for boxes that moved, rebuild() also
///	re-sorts. Queries visit children left first, so a query's results come
///	in the same order every run. id() is what countPairs/writePairs take.
class Bvh
{
public:
	Bvh(const float* lowers, const float* uppers, int n, cudaStream_t stream);
	~Bvh();
	Bvh(const Bvh&) = delete;
	Bvh& operator=(const Bvh&) = delete;

	void rebuild(cudaStream_t stream);
	void refit(cudaStream_t stream);
	std::uintptr_t id() const { return reinterpret_cast<std::uintptr_t>(m_nodes); }

private:
	const float* m_lowers;
	const float* m_uppers;
	int m_n;
	void* m_nodes = nullptr;
	int* m_parents = nullptr;
	int* m_flags = nullptr;
	unsigned long long* m_keys = nullptr;
	unsigned long long* m_sorted = nullptr;
	float* m_bounds = nullptr;
	void* m_temp = nullptr;
	size_t m_tempBytes = 0;
};

}  // namespace ants
}  // namespace b4_cuda

#endif  // B4_HOUSE_ANTS_CUDA_H

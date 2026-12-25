// The kernels of house_ants.py in CUDA; see b4_HouseAntsCUDA.h.
//
// Each kernel follows the Warp kernel of the same name in house_ants.py; read
// that one for the why. The small math library below copies Warp's (quat.h,
// mat.h, vec.h, rand.h) formula for formula, so both backends round alike.

#include "house_ants_cuda.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <cfloat>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "bullet4/shared/rigid_body_data.h"
#include "bullet4/shared/launch.h"

namespace b4_cuda
{
namespace ants
{
namespace
{
// house_ants.py's constants.
constexpr float SCALE = 0.1f;
constexpr int TILE = 512;
constexpr int K_SPOTS = 4;
constexpr int EXIT = 12 * K_SPOTS;
constexpr int BLOCK = 2;
constexpr int NB = TILE / BLOCK;
constexpr int REACH = 12 / BLOCK;
constexpr float FAR = 1.0e9f;
constexpr int LOOKAHEAD = 3;

constexpr int STRIDE = sizeof(b4_cuRigidBodyData) / 4;
constexpr int Q = offsetof(b4_cuRigidBodyData, m_quat) / 4;
constexpr int V = offsetof(b4_cuRigidBodyData, m_linVel) / 4;
constexpr int W = offsetof(b4_cuRigidBodyData, m_angVel) / 4;
constexpr int M = offsetof(b4_cuRigidBodyData, m_invMass) / 4;

constexpr int THREADS = 256;

void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string("house_ants: ") + what + ": " + cudaGetErrorString(e));
}

int blocks(int n) { return (n + THREADS - 1) / THREADS; }

#define LAUNCH(kernel, n, stream, ...)                                     \
	do                                                                     \
	{                                                                      \
		if ((n) > 0)                                                       \
			B4_LAUNCH(kernel, blocks(n), THREADS, 0, (stream))((n), __VA_ARGS__); \
		check(cudaGetLastError(), #kernel);                                \
	} while (0)

// --- Warp's math --------------------------------------------------------------

struct vec2
{
	float x, y;
};
struct vec3
{
	float x, y, z;
};
struct quat
{
	float x, y, z, w;
};
struct mat33
{
	float m[3][3];  // row major
};

__device__ inline float fmin_(float a, float b) { return fminf(a, b); }
__device__ inline float fmax_(float a, float b) { return fmaxf(a, b); }
__device__ inline float clampf(float x, float a, float b) { return fminf(fmaxf(a, x), b); }
__device__ inline int clampi(int x, int a, int b)
{
	const int lo = a > x ? a : x;
	return lo < b ? lo : b;
}

__device__ inline vec2 operator-(vec2 a, vec2 b) { return {a.x - b.x, a.y - b.y}; }
__device__ inline float length(vec2 a) { return sqrtf(a.x * a.x + a.y * a.y); }

__device__ inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline vec3 operator-(vec3 a) { return {-a.x, -a.y, -a.z}; }
__device__ inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline vec3 cross(vec3 a, vec3 b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ inline float length(vec3 a) { return sqrtf(dot(a, a)); }
__device__ inline vec3 normalize(vec3 a)
{
	const float l = sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
	if (l > 0.0f)
		return {a.x / l, a.y / l, a.z / l};
	return {0.0f, 0.0f, 0.0f};
}
__device__ inline vec3 cw_mul(vec3 a, vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

__device__ inline quat qmul(quat a, quat b)
{
	return {a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z, a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
			a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
__device__ inline quat qscale(quat a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
__device__ inline quat qinverse(quat q) { return {-q.x, -q.y, -q.z, q.w}; }
__device__ inline quat qnormalize(quat q)
{
	const float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	if (l > 0.0f)
	{
		const float inv = 1.0f / l;
		return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
	}
	return {0.0f, 0.0f, 0.0f, 1.0f};
}
__device__ inline vec3 rotate(quat q, vec3 x)
{
	const float c = (2.0f * q.w * q.w - 1.0f);
	const float d = 2.0f * (q.x * x.x + q.y * x.y + q.z * x.z);
	return {x.x * c + q.x * d + (q.y * x.z - q.z * x.y) * q.w * 2.0f,
			x.y * c + q.y * d + (q.z * x.x - q.x * x.z) * q.w * 2.0f,
			x.z * c + q.z * d + (q.x * x.y - q.y * x.x) * q.w * 2.0f};
}
__device__ inline vec3 rotate_inv(quat q, vec3 x)
{
	const float c = (2.0f * q.w * q.w - 1.0f);
	const float d = 2.0f * (q.x * x.x + q.y * x.y + q.z * x.z);
	return {x.x * c + q.x * d - (q.y * x.z - q.z * x.y) * q.w * 2.0f,
			x.y * c + q.y * d - (q.z * x.x - q.x * x.z) * q.w * 2.0f,
			x.z * c + q.z * d - (q.x * x.y - q.y * x.x) * q.w * 2.0f};
}

__device__ inline mat33 operator+(const mat33& a, const mat33& b)
{
	mat33 r;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			r.m[i][j] = a.m[i][j] + b.m[i][j];
	return r;
}
__device__ inline mat33 operator-(const mat33& a, const mat33& b)
{
	mat33 r;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			r.m[i][j] = a.m[i][j] - b.m[i][j];
	return r;
}
__device__ inline mat33 operator*(const mat33& a, float s)
{
	mat33 r;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			r.m[i][j] = a.m[i][j] * s;
	return r;
}
__device__ inline mat33 operator*(const mat33& a, const mat33& b)
{
	mat33 r;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
		{
			float sum = 0.0f;
			for (int k = 0; k < 3; k++)
				sum = fmaf(a.m[i][k], b.m[k][j], sum);
			r.m[i][j] = sum;
		}
	return r;
}
// Warp: the columns, scaled by b's components and summed in order.
__device__ inline vec3 operator*(const mat33& a, vec3 b)
{
	vec3 r = {a.m[0][0] * b.x, a.m[1][0] * b.x, a.m[2][0] * b.x};
	r = r + vec3{a.m[0][1] * b.y, a.m[1][1] * b.y, a.m[2][1] * b.y};
	r = r + vec3{a.m[0][2] * b.z, a.m[1][2] * b.z, a.m[2][2] * b.z};
	return r;
}
__device__ inline mat33 identity(float s)
{
	return {{{s, 0.0f, 0.0f}, {0.0f, s, 0.0f}, {0.0f, 0.0f, s}}};
}
__device__ inline mat33 diag(vec3 v)
{
	return {{{v.x, 0.0f, 0.0f}, {0.0f, v.y, 0.0f}, {0.0f, 0.0f, v.z}}};
}
__device__ inline mat33 transpose(const mat33& a)
{
	mat33 r;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			r.m[i][j] = a.m[j][i];
	return r;
}
__device__ inline mat33 skew(vec3 a)
{
	return {{{0.0f, -a.z, a.y}, {a.z, 0.0f, -a.x}, {-a.y, a.x, 0.0f}}};
}
__device__ inline mat33 from_cols(vec3 c1, vec3 c2, vec3 c3)
{
	return {{{c1.x, c2.x, c3.x}, {c1.y, c2.y, c3.y}, {c1.z, c2.z, c3.z}}};
}
__device__ inline mat33 quat_to_matrix(quat q)
{
	return from_cols(rotate(q, {1.0f, 0.0f, 0.0f}), rotate(q, {0.0f, 1.0f, 0.0f}), rotate(q, {0.0f, 0.0f, 1.0f}));
}
__device__ inline mat33 inverse(const mat33& a)
{
	const float(*m)[3] = a.m;
	const float det = dot({m[0][0], m[0][1], m[0][2]}, cross({m[1][0], m[1][1], m[1][2]}, {m[2][0], m[2][1], m[2][2]}));
	mat33 b = {};
	if (det == 0.0f)
		return b;
	b.m[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
	b.m[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
	b.m[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
	b.m[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
	b.m[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
	b.m[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
	b.m[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
	b.m[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
	b.m[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
	return b * (1.0f / det);
}

// Warp's rand.h: PCG hash, state updated in place.
__device__ inline unsigned rand_pcg(unsigned state)
{
	const unsigned b = state * 747796405u + 2891336453u;
	const unsigned c = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
	return (c >> 22u) ^ c;
}
__device__ inline int randi(unsigned& state, int min, int max)
{
	state = rand_pcg(state);
	return state % (max - min) + min;
}
__device__ inline float randf(unsigned& state)
{
	state = rand_pcg(state);
	return (state >> 8) * (1.0f / 16777216.0f);
}
__device__ inline float randn(unsigned& state)
{
	return sqrtf(-2.f * logf(randf(state) + 5.96e-8f)) * cosf(2.f * 3.14159265358979323846f * randf(state));
}

// --- body access ----------------------------------------------------------------

__device__ inline vec3 load3(const float* p) { return {p[0], p[1], p[2]}; }
__device__ inline void store3(float* p, vec3 v)
{
	p[0] = v.x;
	p[1] = v.y;
	p[2] = v.z;
}
__device__ inline quat load4(const float* p) { return {p[0], p[1], p[2], p[3]}; }
__device__ inline quat get_quat(const float* data, int body) { return load4(data + body * STRIDE + Q); }
__device__ inline vec3 get_spin(const float* data, int body) { return load3(data + body * STRIDE + W); }
__device__ inline vec3 get_pos(const float* data, int body) { return load3(data + body * STRIDE); }

__device__ inline vec3 inverse_moment(quat q, vec3 inverse, vec3 v)
{
	return rotate(q, cw_mul(inverse, rotate_inv(q, v)));
}

__device__ inline mat33 world_inverse_inertia(quat q, vec3 inverse)
{
	const mat33 r = quat_to_matrix(q);
	return r * diag(inverse) * transpose(r);
}

// The hinge's angle about its axis, relative to where it was built.
__device__ inline float hinge_angle(quat qa, quat qb, quat ref, vec3 axis)
{
	const quat rel = qmul(qmul(qinverse(qa), qb), qinverse(ref));
	return 2.0f * atan2f(dot({rel.x, rel.y, rel.z}, axis), rel.w);
}

__device__ inline float wrap(float angle) { return atan2f(sinf(angle), cosf(angle)); }

// --- navigation fields --------------------------------------------------------------

__global__ void relaxFieldsKernel(int dim, const int* walkable, const float* cost, const float* src, float* dst,
								  int* changed)
{
	const int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= dim)
		return;
	const int x = tid % NB;
	const int y = tid / NB % NB;
	const int f = tid / (NB * NB);
	const float* field = src + f * NB * NB;
	const float old = field[y * NB + x];
	float best = old;
	if (walkable[y * NB + x] != 0)
	{
		for (int dy = -1; dy < 2; dy++)
			for (int dx = -1; dx < 2; dx++)
			{
				const int xx = x + dx;
				const int yy = y + dy;
				const bool inside = xx >= 0 && yy >= 0 && xx < NB && yy < NB;
				if ((dx != 0 || dy != 0) && inside)
				{
					const bool corner = walkable[y * NB + xx] != 0 && walkable[yy * NB + x] != 0;
					if (walkable[yy * NB + xx] != 0 && corner)
					{
						float step = 0.5f * (cost[y * NB + x] + cost[yy * NB + xx]);
						if (dx != 0 && dy != 0)
							step = step * 1.41421356f;
						best = fmin_(best, field[yy * NB + xx] + step);
					}
				}
			}
	}
	dst[tid] = best;
	if (best < old)
		changed[0] = 1;
}

// --- motors -----------------------------------------------------------------------------

__global__ void pdMotorsKernel(int numAnts, float* data, const int* parents, const int* children, const float* axes,
							   const float* refs, const float* moments, const float* targets,
							   const float* velocities, float dt, float kp, float kd, float limit)
{
	const int ant = blockIdx.x * blockDim.x + threadIdx.x;
	if (ant >= numAnts)
		return;
	for (int j = 0; j < 8; j++)
	{
		const int i = ant * 8 + j;
		const int a = parents[i];
		const int b = children[i];
		const quat qa = get_quat(data, a);
		const quat qb = get_quat(data, b);
		const vec3 axis = load3(axes + 3 * i);
		const float angle = hinge_angle(qa, qb, load4(refs + 4 * i), axis);
		const float error = atan2f(sinf(targets[i] - angle), cosf(targets[i] - angle));
		const vec3 world_axis = rotate(qa, axis);
		vec3 wa = get_spin(data, a);
		vec3 wb = get_spin(data, b);
		const float speed = dot(wb - wa, world_axis);
		const float torque = clampf(kp * error + kd * (velocities[i] - speed), -limit, limit);
		const float impulse = torque * dt;
		wa = wa - inverse_moment(qa, load3(moments + 3 * a), world_axis) * impulse;
		wb = wb + inverse_moment(qb, load3(moments + 3 * b), world_axis) * impulse;
		store3(data + a * STRIDE + W, wa);
		store3(data + b * STRIDE + W, wb);
	}
}

// --- broadphase -----------------------------------------------------------------------

struct BvhNode
{
	float lo[3];
	int left;  // a leaf's item
	float hi[3];
	int right;  // -1: a leaf
};

__device__ inline bool collide(int ownerA, int ownerB) { return ownerA < 0 || ownerA != ownerB; }

__device__ inline bool overlap(const BvhNode& node, vec3 lo, vec3 hi)
{
	return !(lo.x > node.hi[0] || lo.y > node.hi[1] || lo.z > node.hi[2] || hi.x < node.lo[0] ||
			 hi.y < node.lo[1] || hi.z < node.lo[2]);
}

constexpr int STACK = 64;

// Calls visit(item) for every box overlapping [lo, hi], left subtrees first.
template <class Visit>
__device__ inline void query(const BvhNode* nodes, vec3 lo, vec3 hi, Visit visit)
{
	int stack[STACK];
	int top = 0;
	stack[top++] = 0;
	while (top > 0)
	{
		const BvhNode node = nodes[stack[--top]];
		if (!overlap(node, lo, hi))
			continue;
		if (node.right < 0)
			visit(node.left);
		else if (top + 2 <= STACK)
		{
			stack[top++] = node.right;
			stack[top++] = node.left;
		}
	}
}

__global__ void moverBoundsKernel(int n, const float* aabbs, int first, float* lowers, float* uppers)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const float* box = aabbs + (first + i) * 8;  // b4_Aabb: min, an index, max, an index
	store3(lowers + 3 * i, load3(box));
	store3(uppers + 3 * i, load3(box + 4));
}

template <bool Write>
__global__ void findPairsKernel(int n, int first, std::uintptr_t statics, std::uintptr_t movers,
								const float* lowers, const float* uppers, const int* owners, int* counts,
								const int* starts, int* pairs)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const int body = first + i;
	const vec3 lower = load3(lowers + 3 * i);
	const vec3 upper = load3(uppers + 3 * i);
	const int owner = owners[body];
	int found = 0;
	int* out = Write ? pairs + 4 * starts[i] : nullptr;
	query(reinterpret_cast<const BvhNode*>(statics), lower, upper, [&](int s) {
		if (collide(owners[s], owner))
		{
			if (Write)
			{
				int* row = out + 4 * found;
				row[0] = s;
				row[1] = body;
				row[2] = -1;  // NEW_PAIR_MARKER
				row[3] = -1;
			}
			found++;
		}
	});
	query(reinterpret_cast<const BvhNode*>(movers), lower, upper, [&](int m) {
		const int other = first + m;
		if (m > i && collide(owner, owners[other]))
		{
			if (Write)
			{
				int* row = out + 4 * found;
				row[0] = body;
				row[1] = other;
				row[2] = -1;
				row[3] = -1;
			}
			found++;
		}
	});
	if (!Write)
		counts[i] = found;
}

__global__ void keepPairsKernel(int n, const int* pairs, const int* owners, int* keep)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		keep[i] = collide(owners[pairs[4 * i]], owners[pairs[4 * i + 1]]) ? 1 : 0;
}

__global__ void compactPairsKernel(int n, const int* pairs, const int* keep, const int* starts, int* kept)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n && keep[i] != 0)
		for (int k = 0; k < 4; k++)
			kept[4 * starts[i] + k] = pairs[4 * i + k];
}

__global__ void totalKernel(int n, const int* counts, const int* starts, int* total)
{
	if (blockIdx.x == 0 && threadIdx.x == 0)
		total[0] = n > 0 ? starts[n - 1] + counts[n - 1] : 0;
}

// --- navigation -------------------------------------------------------------------------

__global__ void navigateKernel(int numAnts, const float* bodies, int firstAnt, const float* fields,
							   const float* entry, const float* spots, int dimX, int dimY, float roam, int flat,
							   float dt, int* goalHouse, int* goalField, const int* startHouse, unsigned* rng,
							   float* pace, float* wander, float* stall, float* best, int* bestField, int* visits,
							   int* away, int* visited, float* lastXy, float* distance, float* minUp, int* bad,
							   float* speed, float* turn, float sceneScale)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numAnts)
		return;
	const int torso = firstAnt + i * 9;
	const vec3 p = get_pos(bodies, torso) * (1.f / sceneScale);
	const quat q = get_quat(bodies, torso);
	if (!isfinite(p.x + p.y + p.z + q.x + q.y + q.z + q.w))
	{
		bad[0] = 1;
		return;
	}
	const vec3 fwd = rotate(q, {1.0f, 0.0f, 0.0f});
	minUp[i] = fmin_(minUp[i], rotate(q, {0.0f, 0.0f, 1.0f}).z);
	const vec2 xy = {p.x, p.y};
	distance[i] = distance[i] + length(xy - vec2{lastXy[2 * i], lastXy[2 * i + 1]});
	lastXy[2 * i] = xy.x;
	lastXy[2 * i + 1] = xy.y;
	if (flat != 0)
	{
		speed[i] = 1.0f;
		turn[i] = 0.0f;
		return;
	}
	// Its house, and its position in that house's tile, in voxels.
	const float vx = p.x / SCALE + 256.0f;
	const float vy = p.y / SCALE + 256.0f;
	const int tx = clampi(int(floorf(vx / float(TILE))), 0, dimX - 1);
	const int ty = clampi(int(floorf(vy / float(TILE))), 0, dimY - 1);
	const float lx = vx - float(tx * TILE);
	const float ly = vy - float(ty * TILE);
	const int house = ty * dimX + tx;
	// The goal's field once in its house, else the exit toward that house.
	int g = goalHouse[i];
	int f = goalField[i];
	if (g != house)
	{
		const int gx = g % dimX;
		const int gy = g / dimX;
		if (gx > tx)
			f = EXIT;
		else if (gx < tx)
			f = EXIT + 1;
		else if (gy > ty)
			f = EXIT + 2;
		else
			f = EXIT + 3;
	}
	const float* field = fields + f * NB * NB;
	// The walkable block nearest the ant, which may be by a wall or a door.
	const int bx = int(floorf(lx / float(BLOCK)));
	const int by = int(floorf(ly / float(BLOCK)));
	int sx = -1;
	int sy = -1;
	float nearest = 1.0e30f;
	for (int dy = -REACH; dy < REACH + 1; dy++)
		for (int dx = -REACH; dx < REACH + 1; dx++)
		{
			const int xx = bx + dx;
			const int yy = by + dy;
			if (xx >= 0 && yy >= 0 && xx < NB && yy < NB && field[yy * NB + xx] < FAR)
			{
				const float ex = (float(xx) + 0.5f) * float(BLOCK) - lx;
				const float ey = (float(yy) + 0.5f) * float(BLOCK) - ly;
				if (ex * ex + ey * ey < nearest)
				{
					nearest = ex * ex + ey * ey;
					sx = xx;
					sy = yy;
				}
			}
		}
	unsigned s = rng[i];
	// A slowly drifting steering bias, so paths are not ruler-straight.
	const float w = wander[i] * 0.9f + 0.05f * randn(s);
	wander[i] = w;
	if (sx < 0)
	{
		// Knocked off the walkable map: drift until back on it.
		rng[i] = s;
		speed[i] = 0.5f * pace[i];
		turn[i] = clampf(w, -0.8f, 0.8f);
		return;
	}
	const float value = field[sy * NB + sx];
	// Look ahead: walk LOOKAHEAD blocks downhill; head for the block reached.
	int cx = sx;
	int cy = sy;
	for (int k = 0; k < LOOKAHEAD; k++)
	{
		int nx = cx;
		int ny = cy;
		float lowest = field[cy * NB + cx];
		for (int dy = -1; dy < 2; dy++)
			for (int dx = -1; dx < 2; dx++)
			{
				const int xx = cx + dx;
				const int yy = cy + dy;
				if (xx >= 0 && yy >= 0 && xx < NB && yy < NB && field[cy * NB + xx] < FAR &&
					field[yy * NB + cx] < FAR && field[yy * NB + xx] < lowest)
				{
					lowest = field[yy * NB + xx];
					nx = xx;
					ny = yy;
				}
			}
		cx = nx;
		cy = ny;
	}
	const float* e = entry + 2 * (cy * NB + cx);
	const vec2 target = {(float(tx * TILE) + e[0] - 256.0f) * SCALE, (float(ty * TILE) + e[1] - 256.0f) * SCALE};
	const vec2 delta = target - xy;
	const float error = atan2f(fwd.x * delta.y - fwd.y * delta.x, fwd.x * delta.x + fwd.y * delta.y);
	// Progress is getting downhill on the current field; else it stalls.
	if (f != bestField[i])
	{
		bestField[i] = f;
		best[i] = value;
		stall[i] = 0.0f;
	}
	else if (value < best[i] - 2.0f / float(BLOCK))
	{
		best[i] = value;
		stall[i] = 0.0f;
	}
	else
		stall[i] = stall[i] + dt;
	// Arrived: at the spot, or held off close to it.
	const float* spot = spots + 2 * goalField[i];
	const float gap = length(vec2{lx, ly} - vec2{spot[0], spot[1]}) * SCALE;
	const bool arrived = g == house && (gap < 0.45f || (gap < 1.0f && stall[i] > 3.0f));
	if (arrived)
	{
		visits[i] = visits[i] + 1;
		if (g != startHouse[i])
			away[i] = away[i] + 1;
		visited[g * 12 + goalField[i] / K_SPOTS] = 1;
	}
	if (arrived || stall[i] > 10.0f)
	{
		// Next a random spot in another room of the same house or, with
		// probability roam, in any room of a neighbouring house.
		const int gx = g % dimX;
		const int gy = g / dimX;
		int room = goalField[i] / K_SPOTS;
		const int east = int(gx + 1 < dimX);
		const int west = int(gx > 0);
		const int north = int(gy + 1 < dimY);
		const int south = int(gy > 0);
		const int count = east + west + north + south;
		if (count > 0 && randf(s) < roam)
		{
			const int pick = randi(s, 0, count);
			if (pick < east)
				g = g + 1;
			else if (pick < east + west)
				g = g - 1;
			else if (pick < east + west + north)
				g = g + dimX;
			else
				g = g - dimX;
			room = randi(s, 0, 12);
		}
		else
			room = (room + 1 + randi(s, 0, 11)) % 12;
		goalHouse[i] = g;
		goalField[i] = room * K_SPOTS + randi(s, 0, K_SPOTS);
		pace[i] = 0.75f + 0.25f * randf(s);
		bestField[i] = -1;
	}
	rng[i] = s;
	turn[i] = clampf(error * 0.85f + w, -0.8f, 0.8f);
	speed[i] = fmax_(0.0f, cosf(error)) * pace[i];
}

// --- gait -----------------------------------------------------------------------------

__device__ inline vec2 leg_angles(float x, float down)
{
	const float upper = 0.18f;
	const float lower = 0.22f;
	const float reach = sqrtf(x * x + down * down);
	const float c = (upper * upper + reach * reach - lower * lower) / (2.0f * upper * reach);
	const float a = atan2f(x, down) + acosf(fminf(fmaxf(clampf(c, -1.0f, 1.0f), -1.0f), 1.0f));
	const float b = atan2f(x - upper * sinf(a), down - upper * cosf(a));
	return {a, b};
}

__global__ void gaitKernel(int numAnts, float t, float ramp, float dt, int first, const float* cadence,
						   const float* phase, const float* speed, const float* turn, const float* initial,
						   float* last, float* targets, float* velocities, int writeMotors, float* constraints,
						   const int* constraint, int constraintStride, int motorLane, float gain, float maxTorque)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numAnts)
		return;
	for (int leg = 0; leg < 4; leg++)
	{
		const float side = leg % 2 == 1 ? -1.0f : 1.0f;  // LEGS: left, right, left, right
		const float offset = leg == 1 ? 0.5f : leg == 2 ? 0.75f : leg == 3 ? 0.25f : 0.0f;
		float ph = t * cadence[i] + phase[i] + offset;
		ph = ph - floorf(ph);
		const float stride = 0.075f * (speed[i] - side * turn[i]) * ramp;
		float x = 0.0f;
		float lift = 0.0f;
		if (ph < 0.78f)
			x = stride * (1.0f - 2.0f * ph / 0.78f);
		else
		{
			const float u = (ph - 0.78f) / 0.22f;
			x = stride * (-1.0f + 2.0f * u);
			lift = 0.14f * sinf(3.14159265358979323846f * u) * ramp;
		}
		const vec2 ab = leg_angles(x, 0.30f - lift);
		for (int k = 0; k < 2; k++)
		{
			const int j = i * 8 + leg * 2 + k;
			float target = -ab.x - initial[j];
			if (k == 1)
				target = -(ab.y - ab.x) - initial[j];
			float velocity = 0.0f;
			if (first == 0)
				velocity = clampf((target - last[j]) / dt, -15.0f, 15.0f);
			last[j] = target;
			if (writeMotors != 0)
			{
				float* m = constraints + constraint[j] * constraintStride + motorLane;
				m[0] = target;
				m[1] = velocity;
				m[2] = gain;
				m[3] = maxTorque;
			}
			else
			{
				targets[j] = target;
				velocities[j] = velocity;
			}
		}
	}
}

// --- joints ---------------------------------------------------------------------------

// One hinge's rows for this step: everything but the velocities.
struct HingeRows
{
	mat33 ia, ib;  // world inverse inertias
	vec3 ra, rb;  // pivots from the body centers
	mat33 point;  // inverse effective mass of the point constraint
	vec3 pointBias;  // ERP's share of the pivot gap, as a velocity
	vec3 t1, t2;  // the two axes across the hinge
	vec3 angular;  // their 2x2 inverse effective mass: (k11, k12, k22)
	vec2 angularBias;
	vec3 axis;  // the hinge axis, and the motor row along it
	float motorMass;
	float motorSpeed;
};

__global__ void prepareAntJointsKernel(int numJoints, const float* bodies, const int* parents, const int* children,
									   const float* pivotA, const float* pivotB, const float* axisA,
									   const float* axisB, const float* refs, const float* moments,
									   const float* targets, const float* velocities, float gain, float dt,
									   float erp, HingeRows* rows)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= numJoints)
		return;
	const int a = parents[j];
	const int b = children[j];
	const quat qa = get_quat(bodies, a);
	const quat qb = get_quat(bodies, b);
	const vec3 xa = get_pos(bodies, a);
	const vec3 xb = get_pos(bodies, b);
	const float ma = bodies[a * STRIDE + M];
	const float mb = bodies[b * STRIDE + M];
	HingeRows r;
	r.ia = world_inverse_inertia(qa, load3(moments + 3 * a));
	r.ib = world_inverse_inertia(qb, load3(moments + 3 * b));
	// Point: the pivots meet.
	r.ra = rotate(qa, load3(pivotA + 3 * j));
	r.rb = rotate(qb, load3(pivotB + 3 * j));
	const mat33 sa = skew(r.ra);
	const mat33 sb = skew(r.rb);
	const mat33 mass = identity(1.0f) * (ma + mb) - sa * r.ia * sa - sb * r.ib * sb;
	r.point = inverse(mass);
	r.pointBias = (xb + r.rb - xa - r.ra) * (erp / dt);
	// Angular: the hinge axes stay aligned, on the two axes across it.
	const vec3 localAxis = load3(axisA + 3 * j);
	const vec3 axis = normalize(rotate(qa, localAxis));
	const vec3 other = rotate(qb, load3(axisB + 3 * j));
	vec3 up = {0.0f, 0.0f, 1.0f};
	if (length(cross(axis, up)) < 0.1f)
		up = {1.0f, 0.0f, 0.0f};
	r.t1 = normalize(cross(axis, up));
	r.t2 = cross(axis, r.t1);
	const mat33 iab = r.ia + r.ib;
	const float k11 = dot(r.t1, iab * r.t1);
	const float k12 = dot(r.t1, iab * r.t2);
	const float k22 = dot(r.t2, iab * r.t2);
	const float det = k11 * k22 - k12 * k12;
	r.angular = {k22 / det, -k12 / det, k11 / det};
	const vec3 u = cross(axis, other);
	const float bias = erp / dt;
	r.angularBias = {dot(u, r.t1) * bias, dot(u, r.t2) * bias};
	// Motor: the speed that closes the angle's lag to its target.
	const float angle = hinge_angle(qa, qb, load4(refs + 4 * j), localAxis);
	const float lag = wrap(targets[j] - angle);
	r.axis = axis;
	r.motorMass = 1.0f / dot(axis, iab * axis);
	r.motorSpeed = velocities[j] + gain / dt * lag;
	rows[j] = r;
}

__global__ void solveAntJointsKernel(int numAnts, float* bodies, int first, const HingeRows* rows, int motors,
									 float limit, int iterations)
{
	// One thread per ant: Gauss-Seidel over its eight hinges. Bodies are the
	// torso, then upper and lower of each leg; hinge 2l joins the torso to leg
	// l's upper part, hinge 2l + 1 its upper part to its lower part.
	const int ant = blockIdx.x * blockDim.x + threadIdx.x;
	if (ant >= numAnts)
		return;
	const int base = first + ant * 9;
	vec3 v[9], w[9];
	float invMass[9];
	for (int b = 0; b < 9; b++)
	{
		const float* o = bodies + (base + b) * STRIDE;
		v[b] = load3(o + V);
		w[b] = load3(o + W);
		invMass[b] = o[M];
	}
	float applied[8] = {};  // accumulated motor impulse, against the torque limit
	for (int it = 0; it < iterations; it++)
	{
		for (int k = 0; k < 8; k++)
		{
			const int a = k % 2 == 1 ? k : 0;
			const int b = k + 1;
			const HingeRows& r = rows[ant * 8 + k];
			vec3 va = v[a];
			vec3 vb = v[b];
			vec3 wa = w[a];
			vec3 wb = w[b];
			const vec3 drift = vb + cross(wb, r.rb) - va - cross(wa, r.ra);
			const vec3 p = -(r.point * (drift + r.pointBias));
			va = va - p * invMass[a];
			wa = wa - r.ia * cross(r.ra, p);
			vb = vb + p * invMass[b];
			wb = wb + r.ib * cross(r.rb, p);
			const vec3 spin = wb - wa;
			const float r1 = -(dot(spin, r.t1) + r.angularBias.x);
			const float r2 = -(dot(spin, r.t2) + r.angularBias.y);
			const float l1 = r.angular.x * r1 + r.angular.y * r2;
			const float l2 = r.angular.y * r1 + r.angular.z * r2;
			const vec3 torque = r.t1 * l1 + r.t2 * l2;
			wa = wa - r.ia * torque;
			wb = wb + r.ib * torque;
			if (motors != 0)
			{
				float step = (r.motorSpeed - dot(wb - wa, r.axis)) * r.motorMass;
				const float total = clampf(applied[k] + step, -limit, limit);
				step = total - applied[k];
				applied[k] = total;
				wa = wa - r.ia * r.axis * step;
				wb = wb + r.ib * r.axis * step;
			}
			v[a] = va;
			v[b] = vb;
			w[a] = wa;
			w[b] = wb;
		}
	}
	for (int b = 0; b < 9; b++)
	{
		float* o = bodies + (base + b) * STRIDE;
		store3(o + V, v[b]);
		store3(o + W, w[b]);
	}
}

// q rotated by the small world-space rotation vector angle.
__device__ inline quat turn_by(quat q, vec3 angle)
{
	const quat dq = qscale(qmul({angle.x, angle.y, angle.z, 0.0f}, q), 0.5f);
	return qnormalize({q.x + dq.x, q.y + dq.y, q.z + dq.z, q.w + dq.w});
}

__global__ void projectAntJointsKernel(int numAnts, float* bodies, int first, const float* pivotA,
									   const float* pivotB, const float* axisA, const float* axisB,
									   const float* moments, int iterations)
{
	// One thread per ant, after integration: move its bodies so the hinges hold.
	const int ant = blockIdx.x * blockDim.x + threadIdx.x;
	if (ant >= numAnts)
		return;
	const int base = first + ant * 9;
	vec3 x[9];
	quat q[9];
	float invMass[9];
	for (int b = 0; b < 9; b++)
	{
		const float* o = bodies + (base + b) * STRIDE;
		x[b] = load3(o);
		q[b] = load4(o + Q);
		invMass[b] = o[M];
	}
	for (int it = 0; it < iterations; it++)
	{
		for (int k = 0; k < 8; k++)
		{
			const int a = k % 2 == 1 ? k : 0;
			const int b = k + 1;
			const int j = ant * 8 + k;
			quat qa = q[a];
			quat qb = q[b];
			const mat33 ia = world_inverse_inertia(qa, load3(moments + 3 * (base + a)));
			const mat33 ib = world_inverse_inertia(qb, load3(moments + 3 * (base + b)));
			// Pivots: the same 3x3 block as the velocity solve, on the gap.
			const vec3 ra = rotate(qa, load3(pivotA + 3 * j));
			const vec3 rb = rotate(qb, load3(pivotB + 3 * j));
			const vec3 gap = x[b] + rb - x[a] - ra;
			const mat33 sa = skew(ra);
			const mat33 sb = skew(rb);
			const float ma = invMass[a];
			const float mb = invMass[b];
			const mat33 mass = identity(1.0f) * (ma + mb) - sa * ia * sa - sb * ib * sb;
			const vec3 p = -(inverse(mass) * gap);
			x[a] = x[a] - p * ma;
			x[b] = x[b] + p * mb;
			qa = turn_by(qa, -(ia * cross(ra, p)));
			qb = turn_by(qb, ib * cross(rb, p));
			// Axes: rotate them together, across the hinge only.
			const vec3 axis = normalize(rotate(qa, load3(axisA + 3 * j)));
			vec3 u = cross(axis, rotate(qb, load3(axisB + 3 * j)));
			u = u - axis * dot(u, axis);
			const mat33 iab = ia + ib;
			if (length(u) > 1.0e-7f)
			{
				const vec3 n = normalize(u);
				const float angle = length(u) / dot(n, iab * n);
				qa = turn_by(qa, ia * n * angle);
				qb = turn_by(qb, -(ib * n * angle));
			}
			q[a] = qa;
			q[b] = qb;
		}
	}
	for (int b = 0; b < 9; b++)
	{
		float* o = bodies + (base + b) * STRIDE;
		store3(o, x[b]);
		o[Q] = q[b].x;
		o[Q + 1] = q[b].y;
		o[Q + 2] = q[b].z;
		o[Q + 3] = q[b].w;
	}
}

// Non-negative floats order like their bits as ints.
__device__ inline void atomicMaxNonNegative(float* address, float value)
{
	atomicMax(reinterpret_cast<int*>(address), __float_as_int(value));
}

__global__ void measureKernel(int numJoints, const float* bodies, const int* parents, const int* children,
							  const float* pivotA, const float* pivotB, const float* axes, const float* refs,
							  const float* last, int hasLast, float* stats)
{
	// One thread per hinge, for --check: the worst gap between the two pivots,
	// and how far the angle lags the last target (max, sum of squares, count).
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= numJoints)
		return;
	const int a = parents[j];
	const int b = children[j];
	const quat qa = get_quat(bodies, a);
	const quat qb = get_quat(bodies, b);
	const vec3 xa = get_pos(bodies, a);
	const vec3 xb = get_pos(bodies, b);
	const float gap = length(xa + rotate(qa, load3(pivotA + 3 * j)) - xb - rotate(qb, load3(pivotB + 3 * j)));
	atomicMaxNonNegative(stats, gap);
	if (hasLast != 0)
	{
		const float angle = hinge_angle(qa, qb, load4(refs + 4 * j), load3(axes + 3 * j));
		const float e = wrap(last[j] - angle);
		atomicMaxNonNegative(stats + 1, fabsf(e));
		atomicAdd(stats + 2, e * e);
		atomicAdd(stats + 3, 1.0f);
	}
}

// --- LBVH -------------------------------------------------------------------------------

// Scene bounds of the box centers, in one block: bounds = (lo xyz, hi xyz).
__global__ void centerBoundsKernel(int n, const float* lowers, const float* uppers, float* bounds)
{
	__shared__ float lo[3][THREADS];
	__shared__ float hi[3][THREADS];
	float l[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
	float h[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
	for (int i = threadIdx.x; i < n; i += blockDim.x)
		for (int c = 0; c < 3; c++)
		{
			const float center = 0.5f * (lowers[3 * i + c] + uppers[3 * i + c]);
			l[c] = fminf(l[c], center);
			h[c] = fmaxf(h[c], center);
		}
	for (int c = 0; c < 3; c++)
	{
		lo[c][threadIdx.x] = l[c];
		hi[c][threadIdx.x] = h[c];
	}
	__syncthreads();
	for (int half = blockDim.x / 2; half > 0; half /= 2)
	{
		if (threadIdx.x < half)
			for (int c = 0; c < 3; c++)
			{
				lo[c][threadIdx.x] = fminf(lo[c][threadIdx.x], lo[c][threadIdx.x + half]);
				hi[c][threadIdx.x] = fmaxf(hi[c][threadIdx.x], hi[c][threadIdx.x + half]);
			}
		__syncthreads();
	}
	if (threadIdx.x < 3)
	{
		bounds[threadIdx.x] = lo[threadIdx.x][0];
		bounds[3 + threadIdx.x] = hi[threadIdx.x][0];
	}
}

__device__ inline unsigned expandBits(unsigned v)
{
	v = (v * 0x00010001u) & 0xFF0000FFu;
	v = (v * 0x00000101u) & 0x0F00F00Fu;
	v = (v * 0x00000011u) & 0xC30C30C3u;
	v = (v * 0x00000005u) & 0x49249249u;
	return v;
}

// Key: 30-bit Morton code of the center, then the item, so keys are unique.
__global__ void mortonKernel(int n, const float* lowers, const float* uppers, const float* bounds,
							 unsigned long long* keys)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	unsigned code = 0;
	for (int c = 0; c < 3; c++)
	{
		const float extent = bounds[3 + c] - bounds[c];
		const float center = 0.5f * (lowers[3 * i + c] + uppers[3 * i + c]);
		const float t = extent > 0.0f ? (center - bounds[c]) / extent : 0.5f;
		const unsigned cell = (unsigned)fminf(fmaxf(t * 1024.0f, 0.0f), 1023.0f);
		code |= expandBits(cell) << (2 - c);
	}
	keys[i] = ((unsigned long long)code << 32) | (unsigned)i;
}

__device__ inline int delta(const unsigned long long* keys, int n, int i, int j)
{
	if (j < 0 || j >= n)
		return -1;
	return __clzll(keys[i] ^ keys[j]);
}

// Karras 2012: internal node i of n - 1; leaf k is node n - 1 + k.
__global__ void topologyKernel(int n, const unsigned long long* keys, BvhNode* nodes, int* parents)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i == 0)
		parents[0] = -1;
	if (i < n)
	{
		BvhNode& leaf = nodes[n - 1 + i];
		leaf.left = (int)(keys[i] & 0xffffffffu);
		leaf.right = -1;
	}
	if (i >= n - 1)
		return;
	const int d = delta(keys, n, i, i + 1) - delta(keys, n, i, i - 1) >= 0 ? 1 : -1;
	const int dmin = delta(keys, n, i, i - d);
	int lmax = 2;
	while (delta(keys, n, i, i + lmax * d) > dmin)
		lmax *= 2;
	int l = 0;
	for (int t = lmax / 2; t >= 1; t /= 2)
		if (delta(keys, n, i, i + (l + t) * d) > dmin)
			l += t;
	const int j = i + l * d;
	const int dnode = delta(keys, n, i, j);
	int s = 0;
	for (int t = (l + 1) / 2;; t = (t + 1) / 2)
	{
		if (delta(keys, n, i, i + (s + t) * d) > dnode)
			s += t;
		if (t == 1)
			break;
	}
	const int gamma = i + s * d + (d < 0 ? d : 0);
	const int left = min(i, j) == gamma ? n - 1 + gamma : gamma;
	const int right = max(i, j) == gamma + 1 ? n - 1 + gamma + 1 : gamma + 1;
	nodes[i].left = left;
	nodes[i].right = right;
	parents[left] = i;
	parents[right] = i;
}

// Bottom-up: a leaf takes its box; the second child to arrive at a node
// writes the node's bounds and carries on up.
__global__ void refitKernel(int n, const float* lowers, const float* uppers, BvhNode* nodes, const int* parents,
							int* flags)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= n)
		return;
	int node = n - 1 + k;
	const int item = nodes[node].left;
	for (int c = 0; c < 3; c++)
	{
		nodes[node].lo[c] = lowers[3 * item + c];
		nodes[node].hi[c] = uppers[3 * item + c];
	}
	int parent = parents[node];
	while (parent >= 0)
	{
		__threadfence();
		if (atomicAdd(&flags[parent], 1) == 0)
			return;
		volatile BvhNode* v = nodes;
		const int left = v[parent].left;
		const int right = v[parent].right;
		for (int c = 0; c < 3; c++)
		{
			v[parent].lo[c] = fminf(v[left].lo[c], v[right].lo[c]);
			v[parent].hi[c] = fmaxf(v[left].hi[c], v[right].hi[c]);
		}
		node = parent;
		parent = parents[node];
	}
}

// One scratch buffer for CUB's scans, grown as needed.
void* scanTemp(size_t bytes)
{
	static void* temp = nullptr;
	static size_t size = 0;
	if (bytes > size)
	{
		if (temp)
			check(cudaFree(temp), "cudaFree");
		check(cudaMalloc(&temp, bytes), "cudaMalloc");
		size = bytes;
	}
	return temp;
}

}  // namespace

Constants constants()
{
	return {SCALE, TILE, K_SPOTS, EXIT, BLOCK, NB, REACH, LOOKAHEAD, FAR, STRIDE, Q, V, W, M,
			(int)sizeof(HingeRows)};
}

void relaxFields(int dim, const int* walkable, const float* cost, const float* src, float* dst, int* changed,
				 cudaStream_t stream)
{
	LAUNCH(relaxFieldsKernel, dim, stream, walkable, cost, src, dst, changed);
}

void pdMotors(int numAnts, float* bodies, const int* parents, const int* children, const float* axes,
			  const float* refs, const float* moments, const float* targets, const float* velocities, float dt,
			  float kp, float kd, float limit, cudaStream_t stream)
{
	LAUNCH(pdMotorsKernel, numAnts, stream, bodies, parents, children, axes, refs, moments, targets, velocities, dt,
		   kp, kd, limit);
}

void moverBounds(int n, const float* aabbs, int first, float* lowers, float* uppers, cudaStream_t stream)
{
	LAUNCH(moverBoundsKernel, n, stream, aabbs, first, lowers, uppers);
}

void countPairs(int n, int first, std::uintptr_t statics, std::uintptr_t movers, const float* lowers,
				const float* uppers, const int* owners, int* counts, cudaStream_t stream)
{
	LAUNCH(findPairsKernel<false>, n, stream, first, statics, movers, lowers, uppers, owners, counts, nullptr,
		   nullptr);
}

void writePairs(int n, int first, std::uintptr_t statics, std::uintptr_t movers, const float* lowers,
				const float* uppers, const int* owners, const int* starts, int* pairs, cudaStream_t stream)
{
	LAUNCH(findPairsKernel<true>, n, stream, first, statics, movers, lowers, uppers, owners, nullptr, starts,
		   pairs);
}

void keepPairs(int n, const int* pairs, const int* owners, int* keep, cudaStream_t stream)
{
	LAUNCH(keepPairsKernel, n, stream, pairs, owners, keep);
}

void compactPairs(int n, const int* pairs, const int* keep, const int* starts, int* kept, cudaStream_t stream)
{
	LAUNCH(compactPairsKernel, n, stream, pairs, keep, starts, kept);
}

void scanTotal(const int* counts, int* starts, int* total, int n, cudaStream_t stream)
{
	if (n > 0)
	{
		size_t bytes = 0;
		check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, starts, n, stream), "scan size");
		check(cub::DeviceScan::ExclusiveSum(scanTemp(bytes), bytes, counts, starts, n, stream), "scan");
	}
	B4_LAUNCH(totalKernel, 1, 1, 0, stream)(n, counts, starts, total);
	check(cudaGetLastError(), "totalKernel");
}

void navigate(int numAnts, const float* bodies, int firstAnt, const float* fields, const float* entry,
			  const float* spots, int dimX, int dimY, float roam, int flat, float dt, int* goalHouse, int* goalField,
			  const int* startHouse, unsigned* rng, float* pace, float* wander, float* stall, float* best,
			  int* bestField, int* visits, int* away, int* visited, float* lastXy, float* distance, float* minUp,
			  int* bad, float* speed, float* turn, cudaStream_t stream, float sceneScale)
{
	LAUNCH(navigateKernel, numAnts, stream, bodies, firstAnt, fields, entry, spots, dimX, dimY, roam, flat, dt,
		   goalHouse, goalField, startHouse, rng, pace, wander, stall, best, bestField, visits, away, visited, lastXy,
		   distance, minUp, bad, speed, turn, sceneScale);
}

void gait(int numAnts, float t, float ramp, float dt, int first, const float* cadence, const float* phase,
		  const float* speed, const float* turn, const float* initial, float* last, float* targets, float* velocities,
		  int writeMotors, float* constraints, const int* constraint, int constraintStride, int motorLane, float gain,
		  float maxTorque, cudaStream_t stream)
{
	LAUNCH(gaitKernel, numAnts, stream, t, ramp, dt, first, cadence, phase, speed, turn, initial, last, targets,
		   velocities, writeMotors, constraints, constraint, constraintStride, motorLane, gain, maxTorque);
}

void prepareAntJoints(int numJoints, const float* bodies, const int* parents, const int* children,
					  const float* pivotA, const float* pivotB, const float* axisA, const float* axisB,
					  const float* refs, const float* moments, const float* targets, const float* velocities,
					  float gain, float dt, float erp, void* rows, cudaStream_t stream)
{
	LAUNCH(prepareAntJointsKernel, numJoints, stream, bodies, parents, children, pivotA, pivotB, axisA, axisB, refs,
		   moments, targets, velocities, gain, dt, erp, static_cast<HingeRows*>(rows));
}

void solveAntJoints(int numAnts, float* bodies, int first, const void* rows, int motors, float limit,
					int iterations, cudaStream_t stream)
{
	LAUNCH(solveAntJointsKernel, numAnts, stream, bodies, first, static_cast<const HingeRows*>(rows), motors, limit,
		   iterations);
}

void projectAntJoints(int numAnts, float* bodies, int first, const float* pivotA, const float* pivotB,
					  const float* axisA, const float* axisB, const float* moments, int iterations,
					  cudaStream_t stream)
{
	LAUNCH(projectAntJointsKernel, numAnts, stream, bodies, first, pivotA, pivotB, axisA, axisB, moments,
		   iterations);
}

void measure(int numJoints, const float* bodies, const int* parents, const int* children, const float* pivotA,
			 const float* pivotB, const float* axes, const float* refs, const float* last, int hasLast,
			 float* stats, cudaStream_t stream)
{
	LAUNCH(measureKernel, numJoints, stream, bodies, parents, children, pivotA, pivotB, axes, refs, last, hasLast,
		   stats);
}

Bvh::Bvh(const float* lowers, const float* uppers, int n, cudaStream_t stream)
	: m_lowers(lowers), m_uppers(uppers), m_n(n)
{
	if (n < 1)
		throw std::invalid_argument("a BVH needs at least one box");
	check(cudaMalloc(&m_nodes, sizeof(BvhNode) * (2 * n - 1)), "cudaMalloc");
	check(cudaMalloc(&m_parents, sizeof(int) * (2 * n - 1)), "cudaMalloc");
	check(cudaMalloc(&m_flags, sizeof(int) * n), "cudaMalloc");
	check(cudaMalloc(&m_keys, sizeof(unsigned long long) * n), "cudaMalloc");
	check(cudaMalloc(&m_sorted, sizeof(unsigned long long) * n), "cudaMalloc");
	check(cudaMalloc(&m_bounds, sizeof(float) * 6), "cudaMalloc");
	check(cub::DeviceRadixSort::SortKeys(nullptr, m_tempBytes, m_keys, m_sorted, n, 0, 64, stream), "sort size");
	check(cudaMalloc(&m_temp, m_tempBytes), "cudaMalloc");
	rebuild(stream);
}

Bvh::~Bvh()
{
	for (void* p : {m_nodes, (void*)m_parents, (void*)m_flags, (void*)m_keys, (void*)m_sorted, (void*)m_bounds,
					m_temp})
		if (p)
			cudaFree(p);
}

void Bvh::rebuild(cudaStream_t stream)
{
	B4_LAUNCH_COOP(centerBoundsKernel, 1, THREADS, 0, stream)(m_n, m_lowers, m_uppers, m_bounds);
	check(cudaGetLastError(), "centerBoundsKernel");
	LAUNCH(mortonKernel, m_n, stream, m_lowers, m_uppers, m_bounds, m_keys);
	check(cub::DeviceRadixSort::SortKeys(m_temp, m_tempBytes, m_keys, m_sorted, m_n, 0, 64, stream), "sort");
	LAUNCH(topologyKernel, m_n, stream, m_sorted, static_cast<BvhNode*>(m_nodes), m_parents);
	refit(stream);
}

void Bvh::refit(cudaStream_t stream)
{
	check(cudaMemsetAsync(m_flags, 0, sizeof(int) * m_n, stream), "cudaMemsetAsync");
	LAUNCH(refitKernel, m_n, stream, m_lowers, m_uppers, static_cast<BvhNode*>(m_nodes), m_parents, m_flags);
}

}  // namespace ants
}  // namespace b4_cuda

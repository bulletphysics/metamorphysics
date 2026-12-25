/*
Written by Xuchen Han <xuchenhan2015@u.northwestern.edu>

Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2019 Google Inc. http://bulletphysics.org
This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:
1. The origin of this software must not be misrepresented; you must not claim that you wrote the original
software. If you use this software in a product, an acknowledgment in the product documentation would be
appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the
original software.
3. This notice may not be removed or altered from any source distribution.
*/
// Altered CUDA implementation of Bullet's btDeformableNeoHookeanForce,
// btDeformableCorotatedForce and the diagonal modal elasticity in
// btReducedDeformableBody. Bullet 4 supplies time integration and contacts.
#include "Sponge.h"
#include "bullet4/deformable/kernels/deformable_material.h"
#include <climits>
#include <numeric>
#include <vector>
#define MMP_NEDO_EMBEDDED
#include "MMP_ClothNeDO.cu"

namespace {
constexpr int N = SpongeMesh::N, T = SpongeMesh::T, K = SpongeMesh::K;
struct Mat {
    V x, y, z;
}; // columns
__device__ V mul(Mat m, V p) { return p.x * m.x + p.y * m.y + p.z * m.z; }
__device__ V local(Mat m, V p) { return {dot(m.x, p), dot(m.y, p), dot(m.z, p)}; }
namespace material = b4_cuda::deformable::material;
struct Tet {
    int v[4];
    V b[3];
    float vol;
};
struct Model {
    Tet cells[T];
    int adj[N][16]; // degree followed by the adjacent vertices
    V rest[N], mode[K][N];
    float omega2[K];
};
struct Foam {
    Grid g;
    Model *mesh;
    float mu, lambda, invMass;
};
struct Run {
    Solver nn{};
    Fused fused{};
    int first = 0;
    float mass, mu, lambda, lmax;
    Model *model = nullptr;
    int *ids = nullptr;
    Grid g{};
    Network *weights = nullptr;
    float *temp = nullptr;
    ~Run() {
        cudaFree(ids);
        cudaFree(model);
    }
};

__device__ Mat deformation(const Tet &e, const V *x) {
    V p = x[e.v[0]];
    Mat d{x[e.v[1]] - p, x[e.v[2]] - p, x[e.v[3]] - p};
    Mat B{e.b[0], e.b[1], e.b[2]};
    return {mul(d, local(B, {1, 0, 0})), mul(d, local(B, {0, 1, 0})), mul(d, local(B, {0, 0, 1}))};
}

template <bool Corot> __device__ void element(const Tet &e, const V *x, V *grad, float mu, float lambda) {
    Mat f = deformation(e, x);
    Mat B{e.b[0], e.b[1], e.b[2]};
    Mat stress = material::firstPiola(f, material::cofactor(f), mu, lambda, Corot);
    V g1 = e.vol * mul(stress, B.x), g2 = e.vol * mul(stress, B.y), g3 = e.vol * mul(stress, B.z);
    add(grad[e.v[1]], g1);
    add(grad[e.v[2]], g2);
    add(grad[e.v[3]], g3);
    add(grad[e.v[0]], -1.f * (g1 + g2 + g3));
}

// One block owns a sponge. Positions and all element reductions stay in shared memory.
template <int Mode>
__global__ void elastic(Foam a, int iterations, float step, float beta, V *test = nullptr) {
    __shared__ V x[N], grad[N];
    int j = threadIdx.x, i = blockIdx.x * N + j;
    Grid g = a.g;
    // One thread per tet. Keep its inverse rest matrix live across iterations.
    const Tet e = a.mesh->cells[j];
    V pred = {}, delta = {}, vel = {};
    if (j < N) {
        vel = g.body(i, g.vel);
        V p = g.body(i, g.pos) - g.body(blockIdx.x * N, g.pos);
        pred = p + g.dt * vel;
        if constexpr (Mode == NeDO)
            x[j] = g.nodes[i].x;
        else
            x[j] = test ? p : pred;
    }
    for (int k = 0; k < iterations; k++) {
        if (j < N)
            grad[j] = {};
        __syncthreads();
        element<Mode == Corotated>(e, x, grad, a.mu, a.lambda);
        __syncthreads();
        if (test) {
            if (j < N)
                test[i] = -1.f * grad[j];
            return;
        }
        if (j < N) {
            if constexpr (Mode == NeDO) {
                Node &v = g.nodes[i];
                v.grad = (Mass / (g.dt * g.dt)) * (x[j] - v.predicted) + (Mass * a.invMass) * grad[j];
            } else {
                V res = x[j] - pred + (g.dt * g.dt * a.invMass) * grad[j];
                delta = beta * delta - step * res;
            }
        }
        if (j < N && Mode != NeDO)
            x[j] = x[j] + delta;
    }
    if (j < N && Mode != NeDO)
        g.body(i, g.vel) = vel + (1.f / g.dt) * (x[j] - pred);
}

// Fit a moving rigid frame, then solve diagonal mass-normalized modal springs
// by backward Euler. Bullet 4's impulses enter via the predicted nodal velocities.
__global__ void modal(Foam a) {
    __shared__ V scratch[Threads], d[N], center;
    __shared__ Mat r;
    __shared__ float q[K];
    int j = threadIdx.x, i = blockIdx.x * N + j;
    Grid g = a.g;
    V p = {}, b = {};
    if (j < N) {
        p = g.body(i, g.pos) - g.body(blockIdx.x * N, g.pos) + g.dt * g.body(i, g.vel);
        b = a.mesh->rest[j];
    }
    V mean = (1.f / N) * reduce(p, scratch);
    __syncthreads();
    V y = p - mean;
    V cx = reduce(b.x * y, scratch);
    __syncthreads();
    V cy = reduce(b.y * y, scratch);
    __syncthreads();
    V cz = reduce(b.z * y, scratch);
    if (!j) {
        r = material::polar<Mat>({100.f * cx, 100.f * cy, 100.f * cz});
        center = mean;
    }
    __syncthreads();
    if (j < N)
        d[j] = local(r, p - center) - b;
    __syncthreads();
    for (int k = j / 32; k < K; k += Threads / 32) {
        float sum = 0;
        for (int v = j % 32; v < N; v += 32)
            sum += dot(a.mesh->mode[k][v], d[v]);
        for (int l = 16; l; l /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, l);
        if (j % 32 == 0)
            q[k] = sum / (1.f + g.dt * g.dt * a.mesh->omega2[k]);
    }
    __syncthreads();
    if (j < N) {
        V z = {};
        for (int k = 0; k < K; k++)
            z = z + q[k] * a.mesh->mode[k][j];
        g.body(i, g.vel) = g.body(i, g.vel) + (1.f / g.dt) * mul(r, z - d[j]);
    }
}

// XPBD on C = det(F) - 1. One multiplier per tet survives all sweeps
// of this step. Uniform nodal mass is absorbed into the multiplier.
// Damped Jacobi lets the 288 tets of one mesh share one CUDA block.
__global__ void projectVolume(Foam a) {
    __shared__ V x[N], dx[N];
    int j = threadIdx.x, i = blockIdx.x * N + j;
    Grid g = a.g;
    const Tet e = a.mesh->cells[j];
    const float alpha = 1.f / (a.invMass * a.lambda * e.vol * g.dt * g.dt);
    V pred = {};
    if (j < N) {
        V p = g.body(i, g.pos) - g.body(blockIdx.x * N, g.pos);
        pred = x[j] = p + g.dt * g.body(i, g.vel);
    }
    float multiplier = 0;
    for (int k = 0; k < 16; ++k) {
        if (j < N)
            dx[j] = {};
        __syncthreads();
        Mat f = deformation(e, x);
        Mat B{e.b[0], e.b[1], e.b[2]};
        Mat c = material::cofactor(f);
        V q1 = mul(c, B.x), q2 = mul(c, B.y), q3 = mul(c, B.z);
        V q0 = -1.f * (q1 + q2 + q3);
        float denom = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3) + alpha;
        float dl = -.125f * (dot(f.x, c.x) - 1.f + alpha * multiplier) / denom;
        multiplier += dl;
        add(dx[e.v[0]], dl * q0);
        add(dx[e.v[1]], dl * q1);
        add(dx[e.v[2]], dl * q2);
        add(dx[e.v[3]], dl * q3);
        __syncthreads();
        if (j < N)
            x[j] = x[j] + dx[j];
    }
    if (j < N)
        g.body(i, g.vel) = g.body(i, g.vel) + (1.f / g.dt) * (x[j] - pred);
}

__global__ void mixTets(const Model *mesh, const float *x, float *out) {
    int i = blockIdx.x, k = i * W + threadIdx.x;
    auto adj = mesh->adj[i % N];
    float sum = x[k];
    for (int l = 1; l <= adj[0]; l++)
        sum += x[(i - i % N + adj[l]) * W + threadIdx.x];
    out[k] = sum / (1 + adj[0]);
}
__global__ void applyNet(Grid g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.count())
        g.body(i, g.vel) = g.nodes[i].velocity - g.stats[i / N].mean;
}
} // namespace

extern "C" void foamFree(void *handle) { delete static_cast<Run *>(handle); }
extern "C" const char *foamCreate(void **handle, void *stream, float *bodies, int first, int copies,
                                const SpongeMesh *host, size_t sizeBytes, const void *weights, size_t bytes, const void *fusedConfig) {
    if (!handle)
        return "Missing foam handle";
    *handle = nullptr;
    if (!host || sizeBytes != sizeof(SpongeMesh) || !bodies || first < 0 || copies < 1 || copies > 65535 ||
        first > INT_MAX / 20 - copies * N)
        return "Invalid mesh or body range";
    if (!(host->mass > 0 && host->mu > 0 && host->lambda >= 0 && host->lmax > 0))
        return "Invalid material";
    if (bytes != (weights ? sizeof(Network) : 0))
        return "Unexpected NeDO weights";
    try {
        Run *h = new Run;
        *handle = h;
        h->first = first;
        h->mass = host->mass;
        h->mu = host->mu;
        h->lambda = host->lambda;
        h->lmax = host->lmax;
        Solver &s = h->nn;
        check(cudaGetDevice(&s.device));
        s.stream = (cudaStream_t)stream;
        auto &g = h->g;
        g = {N, 1, copies, 20, 0, 8, 0, 0, 1, bodies};
        Model m{};
        for (int t = 0; t < T; t++) {
            for (int id : host->tets[t])
                if ((unsigned)id >= N)
                    return "Invalid tetrahedron";
            memcpy(m.cells[t].v, host->tets[t], sizeof(m.cells[t].v));
            memcpy(m.cells[t].b, host->B[t], sizeof(m.cells[t].b));
            m.cells[t].vol = host->B[t][9];
        }
        for (auto &row : host->adj) {
            if ((unsigned)row[0] >= 16)
                return "Invalid degree";
            for (int j = 1; j <= row[0]; j++)
                if ((unsigned)row[j] >= N)
                    return "Invalid neighbor";
        }
        memcpy(m.adj, host->adj, sizeof(m.adj));
        memcpy(m.rest, host->rest, sizeof(m.rest));
        memcpy(m.mode, host->modes, sizeof(m.mode));
        memcpy(m.omega2, host->eigen, sizeof(m.omega2));
        check(cudaMalloc(&h->model, sizeof(m)));
        check(cudaMemcpy(h->model, &m, sizeof(m), cudaMemcpyHostToDevice));
        int n = g.count();
        check(cudaMalloc(&h->ids, n * sizeof(int)));
        g.ids = h->ids;
        std::vector<int> ids(n);
        std::iota(ids.begin(), ids.end(), first);
        check(cudaMemcpy(h->ids, ids.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        if (!weights && !fusedConfig)
            return nullptr;
        size_t scratch = 0;
        if (fusedConfig) {
            h->fused = *static_cast<const Fused *>(fusedConfig);
            s.load(&h->fused);
        } else {
            check(cublasCreate(&s.blas));
            check(cublasSetStream(s.blas, s.stream));
            check(cudaMalloc(&s.blasWorkspace, 8 << 20));
            check(cublasSetWorkspace(s.blas, s.blasWorkspace, 8 << 20));
            scratch = size_t(n) * 7 * W * sizeof(float) + sizeof(Network);
        }
        size_t size = scratch + n * sizeof(Node) + copies * sizeof(Sheet);
        check(cudaMalloc(&s.storage, size));
        check(cudaMemset(s.storage, 0, size));
        if (!fusedConfig) {
            h->temp = (float *)s.storage;
            h->weights = (Network *)(h->temp + size_t(n) * 7 * W);
            check(cudaMemcpy(h->weights, weights, bytes, cudaMemcpyHostToDevice));
        }
        g.nodes = (Node *)((char *)s.storage + scratch);
        g.stats = (Sheet *)(g.nodes + n);
        float l = logf(1e-4f);
        Sheet stats{0.f, {l, l, l}, {1.e-4f, 1.e-4f, 1.e-4f}, {}};
        std::vector<Sheet> init(copies, stats);
        check(cudaMemcpy(g.stats, init.data(), copies * sizeof(stats), cudaMemcpyHostToDevice));
        return nullptr;
    } catch (const std::exception &e) {
        static thread_local char err[256];
        snprintf(err, sizeof(err), "%s", e.what());
        return err;
    }
}

extern "C" const char *foamStep(void *handle, int method, int iterations, float dt, float *test) {
    if (!handle || iterations < 1 || !(dt > 0) || (test && method > Corotated))
        return "Invalid step";
    Run &h = *static_cast<Run *>(handle);
    h.g.dt = dt;
    Foam f{h.g, h.model, h.mu, h.lambda, 1.f / h.mass};
    // Heavy ball on the incremental potential with a curvature allowance for compression.
    float r = sqrtf(1 + 1.6f * dt * dt * h.lmax), step = 4 / ((1 + r) * (1 + r)),
          beta = (r - 1) * (r - 1) / ((r + 1) * (r + 1));
    Grid g = h.g;
    Solver &s = h.nn;
    auto st = s.stream;
    if (method == NeoHookean)
        elastic<NeoHookean><<<g.sheets, T, 0, st>>>(f, iterations, step, beta, (V *)test);
    else if (method == Corotated)
        elastic<Corotated><<<g.sheets, T, 0, st>>>(f, iterations, step, beta, (V *)test);
    else if (method == Reduced)
        modal<<<g.sheets, Threads, 0, st>>>(f);
    else if ((method == NeDO || method == NeDOXPBD) && (h.weights || s.kernels[0])) {
        // Lie split of the bulk penalty, half to each stage. The network
        // keeps some bulk stiffness while XPBD handles the other half.
        if (method == NeDOXPBD)
            f.lambda *= .5f;
        predict<<<blocks(g.count()), Threads, 0, st>>>(g);
        try {
            for (int k = 0; k < iterations; k++) {
                elastic<NeDO><<<g.sheets, T, 0, st>>>(f, 1, 0, 0);
                if (s.kernels[0]) {
                    s.optimizeFused(g, k == 0, h.fused);
                    continue;
                }
                s.optimize(g, h.weights, k == 0, h.temp,
                           [&](Grid grid, float *x, float *out, cudaStream_t stream) {
                               mixTets<<<grid.count(), W, 0, stream>>>(h.model, x, out);
                           });
            }
        } catch (...) {
            return "NeDO forward pass failed";
        }
        momentum<<<g.sheets, Threads, 0, st>>>(g);
        applyNet<<<blocks(g.count()), Threads, 0, st>>>(g);
        if (method == NeDOXPBD && h.lambda > 0) {
            projectVolume<<<g.sheets, T, 0, st>>>(f);
        }
    } else
        return "Unknown method or missing weights";
    auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// Interactive scene only. Interpolate the mouse drive over all substeps of the
// captured frame. The input buffer persists and is updated once per display frame.
namespace {
// The grip pose is local to a translating carriage in servo mode, and in world
// coordinates (zero offset and velocity) for the prescribed trajectory.
__device__ void poseLink(float *x, const float *a, const float *b, float u, V center, V velocity) {
    V p{a[0], a[1], a[2]}, q{b[0], b[1], b[2]};
    *reinterpret_cast<V *>(x) = center + (p + u * (q - p));
    float norm = 0;
    for (int k = 4; k < 8; k++) {
        x[k] = a[k - 1] + u * (b[k - 1] - a[k - 1]);
        norm += x[k] * x[k];
    }
    float inv = rsqrtf(norm);
    for (int k = 4; k < 8; k++)
        x[k] *= inv;
    *reinterpret_cast<V *>(x + 8) = velocity + V{b[7], b[8], b[9]};
    *reinterpret_cast<V *>(x + 12) = V{b[10], b[11], b[12]};
}

__global__ void mouseDrive(Foam f, const float *data, int links, int phase, int steps) {
    int j = threadIdx.x;
    Grid g = f.g;
    float u = float(phase) / steps;
    if (links) {
        // The prescribed hand must not fall between consecutive drive samples.
        // Gravity in this scene acts only on the free sponge nodes.
        if (j < N)
            g.body(j, g.vel).z -= 9.81f * g.dt;
        if (j >= links)
            return;
        // Two consecutive [links][13] Bullet 4 state tables, shortest quaternion arc.
        auto a = data + j * 13, b = a + links * 13;
        auto x = g.bodies + 20 * (g.ids[0] - links + j);
        poseLink(x, a, b, u, {}, {});
    } else if (j < N && j % 3 == 2 && data[6]) {
        // A compliant patch on the top of the sponge. No positional pins.
        V a = {data[0], data[1], data[2]}, b = {data[3], data[4], data[5]};
        V dx = a + u * (b - a) + f.mesh->rest[j] - g.body(j, g.pos);
        V &v = g.body(j, g.vel);
        V force = 110.f * dx - 1.05f * v;
        v = v + ((g.dt * f.invMass / (N / 3)) * fminf(1.f, 2.f / fmaxf(length(force), 1.e-8f))) * force;
    }
}

struct Servo {
    V center, velocity, force;
    float peak;
};
static_assert(sizeof(Servo) == 10 * sizeof(float));

__global__ void toolServo(Grid g, const float *data, Servo *state, int links, int phase, int steps) {
    __shared__ V scratch[Threads], center, velocity;
    int j = threadIdx.x;
    if (phase > 0) {
        // Project the equal-mass links back onto one translational DOF per
        // axis. Subtract grip motion, retaining the net PGS contact impulse.
        V v = {};
        if (j < links) {
            auto x = g.bodies + 20 * (g.ids[0] - links + j);
            auto b = data + (links + j) * 13;
            v = {x[8] - b[7], x[9] - b[8], x[10] - b[9]};
        }
        V sum = reduce(v, scratch);
        if (!j) {
            state->velocity = (1.f / links) * sum;
            state->center = state->center + g.dt * state->velocity;
        }
    }
    if (!j) {
        if (!phase)
            state->peak = 0;
        if (phase < steps) {
            auto p = data + 26 * links;
            V error = V{p[0], p[1], p[2]} - state->center;
            float mass = p[3], w = 6.283185307f * p[4], limit = p[5];
            // Critically damped spring, with the demo's 0.15 m/s approach
            // speed for faraway goals. Implicit damping and a vector force cap.
            V desired = (.5f * w) * error;
            desired = fminf(1.f, .15f / fmaxf(length(desired), 1.e-9f)) * desired;
            V force = (2.f * mass * w / (1.f + 2.f * g.dt * w)) * (desired - state->velocity);
            state->force = fminf(1.f, limit / fmaxf(length(force), 1.e-9f)) * force;
            state->peak = fmaxf(state->peak, length(state->force));
            state->velocity = state->velocity + (g.dt / mass) * state->force;
        }
        center = state->center;
        velocity = state->velocity;
    }
    __syncthreads();
    if (j < N && phase < steps)
        g.body(j, g.vel).z -= 9.81f * g.dt;
    if (j < links) {
        auto x = g.bodies + 20 * (g.ids[0] - links + j);
        auto a = data + j * 13;
        poseLink(x, a, a + links * 13, float(phase) / steps, center, velocity);
    }
}
} // namespace

extern "C" const char *foamServo(void *handle, const float *input, float *state,
                                int links, int phase, int steps, float dt) {
    if (!handle || !input || !state || links <= 0 || links > Threads || steps <= 0 ||
        phase < 0 || phase > steps || !(dt > 0))
        return "Invalid servo input";
    auto &h = *static_cast<Run *>(handle);
    if (links > h.first || h.g.sheets != 1)
        return "Invalid servo body range";
    h.g.dt = dt;
    toolServo<<<1, Threads, 0, h.nn.stream>>>(h.g, input, reinterpret_cast<Servo *>(state), links, phase, steps);
    auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

extern "C" const char *foamDrive(void *handle, const float *input, int links, int phase, int steps,
                                 float dt) {
    if (!handle || !input || links < 0 || links > Threads || phase < 0 || phase >= steps || !(dt > 0))
        return "Invalid drive input";
    auto &h = *static_cast<Run *>(handle);
    if (links > h.first || h.g.sheets != 1)
        return "Invalid tool body range";
    h.g.dt = dt;
    Foam f{h.g, h.model, h.mu, h.lambda, 1.f / h.mass};
    mouseDrive<<<1, Threads, 0, h.nn.stream>>>(f, input, links, phase, steps);
    auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

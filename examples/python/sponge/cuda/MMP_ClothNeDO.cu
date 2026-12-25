// NeDO's released width-96 optimizer on cloth.py's regular triangle grids.
// Equations adapted from Zhou et al., Neural Deformable Optimizer (Apache-2.0,
// nedo/nn/network.py and nedo/energy/kernels.py). MMP owns the contact solve.
// Each sheet has independent gradient normalization, step control and momentum.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cfloat>
#include <stdexcept>

namespace {
constexpr int W = 96, Threads = 128;
constexpr float Edge = .02f, Mass = .2f * Edge * Edge;
constexpr float Mu = 1.8f, Bulk = 6.f + Mu, Bend = 1.e-5f;

template<int In, int Out> struct Linear { float weight[Out * In], bias[Out]; };
struct Norm { float gain[W], bias[W]; };
struct Network {
    Linear<9, W> encode1;
    Linear<W, W> encode2;
    Norm norm1;
    Linear<W, W> projection;
    Norm norm2;
    Linear<W, 4*W> mlp1;
    Linear<4*W, W> mlp2;
    Norm output;
    Linear<W, W> dir1;
    Linear<W, 3> dir2;
    Linear<W, W> scale1;
    Linear<W, 3> scale2;
};

using V = float3;
__device__ V operator+(V a, V b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ V operator-(V a, V b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ V operator*(float s, V a) { return {s*a.x, s*a.y, s*a.z}; }
__device__ V operator*(V a, V b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
__device__ float dot(V a, V b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ V cross(V a, V b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
__device__ float length(V a) { return sqrtf(dot(a,a)); }
__device__ void add(V& a, V b) {
    atomicAdd(&a.x, b.x);
    atomicAdd(&a.y, b.y);
    atomicAdd(&a.z, b.z);
}
struct Node {
    V predicted, x, grad, lastGrad, lastStep, velocity;
    float limit;
};
struct Sheet {
    float rms;
    V logScale, scale, mean;
};
struct Grid {
    int nx, ny, sheets, stride, pos, vel;
    float dt, gravity, units;
    float* bodies;
    const int* ids; // negative body ids mark pins
    Node* nodes;
    Sheet* stats;
    __host__ __device__ int size() const { return nx*ny; }
    __host__ __device__ int count() const { return size()*sheets; }
    __device__ V& body(int i, int offset) const {
        return *reinterpret_cast<V*>(bodies + abs(ids[i])*stride + offset);
    }
};
__global__ void predict(Grid g) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= g.count()) return;
    Node& v = g.nodes[i];
    V x = g.units * (g.body(i,g.pos) - g.body(i-i%g.size(),g.pos));
    v.velocity = g.body(i,g.vel);
    V travel = (g.dt*g.units) * v.velocity;
    travel.y += g.gravity*g.dt*g.dt*g.units;
    v.predicted = v.x = g.ids[i] < 0 ? x : x+travel;
}
__global__ void inertia(Grid g) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < g.count()) {
        Node& v = g.nodes[i];
        v.grad = (Mass/(g.dt*g.dt)) * (v.x-v.predicted);
    }
}

// The two rest triangles of each cell are right isosceles, with vertex i
// at the right angle, so Dm^-1 is I / Edge in their local tangent frames.
__device__ void stretch(Node* p, int i, int j, int k) {
    V u = (1.f/Edge)*(p[j].x-p[i].x), v = (1.f/Edge)*(p[k].x-p[i].x);
    V n = cross(u,v);
    float J = fmaxf(length(n),1.e-10f);
    float a = (Bulk*(J-1.f)-Mu)/J;
    V du = (.5f*Edge)*(Mu*u + a*cross(v,n));
    V dv = (.5f*Edge)*(Mu*v + a*cross(n,u));
    add(p[i].grad, -1.f*(du+dv));
    add(p[j].grad, du);
    add(p[k].grad, dv);
}

// Derivative of .5 * weight * dihedral_angle^2 about shared edge k-l.
__device__ void bend(Node* p, int i, int j, int k, int l, float rest) {
    V a = p[k].x-p[i].x, b = p[k].x-p[j].x, edge = p[l].x-p[k].x;
    V n = cross(a,edge), m = cross(edge,b);
    float h = length(n), r = length(m), d = length(edge);
    if (fminf(h,fminf(r,d)) < 1.e-6f) return;
    n = (1.f/h)*n;
    m = (1.f/r)*m;
    float angle = atan2f(dot(edge,cross(n,m))/d, dot(n,m));
    float w = -Bend*rest*angle*d;
    V di = (w/h)*n, dj = (w/r)*m;
    V dl = (1.f/(d*d))*(dot(a,edge)*di + dot(b,edge)*dj);
    add(p[i].grad, di);
    add(p[j].grad, dj);
    add(p[k].grad, -1.f*(di+dj+dl));
    add(p[l].grad, dl);
}

__global__ void elasticity(Grid g) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= g.count()) return;
    int x = i%g.nx, y = (i/g.nx)%g.ny;
    if (x+1 == g.nx || y+1 == g.ny) return;
    int b = i+1, c = i+g.nx, d = c+1;
    stretch(g.nodes,i,c,b);
    stretch(g.nodes,d,b,c);
    bend(g.nodes,i,d,b,c,Edge*sqrtf(2.f));
    if (x) bend(g.nodes,b,c-1,i,c,Edge);
    if (y) bend(g.nodes,c,b-g.nx,i,b,Edge);
}

template<class T> __device__ T reduce(T value, T* scratch) {
    int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (int stride=Threads/2; stride; stride/=2) {
        if (t<stride) scratch[t] = scratch[t] + scratch[t+stride];
        __syncthreads();
    }
    return scratch[0];
}
__global__ void rms(Grid g, bool first) {
    int s = blockIdx.x;
    __shared__ V scratch[Threads];
    V sum = {};
    for (int j=threadIdx.x; j<g.size(); j+=Threads) {
        int i = s*g.size()+j;
        Node& v = g.nodes[i];
        if (g.ids[i]<0) v.grad = {};
        else {
            sum.x += dot(v.grad,v.grad);
            sum.y += 3.f;
        }
        if (first) v.limit = (g.dt*g.dt/Mass)*length(v.grad);
    }
    sum = reduce(sum,scratch);
    if (!threadIdx.x) g.stats[s].rms = fmaxf(FLT_MIN, sqrtf(sum.x/fmaxf(1.f,sum.y)));
}
__device__ float clip(float x, float s) { return 10.f*tanhf(.1f*(x/s)); }
__global__ void features(Grid g, float* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=g.count()) return;
    Node& v = g.nodes[i];
    Sheet s = g.stats[i/g.size()];
    V a = v.grad, b = v.lastGrad, c = v.lastStep;
    V* f = reinterpret_cast<V*>(out)+3*i;
    f[0] = {clip(a.x,s.rms),clip(a.y,s.rms),clip(a.z,s.rms)};
    f[1] = {clip(b.x,s.rms),clip(b.y,s.rms),clip(b.z,s.rms)};
    f[2] = {clip(c.x,s.scale.x),clip(c.y,s.scale.y),clip(c.z,s.scale.z)};
    v.lastGrad = a;
}

enum Activation { Identity, Silu, Gelu };
template<int Width, Activation Act>
__global__ void activate(float* x, const float* bias, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*Width) return;
    float a = x[i]+bias[i%Width];
    if (Act == Silu) a = a/(1.f+expf(-a));
    if (Act == Gelu) a = .5f*a*(1.f+erff(.70710678118f*a));
    x[i] = a;
}

__global__ void normalize(float* x, const float* residual, const Norm* norm, float* out) {
    int k = threadIdx.x, i = blockIdx.x*W+k;
    __shared__ float scratch[Threads];
    float a = 0;
    if (k<W) {
        a = x[i] + (residual ? residual[i] : 0.f);
        x[i] = a;
    }
    float mean = reduce(a,scratch)/W;
    __syncthreads();
    a = k<W ? a-mean : 0.f;
    float var = reduce(a*a,scratch)/W;
    if (k<W) out[i] = a*rsqrtf(var+1.e-5f)*norm->gain[k]+norm->bias[k];
}

// Six incident edges in the interior, plus NeDO's self loop.
__global__ void neighbors(Grid g, const float* x, float* out) {
    int i = blockIdx.x, k = i*W+threadIdx.x;
    int col = i%g.nx, row = (i/g.nx)%g.ny;
    bool l = col>0, r = col+1<g.nx, u = row>0, d = row+1<g.ny;
    float sum = x[k];
    if (l) sum += x[k-W];
    if (r) sum += x[k+W];
    if (u) sum += x[k-W*g.nx];
    if (d) sum += x[k+W*g.nx];
    if (l && d) sum += x[k+W*(g.nx-1)];
    if (r && u) sum += x[k-W*(g.nx-1)];
    out[k] = sum / (1+l+r+u+d+(l&&d)+(r&&u));
}
__global__ void pool(Grid g, const float* hidden, float* out) {
    int i = blockIdx.x*W+threadIdx.x;
    float a = 0;
    for (int j=0; j<g.size(); ++j) a += hidden[blockIdx.x*W*g.size()+j*W+threadIdx.x];
    out[i] = a/g.size();
}
__device__ float control(float x, float old) {
    return fmaxf(-20.f,old + 2.f*tanhf(.5f*x) - 1.f);
}
__global__ void scale(Grid g, const V* logits) {
    int s = blockIdx.x*blockDim.x + threadIdx.x;
    if (s>=g.sheets) return;
    Sheet& h = g.stats[s];
    V a = h.logScale, b = logits[s];
    a = {control(b.x,a.x),control(b.y,a.y),control(b.z,a.z)};
    h.logScale = a;
    h.scale = {expf(a.x),expf(a.y),expf(a.z)};
}
__global__ void update(Grid g, const V* direction) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=g.count() || g.ids[i]<0) return;
    Node& v = g.nodes[i];
    V d = direction[i];
    V x = v.x + g.stats[i/g.size()].scale * V{tanhf(d.x),tanhf(d.y),tanhf(d.z)};
    v.lastStep = x - v.x;
    v.x = x;
}

// Bound the correction near equilibrium. A learned step on a nearly zero
// normalized gradient can otherwise keep kicking a sheet at rest.
__global__ void momentum(Grid g) {
    __shared__ V scratch[Threads];
    __shared__ int pinned;
    if (!threadIdx.x) pinned = 0;
    __syncthreads();
    int s = blockIdx.x;
    V sum = {};
    for (int j=threadIdx.x; j<g.size(); j+=Threads) {
        int i = s*g.size()+j;
        Node& v = g.nodes[i];
        if (g.ids[i]<0) atomicExch(&pinned,1);
        V dx = v.x - v.predicted;
        float bound = fminf(1.f,v.limit/fmaxf(1.e-12f,length(dx)));
        V dv = (bound/(g.dt*g.units))*dx;
        v.velocity = v.velocity + dv;
        sum = sum + dv;
    }
    sum = reduce(sum,scratch);
    // Internal forces cannot accelerate a free sheet. Pins can supply a reaction.
    if (!threadIdx.x) g.stats[s].mean = pinned ? V{} : (1.f/g.size())*sum;
}
__global__ void finish(Grid g) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=g.count() || g.ids[i]<0) return;
    // Equal and opposite damping along the grid edges leaves uniform motion intact.
    int x = i%g.nx, y = (i/g.nx)%g.ny;
    V v = g.nodes[i].velocity, lap = {};
    if (x) lap = lap + (g.nodes[i-1].velocity-v);
    if (y) lap = lap + (g.nodes[i-g.nx].velocity-v);
    if (x+1<g.nx) lap = lap + (g.nodes[i+1].velocity-v);
    if (y+1<g.ny) lap = lap + (g.nodes[i+g.nx].velocity-v);
    g.body(i,g.vel) = v - g.stats[i/g.size()].mean + fminf(9.f*g.dt,.1f)*lap;
}

int blocks(int n) { return (n+Threads-1)/Threads; }
template<Activation Act=Identity, int In, int Out>
void dense(cublasHandle_t handle, cudaStream_t stream, const Linear<In,Out>* layer,
           int n, const float* x, float* y) {
    float a = 1.f, b = 0.f;
    auto status = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, Out,n,In,
                              &a,layer->weight,In,x,In,&b,y,Out);
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
    activate<Out,Act><<<blocks(n*Out),Threads,0,stream>>>(y,layer->bias,n);
}

// ABI shared with cloth_nedo_fused.py. Only device pointers are runtime
// arguments to the four kernels. Shapes are specialized ahead of time.
struct Kernel {
    const char *cubin, *name;
    void* args[20];
    int blocks, threads, shared;
};
struct Inputs { V *grad, *prev, *step, *log, *delta, *newLog; };
struct Fused { Inputs data; Kernel kernels[4]; };

__global__ void gather(Grid g, Inputs f, bool first) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= g.count()) return;
    int s = i/g.size();
    Node& v = g.nodes[i];
    if (i%g.size()==0) f.log[s] = g.stats[s].logScale;
    f.prev[i] = v.lastGrad;
    f.step[i] = v.lastStep;
    f.grad[i] = v.lastGrad = g.ids[i]<0 ? V{} : v.grad;
    if (first) v.limit = (g.dt*g.dt/Mass)*length(v.lastGrad);
}
__global__ void applyFused(Grid g, Inputs f) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= g.count()) return;
    int s = i/g.size();
    if (i%g.size()==0) g.stats[s].logScale = f.newLog[s];
    if (g.ids[i]<0) return;
    Node& v = g.nodes[i];
    V x = v.x + f.delta[i];
    v.lastStep = x - v.x;
    v.x = x;
}

void driverCheck(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(message ? message : "NeDO CUDA driver error");
}

struct Solver {
    CUmodule modules[4] = {};
    CUfunction kernels[4] = {};
    cublasHandle_t blas = nullptr;
    void* blasWorkspace = nullptr;
    cudaGraphExec_t graph = nullptr;
    cudaGraph_t child = nullptr;
    cudaStream_t stream = nullptr;
    void* storage = nullptr;
    int device;
    ~Solver() {
        cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (child) cudaGraphDestroy(child);
        for (auto module : modules) if (module) cuModuleUnload(module);
        if (blas) cublasDestroy(blas);
        if (blasWorkspace) cudaFree(blasWorkspace);
        if (storage) cudaFree(storage);
    }

    void load(Fused* fused) {
        for (int i=0;i<4;i++) {
            Kernel& k = fused->kernels[i];
            driverCheck(cuModuleLoadData(&modules[i],k.cubin));
            driverCheck(cuModuleGetFunction(&kernels[i],modules[i],k.name));
            if (k.shared>49152)
                driverCheck(cuFuncSetAttribute(kernels[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,k.shared));
        }
    }

    void optimizeFused(Grid g, bool first, Fused& fused) {
        int n = g.count();
        gather<<<blocks(n),Threads,0,stream>>>(g,fused.data,first);
        for (int i=0;i<4;i++) {
            Kernel& kernel = fused.kernels[i];
            // The last two slots consumed by Triton are null scratch pointers.
            void* args[20];
            for (int j=0;j<20;j++) args[j] = &kernel.args[j];
            driverCheck(cuLaunchKernel(kernels[i],kernel.blocks,g.sheets,1,kernel.threads,1,1,
                                      kernel.shared,stream,args,nullptr));
        }
        applyFused<<<blocks(n),Threads,0,stream>>>(g,fused.data);
    }

    void recordFused(Grid g, int iterations, Fused* fused) {
        int n = g.count();
        predict<<<blocks(n),Threads,0,stream>>>(g);
        for (int k=0;k<iterations;k++) {
            inertia<<<blocks(n),Threads,0,stream>>>(g);
            elasticity<<<blocks(n),Threads,0,stream>>>(g);
            optimizeFused(g,k==0,*fused);
        }
        momentum<<<g.sheets,Threads,0,stream>>>(g);
        finish<<<blocks(n),Threads,0,stream>>>(g);
    }

    // Shared optimizer. The material supplies its own energy gradient and adjacency.
    template<class Mix>
    void optimize(Grid g, const Network* w, bool first, float* temp, Mix mix) {
        int n = g.count(), s = g.sheets;
        float *h = temp, *a = h+n*W, *b = a+n*W, *wide = b+n*W;
        rms<<<s,Threads,0,stream>>>(g,first);
        features<<<blocks(n),Threads,0,stream>>>(g,b);
        dense<Silu>(blas,stream,&w->encode1,n,b,a);
        dense(blas,stream,&w->encode2,n,a,h);
        normalize<<<n,Threads,0,stream>>>(h,nullptr,&w->norm1,a);
        mix(g,a,b,stream);
        dense(blas,stream,&w->projection,n,b,a);
        normalize<<<n,Threads,0,stream>>>(h,a,&w->norm2,b);
        dense<Gelu>(blas,stream,&w->mlp1,n,b,wide);
        dense(blas,stream,&w->mlp2,n,wide,a);
        normalize<<<n,Threads,0,stream>>>(h,a,&w->output,b);
        dense<Silu>(blas,stream,&w->dir1,n,b,a);
        dense(blas,stream,&w->dir2,n,a,wide);
        // Both heads take the *normalized* encoding. The scale head
        // pools this over the sheet, the direction head runs per vertex.
        pool<<<s,W,0,stream>>>(g,b,h);
        dense<Silu>(blas,stream,&w->scale1,s,h,a);
        dense(blas,stream,&w->scale2,s,a,b);
        scale<<<blocks(s),Threads,0,stream>>>(g,reinterpret_cast<V*>(b));
        update<<<blocks(n),Threads,0,stream>>>(g,reinterpret_cast<V*>(wide));
    }
    void record(Grid g, const Network* w, int iterations, float* temp) {
        int n = g.count(), s = g.sheets;
        predict<<<blocks(n),Threads,0,stream>>>(g);
        for (int k=0;k<iterations;k++) {
            inertia<<<blocks(n),Threads,0,stream>>>(g);
            elasticity<<<blocks(n),Threads,0,stream>>>(g);
            optimize(g,w,k==0,temp,[](Grid grid, float* a, float* b, cudaStream_t st) {
                neighbors<<<grid.count(),W,0,st>>>(grid,a,b);
            });
        }
        momentum<<<s,Threads,0,stream>>>(g);
        finish<<<blocks(n),Threads,0,stream>>>(g);
    }
};

void check(cudaError_t err) {
    if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
void check(cublasStatus_t err) {
    if (err!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(err));
}
} // namespace

#ifndef MMP_NEDO_EMBEDDED
// Called once per body buffer / dt. No world pointers are retained across a rebind.
#define NEDO_API extern "C" __attribute__((visibility("default")))
NEDO_API const char* nedoCreate(void** result, int device, cudaStream_t stream,
    float* bodies, int stride, int pos, int vel, int nx, int ny, int sheets, int iterations,
    float dt, float gravity, float units, const int* ids, const void* weights, size_t bytes, Fused* fused) {
    if (bytes!=sizeof(Network)) return "unexpected NeDO weight layout";
    if (nx<2 || ny<2 || sheets<1 || iterations<1 || dt<=0) return "invalid fabric dimensions or timestep";
    Solver* solver = new Solver;
    solver->device = device;
    solver->stream = stream;
    cudaGraph_t graph = nullptr;
    bool capturing = false;
    try {
        check(cudaSetDevice(device));
        if (fused) solver->load(fused);
        else {
            check(cublasCreate(&solver->blas));
            check(cublasSetStream(solver->blas,stream));
            // Child graphs cannot contain allocation nodes. Give cuBLAS a
            // persistent workspace before capturing any of the GEMMs.
            constexpr size_t workspaceBytes = 8 << 20;
            check(cudaMalloc(&solver->blasWorkspace, workspaceBytes));
            check(cublasSetWorkspace(solver->blas,solver->blasWorkspace,workspaceBytes));
        }
        Grid g{nx,ny,sheets,stride,pos,vel,dt,gravity,units,bodies};
        size_t n = g.count();
        size_t work = fused ? 0 : n*7*W*sizeof(float) + sizeof(Network);
        check(cudaMalloc(&solver->storage, work+n*(sizeof(Node)+sizeof(int))+sheets*sizeof(Sheet)));
        auto* scratch = static_cast<float*>(solver->storage);
        auto* w = fused ? nullptr : reinterpret_cast<Network*>(scratch+n*7*W);
        g.nodes = reinterpret_cast<Node*>(static_cast<char*>(solver->storage)+work);
        g.stats = reinterpret_cast<Sheet*>(g.nodes+n);
        int* indices = reinterpret_cast<int*>(g.stats+sheets);
        g.ids = indices;
        if (!fused) check(cudaMemcpy(w,weights,bytes,cudaMemcpyHostToDevice));
        check(cudaMemcpy(indices,ids,n*sizeof(int),cudaMemcpyHostToDevice));
        check(cudaMemsetAsync(g.nodes,0,n*sizeof(Node),stream));
        constexpr float initial = 1.e-4f;
        float log = logf(initial);
        Sheet start{0.f,{log,log,log},{initial,initial,initial},{}};
        for (int i=0;i<sheets;++i)
            check(cudaMemcpyAsync(g.stats+i,&start,sizeof(Sheet),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        capturing = true;
        if (fused) solver->recordFused(g,iterations,fused);
        else solver->record(g,w,iterations,scratch);
        check(cudaGetLastError());
        capturing = false;
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&solver->graph,graph,0));
        solver->child = graph;
        *result = solver;
        return nullptr;
    } catch (const std::exception& ex) {
        static thread_local char error[512];
        snprintf(error,sizeof(error),"%s",ex.what());
        if (capturing) cudaStreamEndCapture(stream,&graph);
        if (graph) cudaGraphDestroy(graph);
        delete solver;
        return error;
    }
}

NEDO_API const char* nedoStep(void* handle) {
    auto* solver = static_cast<Solver*>(handle);
    auto err = cudaSetDevice(solver->device);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t parent = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t count = 0;
    if (err==cudaSuccess)
#if CUDART_VERSION >= 13000
        err = cudaStreamGetCaptureInfo(solver->stream,&status,nullptr,&parent,&deps,nullptr,&count);
#else
        err = cudaStreamGetCaptureInfo_v2(solver->stream,&status,nullptr,&parent,&deps,&count);
#endif
    if (err==cudaSuccess && status==cudaStreamCaptureStatusActive) {
        // cudaGraphLaunch cannot run during stream capture. Splice in a copy
        // of the elasticity graph between this substep and collision detection.
        cudaGraphNode_t node;
        err = cudaGraphAddChildGraphNode(&node,parent,deps,count,solver->child);
        if (err==cudaSuccess)
#if CUDART_VERSION >= 13000
            err = cudaStreamUpdateCaptureDependencies(solver->stream,&node,nullptr,1,cudaStreamSetCaptureDependencies);
#else
            err = cudaStreamUpdateCaptureDependencies(solver->stream,&node,1,cudaStreamSetCaptureDependencies);
#endif
    } else if (err==cudaSuccess) err = cudaGraphLaunch(solver->graph,solver->stream);
    return err==cudaSuccess ? nullptr : cudaGetErrorString(err);
}
NEDO_API void nedoDestroy(void* handle) { delete static_cast<Solver*>(handle); }
#endif

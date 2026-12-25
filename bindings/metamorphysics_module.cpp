/*
pybind11 bindings for the Metamorphysics rigid body pipeline.

The point of these bindings is to keep the simulation on the GPU. `step()` runs
the whole pipeline there, and `sync_transforms_to_vbo()` writes the resulting
world transforms straight into an OpenGL instance buffer that the caller has
mapped for CUDA - body state never round-trips through the CPU. The CPU-side
accessors (`get_positions()` and friends) are there for debugging and say so.
*/
#include <cstring>
#include <limits>
#include "b4_pybind_bridge.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/eval.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <cmath>
#include <memory>
#include <optional>
#include <array>
#include <tuple>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <set>
#include <dlfcn.h>
#include <mutex>
#include <condition_variable>  //	(split_step.inc: a thread per GPU)
#include <thread>
#include <string>
#include <vector>

#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_parallel_linear_bvh_broadphase_cuda.h"
#include "bullet4/broadphase/gpu_robot_broadphase_cuda.h"
#ifdef B4_CPU
#include "bullet4/broadphase/dynamic_bvh_broadphase.h"
#define B4_DEFAULT_BROADPHASE "dbvh"
#else
#define B4_DEFAULT_BROADPHASE "lbvh"
#endif
#include "bullet4/narrowphase/convex_hull_contact_cuda.h"
#include "bullet4/narrowphase/kernels/convex_distance_cuda.h"
#include "bullet4/narrowphase/kernels/sat_clip_hull_contacts_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/convex_hull_utils_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_dvi_solver_cuda.h"
#include "bullet4/rigidbody/gpu_primal_newton_solver_cuda.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/dat_cuda.h"
#include "bullet4/rigidbody/solver_cuda.h"

#include "bullet4/collision/broad_phase/shared/aabb.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/collision/narrow_phase/contact4.h"
#include "bullet4/collision/narrow_phase/raycast_info.h"
#include "bullet4/collision/narrow_phase/shared/rigid_body_data.h"
#include "bullet4/rigidbody/gpu_generic_constraint.h"

#include "render_sync_cuda.h"
#include "seam_exchange_cuda.h"
#include "robot_halo_cuda.h"
#include "profile_zones.h"
#include "world_frontend.inc"  //	kWorldSplit, kWorldFrontend: world_split.py, world_frontend.py (CMakeLists.txt)

void bindPiper(pybind11::module_& m);
void bindSdf(pybind11::module_& m);
void bindDat(pybind11::module_& m);   // dat_bindings.cpp
void bindCloth(pybind11::module_& m);   // cloth_bindings.cpp
void bindDeformable(pybind11::module_& m);  // deformable_bindings.cpp
void bindHouseAnts(pybind11::module_& m);  // house_ants_bindings.cpp
#ifndef B4_CPU  //	(tensor cores: CUDA only)
void bindNeuralClock(pybind11::module_& m);  // neural_clock_bindings.cpp
#endif
void bindRotation(pybind11::module_& m);  // rotation_bindings.cpp
void bindWarmStarts(pybind11::module_& m);  // warmstart_bindings.cpp (after NativeWorld)
void bindKernelSwitch(pybind11::module_& m);  // kernel_switch_bindings.cpp
void bindMeshQuery(pybind11::module_& m);  // mesh_query_bindings.cpp
#ifndef B4_CPU
void initKernelSwitchFromEnvironment(pybind11::module_& m);
#endif

namespace py = pybind11;
using namespace pybind11::literals;

//	b4_ProfileCountsCUDA.cu: the contact point total of `n` manifolds, summed on the GPU (--profile only).
long long b4_SumContactPointsCUDA(const void* contacts, int n, int stride, int countOffset, cudaStream_t stream,
								   long long* usedManifolds, const int* liveCount);

namespace
{
//	A renderer buffer's address (TinyOpenGL3App.cuda_map_vbo()'s, or another device array) must be memory a kernel can
//	write. cuda_map_vbo() does not report a failed mapping: it then hands out small offsets from a null pointer, and the
//	first kernel that writes there stops with "an illegal memory access" at a later synchronization, far from the
//	cause. The usual reason is a window whose OpenGL context is on a GPU that CUDA cannot see (CUDA_VISIBLE_DEVICES
//	without the display's GPU). Device, managed and registered host memory pass (a split world's arrays may be on
//	another GPU); only addresses CUDA does not know are refused.
void checkRenderPointer(std::uintptr_t ptr, const char* what)
{
	if (!ptr)
		throw std::invalid_argument(std::string(what) + " must be a non-null device pointer");
#ifndef B4_CPU
	cudaPointerAttributes attributes{};
	const cudaError_t result = cudaPointerGetAttributes(&attributes, reinterpret_cast<const void*>(ptr));
	if (result == cudaSuccess && attributes.type != cudaMemoryTypeUnregistered)
		return;
	cudaGetLastError();  //	(not a sticky error: clear it, so that a later check does not report it)
	int device = -1;
	cudaGetDevice(&device);
	const char* visible = getenv("CUDA_VISIBLE_DEVICES");
	char address[32];
	snprintf(address, sizeof(address), "0x%llx", (unsigned long long)ptr);
	throw std::runtime_error(
		std::string(what) + " (" + address + ") is not memory that CUDA device " + std::to_string(device) +
		" can write. If it comes from TinyOpenGL3App.cuda_map_vbo(), the OpenGL buffer could not be mapped: the "
		"window's OpenGL context is probably on a GPU that CUDA cannot see" +
		(visible ? std::string(" (CUDA_VISIBLE_DEVICES=") + visible + ")" : std::string()) +
		". Make the display's GPU visible to CUDA, or run without a window (--headless).");
#endif
}

//	The profiler needs the GPU drained on both sides of every zone; see
//	profile_start below.
//	(not while work is captured into a CUDA graph: a wait there would break the capture, and the zone times the
//	capture's host work instead)
#ifdef B4_CPU
//	The CPU backend times every launch: the kernels by their time, per profiled frame (step), longest first.
void printCpuKernelProfile(int numSteps, const char* unit)
{
	std::vector<mmp_cpu::KernelStats> kernels(512);
	const int n = std::min(mmp_cpu::kernelProfile(kernels.data(), (int)kernels.size()), (int)kernels.size());
	if (n <= 0)
		return;
	const double perUnit = 1.0 / std::max(1, numSteps);
	double total = 0;
	for (int i = 0; i < n; i++)
		total += kernels[(size_t)i].seconds;
	std::printf("\nCPU kernels (%d threads), every launch timed: ms/%s, launches/%s, blocks/launch, threads/block; coop: "
				"barriers or warp collectives, run as fibers\n",
				mmp_cpu::hardwareThreads(), unit, unit);
	std::printf("%-58s %9s %6s %9s %10s %8s %5s\n", "kernel", "ms", "%", "launches", "blocks", "threads", "coop");
	for (int i = 0; i < n; i++)
	{
		const mmp_cpu::KernelStats& k = kernels[(size_t)i];
		std::printf("%-58.58s %9.3f %6.1f %9.2f %10.1f %8.0f %5s\n", k.name, 1000.0 * k.seconds * perUnit,
					total > 0 ? 100.0 * k.seconds / total : 0.0, k.launches * perUnit, (double)k.blocks / k.launches,
					(double)k.threads / std::max(1ll, k.blocks), k.cooperative ? "yes" : "");
	}
	std::printf("%-58s %9.3f\n", "all kernels", 1000.0 * total * perUnit);
}
#endif

void drainCudaForProfile()
{
	if (!b4_Capturing())
		cudaStreamSynchronize(0);
}

//	The calling thread's device: the threads of a scene split across GPUs each drive one.
int currentDeviceForProfile()
{
	int device = -1;
	if (cudaGetDevice(&device) != cudaSuccess)
		return -1;
	return device;
}

//	profile_start(gpu=True) marks the zone boundaries with CUDA events, on the stream of the world this
//	thread stepped (or created) last; in a step being captured they become event nodes of its graph.
//	The events are pooled: one can be reused once the GPU is past it.
struct GpuMarkForProfile
{
	cudaEvent_t event;
	int device;
};
thread_local cudaStream_t t_profileStream = 0;
thread_local int t_profileDevice = 0;
std::mutex s_gpuMarksMutex;
std::vector<GpuMarkForProfile*> s_freeGpuMarks;

void releaseGpuMarkForProfile(void* mark)
{
	if (!mark)
		return;
	std::lock_guard<std::mutex> lock(s_gpuMarksMutex);
	s_freeGpuMarks.push_back(static_cast<GpuMarkForProfile*>(mark));
}

bool capturingForProfile()
{
	cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
	return cudaStreamIsCapturing(t_profileStream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

void* markGpuForProfile()
{
	GpuMarkForProfile* mark = 0;
	{
		std::lock_guard<std::mutex> lock(s_gpuMarksMutex);
		for (size_t i = s_freeGpuMarks.size(); i-- > 0;)
			if (s_freeGpuMarks[i]->device == t_profileDevice)
			{
				mark = s_freeGpuMarks[i];
				s_freeGpuMarks.erase(s_freeGpuMarks.begin() + i);
				break;
			}
	}
	if (!mark)
	{
		int current = 0;
		cudaGetDevice(&current);
		if (current != t_profileDevice)
			cudaSetDevice(t_profileDevice);
		cudaEvent_t event;
		const cudaError_t err = cudaEventCreate(&event);
		if (current != t_profileDevice)
			cudaSetDevice(current);
		if (err != cudaSuccess)
		{
			cudaGetLastError();
			return 0;
		}
		mark = new GpuMarkForProfile{event, t_profileDevice};
	}
	//	(outside a capture the external flag is an error)
	const cudaError_t err = capturingForProfile()
								? cudaEventRecordWithFlags(mark->event, t_profileStream, cudaEventRecordExternal)
								: cudaEventRecord(mark->event, t_profileStream);
	if (err != cudaSuccess)
	{
		cudaGetLastError();
		releaseGpuMarkForProfile(mark);
		return 0;
	}
	return mark;
}

int gpuElapsedForProfile(void* start, void* end, double* seconds, bool wait)
{
	if (!start || !end)
		return -1;
	const cudaEvent_t a = static_cast<GpuMarkForProfile*>(start)->event;
	const cudaEvent_t b = static_cast<GpuMarkForProfile*>(end)->event;
	if (wait && cudaEventSynchronize(b) != cudaSuccess)
	{
		cudaGetLastError();
		return -1;
	}
	float ms = 0.f;
	const cudaError_t err = cudaEventElapsedTime(&ms, a, b);
	if (err == cudaErrorNotReady && !wait)
		return 0;
	if (err != cudaSuccess)
	{
		cudaGetLastError();
		return -1;
	}
	*seconds = 1e-3 * ms;
	return 1;
}

const b4_cuda_example::GpuMarkers s_gpuMarkersForProfile = {&markGpuForProfile, &gpuElapsedForProfile,
															  &releaseGpuMarkForProfile, &capturingForProfile};

//	The stream (and its device) --profile-gpu marks on this thread.
void setProfileStream(cudaStream_t stream, int device)
{
	t_profileStream = stream;
	t_profileDevice = device;
}

///	The unit cube used for box shapes; scaled per shape at registration.
const float g_unitCube[8][4] = {
	{-1, -1, -1, 0}, {1, -1, -1, 0}, {1, 1, -1, 0}, {-1, 1, -1, 0},
	{-1, -1, 1, 0}, {1, -1, 1, 0}, {1, 1, 1, 0}, {-1, 1, 1, 0},
};

///	A plain block of device memory, so external code can hand buffers to the
///	stage API from Python without pulling in warp/torch/cupy. Anything that
///	already has device pointers (warp arrays, torch tensors) can be passed
///	straight to the stage calls instead - this is only for the simple cases.
///	Makes `device` current for its lifetime and restores the previous one, so a
///	World on a second GPU can be driven from any thread - the CUDA runtime's
///	current device is per host thread - without disturbing the caller's (e.g.
///	the one the OpenGL interop runs on). -1 leaves the current device alone.
struct DeviceScope
{
	int previous = -1;
	explicit DeviceScope(int device)
	{
		if (device < 0)
			return;
		cudaGetDevice(&previous);
		if (previous != device)
			cudaSetDevice(device);
		else
			previous = -1;
	}
	~DeviceScope()
	{
		if (previous >= 0)
			cudaSetDevice(previous);
	}
	DeviceScope(const DeviceScope&) = delete;
	DeviceScope& operator=(const DeviceScope&) = delete;
};

int currentDevice()
{
	int device = 0;
	cudaGetDevice(&device);
	return device;
}

int checkedDevice(int device)
{
	int count = 0;
	if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
		throw std::runtime_error("no CUDA device");
	if (device < -1 || device >= count)
		throw std::invalid_argument("device must be -1 (the current one) or 0.." + std::to_string(count - 1));
	return device < 0 ? currentDevice() : device;
}

//	NVML, loaded when first needed so that the module does not depend on it.
struct Nvml
{
	typedef int (*InitFn)();
	typedef int (*ByPciFn)(const char*, void**);
	typedef int (*LinkStateFn)(void*, unsigned, int*);
	ByPciFn byPci = 0;
	LinkStateFn linkState = 0;
	bool ok = false;
	Nvml()
	{
		void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
		if (!lib)
			return;
		InitFn init = (InitFn)dlsym(lib, "nvmlInit_v2");
		byPci = (ByPciFn)dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
		linkState = (LinkStateFn)dlsym(lib, "nvmlDeviceGetNvLinkState");
		ok = init && byPci && linkState && init() == 0;
	}
};

//	How many NVLinks of a CUDA device are active; -1 when NVML cannot say.
int activeNvLinks(int cudaDevice)
{
	static Nvml nvml;
	if (!nvml.ok)
		return -1;
	char bus[32];
	if (cudaDeviceGetPCIBusId(bus, sizeof(bus), cudaDevice) != cudaSuccess)
		return -1;
	void* handle = 0;
	if (nvml.byPci(bus, &handle) != 0)
		return -1;
	int active = 0;
	for (unsigned link = 0; link < 18; ++link)
	{
		int state = 0;
		if (nvml.linkState(handle, link, &state) == 0 && state)
			++active;
	}
	return active;
}

//	Ordered pairs (a, b) whose peer access this module has enabled: a's kernels and copies reach b's memory.
std::set<std::pair<int, int>>& enabledPeers()
{
	static std::set<std::pair<int, int>> pairs;
	return pairs;
}

bool canAccessPeer(int a, int b)
{
	int can = 0;
	return a != b && cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can;
}

///	One entry per pair of devices: whether each can reach the other, whether that access is enabled, the
///	driver's performance rank of the link (lower is faster), the NVLinks each device has up, and what that
///	adds up to - "nvlink", "pcie_p2p" (direct over PCIe) or "host_staged" (the driver copies through the host).
py::list peerInfo(const std::vector<int>& devices)
{
	py::list out;
	for (size_t i = 0; i < devices.size(); ++i)
		for (size_t j = i + 1; j < devices.size(); ++j)
		{
			const int a = checkedDevice(devices[i]), b = checkedDevice(devices[j]);
			const bool ab = canAccessPeer(a, b), ba = canAccessPeer(b, a);
			int rank = -1;
			if (ab)
				cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, a, b);
			const int linksA = activeNvLinks(a), linksB = activeNvLinks(b);
			const bool enabled = enabledPeers().count({a, b}) && enabledPeers().count({b, a});
			const bool nvlink = ab && ba && linksA > 0 && linksB > 0;
			py::dict d;
			d["a"] = a;
			d["b"] = b;
			d["can_access"] = ab && ba;
			d["enabled"] = enabled;
			d["performance_rank"] = rank;
			d["nvlinks_a"] = linksA;
			d["nvlinks_b"] = linksB;
			d["kind"] = nvlink ? "nvlink" : (ab && ba ? "pcie_p2p" : "host_staged");
			out.append(d);
		}
	return out;
}


///	The device a pointer lives on (for host <-> device copies from any thread);
///	-1 for host memory.
int pointerDevice(const void* ptr)
{
	cudaPointerAttributes attributes;
	if (cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess)
	{
		cudaGetLastError();
		return -1;
	}
	return attributes.type == cudaMemoryTypeDevice ? attributes.device : -1;
}

class DeviceBuffer
{
public:
	explicit DeviceBuffer(size_t numBytes, int device = -1) : m_size(numBytes), m_device(checkedDevice(device))
	{
		if (numBytes == 0)
			throw std::invalid_argument("size must be non-zero");
		DeviceScope scope(m_device);
		if (cudaMalloc(&m_ptr, numBytes) != cudaSuccess)
			throw std::runtime_error("cudaMalloc failed");
	}
	~DeviceBuffer()
	{
		DeviceScope scope(m_device);
		if (m_ptr)
			cudaFree(m_ptr);
	}
	int device() const { return m_device; }
	DeviceBuffer(const DeviceBuffer&) = delete;
	DeviceBuffer& operator=(const DeviceBuffer&) = delete;

	void upload(py::buffer data)
	{
		py::buffer_info info = data.request();
		const size_t bytes = (size_t)info.size * (size_t)info.itemsize;
		if (bytes > m_size)
			throw std::invalid_argument("upload larger than the buffer");
		DeviceScope scope(m_device);
		if (cudaMemcpy(m_ptr, info.ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			throw std::runtime_error("cudaMemcpy host->device failed");
	}

	py::bytes download(size_t numBytes) const
	{
		if (numBytes == 0 || numBytes > m_size)
			numBytes = m_size;
		std::string out(numBytes, '\0');
		DeviceScope scope(m_device);
		if (cudaMemcpy(&out[0], m_ptr, numBytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			throw std::runtime_error("cudaMemcpy device->host failed");
		return py::bytes(out);
	}

	std::uintptr_t ptr() const { return reinterpret_cast<std::uintptr_t>(m_ptr); }
	size_t size() const { return m_size; }

private:
	void* m_ptr = nullptr;
	size_t m_size = 0;
	int m_device = 0;
};

///	Owns the three pipeline objects and keeps them in a valid order of use.
///	A GJK port by name (NarrowphaseCollision/gjk/b4_GjkCommon.h, b4_gjk::Method).
int gjkMethod(const std::string& name)
{
	if (name == "jolt") return 0;
	if (name == "mujoco") return 1;
	if (name == "bullet") return 2;
	throw std::invalid_argument("method must be 'bullet', 'jolt' or 'mujoco'");
}

///	epa=True needs Bullet's GJK, whose simplexes the EPA stage starts from.
void checkEpaMethod(int method, bool epa)
{
	if (epa && method != gjkMethod("bullet")) throw std::invalid_argument("epa=True needs method='bullet'");
}

///	Convex distance answers (b4_cuConvexDistance, `shape` of them: (pairs,) or (configurations, pairs)) as a dict of
///	arrays: distance, separation, point_a, point_b, normal (shape + (3,)), iterations, status.
py::dict convexDistanceArrays(const std::vector<b4_cuConvexDistance>& d, std::vector<ssize_t> shape)
{
	std::vector<ssize_t> shape3 = shape;
	shape3.push_back(3);
	py::array_t<float> distance(shape), separation(shape), pointA(shape3), pointB(shape3), normal(shape3);
	py::array_t<int> iterations(shape), status(shape);
	float *dist = distance.mutable_data(), *sep = separation.mutable_data(), *a = pointA.mutable_data(),
		  *b = pointB.mutable_data(), *n = normal.mutable_data();
	int *it = iterations.mutable_data(), *st = status.mutable_data();
	for (size_t i = 0; i < d.size(); i++)
	{
		dist[i] = d[i].m_distance;
		sep[i] = d[i].m_separation;
		it[i] = d[i].m_iterations;
		st[i] = d[i].m_status;
		for (int k = 0; k < 3; k++)
		{
			a[3 * i + k] = d[i].m_pointA.s[k];
			b[3 * i + k] = d[i].m_pointB.s[k];
			n[3 * i + k] = d[i].m_normal.s[k];
		}
	}
	return py::dict("distance"_a = distance, "separation"_a = separation, "point_a"_a = pointA, "point_b"_a = pointB,
					"normal"_a = normal, "iterations"_a = iterations, "status"_a = status);
}

///	A device allocation that only grows.
struct GrowingBuffer
{
	void* ptr = nullptr;
	size_t size = 0;
	GrowingBuffer() = default;
	GrowingBuffer(const GrowingBuffer&) = delete;
	GrowingBuffer& operator=(const GrowingBuffer&) = delete;
	~GrowingBuffer() { release(); }
	void release()
	{
		if (ptr) cudaFree(ptr);
		ptr = nullptr;
		size = 0;
	}
	void* reserve(size_t bytes)
	{
		if (bytes > size)
		{
			if (ptr) cudaFree(ptr);
			ptr = nullptr;
			if (cudaMalloc(&ptr, bytes) != cudaSuccess)
				throw std::runtime_error("cudaMalloc failed");
			size = bytes;
		}
		return ptr;
	}
	void upload(const void* data, size_t bytes, cudaStream_t stream = 0)
	{
		reserve(std::max<size_t>(bytes, 1));
		if (bytes && cudaMemcpyAsync(ptr, data, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
			throw std::runtime_error("cudaMemcpy host->device failed");
	}
};

///	The EPA stage's buffers (kernels/b4_ConvexDistanceCUDA.h b4_cuGjkStage), grown to `queries`.
struct GjkStageBuffers
{
	GrowingBuffer simplexes, overlaps, numOverlaps;
	b4_cuGjkStage reserve(size_t queries)
	{
		b4_cuGjkStage stage;
		stage.simplexes = static_cast<b4_cuGjkSimplex*>(simplexes.reserve(sizeof(b4_cuGjkSimplex) * std::max<size_t>(queries, 1)));
		stage.overlaps = static_cast<int*>(overlaps.reserve(sizeof(int) * std::max<size_t>(queries, 1)));
		stage.numOverlaps = static_cast<int*>(numOverlaps.reserve(sizeof(int)));
		return stage;
	}
	void release()
	{
		simplexes.release();
		overlaps.release();
		numOverlaps.release();
	}
};

class World
{
public:
	World(int maxBodies, int maxPairsPerBody, int maxMeshVertices, int maxMeshTriangles, int device = -1,
		  const std::string& broadphase = B4_DEFAULT_BROADPHASE, int maxCompoundPairs = 0, int maxShapes = 0,
		  int maxTriConvexPairs = 0)
		: m_device(checkedDevice(device))
	{
#ifdef B4_CPU
		if (broadphase != "sap" && broadphase != "lbvh" && broadphase != "dbvh" && broadphase != "robot_sap" &&
			broadphase != "robot_lbvh" && broadphase != "robot_dbvh")
			throw std::invalid_argument(
				"broadphase must be 'sap', 'lbvh', 'dbvh', 'robot_sap', 'robot_lbvh' or 'robot_dbvh'");
#else
		if (broadphase == "dbvh" || broadphase == "robot_dbvh")
			throw std::invalid_argument(
				"broadphase 'dbvh' / 'robot_dbvh' is only available on the CPU backend (device='cpu')");
		if (broadphase != "sap" && broadphase != "lbvh" && broadphase != "robot_sap" && broadphase != "robot_lbvh")
			throw std::invalid_argument("broadphase must be 'sap', 'lbvh', 'robot_sap' or 'robot_lbvh'");
#endif
		DeviceScope scope(m_device);
		if (maxBodies <= 0)
			throw std::invalid_argument("max_bodies must be positive");
		if (maxMeshVertices < 0 || maxMeshTriangles < 0)
			throw std::invalid_argument("max_mesh_vertices and max_mesh_triangles must not be negative");

		//	Sized the way GpuRigidBodyDemo::initPhysics does it.
		m_config.m_maxConvexBodies = maxBodies + 10;
		//	(a shape per body by default; many bodies of a few shapes, such as robots' links, need far fewer: the
		//	shapes' arrays, with 12 faces each, take memory per shape)
		if (maxShapes < 0 || maxTriConvexPairs < 0)
			throw std::invalid_argument("max_shapes and max_tri_convex_pairs must not be negative");
		m_config.m_maxConvexShapes = maxShapes ? maxShapes + 10 : m_config.m_maxConvexBodies;
		m_config.m_maxBroadphasePairs = maxPairsPerBody * m_config.m_maxConvexBodies;
		m_config.m_maxContactCapacity = m_config.m_maxBroadphasePairs;
		//	(child, child) pairs of overlapping compounds: the stock 1M was a fixed total, so a
		//	batch of a few thousand worlds with an 84-piece compound part (a gear) went past it,
		//	and the pairs past it were dropped silently (the part lost its grip). 32 per body,
		//	36 bytes each, at least the stock 1M; max_compound_pairs sets it instead.
		if (maxCompoundPairs < 0)
			throw std::invalid_argument("max_compound_pairs must not be negative");
		m_config.m_compoundPairCapacity = maxCompoundPairs ? maxCompoundPairs
			: (int)b4_Min<long long>(b4_Max<long long>(1024LL * 1024, 32LL * m_config.m_maxConvexBodies), 1LL << 30);
		//	(convex body, mesh triangle) pairs: a hull resting on a mesh overlaps a handful of
		//	triangles, so the stock 256k is reached at a few tens of thousands of bodies on a
		//	terrain, and pairs past it are dropped (bodies then fall through). 16 per body, 16
		//	bytes each; the per-pair clipping buffers grow with the pairs actually found.
		m_config.m_maxTriConvexPairCapacity = maxTriConvexPairs ? maxTriConvexPairs
			: b4_Max(m_config.m_maxTriConvexPairCapacity, 16 * m_config.m_maxConvexBodies);

		//	A concave mesh is stored in the same vertex/index/face arrays as the
		//	convex hulls, one "face" per triangle, and those arrays are fixed-size
		//	from here on. The stock limits hold about 8k vertices and 27k triangles
		//	in total, which a terrain passes without trying; going over used to be
		//	an unexplained CUDA abort during registration. Room for the meshes is
		//	added on top of whatever the hulls need.
		m_maxMeshVertices = maxMeshVertices;
		m_maxMeshTriangles = maxMeshTriangles;
		//	Multi-hull scenes (e.g. ViSiR-Parkour's 34 m obstacle course) easily exceed the
		//	8192-edge stock default even without concave meshes; give generous headroom.
		m_config.m_maxConvexVertices = b4_Max(m_config.m_maxConvexVertices, 32768);
		m_config.m_maxConvexUniqueEdges = b4_Max(m_config.m_maxConvexUniqueEdges, 32768);
		if (maxMeshVertices)
			m_config.m_maxConvexVertices = b4_Max(m_config.m_maxConvexVertices, maxMeshVertices + 1024);
		if (maxMeshTriangles)
		{
			m_config.m_maxConvexIndices = b4_Max(m_config.m_maxConvexIndices, maxMeshTriangles * 3 + 4096);
			//	Faces are allocated as maxConvexShapes * maxFacesPerShape, so the
			//	per-shape figure has to carry the whole mesh.
			const int needPerShape = (maxMeshTriangles + m_config.m_maxConvexShapes - 1) / m_config.m_maxConvexShapes;
			m_config.m_maxFacesPerShape = b4_Max(m_config.m_maxFacesPerShape, needPerShape + 12);
			m_config.m_maxConvexUniqueEdges = b4_Max(m_config.m_maxConvexUniqueEdges, maxMeshTriangles * 3 + 4096);
		}

		//	A real stream, not the legacy default one: stream 0 cannot be captured
		//	into a CUDA graph, so using it would silently disable set_use_cuda_graph.
		//	All three stages have to share it or they would race.
		if (cudaStreamCreate(&m_stream) != cudaSuccess)
			m_stream = 0;

		m_narrowphase = new b4_GpuNarrowPhaseCUDA(m_config, m_stream);
		if (broadphase == "lbvh")
			m_broadphase = new b4_GpuParallelLinearBvhBroadphaseCUDA(m_stream);
#ifdef B4_CPU
		else if (broadphase == "dbvh")
			m_broadphase = new b4_DynamicBvhBroadphase(m_stream);
		else if (broadphase == "robot_dbvh")
			m_broadphase = new b4_GpuRobotBroadphaseCUDA(
				m_stream, [](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* { return new b4_DynamicBvhBroadphase(s); });
#endif
		else if (broadphase == "robot_sap")
			//	(one box per robot, then its links: b4_GpuRobotBroadphaseCUDA)
			m_broadphase = new b4_GpuRobotBroadphaseCUDA(
				m_stream, [](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* { return new b4_GpuSapBroadphaseCUDA(s); });
		else if (broadphase == "robot_lbvh")
			m_broadphase = new b4_GpuRobotBroadphaseCUDA(m_stream, [](cudaStream_t s) -> b4_GpuBroadphaseInterfaceCUDA* {
				return new b4_GpuParallelLinearBvhBroadphaseCUDA(s);
			});
		else
			m_broadphase = new b4_GpuSapBroadphaseCUDA(m_stream);
		m_broadphaseName = broadphase;
		m_pipeline = new b4_GpuRigidBodyPipelineCUDA(m_narrowphase, m_broadphase, m_config, m_stream);
		//	Bullet 4 can pose bodies in their body frame and simulate them at their center of mass
		//	(setCenterOfMassOffsets); these bindings, their render kernels and robots read and write the body buffers
		//	as body poses, so the body origin stays the center of mass here until they convert.
		m_pipeline->setCenterOfMassOffsets(false);
		setProfileStream(m_stream, m_device);

	}

	int device() const { return m_device; }
	std::string broadphaseName() const { return m_broadphaseName; }

	~World()
	{
		DeviceScope scope(m_device);
		m_dat.reset();
		if (m_bodyReachGpu)
			cudaFree(m_bodyReachGpu);
		m_distancePairs.release();
		m_distanceOut.release();
		m_distanceStage.release();
		delete m_pipeline;
		delete m_narrowphase;
		delete m_broadphase;
		if (t_profileStream == m_stream)
			setProfileStream(0, m_device);
		if (m_stream) cudaStreamDestroy(m_stream);
	}

	World(const World&) = delete;
	World& operator=(const World&) = delete;

	// --- shapes ------------------------------------------------------------

	///	A box of the given half extents, registered as a convex hull because the
	///	GPU narrowphase's convex path is convex-convex SAT.
	int registerBoxShape(float halfX, float halfY, float halfZ)
	{
		const float scaling[4] = {halfX, halfY, halfZ, 1.f};
		return m_narrowphase->registerConvexHullShape(&g_unitCube[0][0], 4 * sizeof(float), 8, scaling);
	}

	int registerSphereShape(float radius) { return m_narrowphase->registerSphereShape(radius); }
	int registerCapsuleShape(float radius, float halfHeight)
	{
		if (!(radius > 0.f) || !(halfHeight >= 0.f))
			throw std::invalid_argument("a capsule needs a positive radius and a half height of at least 0");
		return m_narrowphase->registerCapsuleShape(radius, halfHeight);
	}

	///	How far apart shapes get contacts (b4_cuSpeculative): True for the usual distance, False for none, or a
	///	distance [m]; None keeps the current one.
	static float speculativeDistance(const py::object& value, float current, float usual, const char* name)
	{
		if (value.is_none())
			return current;
		if (py::isinstance<py::bool_>(value))
			return value.cast<bool>() ? usual : 0.f;
		const float d = value.cast<float>();
		if (!std::isfinite(d) || d < 0.f)
			throw std::invalid_argument(std::string(name) + " must be a bool or a finite nonnegative distance");
		return d;
	}
	void setSpeculativeContacts(const py::object& convex, const py::object& sphere, const py::object& maxPairs)
	{
		m_narrowphase->setSpeculativeDistances(
			speculativeDistance(convex, m_narrowphase->getConvexSpeculativeDistance(), B4_CU_CONVEX_SPECULATIVE_DISTANCE,
								"convex"),
			speculativeDistance(sphere, m_narrowphase->getSphereSpeculativeDistance(), B4_CU_SPHERE_SPECULATIVE_DISTANCE,
								"sphere"));
		if (!maxPairs.is_none())
		{
			const int n = maxPairs.cast<int>();
			if (n < 0)
				throw std::invalid_argument("max_pairs must not be negative");
			m_narrowphase->setMaxSpeculativePairs(n);
		}
	}
	py::dict getSpeculativeContacts() const
	{
		return py::dict("convex"_a = m_narrowphase->getConvexSpeculativeDistance(),
						"sphere"_a = m_narrowphase->getSphereSpeculativeDistance(),
						"max_pairs"_a = m_narrowphase->getMaxSpeculativePairs(),
						"convex_ptr"_a = reinterpret_cast<std::uintptr_t>(m_narrowphase->getConvexSpeculativeGpu()));
	}
	void setConvexReachPtr(std::uintptr_t reach)
	{
		m_narrowphase->setConvexSpeculativeGpu(reinterpret_cast<const float*>(reach));
	}

	///	Bodies' own convex speculative reach (set_body_speculative): a distance [m], True for the usual one, 0 or False
	///	for none, None for the world's - one for all the bodies, or one each.
	void setBodySpeculative(const py::object& bodies, const py::object& reach)
	{
		const int n = m_narrowphase->getNumRigidBodies();
		std::vector<int> ids;
		if (py::isinstance<py::int_>(bodies))
			ids.push_back(bodies.cast<int>());
		else
			for (py::handle b : py::iter(bodies))
				ids.push_back(b.cast<int>());
		for (int b : ids)
			if (b < 0 || b >= n)
				throw std::invalid_argument("set_body_speculative: no body " + std::to_string(b));
		auto value = [](const py::handle& r) -> float {
			if (r.is_none())
				return std::numeric_limits<float>::quiet_NaN();  //	(the world's)
			if (py::isinstance<py::bool_>(r))
				return r.cast<bool>() ? B4_CU_CONVEX_SPECULATIVE_DISTANCE : -1.f;
			const double d = r.cast<double>();
			if (!std::isfinite(d) || d < 0)
				throw std::invalid_argument("set_body_speculative: a reach is a finite nonnegative distance, a bool or "
											"None");
			return d == 0 ? -1.f : (float)d;  //	(0: none at all, not the mean with the other body's)
		};
		std::vector<float> values;
		const bool each = !reach.is_none() && !py::isinstance<py::bool_>(reach) &&
						  (py::isinstance<py::array>(reach) ? py::array::ensure(reach).ndim() > 0
															: py::isinstance<py::sequence>(reach) && !py::isinstance<py::str>(reach));
		if (each)
		{
			for (py::handle r : py::iter(reach))
				values.push_back(value(r));
			if (values.size() != ids.size())
				throw std::invalid_argument("set_body_speculative: one reach, or one per body");
		}
		else
			values.assign(ids.size(), value(reach));
		if (m_bodyReach.empty())
		{
			m_bodyReach.assign(std::max(m_config.m_maxConvexBodies, n), std::numeric_limits<float>::quiet_NaN());
			B4_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&m_bodyReachGpu), m_bodyReach.size() * sizeof(float)));
		}
		for (size_t k = 0; k < ids.size(); k++)
			m_bodyReach[ids[k]] = values[k];
		m_bodyReachSet = 0;
		for (float r : m_bodyReach)
			m_bodyReachSet += r == r;
		//	(synchronous: after the steps already on the stream, which may read the old values)
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		B4_CUDA_CHECK(cudaMemcpy(m_bodyReachGpu, m_bodyReach.data(), m_bodyReach.size() * sizeof(float),
								  cudaMemcpyHostToDevice));
		attachBodyReach();
	}
	///	Each body's own convex reach as set: NaN for the world's, 0 for none.
	py::array_t<float> getBodySpeculative(const py::object& bodies)
	{
		const int n = m_narrowphase->getNumRigidBodies();
		std::vector<int> ids;
		if (bodies.is_none())
			for (int b = 0; b < n; b++)
				ids.push_back(b);
		else if (py::isinstance<py::int_>(bodies))
			ids.push_back(bodies.cast<int>());
		else
			for (py::handle b : py::iter(bodies))
				ids.push_back(b.cast<int>());
		py::array_t<float> out(ids.size());
		float* o = out.mutable_data();
		for (size_t k = 0; k < ids.size(); k++)
		{
			if (ids[k] < 0 || ids[k] >= n)
				throw std::invalid_argument("get_body_speculative: no body " + std::to_string(ids[k]));
			const float r = (size_t)ids[k] < m_bodyReach.size() ? m_bodyReach[ids[k]]
																 : std::numeric_limits<float>::quiet_NaN();
			o[k] = r < 0.f ? 0.f : r;
		}
		return out;
	}

	///	Whether the contact manifolds of bodies of this shape may be recycled (B4_COLLIDABLE_NO_CONTACT_RECYCLING).
	void setShapeContactRecycling(int shape, bool on)
	{
		const int flags = m_narrowphase->getCollidableFlags(shape);
		if (!m_narrowphase->setCollidableFlags(shape, on ? flags & ~B4_COLLIDABLE_NO_CONTACT_RECYCLING
														 : flags | B4_COLLIDABLE_NO_CONTACT_RECYCLING))
			throw std::invalid_argument("no shape " + std::to_string(shape));
	}
	bool getShapeContactRecycling(int shape) const
	{
		return !(m_narrowphase->getCollidableFlags(shape) & B4_COLLIDABLE_NO_CONTACT_RECYCLING);
	}
	///	Whether the manifold reduction may merge the manifolds of pairs with a body of this shape
	///	(B4_COLLIDABLE_NO_MANIFOLD_REDUCTION).
	void setShapeManifoldReduction(int shape, bool on)
	{
		const int flags = m_narrowphase->getCollidableFlags(shape);
		if (!m_narrowphase->setCollidableFlags(shape, on ? flags & ~B4_COLLIDABLE_NO_MANIFOLD_REDUCTION
														 : flags | B4_COLLIDABLE_NO_MANIFOLD_REDUCTION))
			throw std::invalid_argument("no shape " + std::to_string(shape));
	}
	bool getShapeManifoldReduction(int shape) const
	{
		return !(m_narrowphase->getCollidableFlags(shape) & B4_COLLIDABLE_NO_MANIFOLD_REDUCTION);
	}

	// --- DAT (Divide and Truncate) --------------------------------------------
	//	step() truncates each step so that the convex hulls of a body whose shape has DAT on (B4_COLLIDABLE_DAT) end
	//	it not crossing the hulls it has contacts with: b4_DatCUDA, on this world's stream, reading the world's own
	//	shapes, bodies, contacts and collision worlds on the device. Its settings are set_dat's.
	struct DatOptions
	{
		float gamma = 0.85f, skin = 0.0005f, maxReach = 0.1f, gravity = 9.81f;
		int samples = 16, passes = 4, rounds = 3;
		bool isotropic = true, project = true, displacement = false, autoReach = true, motionHistory = true,
			 perWorld = true, keptPairs = true, cudaGraph = true, perBodyReach = true, rotation = false;
		int projector = 0;  //	b4_DatCUDA::Settings::projector: 0 "plane", 1 "ls"
		int planeAxis = 0;  //	b4_DatCUDA::Settings::planeAxis: 0 "normal", 1 "motion"
	};

	void setShapeDat(int shape, bool on)
	{
		const auto* data = m_narrowphase->getInternalData();
		if (shape < 0 || shape >= data->m_collidablesCPU.size())
			throw std::invalid_argument("no shape " + std::to_string(shape));
		const int type = data->m_collidablesCPU[shape].m_shapeType;
		if (on && type != SHAPE_CONVEX_HULL && type != SHAPE_COMPOUND_OF_CONVEX_HULLS)
			throw std::invalid_argument("DAT is for convex hulls (boxes are hulls) and compounds of them");
		const int flags = m_narrowphase->getCollidableFlags(shape);
		m_narrowphase->setCollidableFlags(shape, on ? flags | B4_COLLIDABLE_DAT : flags & ~B4_COLLIDABLE_DAT);
		m_datOn = false;
		for (int i = 0; i < data->m_collidablesCPU.size() && !m_datOn; i++)
			m_datOn = (m_narrowphase->getCollidableFlags(i) & B4_COLLIDABLE_DAT) != 0;
		if (!m_datOn)
			restoreDatReach();
	}
	bool getShapeDat(int shape) const { return (m_narrowphase->getCollidableFlags(shape) & B4_COLLIDABLE_DAT) != 0; }

	void setDat(const py::object& gamma, const py::object& skin, const py::object& isotropic, const py::object& samples,
				const py::object& mode, const py::object& passes, const py::object& rounds, const py::object& velocity,
				const py::object& autoReach, const py::object& maxReach, const py::object& gravity,
				const py::object& motionHistory, const py::object& fallback, const py::object& keptPairs,
				const py::object& cudaGraph, const py::object& perBodyReach, const py::object& rotation,
				const py::object& projector, const py::object& planeAxis)
	{
		DatOptions o = m_datOptions;
		auto number = [](const py::object& v, float* out, float lo, float hi, const char* name) {
			if (v.is_none())
				return;
			const float x = v.cast<float>();
			if (!(x >= lo && x <= hi))
				throw std::invalid_argument(std::string("set_dat: ") + name + " out of range");
			*out = x;
		};
		auto integer = [](const py::object& v, int* out, int lo, int hi, const char* name) {
			if (v.is_none())
				return;
			const int x = v.cast<int>();
			if (x < lo || x > hi)
				throw std::invalid_argument(std::string("set_dat: ") + name + " out of range");
			*out = x;
		};
		auto flag = [](const py::object& v, bool* out) {
			if (!v.is_none())
				*out = v.cast<bool>();
		};
		auto choice = [](const py::object& v, bool* out, const char* yes, const char* no, const char* name) {
			if (v.is_none())
				return;
			const std::string x = v.cast<std::string>();
			if (x != yes && x != no)
				throw std::invalid_argument(std::string("set_dat: ") + name + " is '" + yes + "' or '" + no + "'");
			*out = x == yes;
		};
		number(gamma, &o.gamma, 1.0e-3f, 1.f, "gamma");
		number(skin, &o.skin, 0.f, 1.0e30f, "skin");
		flag(isotropic, &o.isotropic);
		integer(samples, &o.samples, 1, 1024, "samples");
		choice(mode, &o.project, "project", "scale", "mode");
		integer(passes, &o.passes, 1, 64, "passes");
		integer(rounds, &o.rounds, 1, 8, "rounds");
		bool keep = !o.displacement;
		choice(velocity, &keep, "keep", "displacement", "velocity");
		o.displacement = !keep;
		flag(autoReach, &o.autoReach);
		number(maxReach, &o.maxReach, 0.f, 1.0e30f, "max_reach");
		number(gravity, &o.gravity, 0.f, 1.0e30f, "gravity");
		flag(motionHistory, &o.motionHistory);
		choice(fallback, &o.perWorld, "world", "all", "fallback");
		flag(keptPairs, &o.keptPairs);
		flag(cudaGraph, &o.cudaGraph);
		flag(perBodyReach, &o.perBodyReach);
		flag(rotation, &o.rotation);
		if (!projector.is_none())
		{
			const std::string x = projector.cast<std::string>();
			if (x != "plane" && x != "ls")
				throw std::invalid_argument("set_dat: projector is 'plane' or 'ls'");
			o.projector = x == "ls" ? 1 : 0;
		}
		if (!planeAxis.is_none())
		{
			const std::string x = planeAxis.cast<std::string>();
			if (x != "normal" && x != "motion")
				throw std::invalid_argument("set_dat: plane_axis is 'normal' or 'motion'");
			o.planeAxis = x == "motion" ? 1 : 0;
		}
		m_datOptions = o;
		if (m_dat)
			m_dat->setUseCudaGraph(o.cudaGraph);
		restoreDatReach();  //	(set again by the next step, the one for all or each body's)
	}
	py::dict getDat() const
	{
		const DatOptions& o = m_datOptions;
		return py::dict("gamma"_a = o.gamma, "skin"_a = o.skin, "isotropic"_a = o.isotropic, "samples"_a = o.samples,
						"mode"_a = o.project ? "project" : "scale", "passes"_a = o.passes, "rounds"_a = o.rounds,
						"velocity"_a = o.displacement ? "displacement" : "keep", "auto_reach"_a = o.autoReach,
						"max_reach"_a = o.maxReach, "gravity"_a = o.gravity, "motion_history"_a = o.motionHistory,
						"fallback"_a = o.perWorld ? "world" : "all", "kept_pairs"_a = o.keptPairs,
						"cuda_graph"_a = o.cudaGraph, "per_body_reach"_a = o.perBodyReach, "rotation"_a = o.rotation,
						"projector"_a = o.projector == 1 ? "ls" : "plane",
						"plane_axis"_a = o.planeAxis == 1 ? "motion" : "normal", "active"_a = m_datOn);
	}

	//	Since the last call (waits for the stream): body steps projected, scaled back, held by the isotropic bound,
	//	stopped, scaled back because the rounds ran out; the smallest scale; the largest reach auto_reach set.
	py::dict takeDatStats()
	{
		b4_DatCUDA::Stats st;
		if (m_dat)
			st = m_dat->takeStats(m_stream);
		return py::dict("projected"_a = st.projected, "scaled"_a = st.scaled, "isotropic"_a = st.isotropic,
						"stopped"_a = st.stopped, "all_back"_a = st.allBack, "min_t"_a = st.minT,
						"kept_dropped"_a = st.keptDropped, "reach"_a = st.reachMax);
	}

	//	The last step's manifolds' hull overlaps along their normals at the bodies' current poses (> 0: crossing; an
	//	upper bound on the pair's penetration), every convex hull pair whether DAT is on or not (waits for the stream).
	py::array_t<float> datOverlaps()
	{
		requireFinalized();
		const int count = getNumContacts(), slots = contactSlots();
		std::vector<float> host(std::max(slots, 1));
		b4_DatCUDA& d = datSolver();
		b4_DatCUDA::WorldShapes shapes = datShapes();
		shapes.flags = nullptr;  //	(every pair)
		d.setShapes(shapes);
		d.hullOverlaps(reinterpret_cast<const b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu()),
					   reinterpret_cast<const b4_cuContact4Data*>(m_pipeline->getContactsGpu()),
					   m_narrowphase->getNumContactsGpuPtr(), slots, host.data(), m_stream);
		d.setShapes(datShapes());
		const int n = std::min(count, slots);
		py::array_t<float> out(n);
		std::copy(host.begin(), host.begin() + n, out.mutable_data());
		return out;
	}

	//	The world's shapes on the device, where DAT reads them (also NativeWorld.dat_shapes, for native extensions).
	b4_DatCUDA::WorldShapes datShapes()
	{
		auto* data = m_narrowphase->getInternalData();
		static_assert(sizeof(b4_Vector3) == sizeof(b4_cuFloat4), "convex vertices are float4 on the device");
		b4_DatCUDA::WorldShapes s;
		s.collidables = reinterpret_cast<const b4_cuCollidable*>(data->m_collidablesGPU->getDeviceBuffer());
		s.childShapes = reinterpret_cast<const b4_cuGpuChildShape*>(data->m_gpuChildShapes->getDeviceBuffer());
		s.polyhedra = reinterpret_cast<const b4_cuConvexPolyhedronData*>(data->m_convexPolyhedraGPU->getDeviceBuffer());
		s.vertices = reinterpret_cast<const b4_cuFloat4*>(data->m_convexVerticesGPU->getDeviceBuffer());
		s.flags = m_narrowphase->getCollidableFlagsGpu();
		static_assert(sizeof(b4_GpuFace) == sizeof(b4_cuGpuFace), "faces are the same on the device");
		s.faces = reinterpret_cast<const b4_cuGpuFace*>(data->m_convexFacesGPU->getDeviceBuffer());
		return s;
	}
	py::dict datShapesDict()
	{
		const b4_DatCUDA::WorldShapes s = datShapes();
		return py::dict("collidables_ptr"_a = reinterpret_cast<std::uintptr_t>(s.collidables),
						"child_shapes_ptr"_a = reinterpret_cast<std::uintptr_t>(s.childShapes),
						"polyhedra_ptr"_a = reinterpret_cast<std::uintptr_t>(s.polyhedra),
						"vertices_ptr"_a = reinterpret_cast<std::uintptr_t>(s.vertices),
						"flags_ptr"_a = reinterpret_cast<std::uintptr_t>(s.flags));
	}

	int registerPlaneShape(float nx, float ny, float nz, float constant)
	{
		return m_narrowphase->registerPlaneShape(b4_MakeVector3(nx, ny, nz), constant);
	}

	///	An arbitrary convex hull from a flat [x,y,z, x,y,z, ...] vertex list.
	int registerConvexHullShape(const std::vector<float>& vertices, const std::array<float, 3>& scaling)
	{
		if (vertices.empty() || vertices.size() % 3 != 0)
			throw std::invalid_argument("vertices must be a non-empty flat list of x,y,z triples");
		const int shape = m_narrowphase->registerConvexHullShape(vertices.data(), 3 * sizeof(float),
																 (int)(vertices.size() / 3), scaling.data());
		if (shape < 0)
			throw std::runtime_error(
				"convex hull does not fit in the shape buffers (see the b4_Error above for which "
				"pool ran out). Hulls share the fixed vertex/index/face/edge pools with meshes; "
				"size them with World(max_mesh_vertices=..., max_mesh_triangles=...) - for a hull "
				"of n points, budget 2n faces.");
		return shape;
	}

	///	A static triangle mesh. `indices` is a flat list of triangle corner indices
	///	into the flat [x,y,z, ...] `vertices`.
	///
	///	Concave meshes are for static geometry: the narrowphase handles
	///	convex-against-triangle, not triangle-against-triangle, so give a body
	///	using one a mass of 0.
	///	Lists work, but numpy arrays go in without the element-by-element conversion a list needs, which is
	///	most of the call for a mesh of a few hundred thousand triangles.
	int registerConcaveMeshShape(py::array_t<float, py::array::c_style | py::array::forcecast> verticesIn,
								 py::array_t<int, py::array::c_style | py::array::forcecast> indicesIn,
								 const std::vector<float>& scaling, bool identifyEdges)
	{
		const float* vertices = verticesIn.data();
		const int* indices = indicesIn.data();
		const size_t verticesSize = (size_t)verticesIn.size(), indicesSize = (size_t)indicesIn.size();
		if (verticesSize == 0 || verticesSize % 3 != 0)
			throw std::invalid_argument("vertices must be a non-empty flat list of x,y,z triples");
		if (indicesSize == 0 || indicesSize % 3 != 0)
			throw std::invalid_argument("indices must be a non-empty flat list of triangle corners");
		if (scaling.size() != 3)
			throw std::invalid_argument("scaling must have 3 elements");

		const int numVertices = (int)(verticesSize / 3);
		for (size_t i = 0; i < indicesSize; i++)
			if (indices[i] < 0 || indices[i] >= numVertices)
				throw std::invalid_argument("triangle index out of range");

		b4_AlignedObjectArray<b4_Vector3> verts;
		verts.resize(numVertices);
		for (int i = 0; i < numVertices; i++)
			verts[i] = b4_MakeVector3(vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2]);

		b4_AlignedObjectArray<int> idx;
		idx.resize((int)indicesSize);
		for (size_t i = 0; i < indicesSize; i++)
			idx[(int)i] = indices[i];

		//	Registering a mesh that does not fit used to abort inside a cudaMemcpy
		//	with "invalid argument" and no hint as to which limit was hit.
		if (m_maxMeshVertices && numVertices > m_maxMeshVertices)
			throw std::invalid_argument("mesh has " + std::to_string(numVertices) + " vertices but the world was "
										"built for max_mesh_vertices=" + std::to_string(m_maxMeshVertices));
		const int numTriangles = (int)(indicesSize / 3);
		//	(the BVH packs a triangle's index into 21 bits, Bullet's quantized BVH's: past them, triangles alias and
		//	bodies fall through the mesh)
		const int maxBvhTriangles = 1 << 21;
		if (numTriangles > maxBvhTriangles)
			throw std::invalid_argument("mesh has " + std::to_string(numTriangles) + " triangles; a mesh holds at most " +
										std::to_string(maxBvhTriangles) + " (its BVH's triangle indices): split it into meshes");
		if (m_maxMeshTriangles && numTriangles > m_maxMeshTriangles)
			throw std::invalid_argument("mesh has " + std::to_string(numTriangles) + " triangles but the world was "
										"built for max_mesh_triangles=" + std::to_string(m_maxMeshTriangles));
		if (!m_maxMeshVertices && numVertices > 4096)
			throw std::invalid_argument("mesh has " + std::to_string(numVertices) + " vertices; pass "
										"max_mesh_vertices/max_mesh_triangles to World() to size the buffers for it");
		if (!m_maxMeshTriangles && numTriangles > 8192)
			throw std::invalid_argument("mesh has " + std::to_string(numTriangles) + " triangles; pass "
										"max_mesh_vertices/max_mesh_triangles to World() to size the buffers for it");

		const b4_Vector3 s = b4_MakeVector3(scaling[0], scaling[1], scaling[2]);
		return m_narrowphase->registerConcaveMesh(&verts, &idx, s, identifyEdges);
	}

	///	A compound of already-registered convex children, each with its own
	///	transform in the compound's frame. `children` is a list of
	///	(shape_index, (x, y, z), (qx, qy, qz, qw)).
	int registerCompoundShape(const std::vector<std::tuple<int, std::array<float, 3>, std::array<float, 4> > >& children)
	{
		if (children.empty())
			throw std::invalid_argument("a compound needs at least one child");

		b4_AlignedObjectArray<b4_GpuChildShape> childShapes;
		for (size_t i = 0; i < children.size(); i++)
		{
			const int shapeIndex = std::get<0>(children[i]);
			if (shapeIndex < 0)
				throw std::invalid_argument("child shape index must be a registered shape");

			const std::array<float, 3>& pos = std::get<1>(children[i]);
			const std::array<float, 4>& orn = std::get<2>(children[i]);

			b4_GpuChildShape child;
			memset(&child, 0, sizeof(child));
			for (int v = 0; v < 3; v++)
				child.m_childPosition[v] = pos[v];
			child.m_childPosition[3] = 0.f;
			for (int v = 0; v < 4; v++)
				child.m_childOrientation[v] = orn[v];
			child.m_shapeIndex = shapeIndex;
			childShapes.push_back(child);
		}
		return m_narrowphase->registerCompoundShape(&childShapes);
	}

	// --- bodies ------------------------------------------------------------

	///	mass == 0 makes the body static. Register the static ground first so it
	///	becomes body 0, which is the index the solver treats as static.
	int addBody(float mass, const std::vector<float>& position, const std::vector<float>& orientation, int shape,
		float friction, const std::array<float, 3>& linearVelocity,
		const std::array<float, 3>& angularVelocity, const std::vector<float>& localInertia, bool fixedRotation = false)
	{
		if (m_finalized)
			throw std::runtime_error("add bodies before finalize()");
		if (!std::isfinite(mass) || mass < 0 || !std::isfinite(friction) || friction < 0)
			throw std::invalid_argument("mass and friction must be finite and non-negative");
        if (fixedRotation && (!localInertia.empty() || angularVelocity[0] != 0 || angularVelocity[1] != 0 || angularVelocity[2] != 0))
            throw std::invalid_argument("fixed_rotation requires zero angular velocity and no local_inertia override");
		if (!localInertia.empty() && localInertia.size() != 3)
			throw std::invalid_argument("local_inertia must contain three positive diagonal moments");
		for (float v : localInertia)
			if (!std::isfinite(v) || v <= 0)
				throw std::invalid_argument("local_inertia moments must be finite and positive");
		for (int i = 0; i < 3; ++i)
			if (!std::isfinite(linearVelocity[i]) || !std::isfinite(angularVelocity[i]))
				throw std::invalid_argument("velocities must be finite");
		if (position.size() != 3)
			throw std::invalid_argument("position must have 3 elements");
		if (orientation.size() != 4)
			throw std::invalid_argument("orientation must have 4 elements (x, y, z, w)");
		if (shape < 0 || shape >= m_narrowphase->getInternalData()->m_collidablesCPU.size())
			throw std::invalid_argument("invalid shape index");
		if (mass > 0 && m_narrowphase->getCollidableCpu(shape).m_shapeType == SHAPE_CONCAVE_TRIMESH)
			throw std::invalid_argument("concave triangle mesh bodies must be static");

		const float pos[4] = {position[0], position[1], position[2], 0.f};
		const float orn[4] = {orientation[0], orientation[1], orientation[2], orientation[3]};
		const int body = m_pipeline->registerPhysicsInstance(mass, pos, orn, shape, 0, false);
		if (body < 0)
			throw std::runtime_error("registerPhysicsInstance failed; raise max_bodies");
		auto* data = m_narrowphase->getInternalData();
		auto& rb = data->m_bodyBufferCPU->at(body);
		rb.m_frictionCoeff = friction;
		rb.m_linVel = b4_MakeVector3(linearVelocity[0], linearVelocity[1], linearVelocity[2]);
		rb.m_angVel = b4_MakeVector3(angularVelocity[0], angularVelocity[1], angularVelocity[2]);
		if (mass > 0 && (fixedRotation || !localInertia.empty()))
		{
			const b4_Vector3 inv = fixedRotation ? b4_MakeVector3(0, 0, 0) :
                b4_MakeVector3(1.f/localInertia[0], 1.f/localInertia[1], 1.f/localInertia[2]);
			auto& inertia = data->m_inertiaBufferCPU->at(body);
			inertia.m_initInvInertia.setValue(inv[0], 0, 0, 0, inv[1], 0, 0, 0, inv[2]);
			const b4_Matrix3x3 rotation(rb.m_quat);
			inertia.m_invInertiaWorld = rotation.scaled(inv) * rotation.transpose();
		}
		return body;
	}

	///	add_body for many bodies at once, from arrays: a Python loop over
	///	add_body pays the call overhead per body, seconds for a few 100k.
	///	local_inertia rows of zeros (or an empty array) mean the default.
	///	Returns the index of the first body; the others follow in order.
	using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
	using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

	int addBodies(FloatArray mass, FloatArray position, FloatArray orientation, IntArray shape,
		FloatArray friction, FloatArray localInertia)
	{
		const ssize_t n = mass.ndim() == 1 ? mass.shape(0) : -1;
		if (n < 0 || position.ndim() != 2 || position.shape(0) != n || position.shape(1) != 3 ||
			orientation.ndim() != 2 || orientation.shape(0) != n || orientation.shape(1) != 4 ||
			shape.ndim() != 1 || shape.shape(0) != n || friction.ndim() != 1 || friction.shape(0) != n)
			throw std::invalid_argument(
				"add_bodies wants mass (N,), position (N, 3), orientation (N, 4), shape (N,), friction (N,)");
		const bool inertia = localInertia.size() != 0;
		if (inertia && (localInertia.ndim() != 2 || localInertia.shape(0) != n || localInertia.shape(1) != 3))
			throw std::invalid_argument("local_inertia must be empty or (N, 3)");
		const float* m = mass.data();
		const float* p = position.data();
		const float* q = orientation.data();
		const int* s = shape.data();
		const float* f = friction.data();
		const float* li = inertia ? localInertia.data() : nullptr;
		const std::array<float, 3> zero = {0.f, 0.f, 0.f};
		std::vector<float> pos(3), orn(4), moments;
		int first = -1;
		for (ssize_t i = 0; i < n; i++)
		{
			pos.assign(p + 3 * i, p + 3 * i + 3);
			orn.assign(q + 4 * i, q + 4 * i + 4);
			moments.clear();
			if (li && (li[3 * i] || li[3 * i + 1] || li[3 * i + 2]))
				moments.assign(li + 3 * i, li + 3 * i + 3);
			const int body = addBody(m[i], pos, orn, s[i], f[i], zero, zero, moments);
			if (i == 0)
				first = body;
		}
		return first;
	}

	///	Uploads everything registered so far. Call once, after adding bodies and
	///	before the first step.
	void finalize()
	{
		requireBodiesFitCells(m_pipeline->getBatchCellSize());
		m_narrowphase->writeAllBodiesToGpu();
		m_broadphase->writeAabbsToGpu();
		m_finalized = true;
	}

	///	See b4_GpuRigidBodyPipelineCUDA::getLargestDynamicBodyExtent: a dynamic body
	///	larger than a solver cell makes the contact solve race, so refuse it.
	void requireBodiesFitCells(float cellSize) const
	{
		int body = -1;
		const float extent = m_pipeline->getLargestDynamicBodyExtent(&body);
		if (body >= 0 && extent > cellSize)
		{
			char msg[320];
			std::snprintf(msg, sizeof(msg),
						  "dynamic body %d is %g units across, larger than the solver's batch cell size %g; "
						  "call set_batch_cell_size(%g) or larger before finalize() (bodies larger than a "
						  "cell make the contact solve race)",
						  body, extent, cellSize, std::ceil(extent));
			throw std::invalid_argument(msg);
		}
	}

	void requireFinalized() const
	{
		if (!m_finalized)
			throw std::runtime_error("call finalize() first");
	}

	// --- stepping ----------------------------------------------------------

	void step(float deltaTime)
	{
		requireFinalized();
		auto& collector = b4_cuda_example::ProfileCollector::get();
		//	(profiling on the host waits for the stream around every zone: not in a captured step; on the GPU
		//	the zones are marked on this world's stream)
		m_pipeline->setUseStepGraph(!collector.installed() || collector.gpuTimed());
		setProfileStream(m_stream, m_device);
		b4_DatCUDA* dat = m_datOn ? datBeforeStep(deltaTime) : nullptr;
		m_pipeline->stepSimulation(deltaTime);
		if (dat)
			datAfterStep(*dat, deltaTime);
		//	(the count is read back only while profiling: the step keeps it on the device; on the GPU only every
		//	16th step's, for the waits not to change what is measured)
		if (collector.installed() && (!collector.gpuTimed() || m_profiledSteps++ % 16 == 0))
			countProfiledStep(getNumContacts(), 0);
		else if (collector.installed())
			collector.countStep(this, m_narrowphase->getNumRigidBodies(), m_pipeline->getNumConstraints(), -1);
	}

	//	DAT's solver for this world's bodies (made on first use, again if the body count changed), its shapes and
	//	radii from the world's device arrays.
	b4_DatCUDA& datSolver()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		if (!m_dat || m_dat->numBodies() != n)
		{
			restoreDatReach();
			m_dat.reset();
			m_dat = std::make_unique<b4_DatCUDA>(n);
			m_dat->setUseCudaGraph(m_datOptions.cudaGraph);
			m_dat->setShapes(datShapes());
			m_dat->computeRadii(reinterpret_cast<const b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu()), m_stream);
		}
		return *m_dat;
	}
	//	The auto reach's device floats no longer read by the narrowphase (DAT off, auto_reach off, or changed); the
	//	bodies' own reaches (set_body_speculative) read again, if any.
	void restoreDatReach()
	{
		if (m_dat && m_narrowphase->getConvexSpeculativeGpu() == m_dat->reachGpu())
			m_narrowphase->setConvexSpeculativeGpu(nullptr);
		if (m_dat && m_narrowphase->getConvexSpeculativeBodiesGpu() == m_dat->reachBodiesGpu())
			m_narrowphase->setConvexSpeculativeBodiesGpu(nullptr);
		attachBodyReach();
	}
	//	The narrowphase reads each body's reach from the bodies' own (set_body_speculative) - unless DAT's per-body
	//	reach, which starts from them, is what it reads; none set: one reach for all.
	void attachBodyReach()
	{
		const float* current = m_narrowphase->getConvexSpeculativeBodiesGpu();
		if (m_dat && current && current == m_dat->reachBodiesGpu())
			return;
		m_narrowphase->setConvexSpeculativeBodiesGpu(m_bodyReachSet ? m_bodyReachGpu : nullptr);
	}
	//	Before the step: the bodies' start poses, and (auto_reach) the step's convex reach on the device - each body's
	//	own (per_body_reach), or one for all - read by the narrowphase from there, at least the distance
	//	set_speculative_contacts set, at most max_reach.
	b4_DatCUDA* datBeforeStep(float dt)
	{
		b4_DatCUDA& d = datSolver();
		const DatOptions& o = m_datOptions;
		d.setShapes(datShapes());  //	(pointers: where the world's arrays are now)
		auto* articulations = m_pipeline->getArticulations();
		d.setBodyWorldsGpu(articulations->getBodyWorldsGpu(), articulations->getNumBodyWorlds());
		const b4_cuRigidBodyData* bodies = reinterpret_cast<const b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu());
		d.keepStart(bodies, m_stream);
		if (o.autoReach && o.perBodyReach)
		{
			//	(the bodies' own reaches, set_body_speculative, are their floors; a body with none keeps none)
			d.autoReachBodies(bodies, dt, o.gravity, m_narrowphase->getConvexSpeculativeDistance(), o.maxReach,
							  2.5f / o.gamma, m_stream, m_bodyReachSet ? m_bodyReachGpu : nullptr);
			if (m_narrowphase->getConvexSpeculativeBodiesGpu() != d.reachBodiesGpu())
				m_narrowphase->setConvexSpeculativeBodiesGpu(d.reachBodiesGpu());
		}
		else if (o.autoReach)
		{
			d.autoReach(bodies, dt, o.gravity, m_narrowphase->getConvexSpeculativeDistance(), o.maxReach,
						2.5f / o.gamma, m_stream);
			if (m_narrowphase->getConvexSpeculativeGpu() != d.reachGpu())
				m_narrowphase->setConvexSpeculativeGpu(d.reachGpu());
			if (m_narrowphase->getConvexSpeculativeBodiesGpu() == d.reachBodiesGpu())
				m_narrowphase->setConvexSpeculativeBodiesGpu(nullptr);
			attachBodyReach();
		}
		return &d;
	}
	//	After it: the step truncated against its manifolds (and the kept compound pairs still crossing).
	void datAfterStep(b4_DatCUDA& d, float dt)
	{
		const DatOptions& o = m_datOptions;
		b4_DatCUDA::Settings s;
		s.gamma = o.gamma;
		s.skin = o.skin;
		s.samples = o.samples;
		s.project = o.project;
		s.passes = o.passes;
		s.rounds = o.project ? std::max(1, std::min(o.rounds, 8)) : 0;
		s.displacement = o.displacement && !o.project;
		s.motionHistory = o.motionHistory;
		s.perTable = o.perWorld;
		float isotropic = 0.f;
		if (o.autoReach)
			s.isotropicFromReach = o.isotropic ? 0.5f * o.gamma : 0.f;  //	(from the reach on the device)
		else if (o.isotropic)
			isotropic = 0.5f * o.gamma * m_narrowphase->getConvexSpeculativeDistance();
		s.reachPerBody = o.autoReach && o.perBodyReach;
		s.rotation = o.rotation;
		s.projector = o.projector;
		s.planeAxis = o.planeAxis;
		b4_DatCUDA::KeptPairs kept;
		if (o.keptPairs)
			m_narrowphase->getCompoundPairsGpu(&kept.pairs, &kept.normals, &kept.kept, &kept.count, &kept.capacity);
		d.afterStep(reinterpret_cast<b4_cuRigidBodyData*>(m_pipeline->getBodiesGpu()),
					reinterpret_cast<const b4_cuContact4Data*>(m_pipeline->getContactsGpu()),
					m_narrowphase->getNumContactsGpuPtr(), contactSlots(), isotropic, dt, s, m_stream,
					o.keptPairs ? &kept : nullptr,
					reinterpret_cast<const b4_cuInertiaData*>(m_pipeline->getBodyInertiasGpu()));
	}

	///	--profile's scene line, recorded only while profiling is on: bodies and joints are host-side
	///	counts; the contact manifolds that have points (a stage may empty one to disable it) and their
	///	points are summed on the GPU (16 bytes read back), and the solver's contact constraint rows
	///	follow from them.
	void countProfiledStep(int numManifolds, std::uintptr_t contactsPtr, const int* liveCount = nullptr)
	{
		auto& collector = b4_cuda_example::ProfileCollector::get();
		if (!collector.installed())
			return;
		const void* contacts = contactsPtr ? reinterpret_cast<const void*>(contactsPtr) : m_pipeline->getContactsGpu();
		long long manifolds = numManifolds;
		const long long points = b4_SumContactPointsCUDA(contacts, numManifolds, (int)sizeof(b4_Contact4),
														  (int)offsetof(b4_Contact4, m_worldNormalOnB) + 12, m_stream,
														  &manifolds, liveCount);
		if (points < 0)
			manifolds = numManifolds;
		const std::string solver = getSolver();
		long long rows = -1;
		const char* rule = "";
		if (points >= 0)
		{
			if (solver == "primal_newton")
				rows = 4LL * points, rule = "primal_newton: 4 pyramid edges per point";
			else if (solver == "dvi")
				rows = 3 * points, rule = "dvi: 1 normal + 2 friction per point";
			else if (solver == "pgs")
				rows = points + 2LL * manifolds, rule = "pgs: 1 normal per point, 2 friction per manifold";
			else
				rows = points + 3LL * manifolds, rule = "pgs manifold model: 1 normal per point, 2 friction + 1 twist per manifold";
		}
		collector.countStep(this, m_narrowphase->getNumRigidBodies(), m_pipeline->getNumConstraints(), manifolds,
							points, rows, rule);
	}

	void setGravity(const std::vector<float>& g)
	{
		if (g.size() != 3)
			throw std::invalid_argument("gravity must have 3 elements");
		const float grav[3] = {g[0], g[1], g[2]};
		m_pipeline->setGravity(grav);
	}

	void setSortContactsForDeterminism(bool sort) { m_pipeline->setSortContactsForDeterminism(sort); }

	// --- exchangeable solver ------------------------------------------------

	///	Native world solver. PGS is the default.
	void setSolver(const std::string& name)
	{
		if (name == "pgs")
			m_pipeline->setSolverType(B4_SOLVER_PGS);
		else if (name == "primal_newton")
			m_pipeline->setSolverType(B4_SOLVER_PRIMAL_NEWTON);
		else if (name == "dvi")
			m_pipeline->setSolverType(B4_SOLVER_DVI);
		else
			throw std::invalid_argument("solver must be 'pgs', 'dvi' or 'primal_newton'");
	}

	std::string getSolver() const { return m_pipeline->getStepSolver() ? m_pipeline->getStepSolver()->getName() : "pgs"; }

	///	One line for examples to print, e.g. "pgs (4 sub-steps, 1 relax, 30 Hz), exact inertia".
	std::string describeSolver() const
	{
		char buf[256];
		const b4_GpuStepSolverCUDA* solver = m_pipeline->getStepSolver();
		//	The inertia bodies get (registerPhysicsInstance): exact, or the AABB box model.
		const std::string inertia = getInertiaModel() + " inertia";
		if (!solver)
		{
			const b4_GpuPgsContactSolverCUDA::Options& o = m_pipeline->getPgsContactSolver()->getOptions();
			if (o.manifoldModel)
				std::snprintf(buf, sizeof(buf), "pgs (%d sub-steps, %d relax, %g Hz%s), %s", o.substeps, o.relaxIterations,
							  o.contactHertz,
							  o.frictionAnchors ? (o.pushPassFriction ? ", push-pass friction, friction anchors" : ", friction anchors")
												: (o.pushPassFriction ? ", push-pass friction" : ""),
							  inertia.c_str());
			else
				std::snprintf(buf, sizeof(buf), "pgs (classic, %d iterations%s%s), %s", m_pipeline->getNumSolverIterations(),
							  o.warmStarting ? ", warm starting" : "", o.splitImpulse ? ", split impulse" : "",
							  inertia.c_str());
		}
		else if (solver == m_pipeline->getPrimalNewtonSolver())
		{
			const auto& s = m_pipeline->getPrimalNewtonSolver()->settings();
			std::snprintf(buf, sizeof(buf), "primal_newton (%d Newton, %d CG, solref %g %g), %s",
				s.iterations, s.cgIterations, s.solref[0], s.solref[1], inertia.c_str());
		}
		else if (solver == m_pipeline->getDviSolver())
		{
			const auto& s = m_pipeline->getDviSolver()->settings();
			std::snprintf(buf, sizeof(buf), "dvi (sparse LDL, %d Jacobi iterations, %d coupling sweeps), %s",
				s.iterations, s.couplingIterations, inertia.c_str());
		}
		else
			std::snprintf(buf, sizeof(buf), "%s (custom), %s", solver->getName(), inertia.c_str());
		return buf;
	}

	void setPrimalNewton(std::optional<int> iterations, std::optional<int> cgIterations, std::optional<float> tolerance,
						 std::optional<std::array<float, 2>> solref, std::optional<std::array<float, 5>> solimp, std::optional<float> restOffset)
	{
		auto* solver = m_pipeline->getPrimalNewtonSolver();
		auto s = solver->settings();
		if (iterations) s.iterations = *iterations;
		if (cgIterations) s.cgIterations = *cgIterations;
		if (restOffset) s.restOffset = *restOffset;
		if (tolerance) s.tolerance = *tolerance;
		if (solref) std::copy(solref->begin(), solref->end(), s.solref);
		if (solimp) std::copy(solimp->begin(), solimp->end(), s.solimp);
		solver->setSettings(s);
	}

	void setDvi(std::optional<int> iterations, std::optional<int> coupling,
		std::optional<float> alpha, std::optional<float> regularization,
		std::optional<float> compliance, std::optional<float> relaxation,
		std::optional<float> slop, std::optional<float> recovery, std::optional<bool> postStabilize,
		std::optional<float> tolerance, std::optional<bool> warmStartMotors, std::optional<bool> singlePrecision)
	{
		auto s = m_pipeline->getDviSolver()->settings();
		if (iterations) s.iterations = *iterations;
		if (coupling) s.couplingIterations = *coupling;
		if (alpha) s.alpha = *alpha;
		if (regularization) s.regularization = *regularization;
		if (compliance) s.contactCompliance = *compliance;
		if (relaxation) s.relaxation = *relaxation;
		if (slop) s.contactSlop = *slop;
		if (recovery) s.maxRecoverySpeed = *recovery;
		if (postStabilize) s.postStabilizeJoints = *postStabilize;
		if (tolerance) s.tolerance = *tolerance;
		if (warmStartMotors) s.warmStartMotors = *warmStartMotors;
		if (singlePrecision) s.singlePrecision = *singlePrecision;
		if (s.iterations < 1 || s.couplingIterations < 1 || !std::isfinite(s.alpha) || s.alpha < 0.f ||
			!std::isfinite(s.regularization) || s.regularization <= 0.f ||
			!std::isfinite(s.contactCompliance) || s.contactCompliance < 0.f ||
			!std::isfinite(s.relaxation) || s.relaxation <= 0.f || s.relaxation > 1.f ||
			!std::isfinite(s.contactSlop) || s.contactSlop < 0.f ||
			!std::isfinite(s.maxRecoverySpeed) || s.maxRecoverySpeed < 0.f ||
			!std::isfinite(s.tolerance) || s.tolerance < 0.f)
			throw std::invalid_argument("Invalid DVI settings: positive iterations/regularization, relaxation in (0,1], other values finite and nonnegative");
		m_pipeline->getDviSolver()->settings() = s;
	}

	py::dict getDvi() const
	{
		const auto* solver = m_pipeline->getDviSolver();
		const auto& s = solver->settings();
		py::dict out;
		out["iterations"] = s.iterations; out["coupling_iterations"] = s.couplingIterations;
		out["alpha"] = s.alpha; out["regularization"] = s.regularization;
		out["contact_compliance"] = s.contactCompliance; out["relaxation"] = s.relaxation;
		out["contact_slop"] = s.contactSlop; out["max_recovery_speed"] = s.maxRecoverySpeed;
		out["post_stabilize_joints"] = s.postStabilizeJoints;
		out["tolerance"] = s.tolerance; out["warm_start_motors"] = s.warmStartMotors; out["single_precision"] = s.singlePrecision;
		out["bilateral_rows"] = solver->getNumBilateralRows();
		out["factor_nonzeros"] = solver->getFactorNonzeros();
		out["islands"] = solver->getNumIslands();
		return out;
	}

	void setBodyRegistrationMargin(float margin) { m_pipeline->setBodyRegistrationMargin(margin); }

	//	'exact' (the default; 'auto' and 'shape' are its former names) or 'aabb' (the model before exact hulls:
	//	every shape but spheres and capsules a box of its local AABB). Bullet 3's inflated 'bullet' model is gone.
	void setInertiaModel(const std::string& name)
	{
		if (name == "exact" || name == "auto" || name == "shape")
			m_pipeline->setInertiaModel(B4_INERTIA_EXACT);
		else if (name == "aabb")
			m_pipeline->setInertiaModel(B4_INERTIA_AABB);
		else
			throw std::invalid_argument("inertia model must be 'exact' or 'aabb'");
	}

	std::string getInertiaModel() const
	{
		return m_pipeline->getInertiaModel() == B4_INERTIA_AABB ? "aabb" : "exact";
	}

	void setNumSolverIterations(int n) { m_pipeline->setNumSolverIterations(n); }

	void setPgs(std::optional<bool> warmStarting, std::optional<bool> splitImpulse, std::optional<float> baumgarte,
				std::optional<float> slop, std::optional<float> maxCorrection, std::optional<float> warmStartTolerance,
				std::optional<float> linearDamping, std::optional<int> substeps, std::optional<bool> manifoldModel,
				std::optional<int> pushIterations, std::optional<int> relaxIterations, std::optional<float> contactHertz,
				std::optional<float> contactDampingRatio, std::optional<float> contactSpeed,
				std::optional<float> angularDamping, std::optional<float> maxLinearSpeed,
				std::optional<float> linearSlop, std::optional<bool> gyroscopic, std::optional<bool> contactRecycling,
				std::optional<bool> pushPassFriction, std::optional<bool> splitPush, std::optional<bool> restitution,
				std::optional<int> restitutionIterations, std::optional<float> jointHertz,
				std::optional<float> jointDampingRatio, std::optional<float> restitutionThreshold,
				std::optional<bool> persistentContacts, std::optional<float> twistFriction,
				std::optional<float> robotContactErp, std::optional<float> staticContactErp,
				std::optional<float> recycleMultiSlops, std::optional<float> recycleMultiDegrees,
				std::optional<float> restOffset, std::optional<int> maxManifoldsPerPair,
				std::optional<int> reductionCells, std::optional<bool> frictionAnchors,
				std::optional<bool> nesterov)
	{
		b4_GpuPgsContactSolverCUDA::Options o = m_pipeline->getPgsContactSolver()->getOptions();
		const auto finite = [](const std::optional<float>& v, const char* name, bool positive) {
			if (v && (!std::isfinite(*v) || *v < 0.f || (positive && *v == 0.f)))
				throw std::invalid_argument(std::string(name) + " must be finite and " + (positive ? "positive" : "nonnegative"));
		};
		finite(baumgarte, "baumgarte", false);
		finite(slop, "slop", false);
		finite(maxCorrection, "max_correction", true);
		finite(warmStartTolerance, "warm_start_tolerance", true);
		finite(linearDamping, "linear_damping", false);
		//	Switching model without saying more restores that model's usual settings: the manifold model
		//	warm starts and takes 4 sub-steps, the classic one neither.
		if (manifoldModel && *manifoldModel != o.manifoldModel)
		{
			o.warmStarting = *manifoldModel;
			o.substeps = *manifoldModel ? 4 : 1;
		}
		if (warmStarting) o.warmStarting = *warmStarting;
		if (nesterov) o.nesterov = *nesterov;
		if (splitImpulse) o.splitImpulse = *splitImpulse;
		if (baumgarte) o.baumgarte = *baumgarte;
		if (slop) o.slop = *slop;
		if (maxCorrection) o.maxCorrection = *maxCorrection;
		if (warmStartTolerance) o.warmStartTolerance = *warmStartTolerance;
		if (linearDamping) o.linearDamping = *linearDamping;
		if (substeps) { if (*substeps < 1) throw std::invalid_argument("substeps must be >= 1"); o.substeps = *substeps; }
		const auto nonnegative = [](const std::optional<float>& v, const char* name) {
			if (v && (!std::isfinite(*v) || *v < 0.f)) throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
		};
		nonnegative(contactHertz, "contact_hertz");
		nonnegative(contactDampingRatio, "contact_damping_ratio");
		nonnegative(contactSpeed, "contact_speed");
		nonnegative(angularDamping, "angular_damping");
		nonnegative(maxLinearSpeed, "max_linear_speed");
		nonnegative(jointHertz, "joint_hertz");
		nonnegative(restitutionThreshold, "restitution_threshold");
		nonnegative(jointDampingRatio, "joint_damping_ratio");
		nonnegative(twistFriction, "twist_friction");
		nonnegative(robotContactErp, "robot_contact_erp");
		nonnegative(staticContactErp, "static_contact_erp");
		nonnegative(recycleMultiSlops, "recycle_multi_slops");
		nonnegative(recycleMultiDegrees, "recycle_multi_degrees");
		nonnegative(restOffset, "rest_offset");
		if (linearSlop && (!std::isfinite(*linearSlop) || *linearSlop <= 0.f))
			throw std::invalid_argument("linear_slop must be finite and positive");
		if (manifoldModel) o.manifoldModel = *manifoldModel;
		if (pushIterations) o.pushIterations = std::max(0, *pushIterations);
		if (relaxIterations) o.relaxIterations = std::max(0, *relaxIterations);
		if (contactHertz) o.contactHertz = *contactHertz;
		if (contactDampingRatio) o.contactDampingRatio = *contactDampingRatio;
		if (contactSpeed) o.contactSpeed = *contactSpeed;
		if (angularDamping) o.angularDamping = *angularDamping;
		if (maxLinearSpeed) o.maxLinearSpeed = *maxLinearSpeed;
		if (linearSlop) o.linearSlop = *linearSlop;
		if (gyroscopic) o.gyroscopic = *gyroscopic;
		if (contactRecycling) o.contactRecycling = *contactRecycling;
		if (persistentContacts) o.persistentContacts = *persistentContacts;
		if (pushPassFriction) o.pushPassFriction = *pushPassFriction;
		if (frictionAnchors) o.frictionAnchors = *frictionAnchors;
		if (splitPush) o.splitPush = *splitPush;
		if (twistFriction) o.twistFriction = *twistFriction;
		if (robotContactErp) o.robotContactErp = *robotContactErp;
		if (staticContactErp) o.staticContactErp = *staticContactErp;
		if (recycleMultiSlops) o.recycleMultiSlops = *recycleMultiSlops;
		if (recycleMultiDegrees) o.recycleMultiDegrees = *recycleMultiDegrees;
		if (restOffset) o.restOffset = *restOffset;
		if (maxManifoldsPerPair) o.maxManifoldsPerPair = std::max(0, *maxManifoldsPerPair);
		if (reductionCells) o.reductionCells = std::min(8, std::max(1, *reductionCells));
		if (restitution) o.restitution = *restitution;
		if (restitutionIterations) o.restitutionIterations = std::max(1, *restitutionIterations);
		if (jointHertz) o.jointHertz = *jointHertz;
		if (restitutionThreshold) o.restitutionThreshold = *restitutionThreshold;
		if (jointDampingRatio) o.jointDampingRatio = *jointDampingRatio;
		m_pipeline->getPgsContactSolver()->setOptions(o);
	}

	py::dict getPgs()
	{
		const b4_GpuPgsContactSolverCUDA::Options& o = m_pipeline->getPgsContactSolver()->getOptions();
		return py::dict("warm_starting"_a = o.warmStarting, "split_impulse"_a = o.splitImpulse,
						"baumgarte"_a = o.baumgarte, "slop"_a = o.slop, "max_correction"_a = o.maxCorrection,
						"warm_start_tolerance"_a = o.warmStartTolerance, "linear_damping"_a = o.linearDamping,
						"substeps"_a = o.substeps, "manifold_model"_a = o.manifoldModel, "nesterov"_a = o.nesterov,
						"push_iterations"_a = o.pushIterations, "relax_iterations"_a = o.relaxIterations,
						"contact_hertz"_a = o.contactHertz, "contact_damping_ratio"_a = o.contactDampingRatio,
						"contact_speed"_a = o.contactSpeed, "angular_damping"_a = o.angularDamping,
						"max_linear_speed"_a = o.maxLinearSpeed, "linear_slop"_a = o.linearSlop,
						"gyroscopic"_a = o.gyroscopic, "contact_recycling"_a = o.contactRecycling,
						"push_pass_friction"_a = o.pushPassFriction, "split_push"_a = o.splitPush,
						"restitution"_a = o.restitution,
						"restitution_iterations"_a = o.restitutionIterations, "joint_hertz"_a = o.jointHertz,
						"joint_damping_ratio"_a = o.jointDampingRatio, "restitution_threshold"_a = o.restitutionThreshold,
						"persistent_contacts"_a = o.persistentContacts, "twist_friction"_a = o.twistFriction,
						"robot_contact_erp"_a = o.robotContactErp, "static_contact_erp"_a = o.staticContactErp,
						"recycle_multi_slops"_a = o.recycleMultiSlops, "recycle_multi_degrees"_a = o.recycleMultiDegrees,
						"rest_offset"_a = o.restOffset, "max_manifolds_per_pair"_a = o.maxManifoldsPerPair,
						"reduction_cells"_a = o.reductionCells, "friction_anchors"_a = o.frictionAnchors);
	}
	void setSolverGridDimensions(const std::vector<int>& grid)
	{
		if (grid.size() != 3) throw std::invalid_argument("solver grid needs three dimensions");
		m_pipeline->setSolverGridDimensions(grid[0], grid[1], grid[2]);
	}
	std::vector<int> getSolverGridDimensions() const
	{
		const b4_cuInt4 grid = m_pipeline->getSolverGridDimensions();
		return {grid.x, grid.y, grid.z};
	}
	void synchronize() { B4_CUDA_CHECK(cudaStreamSynchronize(m_stream)); }
	void setBatchCellSize(float s)
	{
		if (!(s > 0.f) || !std::isfinite(s))
			throw std::invalid_argument("batch cell size must be finite and positive");
		if (m_finalized)
			requireBodiesFitCells(s);
		m_pipeline->setBatchCellSize(s);
	}
	void setUseCudaGraph(bool g) { m_pipeline->setUseCudaGraph(g); }
	void setDeviceOnlyCounts(bool on) { m_pipeline->setDeviceOnlyCounts(on); }
	bool setTrackActiveBodies(bool track) { return m_pipeline->setTrackActiveBodies(track); }
	py::dict activeBodies() const
	{
		int listed = 0, active = 0, parked = 0;
		long long builds = 0;
		m_pipeline->getActiveBodyCounts(&listed, &active, &parked, &builds);
		py::dict out;
		out["tracking"] = m_pipeline->getTrackActiveBodies();
		out["listed"] = listed;
		out["dynamic"] = active;
		out["parked"] = parked;
		out["static_bvh_builds"] = builds;
		return out;
	}
	bool getUseCudaGraph() const { return m_pipeline->getUseCudaGraph(); }
	///	One ray against the whole scene. Returns None when nothing is hit, which is
	///	what makes it usable for mouse picking.
	py::object raycast(const std::array<float, 3>& from, const std::array<float, 3>& to)
	{
		b4_AlignedObjectArray<b4_RayInfo> rays;
		b4_RayInfo ray;
		ray.m_from = b4_MakeVector3(from[0], from[1], from[2]);
		ray.m_to = b4_MakeVector3(to[0], to[1], to[2]);
		rays.push_back(ray);

		b4_AlignedObjectArray<b4_RayHit> hits;
		hits.resize(1);
		hits[0].m_hitFraction = 1.f;
		hits[0].m_hitBody = -1;
		hits[0].m_hitResult2 = -1;  //	(the body a ray skips: none; 0 would skip body 0)

		m_pipeline->castRays(rays, hits);

		if (hits[0].m_hitBody < 0)
			return py::none();

		return py::dict(
			"body"_a = hits[0].m_hitBody,
			"fraction"_a = hits[0].m_hitFraction,
			"point"_a = std::array<float, 3>{hits[0].m_hitPoint.x, hits[0].m_hitPoint.y, hits[0].m_hitPoint.z},
			"normal"_a = std::array<float, 3>{hits[0].m_hitNormal.x, hits[0].m_hitNormal.y, hits[0].m_hitNormal.z});
	}

	///	Point-to-point constraint, the joint mouse picking is built on. `body_b` of
	///	0 anchors to the static ground body, which is what a pick wants.
    int createDistanceConstraint(int bodyA, int bodyB, float restLength, float breakingThreshold)
    {
        return m_pipeline->createDistanceConstraint(bodyA, bodyB, restLength, breakingThreshold);
    }
	int createPoint2PointConstraint(int bodyA, int bodyB, const std::array<float, 3>& pivotInA,
									const std::array<float, 3>& pivotInB, float breakingThreshold)
	{
		return m_pipeline->createPoint2PointConstraint(bodyA, bodyB, pivotInA.data(), pivotInB.data(),
													  breakingThreshold);
	}

	///	Built-in constraint-based mouse picking: raycast + point-to-point constraint
	///	between the hit dynamic body and a static anchor body.
	py::object startPick(const std::array<float, 3>& rayOrigin, const std::array<float, 3>& rayDir,
						 float maxDist = 2000.f, int anchorBody = -1)
	{
		const float hitDist = m_pipeline->startPick(rayOrigin.data(), rayDir.data(), maxDist, anchorBody);
		if (hitDist <= 0.f) return py::none();
		return py::float_(hitDist);
	}
	bool dragPick(const std::array<float, 3>& rayOrigin, const std::array<float, 3>& rayDir, float hitDist)
	{
		return m_pipeline->dragPick(rayOrigin.data(), rayDir.data(), hitDist);
	}
	void stopPick() { m_pipeline->stopPick(); }
	py::object getPickSegment() const
	{
		float wa[3], wt[3];
		if (!m_pipeline->getPickSegment(wa, wt)) return py::none();
		return py::make_tuple(std::array<float, 3>{wa[0], wa[1], wa[2]},
							  std::array<float, 3>{wt[0], wt[1], wt[2]});
	}
	int getPickedBody() const { return m_pipeline->getPickedBody(); }

	///	Hinge: the pivots are pinned together and the two hinge axes are kept
	///	aligned, leaving rotation about the axis free. Pivots and axes are both in
	///	the respective body's local frame, and the axes should already be parallel
	///	in the world when the hinge is created.
	int createHingeConstraint(int bodyA, int bodyB, const std::array<float, 3>& pivotInA,
							  const std::array<float, 3>& pivotInB, const std::array<float, 3>& axisInA,
							  const std::array<float, 3>& axisInB, float breakingThreshold)
	{
        const int n = m_narrowphase->getNumRigidBodies();
        if (bodyA < 0 || bodyB < 0 || bodyA >= n || bodyB >= n || bodyA == bodyB)
            throw std::invalid_argument("hinge bodies must be distinct valid body indices");
        for (int k = 0; k < 3; ++k)
            if (!std::isfinite(axisInA[k]) || !std::isfinite(axisInB[k]) ||
                !std::isfinite(pivotInA[k]) || !std::isfinite(pivotInB[k]))
                throw std::invalid_argument("hinge frames must be finite");
        float normA = 0, normB = 0;
        for (int k = 0; k < 3; ++k) { normA += axisInA[k]*axisInA[k]; normB += axisInB[k]*axisInB[k]; }
        if (normA < 1e-12f || normB < 1e-12f)
            throw std::invalid_argument("hinge axes must be nonzero");
        if (m_finalized) m_narrowphase->readbackAllBodiesToCpu();
		return m_pipeline->createHingeConstraint(bodyA, bodyB, pivotInA.data(), pivotInB.data(), axisInA.data(),
												 axisInB.data(), breakingThreshold);
	}

    int createSliderConstraint(int a, int b, const std::array<float, 3>& pa,
        const std::array<float, 3>& pb, const std::array<float, 3>& axis, float breaking)
    {
        const int n = m_narrowphase->getNumRigidBodies();
        if (a < 0 || b < 0 || a >= n || b >= n || a == b)
            throw std::invalid_argument("slider bodies must be distinct valid indices");
        float norm = 0;
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(pa[k]) || !std::isfinite(pb[k]) || !std::isfinite(axis[k]))
                throw std::invalid_argument("slider pivots and axis must be finite");
            norm += axis[k]*axis[k];
        }
        if (norm < 1e-12f) throw std::invalid_argument("slider axis must be nonzero");
        if (m_finalized) m_narrowphase->readbackAllBodiesToCpu();
        return m_pipeline->createSliderConstraint(a, b, pa.data(), pb.data(), axis.data(), breaking);
    }

	///	Fixed: pivots pinned together and the relative orientation held at
	///	`rel_target_ab`, a quaternion (x, y, z, w) equal to qA * inverse(qB) at the
	///	moment the two bodies are in the pose you want to freeze.
	int createFixedConstraint(int bodyA, int bodyB, const std::array<float, 3>& pivotInA,
							  const std::array<float, 3>& pivotInB, const std::array<float, 4>& relTargetAB,
							  float breakingThreshold)
	{
		return m_pipeline->createFixedConstraint(bodyA, bodyB, pivotInA.data(), pivotInB.data(), relTargetAB.data(),
												breakingThreshold);
	}

	bool setConstraintPivotB(int uid, const std::array<float, 3>& pivotInB)
	{
		return m_pipeline->setConstraintPivotB(uid, pivotInB.data());
	}

    bool setPointJointSpring(int uid, float stiffness, float damping)
    {
        return m_pipeline->setPointJointSpring(uid, stiffness, damping);
    }

    bool setJointSoftness(int uid, float hertz, float dampingRatio)
    {
        return m_pipeline->setJointSoftness(uid, hertz, dampingRatio);
    }

    bool setJointDissipation(int uid, float damping, float friction)
    {
        return m_pipeline->setJointDissipation(uid, damping, friction);
    }

	bool setConstraintEnabled(int uid, bool enabled) { return m_pipeline->setConstraintEnabled(uid, enabled); }

	bool setJointSolver(int uid, const std::string& solver, int iterations)
	{
		int id;
		if (solver == "default") id = B4_JOINT_SOLVER_DEFAULT;
		else if (solver == "pgs") id = B4_JOINT_SOLVER_PGS;
		else if (solver == "dvi") id = B4_JOINT_SOLVER_DVI;
		else throw std::invalid_argument("Joint solver must be 'default', 'pgs' or 'dvi'");
		return m_pipeline->setJointSolver(uid, id, iterations);
	}
	py::dict getJointSolver(int uid) const
	{
		int id = m_pipeline->getJointSolver(uid);
		return py::dict("solver"_a = (id == B4_JOINT_SOLVER_DEFAULT ? "default" : id == B4_JOINT_SOLVER_PGS ? "pgs" : "dvi"),
			"iterations"_a = m_pipeline->getJointSolverIterations(uid));
	}
	void setJointCouplingIterations(int iterations) { m_pipeline->setJointCouplingIterations(iterations); }
	int getJointCouplingIterations() const { return m_pipeline->getJointCouplingIterations(); }

    void setHingeMotors(const std::vector<int>& uids, const std::vector<float>& positions,
                        const std::vector<float>& velocities, float gain, float torque, bool enabled)
    {
        if (uids.size() != positions.size() || uids.size() != velocities.size())
            throw std::invalid_argument("uids, positions and velocities must have equal lengths");
        if (!std::isfinite(gain) || gain < 0 || gain > 1 || !std::isfinite(torque) || torque < 0)
            throw std::invalid_argument("position_gain must be in [0,1]; max_torque must be nonnegative");
        for (size_t i = 0; i < uids.size(); ++i)
            if (!std::isfinite(positions[i]) || !std::isfinite(velocities[i]))
                throw std::invalid_argument("motor targets must be finite");
        if (!m_pipeline->setHingeMotors((int)uids.size(), uids.data(), positions.data(),
                                       velocities.data(), gain, torque, enabled))
            throw std::invalid_argument("unknown or non-hinge constraint uid");
    }

    void setSliderMotors(const std::vector<int>& uids, const std::vector<float>& positions,
                        const std::vector<float>& velocities, float gain, float force, bool enabled)
    {
        if (uids.size() != positions.size() || uids.size() != velocities.size())
            throw std::invalid_argument("uids, positions and velocities must have equal lengths");
        if (!std::isfinite(gain) || gain < 0 || gain > 1 || !std::isfinite(force) || force < 0)
            throw std::invalid_argument("position_gain must be in [0,1]; max_force must be nonnegative");
        for (size_t i = 0; i < uids.size(); ++i)
            if (!std::isfinite(positions[i]) || !std::isfinite(velocities[i]))
                throw std::invalid_argument("motor targets must be finite");
        if (!m_pipeline->setSliderMotors((int)uids.size(), uids.data(), positions.data(),
                                       velocities.data(), gain, force, enabled))
            throw std::invalid_argument("unknown or non-slider constraint uid");
    }

	void removeConstraint(int uid) { m_pipeline->removeConstraintByUid(uid); }

	void writeAllInstancesToGpu() { m_pipeline->writeAllInstancesToGpu(); }

	///	Many rays in one call. The pipeline's castRays() is batched already - it
	///	builds the BVH once and traverses every ray in parallel - so this is what a
	///	depth image or a simple ray tracer wants; calling raycast() in a Python loop
	///	pays the BVH build and a round trip per ray.
	py::tuple raycastBatch(py::array_t<float, py::array::c_style | py::array::forcecast> rayFrom,
						   py::array_t<float, py::array::c_style | py::array::forcecast> rayTo)
	{
		if (rayFrom.ndim() != 2 || rayFrom.shape(1) != 3 || rayTo.ndim() != 2 || rayTo.shape(1) != 3)
			throw std::invalid_argument("ray_from and ray_to must both be (N, 3)");
		if (rayFrom.shape(0) != rayTo.shape(0))
			throw std::invalid_argument("ray_from and ray_to must have the same length");

		const ssize_t n = rayFrom.shape(0);
		const float* from = rayFrom.data();
		const float* to = rayTo.data();

		b4_AlignedObjectArray<b4_RayInfo> rays;
		rays.resize((int)n);
		b4_AlignedObjectArray<b4_RayHit> hits;
		hits.resize((int)n);
		for (ssize_t i = 0; i < n; i++)
		{
			rays[(int)i].m_from = b4_MakeVector3(from[i * 3 + 0], from[i * 3 + 1], from[i * 3 + 2]);
			rays[(int)i].m_to = b4_MakeVector3(to[i * 3 + 0], to[i * 3 + 1], to[i * 3 + 2]);
			hits[(int)i].m_hitFraction = 1.f;
			hits[(int)i].m_hitBody = -1;
			hits[(int)i].m_hitResult2 = -1;  //	(the body a ray skips: none; 0 would skip body 0)
		}

		if (n)
			m_pipeline->castRays(rays, hits);

		py::array_t<int> body(n);
		py::array_t<float> fraction(n);
		py::array_t<float> point({n, (ssize_t)3});
		py::array_t<float> normal({n, (ssize_t)3});
		int* bodyPtr = body.mutable_data();
		float* fracPtr = fraction.mutable_data();
		float* pointPtr = point.mutable_data();
		float* normalPtr = normal.mutable_data();
		for (ssize_t i = 0; i < n; i++)
		{
			const b4_RayHit& h = hits[(int)i];
			bodyPtr[i] = h.m_hitBody;
			fracPtr[i] = h.m_hitFraction;
			pointPtr[i * 3 + 0] = h.m_hitPoint.x;
			pointPtr[i * 3 + 1] = h.m_hitPoint.y;
			pointPtr[i * 3 + 2] = h.m_hitPoint.z;
			normalPtr[i * 3 + 0] = h.m_hitNormal.x;
			normalPtr[i * 3 + 1] = h.m_hitNormal.y;
			normalPtr[i * 3 + 2] = h.m_hitNormal.z;
		}
		return py::make_tuple(body, fraction, point, normal);
	}

	///	raycast_batch with the rays and hits already on the device, so neither
	///	crosses the bus. Fill/read them with warp, torch, cupy or DeviceBuffer using
	///	the b4_RayInfo / b4_RayHit layouts in struct_layout.
	void raycastBatchDevice(std::uintptr_t raysPtr, std::uintptr_t hitsPtr, int numRays)
	{
		if (numRays < 0)
			throw std::invalid_argument("num_rays must not be negative");
		if (numRays && (!raysPtr || !hitsPtr))
			throw std::invalid_argument("rays_ptr and hits_ptr must be non-null");
		m_pipeline->castRaysDevice(reinterpret_cast<b4_RayInfo*>(raysPtr), reinterpret_cast<b4_RayHit*>(hitsPtr),
								   numRays);
	}

	py::dict cudaGraphStats() const
	{
		unsigned long long c = 0, i = 0, f = 0, r = 0;
		m_pipeline->getCudaGraphStats(c, i, f, r);
		return py::dict("captures"_a = c, "instantiations"_a = i, "fallbacks"_a = f, "replays"_a = r,
			"joint_preparations"_a = m_pipeline->getSoftJointPreparationCount());
	}
	float getBatchCellSize() const { return m_pipeline->getBatchCellSize(); }

	void setAngularDamping(float d) { m_pipeline->setAngularDamping(d); }
	float getAngularDamping() const { return m_pipeline->getAngularDamping(); }

	void setBatchingMode(const std::string& mode)
	{
		if (mode == "parallel")
			m_pipeline->setBatchingMode(B4_BATCHING_PARALLEL);
		else if (mode == "serial")
			m_pipeline->setBatchingMode(B4_BATCHING_SERIAL_PORT);
		else if (mode == "legacy")
			m_pipeline->setBatchingMode(B4_BATCHING_LEGACY_RACY);
		else
			throw std::invalid_argument("batching mode must be 'parallel', 'serial' or 'legacy'");
	}

	// --- pipeline stages ---------------------------------------------------
	//
	//	step() is these six in order. Exposed separately so collision detection
	//	can be replaced: run your own broadphase and/or narrowphase and hand the
	//	device pointers to the later stages.

	void computeAabbs() { requireFinalized(); m_pipeline->computeAabbs(); }
	int computeOverlappingPairs() { requireFinalized(); return m_pipeline->computeOverlappingPairs(); }
	int computeOverlappingPairsDevice(int capacity) { requireFinalized(); return m_pipeline->computeOverlappingPairsDevice(capacity); }
	std::uintptr_t pairCountPtr() const { return reinterpret_cast<std::uintptr_t>(m_pipeline->getPairCountGpu()); }

	int computeContacts(std::uintptr_t pairsPtr, int numPairs)
	{
		requireFinalized();
		return m_pipeline->computeContacts(reinterpret_cast<b4_Int4*>(pairsPtr), numPairs);
	}

	int computeContactsDevice(std::uintptr_t pairsPtr, int numPairs, std::uintptr_t pairCountPtr)
	{
		requireFinalized();
		m_narrowphase->setDeviceOnlyCounts(true);
		struct RestoreCounts
		{
			b4_GpuNarrowPhaseCUDA* narrowphase;
			~RestoreCounts() { narrowphase->setDeviceOnlyCounts(false); }
		} restore{m_narrowphase};
		return m_pipeline->computeContacts(reinterpret_cast<b4_Int4*>(pairsPtr), numPairs,
										   reinterpret_cast<const int*>(pairCountPtr));
	}

	void solveJoints(float dt, int iterations) {
        requireFinalized();
        if (!std::isfinite(dt) || dt <= 0 || iterations < 1)
            throw std::invalid_argument("dt must be finite and positive; iterations must be >= 1");
        m_pipeline->solveJoints(dt, iterations);
    }

	void batchContacts(int numContacts, std::uintptr_t contactsPtr)
	{
		requireFinalized();
		m_pipeline->batchContacts(numContacts, reinterpret_cast<b4_Contact4*>(contactsPtr));
	}
	void solveBatchedContacts() { requireFinalized(); m_pipeline->solveBatchedContacts(); }

	void solveContacts(int numContacts, std::uintptr_t contactsPtr)
	{
		requireFinalized();
		m_pipeline->solveContacts(numContacts, reinterpret_cast<b4_Contact4*>(contactsPtr));
	}

	void integrate(float dt)
	{
		requireFinalized();
		m_pipeline->integrate(dt);
		if (b4_cuda_example::ProfileCollector::get().installed())
			countProfiledStep(getNumContacts(), 0);  //	the staged PGS path ends here
	}

	void solveAndIntegrate(int numContacts, std::uintptr_t contactsPtr, float dt, std::uintptr_t countPtr)
	{
		requireFinalized();
		setProfileStream(m_stream, m_device);
		m_pipeline->solveAndIntegrate(numContacts, reinterpret_cast<b4_Contact4*>(contactsPtr), dt, reinterpret_cast<const int*>(countPtr));
		auto& collector = b4_cuda_example::ProfileCollector::get();
		if (collector.installed() && (!collector.gpuTimed() || m_profiledSteps++ % 16 == 0))
			countProfiledStep(numContacts, contactsPtr, reinterpret_cast<const int*>(countPtr));
		else if (collector.installed())
			collector.countStep(this, m_narrowphase->getNumRigidBodies(), m_pipeline->getNumConstraints(), -1);
	}

	// --- device pointers ---------------------------------------------------

	std::uintptr_t bodiesPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getBodiesGpu()); }
	std::uintptr_t inertiasPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getBodyInertiasGpu()); }
	std::uintptr_t contactsPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getContactsGpu()); }
	std::uintptr_t contactCountPtr() const
	{
		return reinterpret_cast<std::uintptr_t>(m_narrowphase->getNumContactsGpuPtr());
	}
	int contactSlots() const { return m_narrowphase->getNumContactSlots(); }
	py::dict compoundPairBuffers() const
	{
		const int *pairs = nullptr, *kept = nullptr, *count = nullptr;
		const float* normals = nullptr;
		int capacity = 0;
		m_narrowphase->getCompoundPairsGpu(&pairs, &normals, &kept, &count, &capacity);
		py::dict d;
		d["pairs_ptr"] = reinterpret_cast<std::uintptr_t>(pairs);
		d["normals_ptr"] = reinterpret_cast<std::uintptr_t>(normals);
		d["kept_ptr"] = reinterpret_cast<std::uintptr_t>(kept);
		d["count_ptr"] = reinterpret_cast<std::uintptr_t>(count);
		d["capacity"] = capacity;
		return d;
	}
	//	The manifold model's cache after a step (b4_GpuPgsContactSolverCUDA::getWarmContactsGpu ...).
	std::uintptr_t warmContactsPtr()
	{
		return reinterpret_cast<std::uintptr_t>(m_pipeline->getPgsContactSolver()->getWarmContactsGpu());
	}
	std::uintptr_t warmImpulsesPtr()
	{
		return reinterpret_cast<std::uintptr_t>(m_pipeline->getPgsContactSolver()->getWarmImpulsesGpu());
	}
	int warmCount() { return m_pipeline->getPgsContactSolver()->getNumWarm(); }
	std::uintptr_t warmCountPtr()
	{
		return reinterpret_cast<std::uintptr_t>(m_pipeline->getPgsContactSolver()->getNumWarmGpu());
	}
	void setRecordStepImpulses(bool record) { m_pipeline->getPgsContactSolver()->setRecordStepImpulses(record); }
	std::uintptr_t stepImpulsesPtr()
	{
		return reinterpret_cast<std::uintptr_t>(m_pipeline->getPgsContactSolver()->getStepImpulsesGpu());
	}
	std::uintptr_t pairsPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getOverlappingPairsGpu()); }
	std::uintptr_t aabbsPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getWorldSpaceAabbsGpu()); }
	///	Device pointers of the narrowphase's shape pools, for GPU stages that edit shapes in place (cloth.py
	///	moves convex hulls with the cloth). All are device addresses; sizes are in the b4_Config limits.
	py::dict narrowphasePtrs()
	{
		auto* d = m_narrowphase->getInternalData();
		auto addr = [](auto* array) { return reinterpret_cast<std::uintptr_t>(array->getDeviceBuffer()); };
		py::dict out;
		out["collidables"] = addr(d->m_collidablesGPU);
		out["polyhedra"] = addr(d->m_convexPolyhedraGPU);
		out["vertices"] = addr(d->m_convexVerticesGPU);
		out["faces"] = addr(d->m_convexFacesGPU);
		out["indices"] = addr(d->m_convexIndicesGPU);
		out["edges"] = addr(d->m_uniqueEdgesGPU);
		out["local_aabbs"] = addr(d->m_localShapeAABBGPU);
		return out;
	}
	///	A body's concave mesh as the narrowphase keeps it (its host copies): the triangles in the mesh's frame, in
	///	the order its BVH's leaves name them, and that quantized BVH - for another collider (the SDF collider's
	///	register_world_mesh) to walk the same tree.
	py::dict concaveMeshData(int body)
	{
		auto* d = m_narrowphase->getInternalData();
		if (body < 0 || body >= d->m_bodyBufferCPU->size())
			throw std::invalid_argument("concave_mesh_data: no such body");
		const int collidable = (int)d->m_bodyBufferCPU->at(body).m_collidableIdx;
		if (collidable < 0 || collidable >= d->m_collidablesCPU.size() ||
			d->m_collidablesCPU[collidable].m_shapeType != B4_CU_SHAPE_CONCAVE_TRIMESH)
			throw std::invalid_argument("concave_mesh_data: the body's shape is not a concave mesh");
		const b4_Collidable& col = d->m_collidablesCPU[collidable];
		const b4_ConvexPolyhedronData& mesh = d->m_convexPolyhedra[col.m_shapeIndex];
		const b4_BvhInfo& info = d->m_bvhInfoCPU[col.m_bvhIndex];
		py::array_t<float> triangles(std::vector<py::ssize_t>{mesh.m_numFaces, 3, 3});
		float* t = triangles.mutable_data();
		for (int i = 0; i < mesh.m_numFaces; i++)
		{
			const b4_GpuFace& face = d->m_convexFaces[mesh.m_faceOffset + i];
			for (int k = 0; k < 3; k++)
			{
				const b4_Vector3& v = d->m_convexVertices[mesh.m_vertexOffset + d->m_convexIndices[face.m_indexOffset + k]];
				t[9 * i + 3 * k] = v.x;
				t[9 * i + 3 * k + 1] = v.y;
				t[9 * i + 3 * k + 2] = v.z;
			}
		}
		static_assert(sizeof(b4_QuantizedBvhNode) == 16, "a quantized BVH node is 16 bytes");
		py::array_t<int> nodes(std::vector<py::ssize_t>{info.m_numNodes, 4});
		std::memcpy(nodes.mutable_data(), &d->m_treeNodesCPU[info.m_nodeOffset], (size_t)info.m_numNodes * 16);
		auto vec = [](const b4_Vector3& v) { return py::make_tuple(v.x, v.y, v.z); };
		py::dict out;
		out["triangles"] = triangles;
		out["bvh_nodes"] = nodes;
		out["bvh_aabb_min"] = vec(info.m_aabbMin);
		out["bvh_aabb_max"] = vec(info.m_aabbMax);
		out["bvh_quantization"] = vec(info.m_quantization);
		return out;
	}
	// --- convex distances -----------------------------------------------------

	///	GJK distances between pairs of bodies with convex hull shapes, at the bodies' current transforms on the GPU.
	///	pairs: (n, 2) body indices.
	py::dict convexDistances(py::array_t<int, py::array::c_style | py::array::forcecast> pairs, const std::string& method,
							 bool epa)
	{
		requireFinalized();
		if (pairs.ndim() != 2 || pairs.shape(1) != 2)
			throw std::invalid_argument("pairs must be (n, 2) body indices");
		const int n = (int)pairs.shape(0), m = gjkMethod(method);
		checkEpaMethod(m, epa);
		std::vector<b4_Int4> packed((size_t)n);
		const int* p = pairs.data();
		for (int i = 0; i < n; i++)
		{
			if (p[2 * i] < 0 || p[2 * i] >= getNumBodies() || p[2 * i + 1] < 0 || p[2 * i + 1] >= getNumBodies())
				throw std::out_of_range("pair body index out of range");
			packed[(size_t)i] = b4_MakeInt4(p[2 * i], p[2 * i + 1], 0, 0);
		}
		std::vector<b4_cuConvexDistance> out((size_t)n);
		if (n)
		{
			m_distancePairs.upload(packed.data(), sizeof(b4_Int4) * n, m_stream);
			computeConvexDistances(reinterpret_cast<std::uintptr_t>(m_distancePairs.ptr), n,
								   reinterpret_cast<std::uintptr_t>(m_distanceOut.reserve(sizeof(b4_cuConvexDistance) * n)), method,
								   epa);
			if (cudaMemcpyAsync(out.data(), m_distanceOut.ptr, sizeof(b4_cuConvexDistance) * n, cudaMemcpyDeviceToHost,
								m_stream) != cudaSuccess || cudaStreamSynchronize(m_stream) != cudaSuccess)
				throw std::runtime_error("convex distances: CUDA error");
		}
		return convexDistanceArrays(out, {(ssize_t)n});
	}

	///	convexDistances on device buffers: pairs_ptr b4_Int4[num_pairs] (as the broadphase's pairs), out_ptr
	///	b4_ConvexDistance[num_pairs] (struct_layout). Queued on the world's stream.
	void computeConvexDistances(std::uintptr_t pairsPtr, int numPairs, std::uintptr_t outPtr, const std::string& method,
								bool epa)
	{
		requireFinalized();
		const int m = gjkMethod(method);
		checkEpaMethod(m, epa);
		auto* d = m_narrowphase->getInternalData();
		const auto* pairs = reinterpret_cast<const b4_cuInt4*>(pairsPtr);
		const auto* bodies = reinterpret_cast<const b4_cuRigidBodyData_t*>(m_narrowphase->getBodiesGpu());
		const auto* collidables = reinterpret_cast<const b4_cuCollidable_t*>(d->m_collidablesGPU->getDeviceBuffer());
		const auto* polyhedra = reinterpret_cast<const b4_cuConvexPolyhedronData_t*>(d->m_convexPolyhedraGPU->getDeviceBuffer());
		const auto* vertices = reinterpret_cast<const b4_cuFloat4*>(d->m_convexVerticesGPU->getDeviceBuffer());
		auto* out = reinterpret_cast<b4_cuConvexDistance*>(outPtr);
		b4_cuGjkStage stage = {};
		if (epa) stage = m_distanceStage.reserve((size_t)std::max(numPairs, 0));
		b4_cuda::convexDistanceBodiesKernel(numPairs, pairs, bodies, collidables, polyhedra, vertices, m, out, m_stream,
											 epa ? &stage : nullptr);
		if (epa)
			b4_cuda::convexPenetrationBodiesKernel(numPairs, pairs, bodies, collidables, polyhedra, vertices, stage, out,
													m_stream);
	}

	std::uintptr_t constraintsPtr() { return reinterpret_cast<std::uintptr_t>(m_pipeline->getConstraintsGpu()); }
	int numConstraints() const { return m_pipeline->getNumConstraints(); }
	int numPairs() const { return m_pipeline->getNumOverlappingPairs(); }
	int staticIndex() const { return m_pipeline->getStatic0Index(); }

	// --- rendering ---------------------------------------------------------

	///	Writes the world transforms into a mapped OpenGL instance buffer on the
	///	GPU. `positions_ptr` and `orientations_ptr` are device addresses, as
	///	returned by TinyOpenGL3App.cuda_map_vbo().
	void syncTransformsToVbo(std::uintptr_t positionsPtr, std::uintptr_t orientationsPtr, int firstInstance,
							 int numBodies)
	{
		checkRenderPointer(positionsPtr, "positions_ptr");
		checkRenderPointer(orientationsPtr, "orientations_ptr");

		const int total = m_narrowphase->getNumRigidBodies();
		const int count = (numBodies < 0) ? total : numBodies;
		if (count > total)
			throw std::invalid_argument("num_bodies exceeds the number of registered bodies");
		if (firstInstance < 0)
			throw std::invalid_argument("first_instance must be >= 0");

		b4_cuda::SyncBodyTransformsToVbo(m_narrowphase->getBodiesGpu(), reinterpret_cast<void*>(positionsPtr),
										reinterpret_cast<void*>(orientationsPtr), count, firstInstance);
	}

	///	Body i goes to slot slots[i] (negative: skipped) of the output arrays, at base + slot; see
	///	b4_cuda::PackTransforms. Used when a scene is split across worlds (multigpu.py).
	void syncTransformsIndexed(std::uintptr_t slotsPtr, std::uintptr_t positionsPtr, std::uintptr_t orientationsPtr,
							   int base)
	{
		checkRenderPointer(slotsPtr, "slots_ptr");
		checkRenderPointer(positionsPtr, "positions_ptr");
		checkRenderPointer(orientationsPtr, "orientations_ptr");
		b4_cuda::PackTransforms(m_narrowphase->getBodiesGpu(), reinterpret_cast<const int*>(slotsPtr),
								 reinterpret_cast<void*>(positionsPtr), reinterpret_cast<void*>(orientationsPtr),
								 m_narrowphase->getNumRigidBodies(), base, 0);
	}

	///	Instances that follow a body at a fixed local offset - the children of a compound, drawn as the
	///	plain box and sphere shapes - so a compound needs no baked mesh. `bodies` is (N,) int,
	///	`local_positions` (N, 3) and `local_orientations` (N, 4, x y z w), one row per instance, in the
	///	order the instances are registered with the renderer. Uploaded once; sync_linked_transforms_to_vbo()
	///	then moves them on the GPU every frame.
	void setRenderLinks(py::array_t<int, py::array::c_style | py::array::forcecast> bodies,
						py::array_t<float, py::array::c_style | py::array::forcecast> localPositions,
						py::array_t<float, py::array::c_style | py::array::forcecast> localOrientations,
						std::optional<py::array_t<int, py::array::c_style | py::array::forcecast>> slots)
	{
		const ssize_t n = bodies.size();
		if (slots && (slots->ndim() != 1 || slots->size() != n))
			throw std::invalid_argument("slots must be (N,)");
		if (bodies.ndim() != 1 || localPositions.ndim() != 2 || localPositions.shape(1) != 3 ||
			localPositions.shape(0) != n || localOrientations.ndim() != 2 || localOrientations.shape(1) != 4 ||
			localOrientations.shape(0) != n)
			throw std::invalid_argument("bodies must be (N,), local_positions (N, 3), local_orientations (N, 4)");
		std::vector<b4_cuda::RenderLink> links((size_t)n);
		const int numBodies = m_narrowphase->getNumRigidBodies();
		for (ssize_t i = 0; i < n; i++)
		{
			if (bodies.data()[i] < 0 || bodies.data()[i] >= numBodies)
				throw std::invalid_argument("a render link names a body that does not exist");
			b4_cuda::RenderLink& l = links[(size_t)i];
			l.m_body = bodies.data()[i];
			l.m_slot = slots ? slots->data()[i] + 1 : 0;
			l.m_localPosition = make_float4(localPositions.data()[i * 3], localPositions.data()[i * 3 + 1],
											localPositions.data()[i * 3 + 2], 0.f);
			l.m_localOrientation = make_float4(localOrientations.data()[i * 4], localOrientations.data()[i * 4 + 1],
											   localOrientations.data()[i * 4 + 2], localOrientations.data()[i * 4 + 3]);
		}
		m_renderLinks.reset();
		m_numRenderLinks = (int)n;
		if (n == 0)
			return;
		m_renderLinks = std::make_unique<DeviceBuffer>((size_t)n * sizeof(b4_cuda::RenderLink), m_device);
		m_renderLinks->upload(py::memoryview::from_memory(links.data(), (ssize_t)(links.size() * sizeof(b4_cuda::RenderLink))));
	}

	void syncLinkedTransformsToVbo(std::uintptr_t positionsPtr, std::uintptr_t orientationsPtr, int firstInstance)
	{
		checkRenderPointer(positionsPtr, "positions_ptr");
		checkRenderPointer(orientationsPtr, "orientations_ptr");
		if (firstInstance < 0)
			throw std::invalid_argument("first_instance must be >= 0");
		if (!m_renderLinks)
			return;
		b4_cuda::SyncLinkedTransformsToVbo(
			m_narrowphase->getBodiesGpu(), reinterpret_cast<const b4_cuda::RenderLink*>(m_renderLinks->ptr()),
			reinterpret_cast<void*>(positionsPtr), reinterpret_cast<void*>(orientationsPtr), m_numRenderLinks,
			firstInstance);
	}

	void colorSolverCellsToVbo(std::uintptr_t colorsPtr, const std::string& mode, int firstInstance)
	{
		checkRenderPointer(colorsPtr, "colors_ptr");
		if (firstInstance < 0)
			throw std::invalid_argument("first_instance must be >= 0");
		if (mode != "cell" && mode != "batch")
			throw std::invalid_argument("color mode must be 'cell' or 'batch'");
		b4_cuda::ColorSolverCellsToVbo(m_narrowphase->getBodiesGpu(), reinterpret_cast<void*>(colorsPtr),
			m_narrowphase->getNumRigidBodies(), firstInstance, m_pipeline->getBatchCellSize(),
			m_pipeline->getSolverGridDimensions(), mode == "batch");
	}

	// --- introspection (host copies; for debugging) ------------------------

	int getNumBodies() const { return m_narrowphase->getNumRigidBodies(); }
	int getNumContacts() const { return m_narrowphase->getNumContactsGpu(); }

	float4 queryBody(int body, float4 point, bool angleOnly)
	{
		requireFinalized();
		if (body < 0 || body >= getNumBodies()) throw std::invalid_argument("invalid body index");
		if (!m_bodyQuery) m_bodyQuery = std::make_unique<DeviceBuffer>(sizeof(float4), m_device);
		auto* result = reinterpret_cast<float4*>(m_bodyQuery->ptr());
		b4_cuda::QueryBodyOnGpu(m_narrowphase->getBodiesGpu(), body, point, angleOnly, result, m_stream);
		float4 value{};
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		const size_t bytes = (angleOnly ? 1 : 3)*sizeof(float);
		++b4_CudaReadbackCallsRef(); b4_CudaReadbackBytesRef() += bytes; ++b4_HostSyncsRef();
		B4_CUDA_CHECK(cudaMemcpyAsync(angleOnly ? &value.w : &value.x, angleOnly ? &result->w : &result->x,
			bytes, cudaMemcpyDeviceToHost, m_stream));
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		return value;
	}
	float bodyAngleZ(int body) { return queryBody(body, make_float4(0,0,0,0), true).w; }
	std::vector<float> bodyPointToLocal(int body, const std::vector<float>& p)
	{
		if (p.size() != 3) throw std::invalid_argument("point must contain XYZ");
		const auto v = queryBody(body, make_float4(p[0],p[1],p[2],0), false);
		return {v.x,v.y,v.z};
	}

	///	Reads body transforms back to the CPU. This is a device-to-host copy
	///	every call - use sync_transforms_to_vbo() for rendering.
	std::vector<float> getPositions()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		m_narrowphase->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_narrowphase->getBodiesCpu();

		std::vector<float> out((size_t)n * 3);
		for (int i = 0; i < n; i++)
		{
			out[i * 3 + 0] = bodies[i].m_pos.x;
			out[i * 3 + 1] = bodies[i].m_pos.y;
			out[i * 3 + 2] = bodies[i].m_pos.z;
		}
		return out;
	}

	///	As get_positions(), but quaternions (x, y, z, w).
	std::vector<float> getOrientations()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		m_narrowphase->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_narrowphase->getBodiesCpu();

		std::vector<float> out((size_t)n * 4);
		for (int i = 0; i < n; i++)
		{
			out[i * 4 + 0] = bodies[i].m_quat.x;
			out[i * 4 + 1] = bodies[i].m_quat.y;
			out[i * 4 + 2] = bodies[i].m_quat.z;
			out[i * 4 + 3] = bodies[i].m_quat.w;
		}
		return out;
	}

	///	As get_positions(), but each body's linear velocity (m/s, world frame).
	std::vector<float> getLinearVelocities()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		m_narrowphase->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_narrowphase->getBodiesCpu();

		std::vector<float> out((size_t)n * 3);
		for (int i = 0; i < n; i++)
		{
			out[i * 3 + 0] = bodies[i].m_linVel.x;
			out[i * 3 + 1] = bodies[i].m_linVel.y;
			out[i * 3 + 2] = bodies[i].m_linVel.z;
		}
		return out;
	}

	///	As get_positions(), but each body's angular velocity (rad/s, world frame).
	std::vector<float> getAngularVelocities()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		m_narrowphase->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_narrowphase->getBodiesCpu();

		std::vector<float> out((size_t)n * 3);
		for (int i = 0; i < n; i++)
		{
			out[i * 3 + 0] = bodies[i].m_angVel.x;
			out[i * 3 + 1] = bodies[i].m_angVel.y;
			out[i * 3 + 2] = bodies[i].m_angVel.z;
		}
		return out;
	}

	///	Every body's state from one device-to-host copy, as a [num_bodies, 13] float32 array: position (3),
	///	quaternion (x, y, z, w), linear velocity (3) and angular velocity (3), all in the world frame.
	py::array_t<float> getBodyStates()
	{
		const int n = m_narrowphase->getNumRigidBodies();
		m_narrowphase->readbackAllBodiesToCpu();
		const b4_RigidBodyData* bodies = m_narrowphase->getBodiesCpu();

		py::array_t<float> out({(py::ssize_t)n, (py::ssize_t)13});
		auto o = out.mutable_unchecked<2>();
		for (int i = 0; i < n; i++)
		{
			const b4_RigidBodyData& b = bodies[i];
			const float row[13] = {b.m_pos.x, b.m_pos.y, b.m_pos.z, b.m_quat.x, b.m_quat.y, b.m_quat.z, b.m_quat.w,
								   b.m_linVel.x, b.m_linVel.y, b.m_linVel.z, b.m_angVel.x, b.m_angVel.y, b.m_angVel.z};
			for (int k = 0; k < 13; k++)
				o(i, k) = row[k];
		}
		return out;
	}

	///	Writes `count` bodies' state, from body `first` on, out of a contiguous float32 device array laid out as
	///	getBodyStates() returns it: position (3), quaternion (x, y, z, w), linear velocity (3) and angular velocity
	///	(3), world frame. Device to device on the world's stream, four strided copies, the w lanes of the position
	///	and velocities left as they are; returns once the copies are done. The caller's writes to the array must
	///	be complete (synchronize its stream first).
	void setBodyStatesDevice(std::uintptr_t states, int first, int count)
	{
		requireFinalized();
		if (!states || first < 0 || count < 0 || first + count > getNumBodies())
			throw std::invalid_argument("set_body_states_device needs a device pointer and bodies within the world");
		if (!count)
			return;
		static_assert(sizeof(b4_RigidBodyData) == 80, "position, quaternion and velocities lead the body, 16 bytes each");
		char* dst = reinterpret_cast<char*>(m_narrowphase->getBodiesGpu() + first);
		const char* src = reinterpret_cast<const char*>(states);
		const size_t pitch = sizeof(b4_RigidBodyData), row = 13 * sizeof(float);
		const size_t fields[4][3] = {{0, 0, 12}, {16, 12, 16}, {32, 28, 12}, {48, 40, 12}};  // body, array, bytes
		for (const auto& f : fields)
			B4_CUDA_CHECK(cudaMemcpy2DAsync(dst + f[0], pitch, src + f[1], row, f[2], count, cudaMemcpyDeviceToDevice,
											 m_stream));
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
	}

	///	As setBodyStatesDevice(), from a host array [count, 13].
	void setBodyStates(py::array_t<float, py::array::c_style | py::array::forcecast> states, int first)
	{
		if (states.ndim() != 2 || states.shape(1) != 13)
			throw std::invalid_argument("states must be [count, 13]");
		const int count = static_cast<int>(states.shape(0));
		if (!count)
			return;
		const size_t bytes = static_cast<size_t>(count) * 13 * sizeof(float);
		if (!m_stateUpload || m_stateUploadBytes < bytes)
		{
			m_stateUpload = std::make_unique<DeviceBuffer>(bytes, m_device);
			m_stateUploadBytes = bytes;
		}
		m_stateUpload->upload(states);
		setBodyStatesDevice(reinterpret_cast<std::uintptr_t>(m_stateUpload->ptr()), first, count);
	}

	///	The stream every pipeline stage is issued on, for user stages slotted
	///	between them.
	std::uintptr_t streamPtr() const { return reinterpret_cast<std::uintptr_t>(m_stream); }
	///	The world's b4_GpuRigidBodyPipelineCUDA, for the bindings of other files (warmstart_bindings.cpp).
	std::uintptr_t pipelinePtr() const { return reinterpret_cast<std::uintptr_t>(m_pipeline); }

	// --- robots (articulations), see b4_GpuArticulationsCUDA.h ---------------

	int addArticulationType(const std::vector<int>& parent, const std::vector<int>& factorIndex,
							const std::vector<std::vector<int> >& linkDofs)
	{
		b4_Array<b4_Array<int> > dofs;
		dofs.reserve(static_cast<int>(linkDofs.size()));
		for (const auto& v : linkDofs)
			dofs.push_back(b4Array(v));
		b4_ClearLastError();
		int idx = m_pipeline->getArticulations()->addType(b4Span(parent), b4Span(factorIndex), dofs);
		b4CheckLastError();
		return idx;
	}

	void setArticulationPositions(int index, std::uintptr_t q)
	{
		m_pipeline->getArticulations()->setInstancePositions(index, reinterpret_cast<const float*>(q));
	}
	void setArticulationTypeLimits(int type, const std::vector<int>& dofs, const std::vector<int>& positions,
								   const std::vector<float>& lower, const std::vector<float>& upper)
	{
		b4_ClearLastError();
		m_pipeline->getArticulations()->setTypeLimits(type, b4Span(dofs), b4Span(positions), b4Span(lower),
													  b4Span(upper));
		b4CheckLastError();
	}
	void setJointLimitRows(bool enabled, float gap, float erp)
	{
		m_pipeline->getArticulations()->setLimitRows(enabled, gap, erp);
	}

	int addArticulation(int type, std::uintptr_t qd, std::uintptr_t factor, std::uintptr_t axis, std::uintptr_t links,
						int stride, const std::vector<int>& linkBodies, int colour, const std::array<float, 3>& origin)
	{
		const int numBodies = m_narrowphase->getNumRigidBodies();
		for (int body : linkBodies)
		{
			if (body >= numBodies)
				throw std::invalid_argument("link body " + std::to_string(body) + " does not exist");
			if (body >= 0 && m_narrowphase->getBodiesCpu()[body].m_invMass == 0.f)
				throw std::invalid_argument("link body " + std::to_string(body) +
											" is static; give the bodies of robot links a positive mass");
		}
		b4_ClearLastError();
		int idx = m_pipeline->getArticulations()->addInstance(
			type, reinterpret_cast<float*>(qd), reinterpret_cast<const float*>(factor),
			reinterpret_cast<const float*>(axis), reinterpret_cast<const float*>(links), stride, b4Span(linkBodies),
			colour, origin.data());
		b4CheckLastError();
		return idx;
	}

	void setArticulationArrays(int instance, std::uintptr_t qd, std::uintptr_t factor, std::uintptr_t axis,
							   std::uintptr_t links, int stride)
	{
		m_pipeline->getArticulations()->setInstanceArrays(
			instance, reinterpret_cast<float*>(qd), reinterpret_cast<const float*>(factor),
			reinterpret_cast<const float*>(axis), reinterpret_cast<const float*>(links), stride);
	}

	void setArticulationOrigin(int instance, const std::array<float, 3>& origin)
	{
		m_pipeline->getArticulations()->setInstanceOrigin(instance, origin.data());
	}

	void setArticulationColour(int instance, int colour)
	{
		m_pipeline->getArticulations()->setInstanceColour(instance, colour);
	}

	static void articulationPythonTrampoline(void* ctx, int event, int substep)
	{
		World* self = static_cast<World*>(ctx);
		py::gil_scoped_acquire gil;
		self->m_articulationCallback(event, substep);
	}

	///	callback(event, substep) runs the robots' kernels on stream_ptr, see
	///	set_articulation_callback's docstring. None removes it.
	void setArticulationCallback(py::object callback)
	{
		b4_GpuArticulationsCUDA* articulations = m_pipeline->getArticulations();
		if (callback.is_none())
		{
			articulations->setCallback(b4_GpuArticulationsCUDA::Callback());
			m_articulationCallback = py::none();
			return;
		}
		m_articulationCallback = callback;
		articulations->setCallback(b4_GpuArticulationsCUDA::Callback{&World::articulationPythonTrampoline, this});
	}

	///	function(context, event, substep), a C function at an address (0 removes it),
	///	instead of a Python callback: no Python in the step, and its work is recorded
	///	into the step's CUDA graphs.
	void setArticulationNativeCallback(uintptr_t function, uintptr_t context)
	{
		b4_GpuArticulationsCUDA* articulations = m_pipeline->getArticulations();
		m_articulationCallback = py::none();
		if (!function)
		{
			articulations->setCallback(b4_GpuArticulationsCUDA::Callback());
			return;
		}
		using Function = void (*)(void*, int, int);
		articulations->setCallback(
			b4_GpuArticulationsCUDA::Callback{reinterpret_cast<Function>(function), reinterpret_cast<void*>(context)},
			true);
	}

	void setDynamicRobotColours(bool dynamic) { m_pipeline->getArticulations()->setDynamicColours(dynamic); }

	void setRobotCanonicalOrder(bool canonical) { m_pipeline->getArticulations()->setCanonicalOrder(canonical); }
	void clearBodyContacts(std::uintptr_t flagsPtr)
	{
		m_pipeline->getPgsContactSolver()->clearBodyWarm(reinterpret_cast<const int*>(flagsPtr),
														 m_narrowphase->getNumRigidBodies());
	}
	void clearRobotContacts(int group, std::uintptr_t flagsPtr)
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		m_pipeline->getPgsContactSolver()->clearRobotWarm(a->getBodyLinksGpu(), a->getNumBodyLinks(),
														  a->getRobotGroupFirstInstance(group), a->getRobotGroupSize(group),
														  reinterpret_cast<const int*>(flagsPtr));
	}
	bool getRobotCanonicalOrder() { return m_pipeline->getArticulations()->getCanonicalOrder(); }

	void setRobotColouring(const std::string& colouring)
	{
		static const char* names[] = {"fixed", "dynamic", "cells"};
		for (int i = 0; i < 3; ++i)
			if (colouring == names[i])
			{
				m_pipeline->getArticulations()->setColouring(i);
				return;
			}
		throw std::invalid_argument("robot colouring: 'fixed', 'dynamic' or 'cells'");
	}

	std::string getRobotColouring()
	{
		static const char* names[] = {"fixed", "dynamic", "cells"};
		return names[m_pipeline->getArticulations()->getColouring()];
	}

	py::dict robotColourStats()
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		int colours = 0, serial = 0;
		a->getLastColours(&colours, &serial);
		return py::dict("colouring"_a = getRobotColouring(), "dynamic"_a = a->getDynamicColours(),
						"passes"_a = a->getNumColourPasses(),
						"colours"_a = colours, "serial"_a = serial);
	}

	void setBodyWorlds(IntArray worlds)
	{
		if (worlds.ndim() != 1)
			throw std::invalid_argument("worlds must be a 1D array of world indices, one per body");
		m_pipeline->getArticulations()->setBodyWorlds(worlds.data(), (int)worlds.shape(0));
	}

	void setSolverGroups(IntArray groups)
	{
		if (groups.ndim() != 1) throw std::invalid_argument("solver groups must be a 1D array");
		m_pipeline->setSolverGroups(groups.data(), (int)groups.size());
	}
	void setSolverGroupsFromWorlds() { m_pipeline->setSolverGroupsFromWorlds(); }
	int numSolverGroups() const { return m_pipeline->getNumSolverGroups(); }

	void setExternalContacts(std::uintptr_t contactsPtr, int capacity, std::uintptr_t countPtr)
	{
		m_pipeline->setExternalContacts(reinterpret_cast<const b4_Contact4*>(contactsPtr), capacity,
										reinterpret_cast<const int*>(countPtr));
		const bool on = contactsPtr && capacity > 0;
		m_externalContacts[0] = on ? contactsPtr : 0;
		m_externalContacts[1] = on ? (std::uintptr_t)capacity : 0;
		m_externalContacts[2] = on ? countPtr : 0;
	}
	py::object externalContacts() const
	{
		if (!m_externalContacts[0])
			return py::none();
		return py::make_tuple(m_externalContacts[0], (int)m_externalContacts[1], m_externalContacts[2]);
	}

	void setBodyCollisionFilters(IntArray contype, IntArray conaffinity)
	{
		if (contype.ndim() != 1 || conaffinity.ndim() != 1 || contype.shape(0) != conaffinity.shape(0))
			throw std::invalid_argument("contype and conaffinity: 1D int arrays, one per body");
		m_pipeline->getArticulations()->setBodyCollisionFilters(contype.data(), conaffinity.data(),
																 (int)contype.shape(0));
	}

	void setBodyWorld(int body, int world)
	{
		if (body < 0 || body >= m_narrowphase->getNumRigidBodies())
			throw std::invalid_argument("invalid body");
		m_pipeline->getArticulations()->setBodyWorld(body, world);
	}

	void setSelfCollision(bool selfCollision) { m_pipeline->getArticulations()->setSelfCollision(selfCollision); }

	void setSelfCollisionExclusion(const std::string& rule)
	{
		if (rule != "ancestors" && rule != "parent")
			throw std::invalid_argument("set_self_collision_exclusion: 'ancestors' or 'parent'");
		m_pipeline->getArticulations()->setSelfCollisionParentOnly(rule == "parent");
	}
	std::string getSelfCollisionExclusion()
	{
		return m_pipeline->getArticulations()->getSelfCollisionParentOnly() ? "parent" : "ancestors";
	}
	void setSelfCollisionFriction(float factor)
	{
		if (!std::isfinite(factor) || factor < 0.f)
			throw std::invalid_argument("set_self_collision_friction: a factor >= 0");
		m_pipeline->getArticulations()->setSelfCollisionFriction(factor);
	}
	float getSelfCollisionFriction() { return m_pipeline->getArticulations()->getSelfCollisionFriction(); }

	void syncArticulations()
	{
		requireFinalized();
		m_pipeline->syncArticulations();
	}

	void reserveCounts(int pairs, int concavePairs, int contacts, int robotSides)
	{
		if (pairs < 0 || concavePairs < 0 || contacts < 0 || robotSides < 0)
			throw std::invalid_argument("pairs, concave_pairs, contacts and robot_sides must not be negative");
		m_broadphase->reservePairs(pairs);
		m_narrowphase->reserveCounts(concavePairs, contacts);
		if (robotSides)
			m_pipeline->getArticulations()->reserveSides(robotSides);
	}

	py::dict droppedCounts()
	{
		long long pairs = 0, compoundPairs = 0, concavePairs = 0, contacts = 0;
		m_pipeline->getDroppedCounts(&pairs, &compoundPairs, &concavePairs, &contacts);
		py::dict out;
		out["pairs"] = pairs;
		out["compound_pairs"] = compoundPairs;
		out["concave_pairs"] = concavePairs;
		out["contacts"] = contacts;
		return out;
	}

	py::dict peakCounts()
	{
		int compoundPairs = 0, concavePairs = 0, contacts = 0;
		m_narrowphase->getPeaks(&compoundPairs, &concavePairs, &contacts);
		py::dict out;
		out["compound_pairs"] = compoundPairs;
		out["compound_pair_capacity"] = m_config.m_compoundPairCapacity;
		out["concave_pairs"] = concavePairs;
		out["concave_pair_capacity"] = m_config.m_maxTriConvexPairCapacity;
		out["contacts"] = contacts;
		out["contact_capacity"] = m_config.m_maxContactCapacity;
		return out;
	}

	py::dict articulationStats()
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		py::dict out;
		out["types"] = a->getNumTypes();
		out["robots"] = a->getNumInstances();
		out["links"] = a->getNumProxies();
		out["colours"] = a->getNumColours();
		int manifolds = 0, sides = 0, overflows = 0;
		a->readTotals(&manifolds, &sides, &overflows);
		out["manifolds"] = manifolds;
		out["robot_links_in_contact"] = sides;
		out["manifolds_without_room"] = overflows;
		return out;
	}

	// --- robots with built-in dynamics (b4_RobotDynamicsCUDA.h), see robots.py -------

	int addRobotModel(bool floating, IntArray parent, IntArray joint, FloatArray rotation, FloatArray translation,
					  FloatArray axis, FloatArray armature, FloatArray effortLimit, FloatArray mass, FloatArray com,
					  FloatArray inertia, IntArray linkBody, FloatArray linkRotation, FloatArray linkTranslation,
					  const std::array<float, 3>& basePosition, const std::array<float, 4>& baseRotation,
					  std::optional<FloatArray> lowerLimit, std::optional<FloatArray> upperLimit,
					  std::optional<FloatArray> topSpeed, float gravityScale, std::optional<FloatArray> damping,
					  std::optional<IntArray> coupled, std::optional<FloatArray> couplingStiffness,
					  std::optional<FloatArray> couplingDamping, float stopErp, float stopCfm, float stopTolerance,
					  bool stopSplit, bool speedStop, std::optional<FloatArray> couplingMultiplier,
					  std::optional<FloatArray> couplingOffset, std::optional<IntArray> couplingConstraint,
					  std::optional<IntArray> loopLinks, std::optional<FloatArray> loopFrames,
					  std::optional<IntArray> loopRows, std::optional<IntArray> excludedLinkPairs, bool pdClampImplicit)
	{
		const auto ints = [](const IntArray& a) { return b4Array(a.data(), static_cast<size_t>(a.size())); };
		const auto floats = [](const FloatArray& a) { return b4Array(a.data(), static_cast<size_t>(a.size())); };
		b4_GpuArticulationsCUDA::RobotModel d;
		d.floating = floating;
		d.parent = ints(parent);
		d.joint = ints(joint);
		d.rotation = floats(rotation);
		d.translation = floats(translation);
		d.axis = floats(axis);
		d.armature = floats(armature);
		d.effortLimit = floats(effortLimit);
		if (lowerLimit)
			d.lowerLimit = floats(*lowerLimit);
		if (upperLimit)
			d.upperLimit = floats(*upperLimit);
		if (topSpeed)
			d.topSpeed = floats(*topSpeed);
		if (damping)
			d.damping = floats(*damping);
		if (coupled)
		{
			if (!couplingStiffness || !couplingDamping)
				throw std::invalid_argument("coupled needs coupling_stiffness and coupling_damping");
			d.coupled = ints(*coupled);
			d.couplingStiffness = floats(*couplingStiffness);
			d.couplingDamping = floats(*couplingDamping);
		}
		if (couplingMultiplier)
			d.couplingMultiplier = floats(*couplingMultiplier);
		if (couplingOffset)
			d.couplingOffset = floats(*couplingOffset);
		if (couplingConstraint)
			d.couplingConstraint = ints(*couplingConstraint);
		if (loopLinks || loopFrames || loopRows)
		{
			if (!loopLinks || !loopFrames || !loopRows)
				throw std::invalid_argument("loop_links, loop_frames and loop_rows go together");
			d.loopLinks = ints(*loopLinks);
			d.loopFrames = floats(*loopFrames);
			d.loopRows = ints(*loopRows);
		}
		if (excludedLinkPairs)
			d.excludedLinkPairs = ints(*excludedLinkPairs);
		d.mass = floats(mass);
		d.com = floats(com);
		d.inertia = floats(inertia);
		d.linkBody = ints(linkBody);
		d.linkRotation = floats(linkRotation);
		d.linkTranslation = floats(linkTranslation);
		std::copy(basePosition.begin(), basePosition.end(), d.basePosition);
		std::copy(baseRotation.begin(), baseRotation.end(), d.baseRotation);
		d.gravityScale = gravityScale;
		d.stopErp = stopErp;
		d.stopCfm = stopCfm;
		d.stopTolerance = stopTolerance;
		d.stopSplit = stopSplit;
		d.speedStop = speedStop;
		d.pdClampImplicit = pdClampImplicit;
		b4_ClearLastError();
		int idx = m_pipeline->getArticulations()->addRobotModel(d);
		b4CheckLastError();
		return idx;
	}

	int addRobotGroup(int model, IntArray linkBodies, IntArray colours, FloatArray origins)
	{
		if (origins.ndim() != 2 || origins.shape(1) != 3)
			throw std::invalid_argument("origins must be (count, 3)");
		const int count = (int)origins.shape(0);
		const int numBodies = m_narrowphase->getNumRigidBodies();
		std::vector<int> bodies(linkBodies.data(), linkBodies.data() + linkBodies.size());
		for (int body : bodies)
		{
			if (body >= numBodies)
				throw std::invalid_argument("link body " + std::to_string(body) + " does not exist");
			if (body >= 0 && m_narrowphase->getBodiesCpu()[body].m_invMass == 0.f)
				throw std::invalid_argument("link body " + std::to_string(body) +
											" is static; give the bodies of robot links a positive mass");
		}
		b4_ClearLastError();
		int idx = m_pipeline->getArticulations()->addRobotGroup(
			model, count, b4Span(bodies), b4Span(colours.data(), static_cast<size_t>(colours.size())),
			b4Span(origins.data(), static_cast<size_t>(origins.size())));
		b4CheckLastError();
		return idx;
	}

	static int robotArrayIndex(const std::string& name)
	{
		static const char* names[] = {"q",		"qd",		"qdd",	 "control", "axis",	  "links",
									  "bodies", "response", "stops", "push",	"mass_scale", "max_speed",
									  "target_velocity", "coupling", "loop"};
		static_assert(sizeof(names) / sizeof(names[0]) == b4_GpuArticulationsCUDA::kNumRobotArrays,
					  "a name per robot array");
		for (int i = 0; i < b4_GpuArticulationsCUDA::kNumRobotArrays; ++i)
			if (name == names[i])
				return i;
		throw std::invalid_argument(
			"robot arrays are q, qd, qdd, control, axis, links, bodies, response, stops, push, mass_scale, "
			"max_speed, target_velocity and coupling, not " + name);
	}

	py::dict robotGroupInfo(int group)
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		const int model = a->getRobotGroupModel(group);
		int numBodies, numLinks, numDofs;
		bool floating;
		a->getRobotModelInfo(model, &numBodies, &numLinks, &numDofs, &floating);
		py::dict out;
		out["count"] = a->getRobotGroupSize(group);
		out["model"] = model;
		out["first_instance"] = a->getRobotGroupFirstInstance(group);
		out["num_bodies"] = numBodies;
		out["num_links"] = numLinks;
		out["num_dofs"] = numDofs;
		out["floating"] = floating;
		out["num_positions"] = a->getRobotModelPositions(model);
		return out;
	}

	///	A group's array on the device and its floats per robot (SplitStep's robot exchange).
	float* robotArrayDevice(int group, const std::string& name, int* per)
	{
		return const_cast<float*>(m_pipeline->getArticulations()->getRobotArray(group, robotArrayIndex(name), per));
	}

	std::uintptr_t robotArrayPtr(int group, const std::string& name)
	{
		return reinterpret_cast<std::uintptr_t>(
			m_pipeline->getArticulations()->getRobotArray(group, robotArrayIndex(name)));
	}

	py::array_t<float> getRobotArray(int group, const std::string& name)
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		int per = 0;
		const float* device = a->getRobotArray(group, robotArrayIndex(name), &per);
		const int count = a->getRobotGroupSize(group);
		py::array_t<float> out({count, per});
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		if (count * per > 0)
			B4_CUDA_CHECK(cudaMemcpy(out.mutable_data(), device, sizeof(float) * count * per, cudaMemcpyDeviceToHost));
		return out;
	}

	void setRobotArray(int group, const std::string& name, FloatArray values)
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		int per = 0;
		float* device = a->getRobotArray(group, robotArrayIndex(name), &per);
		const int count = a->getRobotGroupSize(group);
		if (values.size() != (ssize_t)count * per)
			throw std::invalid_argument(name + " needs " + std::to_string(count) + " x " + std::to_string(per) +
										" values");
		B4_CUDA_CHECK(cudaStreamSynchronize(m_stream));
		if (count * per > 0)
			B4_CUDA_CHECK(cudaMemcpy(device, values.data(), sizeof(float) * count * per, cudaMemcpyHostToDevice));
	}

	void setRobotResponseEverySubstep(bool every) { m_pipeline->getArticulations()->setResponseEverySubstep(every); }

	void setRobotTrajectory(int group, FloatArray table, IntArray joints, IntArray channels, float rowDt,
							py::object startTime, float loopStart)
	{
		if (table.ndim() != 2 && table.ndim() != 3)
			throw std::invalid_argument("table must be (rows, columns), or (robots, rows, columns): one per robot");
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		if (table.ndim() == 3 && table.shape(0) != a->getRobotGroupSize(group))
			throw std::invalid_argument("a table per robot: (robots of the group, rows, columns)");
		const std::vector<float> times = startTimes(startTime, a->getRobotTime());
		b4_ClearLastError();
		a->setRobotTrajectory(group, b4Span(table.data(), static_cast<size_t>(table.size())),
							  (int)table.shape(table.ndim() - 2),
							  b4Span(joints.data(), static_cast<size_t>(joints.size())),
							  b4Span(channels.data(), static_cast<size_t>(channels.size())), rowDt, b4Span(times),
							  loopStart);
		b4CheckLastError();
	}

	void updateRobotTrajectory(int group, IntArray copies, FloatArray tables, py::object startTime)
	{
		if (tables.ndim() != 3 || tables.shape(0) != copies.size())
			throw std::invalid_argument("tables must be (copies, rows, columns)");
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		const std::vector<float> times = startTimes(startTime, a->getRobotTime());
		b4_ClearLastError();
		a->updateRobotTrajectory(group, b4Span(copies.data(), static_cast<size_t>(copies.size())),
								 b4Span(tables.data(), static_cast<size_t>(tables.size())), b4Span(times));
		b4CheckLastError();
	}

	//	start_time: None (now), a number, or one per robot
	static std::vector<float> startTimes(const py::object& startTime, double now)
	{
		if (startTime.is_none())
			return {(float)now};
		if (py::isinstance<py::float_>(startTime) || py::isinstance<py::int_>(startTime))
			return {startTime.cast<float>()};
		FloatArray times = py::cast<FloatArray>(startTime);
		if (times.size() < 1)
			throw std::invalid_argument("start_time: None, a number or one per robot");
		return std::vector<float>(times.data(), times.data() + times.size());
	}

	void clearRobotTrajectory(int group) { m_pipeline->getArticulations()->clearRobotTrajectory(group); }
	double robotTime() { return m_pipeline->getArticulations()->getRobotTime(); }
	void setRobotTime(double time) { m_pipeline->getArticulations()->setRobotTime(time); }

	void setRobotPick(int group, int copy, int link, const std::array<float, 3>& local,
					  const std::array<float, 3>& target, float maxForce, float hertz, float dampingRatio)
	{
		m_pipeline->getArticulations()->setRobotPick(group, copy, link, local.data(), target.data(), maxForce, hertz,
													 dampingRatio);
	}
	void clearRobotPick() { m_pipeline->getArticulations()->clearRobotPick(); }

	///	solve_robot_ik: see its binding. Arrays of one copy broadcast to all.
	py::object solveRobotIk(int group, IntArray links, FloatArray positions, std::optional<FloatArray> bodyPoints,
							std::optional<FloatArray> orientations, std::optional<IntArray> copies,
							std::optional<FloatArray> seeds, std::optional<FloatArray> reference,
							std::optional<FloatArray> lower, std::optional<FloatArray> upper, const std::string& method,
							int maxIterations, float damping, std::optional<float> alpha, float targetTolerance,
							float stepTolerance, float referenceWeight, bool nullspace, bool clamp, bool writeTargets,
							bool wait)
	{
		requireFinalized();
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		if (!a->uploaded())
			m_pipeline->syncArticulations();
		const int count = a->getRobotGroupSize(group);
		int numBodies, numLinks, numDofs;
		bool floating;
		a->getRobotModelInfo(a->getRobotGroupModel(group), &numBodies, &numLinks, &numDofs, &floating);
		const int numJoints = numBodies - 1;
		std::vector<int> problems;
		if (copies)
			problems.assign(copies->data(), copies->data() + copies->size());
		else
			for (int i = 0; i < count; ++i)
				problems.push_back(i);
		const int P = (int)problems.size();
		const int T = (int)links.size();
		if (T < 1)
			throw std::invalid_argument("solve_robot_ik needs at least one target link");
		//	(the values of copy p: all copies' or one copy's for all)
		auto perCopy = [P](const float* data, ssize_t size, ssize_t per, const char* what) -> std::vector<float>
		{
			if (size != per && size != (ssize_t)P * per)
				throw std::invalid_argument(std::string(what) + " needs " + std::to_string(per) + " values per copy");
			std::vector<float> out((size_t)P * per);
			for (int p = 0; p < P; ++p)
				std::copy(data + (size == per ? 0 : (ssize_t)p * per), data + (size == per ? 0 : (ssize_t)p * per) + per,
						  out.begin() + (ssize_t)p * per);
			return out;
		};
		const std::vector<float> position = perCopy(positions.data(), positions.size(), 3 * T, "positions");
		std::vector<float> point((size_t)P * 3 * T, 0.f), rotation;
		if (bodyPoints)
			point = perCopy(bodyPoints->data(), bodyPoints->size(), 3 * T, "body_points");
		if (orientations)
			rotation = perCopy(orientations->data(), orientations->size(), 4 * T, "orientations");
		std::vector<b4_cuda::robot::IkTarget> targets((size_t)P * T);
		for (int p = 0; p < P; ++p)
			for (int k = 0; k < T; ++k)
			{
				const size_t i = (size_t)p * T + k;
				b4_cuda::robot::IkTarget& t = targets[i];
				t = b4_cuda::robot::IkTarget{};
				t.link = links.data()[k];
				t.bodyPoint = b4_cuMakeFloat4(point[3 * i], point[3 * i + 1], point[3 * i + 2], 0.f);
				t.position = b4_cuMakeFloat4(position[3 * i], position[3 * i + 1], position[3 * i + 2], 0.f);
				t.rotation = b4_cuMakeFloat4(0.f, 0.f, 0.f, 1.f);
				//	(a row of NaN: no orientation for that target)
				if (!rotation.empty() && rotation[4 * i] == rotation[4 * i])
				{
					t.orientation = 1;
					t.rotation =
						b4_cuMakeFloat4(rotation[4 * i], rotation[4 * i + 1], rotation[4 * i + 2], rotation[4 * i + 3]);
				}
			}
		std::vector<float> in[4];
		const std::optional<FloatArray>* arrays[4] = {&seeds, &reference, &lower, &upper};
		const char* names[4] = {"seeds", "reference", "lower", "upper"};
		for (int k = 0; k < 4; ++k)
			if (*arrays[k])
				in[k] = perCopy((*arrays[k])->data(), (*arrays[k])->size(), numJoints, names[k]);
		b4_cuda::robot::IkSettings settings;
		if (method == "dls" || method == "damped_least_squares")
			settings.method = b4_cuda::robot::IK_DAMPED_LEAST_SQUARES;
		else if (method == "pinv" || method == "pseudo_inverse")
			settings.method = b4_cuda::robot::IK_PSEUDO_INVERSE;
		else if (method == "transpose" || method == "jacobian_transpose")
			settings.method = b4_cuda::robot::IK_JACOBIAN_TRANSPOSE;
		else
			throw std::invalid_argument("method: 'dls', 'pinv' or 'transpose'");
		settings.maxIterations = maxIterations;
		settings.lambda = damping;
		//	(TDS's step size, 5, is the Jacobian transpose's: the others take whole steps)
		settings.alpha = alpha ? *alpha : (settings.method == b4_cuda::robot::IK_JACOBIAN_TRANSPOSE ? 5.f : 1.f);
		settings.targetTolerance = targetTolerance;
		settings.stepTolerance = stepTolerance;
		settings.referenceWeight = referenceWeight;
		settings.nullspace = nullspace ? 1 : 0;
		settings.clamp = clamp ? 1 : 0;
		auto ptr = [](const std::vector<float>& v) { return v.empty() ? nullptr : v.data(); };
		if (!wait)
		{
			b4_ClearLastError();
			a->solveRobotIk(group, b4Span(problems), T, b4Span(targets), ptr(in[0]), ptr(in[1]), ptr(in[2]), ptr(in[3]),
							settings, writeTargets, nullptr, nullptr);
			b4CheckLastError();
			return py::none();
		}
		py::array_t<float> q({P, numJoints});
		py::array_t<float> results({P, 4});
		b4_ClearLastError();
		a->solveRobotIk(group, b4Span(problems), T, b4Span(targets), ptr(in[0]), ptr(in[1]), ptr(in[2]), ptr(in[3]),
						settings, writeTargets, q.mutable_data(), results.mutable_data());
		b4CheckLastError();
		return py::make_tuple(q, results);
	}

	void computeRobotDynamics(float h, const std::array<float, 3>& gravity)
	{
		requireFinalized();
		m_pipeline->syncArticulations();
		m_pipeline->getArticulations()->computeRobotDynamics(h, gravity.data());
	}

	py::array_t<float> robotResponse(int group, int copy, int link, const std::array<float, 3>& direction,
									 const std::array<float, 3>& point, bool twist)
	{
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		if (copy < 0 || copy >= a->getRobotGroupSize(group))
			throw std::invalid_argument("invalid copy");
		int numBodies, numLinks, numDofs;
		bool floating;
		a->getRobotModelInfo(a->getRobotGroupModel(group), &numBodies, &numLinks, &numDofs, &floating);
		py::array_t<float> out(numDofs);
		a->robotResponse(a->getRobotGroupFirstInstance(group) + copy, link, direction.data(), point.data(), twist,
						 out.mutable_data());
		return out;
	}

	void setRobotVisuals(IntArray groups, IntArray copies, IntArray links, FloatArray localPositions,
						 FloatArray localOrientations, IntArray slots)
	{
		const ssize_t n = groups.size();
		if (copies.size() != n || links.size() != n || slots.size() != n || localPositions.size() != 3 * n ||
			localOrientations.size() != 4 * n)
			throw std::invalid_argument("one group, copy, link, slot, local position (3) and orientation (4) per visual");
		b4_GpuArticulationsCUDA* a = m_pipeline->getArticulations();
		std::vector<b4_cuda::RobotVisual> visuals(n);
		for (ssize_t i = 0; i < n; ++i)
		{
			const int g = groups.data()[i], c = copies.data()[i], l = links.data()[i];
			int per = 0;
			const float* base = a->getRobotArray(g, b4_GpuArticulationsCUDA::ROBOT_LINKS, &per);
			if (c < 0 || c >= a->getRobotGroupSize(g) || l < 0 || 7 * l >= per)
				throw std::invalid_argument("invalid copy or link of a robot visual");
			b4_cuda::RobotVisual& v = visuals[i];
			v.m_link = base + (size_t)c * per + 7 * l;
			v.m_slot = slots.data()[i];
			v.m_unused = 0;
			float origin[3];
			a->getInstanceOrigin(a->getRobotGroupFirstInstance(g) + c, origin);
			v.m_origin = make_float4(origin[0], origin[1], origin[2], 0.f);
			const float* p = localPositions.data() + 3 * i;
			const float* q = localOrientations.data() + 4 * i;
			v.m_localPosition = make_float4(p[0], p[1], p[2], 0.f);
			v.m_localOrientation = make_float4(q[0], q[1], q[2], q[3]);
		}
		m_numRobotVisuals = (int)n;
		m_robotVisuals.reset();
		if (n > 0)
		{
			m_robotVisuals = std::make_unique<DeviceBuffer>(visuals.size() * sizeof(b4_cuda::RobotVisual), m_device);
			B4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(m_robotVisuals->ptr()), visuals.data(),
									  visuals.size() * sizeof(b4_cuda::RobotVisual), cudaMemcpyHostToDevice));
		}
	}

	void syncRobotVisualsToVbo(std::uintptr_t positionsPtr, std::uintptr_t orientationsPtr, int base)
	{
		checkRenderPointer(positionsPtr, "positions_ptr");
		checkRenderPointer(orientationsPtr, "orientations_ptr");
		if (!m_robotVisuals)
			return;
		b4_cuda::SyncRobotVisualsToVbo(reinterpret_cast<const b4_cuda::RobotVisual*>(m_robotVisuals->ptr()),
										reinterpret_cast<void*>(positionsPtr), reinterpret_cast<void*>(orientationsPtr),
										m_numRobotVisuals, base);
	}

private:
	std::unique_ptr<DeviceBuffer> m_robotVisuals;
	int m_numRobotVisuals = 0;
	py::object m_articulationCallback;
	std::uintptr_t m_externalContacts[3] = {0, 0, 0};  // set_external_contacts: pointer, capacity, count pointer
	b4_Config m_config;
	int m_maxMeshVertices = 0;
	int m_maxMeshTriangles = 0;
	cudaStream_t m_stream = 0;
	int m_device = 0;  // the CUDA device everything of this world lives on
	GrowingBuffer m_distancePairs, m_distanceOut;  // convex_distances()
	GjkStageBuffers m_distanceStage;			   // convex_distances(epa=True)
	long long m_profiledSteps = 0;  // (--profile-gpu counts the contacts of some)
	std::unique_ptr<DeviceBuffer> m_renderLinks;  // set_render_links(): compound children that follow a body
	std::unique_ptr<DeviceBuffer> m_bodyQuery;
	std::unique_ptr<DeviceBuffer> m_stateUpload;  // set_body_states(): the host rows on their way to the bodies
	size_t m_stateUploadBytes = 0;
	int m_numRenderLinks = 0;
	b4_GpuNarrowPhaseCUDA* m_narrowphase = nullptr;
	b4_GpuBroadphaseInterfaceCUDA* m_broadphase = nullptr;
	std::string m_broadphaseName;
	b4_GpuRigidBodyPipelineCUDA* m_pipeline = nullptr;
	bool m_finalized = false;
	DatOptions m_datOptions;            // set_dat
	bool m_datOn = false;               // a shape has DAT on (set_shape_dat): step() runs it
	std::unique_ptr<b4_DatCUDA> m_dat;  // DAT's buffers (made on first use)
	//	set_body_speculative: each body's own convex reach (NaN: the world's; negative: none), for every body the world
	//	can hold, on the host and the device; how many are not NaN
	std::vector<float> m_bodyReach;
	float* m_bodyReachGpu = nullptr;
	int m_bodyReachSet = 0;
};

#include "split_step.inc"  //	SplitStep: the step of a scene split across GPUs, robots too (world_split.py)

///	GJK distances between convex point clouds on the GPU, apart from any World: each hull's points given once, then
///	pairs of them queried at any poses (NarrowphaseCollision/gjk, kernels/b4_ConvexDistanceCUDA). The points need not
///	be a hull's vertices (inner ones are never support points), and faces play no part: no limit on their size.
class ConvexDistance
{
public:
	explicit ConvexDistance(int device) : m_device(checkedDevice(device)) {}
	~ConvexDistance()
	{
		DeviceScope scope(m_device);
		for (GrowingBuffer* b : {&m_pointsGpu, &m_offsetsGpu, &m_countsGpu, &m_pairsGpu, &m_posesGpu, &m_outGpu}) b->release();
		m_stage.release();
	}
	ConvexDistance(const ConvexDistance&) = delete;
	ConvexDistance& operator=(const ConvexDistance&) = delete;

	int device() const { return m_device; }
	int numHulls() const { return (int)m_counts.size(); }

	///	A hull's points, (n, 3) in its own frame; returns its index.
	int addHull(py::array_t<float, py::array::c_style | py::array::forcecast> points)
	{
		if (points.ndim() != 2 || points.shape(1) != 3 || points.shape(0) < 1)
			throw std::invalid_argument("points must be (n, 3), n >= 1");
		const float* p = points.data();
		m_offsets.push_back((int)m_points.size());
		m_counts.push_back((int)points.shape(0));
		for (ssize_t i = 0; i < points.shape(0); i++)
		{
			if (!std::isfinite(p[3 * i]) || !std::isfinite(p[3 * i + 1]) || !std::isfinite(p[3 * i + 2]))
				throw std::invalid_argument("points must be finite");
			m_points.push_back(make_float4(p[3 * i], p[3 * i + 1], p[3 * i + 2], 0.f));
		}
		m_uploaded = false;
		return numHulls() - 1;
	}

	///	Distances between pairs of hulls ((n, 2) hull indices) placed by poses: (num_hulls, 7) position and
	///	orientation (x, y, z, w) per hull, or (k, num_hulls, 7) for k configurations at once. Returns a dict of arrays
	///	shaped (n,) (or (k, n)), with (.., 3) points and normals: distance, separation (a certified lower bound on the
	///	distance), point_a, point_b, normal (from a towards b), iterations, status (0 separated, 1 overlap, 2 the
	///	iteration limit).
	py::dict compute(py::array_t<int, py::array::c_style | py::array::forcecast> pairs,
					 py::array_t<float, py::array::c_style | py::array::forcecast> poses, const std::string& method,
					 bool epa)
	{
		const int m = gjkMethod(method), hulls = numHulls();
		checkEpaMethod(m, epa);
		if (pairs.ndim() != 2 || pairs.shape(1) != 2)
			throw std::invalid_argument("pairs must be (n, 2) hull indices");
		const bool batched = poses.ndim() == 3;
		if (!(poses.ndim() == 2 || batched) || poses.shape(poses.ndim() - 2) != hulls || poses.shape(poses.ndim() - 1) != 7)
			throw std::invalid_argument("poses must be (num_hulls, 7) or (k, num_hulls, 7)");
		const int n = (int)pairs.shape(0), k = batched ? (int)poses.shape(0) : 1;
		const int* pr = pairs.data();
		for (int i = 0; i < 2 * n; i++)
			if (pr[i] < 0 || pr[i] >= hulls)
				throw std::out_of_range("pair hull index out of range");
		std::vector<float4> packed((size_t)2 * k * hulls);
		const float* q = poses.data();
		for (size_t i = 0; i < (size_t)k * hulls; i++)
		{
			packed[2 * i] = make_float4(q[7 * i], q[7 * i + 1], q[7 * i + 2], 0.f);
			packed[2 * i + 1] = make_float4(q[7 * i + 3], q[7 * i + 4], q[7 * i + 5], q[7 * i + 6]);
		}
		std::vector<b4_cuConvexDistance> out((size_t)n * k);
		if (n && k)
		{
			DeviceScope scope(m_device);
			if (!m_uploaded)
			{
				m_pointsGpu.upload(m_points.data(), sizeof(float4) * m_points.size());
				m_offsetsGpu.upload(m_offsets.data(), sizeof(int) * m_offsets.size());
				m_countsGpu.upload(m_counts.data(), sizeof(int) * m_counts.size());
				m_uploaded = true;
			}
			m_pairsGpu.upload(pr, sizeof(int2) * n);
			m_posesGpu.upload(packed.data(), sizeof(float4) * packed.size());
			auto* result = static_cast<b4_cuConvexDistance*>(m_outGpu.reserve(sizeof(b4_cuConvexDistance) * out.size()));
			const auto* pairsGpu = static_cast<const int2*>(m_pairsGpu.ptr);
			const auto* offsets = static_cast<const int*>(m_offsetsGpu.ptr);
			const auto* counts = static_cast<const int*>(m_countsGpu.ptr);
			const auto* pointsGpu = static_cast<const float4*>(m_pointsGpu.ptr);
			const auto* posesGpu = static_cast<const float4*>(m_posesGpu.ptr);
			b4_cuGjkStage stage = {};
			if (epa) stage = m_stage.reserve(out.size());
			b4_cuda::convexDistanceHullsKernel(n, pairsGpu, k, hulls, offsets, counts, pointsGpu, posesGpu, m, result, 0,
												epa ? &stage : nullptr);
			if (epa)
				b4_cuda::convexPenetrationHullsKernel(n, pairsGpu, k, hulls, offsets, counts, pointsGpu, posesGpu, stage,
													   result, 0);
			if (cudaMemcpy(out.data(), result, sizeof(b4_cuConvexDistance) * out.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
				throw std::runtime_error(std::string("convex distances: ") + cudaGetErrorString(cudaGetLastError()));
		}
		return convexDistanceArrays(out, batched ? std::vector<ssize_t>{k, n} : std::vector<ssize_t>{n});
	}

private:
	int m_device;
	std::vector<float4> m_points;
	std::vector<int> m_offsets, m_counts;
	bool m_uploaded = false;
	GrowingBuffer m_pointsGpu, m_offsetsGpu, m_countsGpu, m_pairsGpu, m_posesGpu, m_outGpu;
	GjkStageBuffers m_stage;  // compute(epa=True)
};

}  // namespace

///	Binds a World method so the world's device is current for the call (see
///	DeviceScope): every method, so a World on another GPU just works.
template <class R, class... A>
auto onDevice(R (World::*f)(A...))
{
	return [f](World& w, A... a) -> R {
		DeviceScope scope(w.device());
		b4_ClearLastError();
		if constexpr (std::is_void_v<R>)
		{
			(w.*f)(std::forward<A>(a)...);
			b4CheckLastError();
		}
		else
		{
			R result = (w.*f)(std::forward<A>(a)...);
			b4CheckLastError();
			return result;
		}
	};
}

template <class R, class... A>
auto onDevice(R (World::*f)(A...) const)
{
	return [f](const World& w, A... a) -> R {
		DeviceScope scope(w.device());
		b4_ClearLastError();
		if constexpr (std::is_void_v<R>)
		{
			(w.*f)(std::forward<A>(a)...);
			b4CheckLastError();
		}
		else
		{
			R result = (w.*f)(std::forward<A>(a)...);
			b4CheckLastError();
			return result;
		}
	};
}

//	The module's name: metamorphysics, or for the CPU backend metamorphysics_cpu (CMakeLists.txt), so both can be
//	installed and imported side by side.
#ifndef MMP_PYTHON_MODULE
#define MMP_PYTHON_MODULE metamorphysics
#endif
PYBIND11_MODULE(MMP_PYTHON_MODULE, m)
{
	bindHouseAnts(m);
#ifndef B4_CPU
	bindNeuralClock(m);
#endif
	bindPiper(m);
	bindSdf(m);
	bindDat(m);
	bindCloth(m);
	bindDeformable(m);
	bindRotation(m);
	bindKernelSwitch(m);
	bindMeshQuery(m);
	m.def("convex_hull_mesh", [](const std::vector<float>& vertices, const std::array<float, 3>& scaling) {
		if (vertices.size() % 3)
			throw std::invalid_argument("vertices must be a flat list of xyz triples");
		b4_ConvexUtility hull;
		b4_BuildConvexHullCUDA(hull, vertices.data(), 3 * sizeof(float), int(vertices.size()/3), scaling.data());
		std::vector<float> points;
		std::vector<int> triangles;
		for (int i = 0; i < hull.m_vertices.size(); ++i)
			for (int j = 0; j < 3; ++j) points.push_back(hull.m_vertices[i][j]);
		for (int i = 0; i < hull.m_faces.size(); ++i)
		{
			const auto& face = hull.m_faces[i];
			for (int j = 1; j + 1 < face.m_indices.size(); ++j)
			{
				triangles.push_back(face.m_indices[0]);
				triangles.push_back(face.m_indices[j]);
				triangles.push_back(face.m_indices[j+1]);
			}
		}
		return py::make_tuple(points, triangles);
	}, py::arg("vertices"), py::arg("scaling") = std::array<float, 3>{1.f, 1.f, 1.f},
	   "Build the collision hull's surface as (flat xyz vertices, triangle indices).\n"
	   "Uses Bullet's hull builder on the host; no SciPy dependency or GPU required.");
	m.def("convex_hull_faces", [](const std::vector<float>& vertices, const std::array<float, 3>& scaling) {
		if (vertices.size() % 3)
			throw std::invalid_argument("vertices must be a flat list of xyz triples");
		b4_ConvexUtility hull;
		b4_BuildConvexHullCUDA(hull, vertices.data(), 3 * sizeof(float), int(vertices.size()/3), scaling.data());
		std::vector<float> points;
		for (int i = 0; i < hull.m_vertices.size(); ++i)
			for (int j = 0; j < 3; ++j) points.push_back(hull.m_vertices[i][j]);
		std::vector<std::vector<int>> faces(hull.m_faces.size());
		for (int i = 0; i < hull.m_faces.size(); ++i)
			for (int j = 0; j < hull.m_faces[i].m_indices.size(); ++j)
				faces[i].push_back(hull.m_faces[i].m_indices[j]);
		return py::make_tuple(points, faces);
	}, py::arg("vertices"), py::arg("scaling") = std::array<float, 3>{1.f, 1.f, 1.f},
	   "The collision hull's faces as register_convex_hull_shape builds them: (flat xyz vertices, a list of faces,\n"
	   "each its vertices' indices in order). Coplanar triangles merge into one face, so a cylinder's cap is one\n"
	   "face of all its rim's vertices. Faces may have up to max_hull_face_vertices (1024); every hull pair's clipping\n"
	   "scratch holds twice the largest face's vertices.");
	m.attr("max_hull_face_vertices") = B4_MAX_HULL_FACE_VERTICES;
	m.doc() = "CUDA rigid body pipeline (src/Metamorphysics), with GPU-side transform sync for OpenGL interop";

	//	Layout of the structs the device pointers refer to, so an external
	//	broadphase/narrowphase can read and write them without guessing.
	py::dict layout;
	layout["b4_RigidBodyData"] = py::dict(
		"size"_a = (int)sizeof(b4_RigidBodyData),
		"pos"_a = (int)offsetof(b4_RigidBodyData, m_pos),
		"quat"_a = (int)offsetof(b4_RigidBodyData, m_quat),
		"linVel"_a = (int)offsetof(b4_RigidBodyData, m_linVel),
		"angVel"_a = (int)offsetof(b4_RigidBodyData, m_angVel),
		"collidableIdx"_a = (int)offsetof(b4_RigidBodyData, m_collidableIdx),
		"invMass"_a = (int)offsetof(b4_RigidBodyData, m_invMass));
	layout["b4_Contact4"] = py::dict(
		"size"_a = (int)sizeof(b4_Contact4),
		"worldPosB"_a = (int)offsetof(b4_Contact4, m_worldPosB),
		"worldNormalOnB"_a = (int)offsetof(b4_Contact4, m_worldNormalOnB),
		"batchIdx"_a = (int)offsetof(b4_Contact4, m_batchIdx),
		"bodyAPtrAndSignBit"_a = (int)offsetof(b4_Contact4, m_bodyAPtrAndSignBit),
		"bodyBPtrAndSignBit"_a = (int)offsetof(b4_Contact4, m_bodyBPtrAndSignBit),
		"restituitionCoeffCmp"_a = (int)offsetof(b4_Contact4, m_restituitionCoeffCmp),
		"frictionCoeffCmp"_a = (int)offsetof(b4_Contact4, m_frictionCoeffCmp),
		"childIndexA"_a = (int)offsetof(b4_Contact4, m_childIndexA),
		"childIndexB"_a = (int)offsetof(b4_Contact4, m_childIndexB));

	layout["b4_RayInfo"] = py::dict(
		"size"_a = (int)sizeof(b4_RayInfo),
		"from"_a = (int)offsetof(b4_RayInfo, m_from),
		"to"_a = (int)offsetof(b4_RayInfo, m_to));

	layout["b4_RayHit"] = py::dict(
		"size"_a = (int)sizeof(b4_RayHit),
		"hitFraction"_a = (int)offsetof(b4_RayHit, m_hitFraction),
		"hitBody"_a = (int)offsetof(b4_RayHit, m_hitBody),
		"hitPoint"_a = (int)offsetof(b4_RayHit, m_hitPoint),
		"hitNormal"_a = (int)offsetof(b4_RayHit, m_hitNormal));
	layout["b4_GpuGenericConstraint"] = py::dict(
		"size"_a = (int)sizeof(b4_GpuGenericConstraint),
		"rbA"_a = (int)offsetof(b4_GpuGenericConstraint, m_rbA),
		"rbB"_a = (int)offsetof(b4_GpuGenericConstraint, m_rbB),
		"motor"_a = (int)offsetof(b4_GpuGenericConstraint, m_motor),
		"flags"_a = (int)offsetof(b4_GpuGenericConstraint, m_flags),
		"uid"_a = (int)offsetof(b4_GpuGenericConstraint, m_uid));
	layout["b4_Aabb"] = py::dict("size"_a = (int)sizeof(b4_Aabb));
	layout["b4_Int4"] = py::dict("size"_a = (int)sizeof(b4_Int4));
	layout["b4_InertiaData"] = py::dict("size"_a = (int)sizeof(b4_InertiaData));
	layout["b4_Collidable"] = py::dict("size"_a = (int)sizeof(b4_cuCollidable),
		"shapeType"_a = (int)offsetof(b4_cuCollidable, m_shapeType));
	layout["b4_ConvexDistance"] = py::dict(
		"size"_a = (int)sizeof(b4_cuConvexDistance), "pointA"_a = (int)offsetof(b4_cuConvexDistance, m_pointA),
		"pointB"_a = (int)offsetof(b4_cuConvexDistance, m_pointB), "normal"_a = (int)offsetof(b4_cuConvexDistance, m_normal),
		"distance"_a = (int)offsetof(b4_cuConvexDistance, m_distance),
		"separation"_a = (int)offsetof(b4_cuConvexDistance, m_separation),
		"iterations"_a = (int)offsetof(b4_cuConvexDistance, m_iterations),
		"status"_a = (int)offsetof(b4_cuConvexDistance, m_status));
	// Backward-compatible MMP_* aliases alongside canonical b4_* struct layout keys.
	layout["MMP_RigidBodyData"] = layout["b4_RigidBodyData"];
	layout["MMP_Contact4"] = layout["b4_Contact4"];
	layout["MMP_RayInfo"] = layout["b4_RayInfo"];
	layout["MMP_RayHit"] = layout["b4_RayHit"];
	layout["MMP_GpuGenericConstraint"] = layout["b4_GpuGenericConstraint"];
	layout["MMP_Aabb"] = layout["b4_Aabb"];
	layout["MMP_Int4"] = layout["b4_Int4"];
	layout["MMP_InertiaData"] = layout["b4_InertiaData"];
	layout["MMP_Collidable"] = layout["b4_Collidable"];
	layout["MMP_ConvexDistance"] = layout["b4_ConvexDistance"];
	m.attr("struct_layout") = layout;
	m.attr("shape_sphere") = (int)B4_CU_SHAPE_SPHERE;
	m.attr("shape_capsule") = (int)B4_CU_SHAPE_CAPSULE;
	m.attr("shape_plane") = (int)B4_CU_SHAPE_PLANE;
	//	(the usual speculative contact distances, World.set_speculative_contacts: b4_Collidable.h)
	m.attr("sphere_speculative_distance") = B4_CU_SPHERE_SPECULATIVE_DISTANCE;
	m.attr("convex_speculative_distance") = B4_CU_CONVEX_SPECULATIVE_DISTANCE;

	//	Raw device memcpy helpers, so a Python-side stage can look at buffers the
	//	pipeline owns. Both cross the bus - a GPU-resident replacement stage
	//	should read the device pointers directly instead.
	m.def("download_device",
		  [](std::uintptr_t ptr, size_t numBytes) {
			  if (!ptr || numBytes == 0)
				  throw std::invalid_argument("null pointer or zero size");
			  std::string out(numBytes, '\0');
			  DeviceScope scope(pointerDevice(reinterpret_cast<void*>(ptr)));
			  if (cudaMemcpy(&out[0], reinterpret_cast<void*>(ptr), numBytes, cudaMemcpyDeviceToHost) != cudaSuccess)
				  throw std::runtime_error("cudaMemcpy device->host failed");
			  return py::bytes(out);
		  },
		  py::arg("ptr"), py::arg("num_bytes"), "Copy device memory to host bytes. Debugging / host-side stages.");

	m.def("upload_device",
		  [](std::uintptr_t ptr, py::buffer data) {
			  py::buffer_info info = data.request();
			  const size_t bytes = (size_t)info.size * (size_t)info.itemsize;
			  if (!ptr || bytes == 0)
				  throw std::invalid_argument("null pointer or empty data");
			  DeviceScope scope(pointerDevice(reinterpret_cast<void*>(ptr)));
			  if (cudaMemcpy(reinterpret_cast<void*>(ptr), info.ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
				  throw std::runtime_error("cudaMemcpy host->device failed");
		  },
		  py::arg("ptr"), py::arg("data"), "Copy a host buffer into device memory.");


	static const char* const compoundMidphases[] = {"legacy", "flat", "bvh"};  //	B4_COMPOUND_MIDPHASE_*
	m.def("set_compound_midphase",
		  [](const std::string& name) {
			  for (int i = 0; i < 3; i++)
				  if (name == compoundMidphases[i])
				  {
					  b4_CompoundMidphaseCUDA = i;
					  return;
				  }
			  throw std::invalid_argument("compound midphase must be 'legacy', 'flat' or 'bvh'");
		  },
		  py::arg("name"),
		  "Which children of a compound reach the narrowphase (global, default 'bvh').\n"
		  "\n"
		  "'legacy' is Bullet3's: against a convex shape or a triangle every child is\n"
		  "paired, and two compounds walk both BVHs in world space. 'flat' tests each\n"
		  "child's box on its own, in the compound's frame. 'bvh' walks the compound's\n"
		  "BVH - against a mesh or another compound, both trees together - in one\n"
		  "shape's frame. 'legacy' also leaves a compound that comes before a mesh in a\n"
		  "pair uncollided with it.");
	m.def("get_compound_midphase", []() { return std::string(compoundMidphases[b4_CompoundMidphaseCUDA]); });

	//	Profiling. This is Bullet's own B4_PROFILE zone mechanism, the same one the
	//	C++ examples use through examples/Metamorphysics/ProfileZones.h, so the zone
	//	names and numbers line up with --profile there.
	m.def("profile_start", [](bool sync, bool gpu) {
			  b4_cuda_example::ProfileCollector::get().install(sync ? &drainCudaForProfile : 0, &currentDeviceForProfile,
																gpu ? &s_gpuMarkersForProfile : 0);
#ifdef B4_CPU
			  mmp_cpu::resetKernelProfile();
			  mmp_cpu::setKernelProfiling(true);
#endif
		  },
		  py::arg("sync") = true, py::arg("gpu") = false,
		  "Start collecting per-zone timings.\n"
		  "\n"
		  "With sync=True (the default) every zone is bracketed by a\n"
		  "cudaStreamSynchronize, so these are synchronized wall times: CPU launch\n"
		  "work plus GPU completion waits, not isolated kernel execution times. This serialises the\n"
		  "pipeline, so the total goes up while profiling is on - read the\n"
		  "breakdown, not the absolute number.\n"
		  "\n"
		  "With sync=False nothing is synchronised and the numbers are host CPU time\n"
		  "per zone - what the CPU spends issuing the work rather than what the GPU\n"
		  "spends doing it. Use this when the step is CPU-bound.\n"
		  "\n"
		  "With gpu=True (sync is then ignored) every zone boundary is a CUDA event on\n"
		  "the stream of the world the thread stepped last - an event node when the\n"
		  "step is captured into a CUDA graph - and a zone's time is the GPU time\n"
		  "between its two events. Nothing waits and the step graph stays on, so\n"
		  "the step runs as fast as unprofiled; zones around host work show the\n"
		  "time the GPU waited for it.");
	m.attr("backend") =
#ifdef B4_CPU
		"cpu";
	m.def("cpu_kernel_profile", []() {
			  std::vector<mmp_cpu::KernelStats> kernels(512);
			  const int n = std::min(mmp_cpu::kernelProfile(kernels.data(), (int)kernels.size()), (int)kernels.size());
			  py::list out;
			  for (int i = 0; i < n; i++)
			  {
				  const mmp_cpu::KernelStats& k = kernels[(size_t)i];
				  py::dict d;
				  d["name"] = k.name;
				  d["file"] = k.file;
				  d["cooperative"] = k.cooperative;
				  d["launches"] = k.launches;
				  d["blocks"] = k.blocks;
				  d["threads"] = k.threads;
				  d["seconds"] = k.seconds;
				  out.append(d);
			  }
			  return out;
		  },
		  "The CPU backend's kernel profile since profile_start (or profile_reset): a dict per kernel, the longest first.");
	{
		static const char* const kPaths[] = {"serial", "kernels"};
		auto pathName = [](int path) -> const char* { return path < 0 ? "auto" : kPaths[path ? 1 : 0]; };
		auto pathOf = [](const py::object& value, const char* stage) -> int {
			const std::string v = py::str(value);
			if (v == "auto")
				return mmp_cpu::kCpuPathAuto;
			if (v == "serial")
				return mmp_cpu::kCpuPathSerial;
			if (v == "kernels")
				return mmp_cpu::kCpuPathKernels;
			throw py::value_error(std::string(stage) + " must be 'auto', 'serial' or 'kernels', not '" + v + "'");
		};
		m.def("set_cpu_options",
			  [pathOf](py::object threads, py::object spin_us, py::object broadphase, py::object midphase,
					   py::object robots) {
				  //	(all checked before any is set)
				  const int n = threads.is_none() ? -1 : threads.cast<int>();
				  const int spin = spin_us.is_none() ? -1 : spin_us.cast<int>();
				  if (!threads.is_none() && n < 0)
					  throw py::value_error("threads must be >= 0 (0: the hardware's)");
				  if (!spin_us.is_none() && spin < 0)
					  throw py::value_error("spin_us must be >= 0");
				  const int bp = broadphase.is_none() ? -2 : pathOf(broadphase, "broadphase");
				  const int mp = midphase.is_none() ? -2 : pathOf(midphase, "midphase");
				  const int rb = robots.is_none() ? -2 : pathOf(robots, "robots");
				  if (n >= 0)
				  {
					  py::gil_scoped_release release;  //	(the workers stop and start)
					  mmp_cpu::setThreads(n);
				  }
				  if (spin >= 0)
					  mmp_cpu::setSpinMicroseconds(spin);
				  if (bp != -2)
					  mmp_cpu::setPath(mmp_cpu::kCpuBroadphase, bp);
				  if (mp != -2)
					  mmp_cpu::setPath(mmp_cpu::kCpuMidphase, mp);
				  if (rb != -2)
					  mmp_cpu::setPath(mmp_cpu::kCpuRobots, rb);
			  },
			  py::arg("threads") = py::none(), py::arg("spin_us") = py::none(), py::arg("broadphase") = py::none(),
			  py::arg("midphase") = py::none(), py::arg("robots") = py::none(),
			  "The CPU engine's options, for every CPU world of the process (they share one pool of threads); set them\n"
			  "between steps. Those not given stay as they are.\n"
			  "  threads: the threads a step runs on, the calling one included (0: the hardware's, the default)\n"
			  "  spin_us: how long an idle thread spins for the next launch before it sleeps (default 200)\n"
			  "  broadphase, midphase, robots: 'serial' (by the calling thread: the fastest for one robot or a small\n"
			  "    scene), 'kernels' (on all the threads: for thousands of bodies), or 'auto' (the default: serial for\n"
			  "    up to 2048 AABBs / 4096 midphase pairs / 3 robots or on one thread, the kernels for more). robots:\n"
			  "    'serial' runs every robot by the calling thread, 'auto' a robot to a thread on all the threads,\n"
			  "    'kernels' the GPU's warp kernels.\n"
			  "Their initial values come from the environment where it sets them (B4_CPU_THREADS, B4_CPU_SPIN_US,\n"
			  "B4_CPU_SAP_KERNELS, B4_CPU_MIDPHASE_KERNELS, B4_CPU_ROBOT_KERNELS).");
		m.def("cpu_options",
			  [pathName]() {
				  py::dict d;
				  d["threads"] = mmp_cpu::hardwareThreads();
				  d["spin_us"] = mmp_cpu::spinMicroseconds();
				  d["broadphase"] = pathName(mmp_cpu::path(mmp_cpu::kCpuBroadphase));
				  d["midphase"] = pathName(mmp_cpu::path(mmp_cpu::kCpuMidphase));
				  d["robots"] = pathName(mmp_cpu::path(mmp_cpu::kCpuRobots));
				  return d;
			  },
			  "The CPU engine's options (set_cpu_options) as a dict.");
	}
#else
		"cuda";
#endif
	m.def("profile_stop", []() {
		b4_cuda_example::ProfileCollector::get().uninstall();
#ifdef B4_CPU
		mmp_cpu::setKernelProfiling(false);
#endif
	});
	m.def("profile_count_step", [](std::uintptr_t world, long long bodies, long long joints, long long manifolds,
								   long long points, long long rows, const std::string& rowRule) {
			  b4_cuda_example::ProfileCollector::get().countStep(reinterpret_cast<const void*>(world), bodies, joints,
																  manifolds, points, rows, rowRule.c_str());
		  },
		  py::arg("world"), py::arg("bodies"), py::arg("joints"), py::arg("manifolds"), py::arg("points") = -1,
		  py::arg("rows") = -1, py::arg("row_rule") = "",
		  "Record one simulation step's scene size for profile_report's scene line. World.step and\n"
		  "solve_and_integrate do this themselves; for a pipeline of your own, `world` is any id.");
	m.def("profile_reset", []() {
		b4_cuda_example::ProfileCollector::get().reset();
#ifdef B4_CPU
		mmp_cpu::resetKernelProfile();
#endif
	});
	m.def("profile_report", [](const std::string& label, int numSteps, double wallSeconds, const std::string& unit,
							   bool hierarchy, bool tables) {
			  //	dump() writes with std::printf, which has its own buffer. Flush
			  //	Python's stream first and the C one after, or the two interleave.
			  py::module_::import("sys").attr("stdout").attr("flush")();
			  b4_cuda_example::ProfileCollector::get().dump(label.c_str(), numSteps, wallSeconds, unit.c_str(), hierarchy,
															  tables);
#ifdef B4_CPU
			  printCpuKernelProfile(numSteps, unit.c_str());
#endif
			  std::fflush(stdout);
		  },
		  py::arg("label") = "Metamorphysics", py::arg("num_steps") = 1, py::arg("wall_seconds") = 0.0, py::arg("unit") = "step",
		  py::arg("hierarchy") = true, py::arg("tables") = false,
		  "Print what the C++ examples print with --profile: the zone hierarchy (hierarchy=True), All with the\n"
		  "main thread and each GPU's worker thread beneath it and the zones each ran nested under it. Zones\n"
		  "may be recorded from several threads, so a scene split across GPUs is profiled too. tables=True\n"
		  "(--profile-tables) first prints the flat end-to-end and per-zone tables, which add up to the total.");
	m.def("profile_zones", []() {
			  py::dict out;
			  b4_cuda_example::ProfileCollector::get().flush();
			  const auto& zones = b4_cuda_example::ProfileCollector::get().zones();
			  for (auto it = zones.begin(); it != zones.end(); ++it)
			  {
				  out[py::str(it->first)] = py::dict(
					  "self_seconds"_a = it->second.selfSeconds,
					  "total_seconds"_a = it->second.inclusiveSeconds,
					  "calls"_a = it->second.calls);
			  }
			  return out;
		  },
		  "The collected zones as {name: {self_seconds, total_seconds, calls}}.");
	//	Zones for the caller's own code, so it shows up by name in the table rather
	//	than as 'missed'. The collector keeps the name pointer, so names are
	//	interned for the life of the module.
	m.def("profile_enter", [](const std::string& name) {
			  auto& collector = b4_cuda_example::ProfileCollector::get();
			  if (!collector.installed())
				  return;
			  static std::set<std::string> names;
			  collector.enterZone(names.insert(name).first->c_str());
		  },
		  py::arg("name"),
		  "Open a profile zone around your own code; nests inside and around Bullet's zones.\n"
		  "Does nothing unless profiling was started. Pair with profile_leave().");
	m.def("profile_leave", []() { b4_cuda_example::ProfileCollector::get().leaveZone(); },
		  "Close the zone opened by the last profile_enter().");

	m.def("set_device_blocking_sync", [](bool blocking, int device) {
		DeviceScope scope(checkedDevice(device));
		unsigned flags = 0;
		B4_CUDA_CHECK(cudaGetDeviceFlags(&flags));
		B4_CUDA_CHECK(cudaSetDeviceFlags((flags & ~cudaDeviceScheduleMask) |
			(blocking ? cudaDeviceScheduleBlockingSync : cudaDeviceScheduleAuto)));
	}, py::arg("blocking") = true, py::arg("device") = -1,
	"Sleep instead of spin while waiting for CUDA work on this device. Set before constructing worlds.");
	m.def("device_count", []() {
			  int count = 0;
			  if (cudaGetDeviceCount(&count) != cudaSuccess)
				  return 0;
			  return count;
		  },
		  "Number of CUDA devices; World(device=i) and DeviceBuffer(n, device=i) pick one.");
	m.def("device_memory", [](int device) {
			  DeviceScope scope(checkedDevice(device));
			  size_t free = 0, total = 0;
			  if (cudaMemGetInfo(&free, &total) != cudaSuccess)
				  throw std::runtime_error("cudaMemGetInfo failed");
			  return py::dict("free"_a = free, "total"_a = total,
							  "growable_mapped"_a = b4_CudaVmmMappedBytesRef().load(),
							  "growable_reserved"_a = b4_CudaVmmReservedBytesRef().load());
		  },
		  py::arg("device") = -1,
		  "The device's free and total memory in bytes (cudaMemGetInfo; the current device by default).\n"
		  "The buffers sized for a world's largest scene (contacts, pairs, clipping scratch, the classic\n"
		  "solver's constraints) take memory only as the scene needs it, where the driver supports virtual\n"
		  "memory management (B4_VMM=0: all of it up front): growable_mapped is the memory they hold and\n"
		  "growable_reserved their address space, in bytes, of all devices.");
	m.def("set_device", [](int device) {
			  if (cudaSetDevice(checkedDevice(device)) != cudaSuccess)
				  throw std::runtime_error("cudaSetDevice failed");
		  },
		  py::arg("device"),
		  "Make `device` the calling thread's current CUDA device: a thread that drives one GPU of a split scene sets it\n"
		  "once, so profiler zones and stray CUDA calls are attributed to that GPU.");
	m.def("device_name", [](int device) {
			  cudaDeviceProp prop;
			  if (cudaGetDeviceProperties(&prop, checkedDevice(device)) != cudaSuccess)
				  throw std::runtime_error("cudaGetDeviceProperties failed");
			  return std::string(prop.name);
		  },
		  py::arg("device"));
	m.def("copy_device",
		  [](std::uintptr_t dst, std::uintptr_t src, size_t numBytes) {
			  if (!dst || !src || numBytes == 0)
				  throw std::invalid_argument("null pointer or zero size");
			  //	cudaMemcpyDefault works out the direction from the pointers; between
			  //	two GPUs without peer access the driver stages it through the host.
			  py::gil_scoped_release release;
			  if (cudaMemcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), numBytes, cudaMemcpyDefault) !=
				  cudaSuccess)
				  throw std::runtime_error("cudaMemcpy device->device failed");
		  },
		  py::arg("dst"), py::arg("src"), py::arg("num_bytes"),
		  "Copy device memory to device memory, on the same GPU or across two.");
	m.def("peer_info", &peerInfo, py::arg("devices"),
		  "For every pair of the given devices: {a, b, can_access, enabled, performance_rank, nvlinks_a, nvlinks_b, kind}\n"
		  "where kind is 'nvlink', 'pcie_p2p' or 'host_staged'. nvlinks_* are the active NVLinks of each device\n"
		  "(-1 when NVML is not available).");
	m.def("enable_peer_access", [](const std::vector<int>& devices) {
			  for (int a : devices)
				  for (int b : devices)
				  {
					  if (a == b || !canAccessPeer(checkedDevice(a), checkedDevice(b)))
						  continue;
					  DeviceScope scope(a);
					  const cudaError_t err = cudaDeviceEnablePeerAccess(b, 0);
					  if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled)
						  enabledPeers().insert({a, b});
					  cudaGetLastError();  // an already enabled pair leaves the error set
				  }
			  return peerInfo(devices);
		  },
		  py::arg("devices"),
		  "Let each of the devices reach the others' memory directly where the hardware allows it (NVLink, or P2P over\n"
		  "PCIe), so copy_device between them skips the host. Returns peer_info(devices).");
	m.def("disable_peer_access", [](const std::vector<int>& devices) {
			  for (int a : devices)
				  for (int b : devices)
				  {
					  if (!enabledPeers().count({a, b}))
						  continue;
					  DeviceScope scope(a);
					  cudaDeviceDisablePeerAccess(b);
					  cudaGetLastError();
					  enabledPeers().erase({a, b});
				  }
			  return peerInfo(devices);
		  },
		  py::arg("devices"), "Undo enable_peer_access: copies between the devices go through the host again.");
	m.def("scatter_transforms",
		  [](int device, std::uintptr_t packedPositions, std::uintptr_t packedOrientations, std::uintptr_t ids,
			 std::uintptr_t positions, std::uintptr_t orientations, int n, int base) {
			  if (!packedPositions || !packedOrientations || !ids || !positions || !orientations || n < 0)
				  throw std::invalid_argument("bad scatter_transforms arguments");
			  py::gil_scoped_release release;
			  DeviceScope scope(checkedDevice(device));
			  b4_cuda::ScatterTransforms(reinterpret_cast<const void*>(packedPositions),
										  reinterpret_cast<const void*>(packedOrientations),
										  reinterpret_cast<const int*>(ids), reinterpret_cast<void*>(positions),
										  reinterpret_cast<void*>(orientations), n, base, 0);
			  if (cudaStreamSynchronize(0) != cudaSuccess)
				  throw std::runtime_error("scatter_transforms failed");
		  },
		  py::arg("device"), py::arg("packed_positions"), py::arg("packed_orientations"), py::arg("ids"),
		  py::arg("positions"), py::arg("orientations"), py::arg("n"), py::arg("base") = 0,
		  "positions/orientations[base + ids[k]] = packed[k] for k in [0, n), on `device`.");
	m.def("seam_merge",
		  [](int device, std::uintptr_t a, std::uintptr_t b, std::uintptr_t owns, int n, int recordSize, int posOffset,
			 double cut) {
			  if (!a || !b || !owns || n < 0 || recordSize <= 0 || recordSize % 4 || posOffset < 0 ||
				  posOffset + 4 > recordSize)
				  throw std::invalid_argument("bad seam_merge arguments");
			  py::gil_scoped_release release;
			  DeviceScope scope(checkedDevice(device));
			  b4_cuda::SeamMerge(reinterpret_cast<unsigned char*>(a), reinterpret_cast<const unsigned char*>(b),
								  reinterpret_cast<unsigned char*>(owns), n, recordSize, posOffset, cut, 0);
			  if (cudaStreamSynchronize(0) != cudaSuccess)
				  throw std::runtime_error("seam_merge failed");
		  },
		  py::arg("device"), py::arg("a_ptr"), py::arg("b_ptr"), py::arg("owns_ptr"), py::arg("n"),
		  py::arg("record_size"), py::arg("pos_offset"), py::arg("cut"),
		  "Merge the band of a seam on `device` (see multigpu.py): a_ptr is this world's n body records, b_ptr the\n"
		  "neighbour's already copied to this device, owns_ptr n bytes saying who owns each body. Keeps the owner's\n"
		  "record in a_ptr and sets owns to whether its x (float at pos_offset) is below `cut`. owns bit 0 is the\n"
		  "owner (set: this world), bit 1 pins it.");

	m.def("readback_calls", &b4_GetCudaReadbackCalls,
		  "Number of device-to-host copies the pipeline has made. Every read-back in\n"
		  "the CUDA tree goes through b4_CudaArray, so this accounts for all of them.");
	m.def("readback_stall_ns", &b4_GetCudaReadbackStallNs,
		  "Wall nanoseconds spent blocked waiting for read-backs. This is what a\n"
		  "synchronous count costs: not the copy, but the pipeline drain.");
	m.def("readback_bytes", &b4_GetCudaReadbackBytes, "Bytes copied device-to-host so far.");
	m.def("reset_readback_counters", &b4_ResetCudaReadbackCounters);

	m.def(
		"is_cross_platform_deterministic",
		[]() {
#if defined(B4_CROSS_PLATFORM_DETERMINISTIC) && B4_CROSS_PLATFORM_DETERMINISTIC
			return true;
#else
			return false;
#endif
		},
		"True when Bullet 4 was compiled with -DB4_CROSS_PLATFORM_DETERMINISTIC=ON for bit-exact\n"
		"cross-platform and cross-compiler CPU determinism.");
	m.def("last_error_status", []() { return static_cast<int>(b4_GetLastErrorStatus()); },
		  "Thread-local Bullet 4 error status code (0 == B4_OK).");
	m.def("last_error_message", []() { return std::string(b4_GetLastErrorMessage()); },
		  "Thread-local Bullet 4 error message string (empty when B4_OK).");
	m.def("clear_last_error", &b4_ClearLastError, "Clear the thread-local Bullet 4 error status.");

	py::class_<DeviceBuffer>(m, "DeviceBuffer", py::module_local(),
							 "A block of device memory, for handing external buffers to the stage API.")
		.def(py::init<size_t, int>(), py::arg("num_bytes"), py::arg("device") = -1)
		.def_property_readonly("device", &DeviceBuffer::device)
		.def("upload", &DeviceBuffer::upload, py::arg("data"),
			 "Copy a host buffer (bytes, numpy array, ...) into device memory.")
		.def("download", &DeviceBuffer::download, py::arg("num_bytes") = 0,
			 "Copy device memory back to host bytes. Debugging only.")
		.def_property_readonly("ptr", &DeviceBuffer::ptr, "Device address, for the stage calls.")
		.def_property_readonly("size", &DeviceBuffer::size);

	py::class_<ConvexDistance>(m, "ConvexDistance", py::module_local(),
							   "GJK distances between convex point clouds on the GPU, apart from any World: add each\n"
							   "hull's points once, then query pairs of them at any poses (the ports in\n"
							   "src/Metamorphysics/NarrowphaseCollision/gjk). The points need not be a hull's vertices,\n"
							   "and faces play no part: no limit on their size.")
		.def(py::init<int>(), py::arg("device") = -1)
		.def_property_readonly("device", &ConvexDistance::device)
		.def_property_readonly("num_hulls", &ConvexDistance::numHulls)
		.def("add_hull", &ConvexDistance::addHull, py::arg("points"),
			 "A hull's points, (n, 3) in its own frame. Returns its index.")
		.def("compute", &ConvexDistance::compute, py::arg("pairs"), py::arg("poses"), py::arg("method") = "bullet",
			 py::arg("epa") = false,
			 "Distances between pairs of hulls ((n, 2) indices) placed by poses: (num_hulls, 7) position and\n"
			 "orientation (x, y, z, w), or (k, num_hulls, 7) for k configurations in one launch. method: 'bullet'\n"
			 "(MMP's own GJK), 'jolt' or 'mujoco'. Returns a dict of arrays shaped (n,) or (k, n) (points and normals (.., 3)):\n"
			 "distance, separation (a certified lower bound on the distance), point_a, point_b, normal (from a\n"
			 "towards b), iterations, status (0 separated, 1 overlap, 2 the iteration limit, 4 EPA failed).\n"
			 "epa (method 'bullet'): overlapping pairs get their penetration from EPA, a second GPU stage that\n"
			 "starts from GJK's last simplex: distance -depth, the normal along which b moved by the depth just\n"
			 "touches a, and the witness points (point_b - point_a = distance * normal).");

	//	(the engine's own world; the module's World, world_frontend.py, holds one of this engine's or the other's)
	py::class_<World>(m, "NativeWorld", py::module_local())
		.def(py::init<int, int, int, int, int, std::string, int, int, int>(), py::arg("max_bodies") = 1024,
			 py::arg("max_pairs_per_body") = 16, py::arg("max_mesh_vertices") = 0, py::arg("max_mesh_triangles") = 0,
			 py::arg("device") = -1, py::arg("broadphase") = B4_DEFAULT_BROADPHASE, py::arg("max_compound_pairs") = 0,
			 py::arg("max_shapes") = 0, py::arg("max_tri_convex_pairs") = 0,
			 "Creates the narrowphase, broadphase and pipeline.\n"
			 "\n"
			 "device is the CUDA device it all lives on (-1: the current one). Every\n"
			 "method makes it current for the call, so worlds on several GPUs can be\n"
			 "used side by side, and step() releases the GIL so they can step in\n"
			 "parallel from Python threads.\n"
			 "\n"
			 "broadphase: 'lbvh' (CUDA default: parallel linear BVH rebuilt every step),\n"
			 "'dbvh' / 'robot_dbvh' (CPU default: two-tree dynamic AABB BVH, CPU backend only),\n"
			 "'sap' / 'robot_sap' (1-axis sweep and prune), or 'robot_lbvh'.\n"
			 "\n"
			 "max_mesh_vertices/max_mesh_triangles size the buffers for static\n"
			 "triangle meshes. Meshes share the fixed-size vertex, index and face\n"
			 "arrays with the convex hulls, so anything much past a few thousand\n"
			 "triangles needs these set; register_concave_mesh_shape raises if the\n"
			 "mesh does not fit.\n"
			 "\n"
			 "max_compound_pairs: room for the (child, child) pairs of overlapping compound\n"
			 "shapes per step (0: 32 per body, at least 1M; 36 bytes each). Pairs past it\n"
			 "are dropped for the step and counted in dropped_counts()['compound_pairs'].\n"
			 "\n"
			 "max_shapes: room for registered shapes (0: one per body). The shapes' arrays\n"
			 "(12 hull faces each) take memory per shape: a world of many bodies of few\n"
			 "shapes, such as robots' links, needs far fewer.\n"
			 "max_tri_convex_pairs: room for (convex body, mesh triangle) pairs per step (0: 16\n"
			 "per body, at least the stock 256k); without triangle meshes few are needed.")

		.def("register_box_shape", onDevice(&World::registerBoxShape), py::arg("half_x"), py::arg("half_y"), py::arg("half_z"),
			 "Registers a box collision shape (as a convex hull) and returns its index.")
		.def("register_sphere_shape", onDevice(&World::registerSphereShape), py::arg("radius"))
		.def("register_capsule_shape", onDevice(&World::registerCapsuleShape), py::arg("radius"),
			 py::arg("half_height"),
			 "A capsule along its local z axis: the points within radius of the segment from -half_height to\n"
			 "+half_height. Contacts with planes, spheres, capsules, convex hulls and triangle meshes (and as a child\n"
			 "of a compound), closed form. SdfCollider shapes are separate (its own \"capsule\" kind, along y).")
		.def("register_plane_shape", onDevice(&World::registerPlaneShape), py::arg("nx"), py::arg("ny"), py::arg("nz"),
			 py::arg("constant") = 0.f)
		.def("register_concave_mesh_shape", onDevice(&World::registerConcaveMeshShape), py::arg("vertices"),
			 py::arg("indices"), py::arg("scaling") = std::vector<float>{1.f, 1.f, 1.f}, py::kw_only(),
			 py::arg("identify_edges") = true,
			 "Register a static triangle mesh.\n"
			 "vertices is a flat [x, y, z, ...] list, indices a flat list of triangle\n"
			 "corners into it. The narrowphase does convex-against-triangle, not\n"
			 "triangle-against-triangle, so a body using this shape must be static\n"
			 "(mass 0).\n"
			 "identify_edges (on by default) finds which triangles share each edge, as\n"
			 "physics engines usually do, and marks the flat ones (within 5 degrees), so hulls, spheres and\n"
			 "capsules slide and roll over the seams between coplanar triangles instead of catching on them. It costs\n"
			 "about 10-30% more registration time and nothing measurable per step.")
		.def("register_compound_shape", onDevice(&World::registerCompoundShape), py::arg("children"),
			 "Register a compound of already-registered convex shapes.\n"
			 "children is a list of (shape_index, (x, y, z), (qx, qy, qz, qw)), each\n"
			 "child's transform being relative to the compound's own frame.")
		.def("register_convex_hull_shape", onDevice(&World::registerConvexHullShape), py::arg("vertices"),
			 py::arg("scaling") = std::array<float, 3>{1.f, 1.f, 1.f},
			 "Registers a 3D convex hull from flat xyz points with optional local scaling.\n"
			 "Rejects degenerate/non-finite input and faces exceeding max_hull_face_vertices (1024) vertices.\n"
			 "Every hull pair's clipping scratch holds twice the largest registered face's vertices (16 bytes each,\n"
			 "three buffers): a 192-gon cap costs 18 KB a pair; convex_hull_faces shows a hull's faces.")

		.def("set_speculative_contacts", onDevice(&World::setSpeculativeContacts), py::arg("convex") = py::none(),
			 py::arg("sphere") = py::none(), py::arg("max_pairs") = py::none(),
			 "Speculative contacts: shapes touch from this far apart on, so that one coming down between two\n"
			 "collision detections is caught at the surface instead of found sunk in at the next (the solver lets\n"
			 "them close, but not cross). convex: convex hulls, compounds' children and meshes' triangles, against\n"
			 "planes and each other; sphere: spheres against planes and triangles. True for the usual distance\n"
			 "(convex_speculative_distance, sphere_speculative_distance), False or 0 for none (the default), or a\n"
			 "distance [m]; None keeps the current one. Bounding boxes reach as far, so they cost pairs and\n"
			 "contacts: a scene whose shapes never move far against the collision detection rate needs none.\n"
			 "max_pairs: at most this many speculative (child, child) pairs per compound body pair (0: no limit, the\n"
			 "default; None keeps it). Children whose boxes overlap without the reach are always paired; of the\n"
			 "others the most urgent are kept - the soonest impact at their closing speed, from both bodies' linear\n"
			 "and angular velocity at the children, so a side swinging down outranks a nearer side at rest - spread\n"
			 "out over the pair. The BVH compound midphase only (set_compound_midphase('bvh'), the default).")
		.def("get_speculative_contacts", onDevice(&World::getSpeculativeContacts),
			 "The speculative contact distances [m] (0: none) and max_pairs as a dict: convex, sphere, max_pairs;\n"
			 "convex_ptr: the device float the convex reach is read from (set_convex_reach_ptr; 0: none).")
		.def("set_body_speculative", onDevice(&World::setBodySpeculative), py::arg("bodies"), py::arg("reach"),
			 "Bodies' own convex speculative reach, in place of the world's (set_speculative_contacts' convex), for their\n"
			 "convex hulls, compounds' children and meshes' triangles. bodies: a body or a list of them; reach: a\n"
			 "distance [m], True for the usual one, 0 or False for none - no speculative contacts for any pair with\n"
			 "the body, whatever the other's -, None for the world's again; one for all, or a list, one per body. A\n"
			 "body's bounding box reaches its own; a pair's contacts reach the mean of its two bodies' (one without\n"
			 "its own: the world's). With DAT's per-body auto reach (set_dat per_body_reach) a body's own is the floor\n"
			 "its motion raises (none stays none); with DAT's one reach for all, it applies to the bodies without\n"
			 "their own. Spheres keep the world's sphere distance.")
		.def("get_body_speculative", onDevice(&World::getBodySpeculative), py::arg("bodies") = py::none(),
			 "The bodies' own convex speculative reach as set_body_speculative set it (every body's by default): NaN\n"
			 "for the world's, 0 for none.")
		.def("set_convex_reach_ptr", onDevice(&World::setConvexReachPtr), py::arg("ptr"),
			 "A device float (a float32 on the World's device, or the CPU engine's memory) the convex speculative\n"
			 "reach is read from at every collision detection, in place of the convex distance set_speculative_contacts\n"
			 "set: a reach computed on the device each step - DAT's from the bodies' motion - with no read-back and\n"
			 "the same launches every step. The distance set stays the reach set by hand. 0: back to it.")
		.def("set_shape_contact_recycling", onDevice(&World::setShapeContactRecycling), py::arg("shape"),
			 py::arg("on"),
			 "Whether the contact manifolds of bodies of this shape (a register_*_shape index) may be recycled: a\n"
			 "pair's is only when both shapes allow it, and set_pgs(contact_recycling=True), the default, too. Turn\n"
			 "it off for a part that rolls, or turns in a grasp, whose recycled points would lift off with it.\n"
			 "Default on; it can change at any time.")
		.def("get_shape_contact_recycling", onDevice(&World::getShapeContactRecycling), py::arg("shape"))
		.def("set_shape_manifold_reduction", onDevice(&World::setShapeManifoldReduction), py::arg("shape"),
			 py::arg("on"),
			 "Whether set_pgs(max_manifolds_per_pair=...) may reduce the manifolds of a body pair with a body of this\n"
			 "shape (a register_*_shape index): False keeps every such pair's manifolds, however many - for contacts\n"
			 "whose normals the reduction would merge wrongly, such as a nut's thread contacts (one normal direction,\n"
			 "but the helix holds the nut only with all of them), or contacts of your own solved with the world's\n"
			 "(set_external_contacts) on bodies of such a shape. Default on; it can change at any time.")
		.def("get_shape_manifold_reduction", onDevice(&World::getShapeManifoldReduction), py::arg("shape"))
		.def("set_shape_dat", onDevice(&World::setShapeDat), py::arg("shape"), py::arg("on") = true,
			 "DAT (Divide and Truncate, Chen et al., SIGGRAPH 2026) for bodies of this shape (a register_*_shape index:\n"
			 "a convex hull, a box, or a compound of hulls): step() truncates each step so that their hulls end it not\n"
			 "crossing the hulls they have contacts with - a pair is checked when both bodies' shapes have it on\n"
			 "(a plate and its table: both on; a gripper's fingers off, so DAT never holds back a plate they carry)\n"
			 "and both sides are convex hulls. It runs on the world's device and stream, inside step() (not the\n"
			 "split step's calls); set_dat sets how. Default off; it can change at any time.")
		.def("get_shape_dat", onDevice(&World::getShapeDat), py::arg("shape"))
		.def("set_dat", onDevice(&World::setDat), py::kw_only(), py::arg("gamma") = py::none(),
			 py::arg("skin") = py::none(), py::arg("isotropic") = py::none(), py::arg("samples") = py::none(),
			 py::arg("mode") = py::none(), py::arg("passes") = py::none(), py::arg("rounds") = py::none(),
			 py::arg("velocity") = py::none(), py::arg("auto_reach") = py::none(), py::arg("max_reach") = py::none(),
			 py::arg("gravity") = py::none(), py::arg("motion_history") = py::none(), py::arg("fallback") = py::none(),
			 py::arg("kept_pairs") = py::none(), py::arg("cuda_graph") = py::none(), py::arg("per_body_reach") = py::none(),
			 py::arg("rotation") = py::none(), py::arg("projector") = py::none(), py::arg("plane_axis") = py::none(),
			 "How DAT truncates the steps of the shapes that have it on (set_shape_dat); None keeps a setting.\n"
			 "gamma (0.85): the share of the way to a plane a step takes. skin (0.0005 m): the overlap allowed.\n"
			 "isotropic (True): no point of a body moves more than 0.5 x gamma x the convex speculative reach in a\n"
			 "step (pairs beyond the reach have no contacts, so no planes). samples (16): along each vertex's\n"
			 "trajectory before bisecting. mode 'project' (default: a body across a plane is moved back along its\n"
			 "normal, its rotation and sliding kept) or 'scale' (the paper's: the whole step scaled back). passes (4)\n"
			 "and rounds (3, at most 8): project's pushes per round and rounds of planes. velocity 'keep' (default:\n"
			 "the solver's, less the velocity into the planes) or 'displacement' (scale only). auto_reach (True):\n"
			 "the convex reach set on the device before each step from the bodies' motion, from the\n"
			 "set_speculative_contacts distance up to max_reach (0.1 m), with gravity (9.81 m/s^2): per_body_reach\n"
			 "(True) each body's own from its own motion (its bounding box reaches it, a pair's contacts the mean\n"
			 "of its two bodies', its speed bound follows it), else one for all from the fastest. motion_history\n"
			 "(True): the last step's motion counts too. fallback 'world' (default: when the rounds run out, only the\n"
			 "collision worlds, set_body_worlds, with a body still crossing are scaled back) or 'all'. kept_pairs\n"
			 "(True): compound child pairs within the reach that clip to no contact points get planes too when they\n"
			 "still cross. cuda_graph (True): DAT's launches replayed as a CUDA graph. rotation (False): 'project'\n"
			 "pushes a body back across a plane as an impulse at its vertex the most across would, turning it as well as\n"
			 "moving it (by its mass and inertia), and takes that vertex's velocity into the plane off its linear and\n"
			 "angular velocity; False moves it along the normal only, its rotation kept - a crossing its turning made\n"
			 "(a nut turning on flat-faced thread wedges) then falls back to scaling the whole step, the turn with it.\n"
			 "projector ('plane'): the push of mode 'project' each pass - 'plane' a body's most-crossed plane alone, 'ls' all the\n"
			 "planes it crosses at once (the least squares of their excesses, weighted by excess, in its mass metric; with\n"
			 "rotation its turn back too; and of its vertices' velocities into them): planes crossed all around a body (a\n"
			 "nut on its bolt's thread) whose sideways parts cancel, which one at a time push it from side to side.\n"
			 "plane_axis ('normal'): a pair's plane along its manifold's normal, or 'motion': along the separating axis\n"
			 "(of that normal and the two hulls' face normals) that separates them at the step's start as well and that\n"
			 "the step crosses least - a nut turned on thread wedges, whose narrowphase normal is often the radial plane\n"
			 "between neighbouring wedges (a turn of a few degrees crosses it by a millimetre at the rim), slides along\n"
			 "the flank between them instead. Both default to the old behaviour.")
		.def("get_dat", onDevice(&World::getDat), "set_dat's settings, and whether a shape has DAT on (active).")
		.def("take_dat_stats", onDevice(&World::takeDatStats),
			 "DAT since the last call (waits for the stream): body steps projected, scaled back, held by the isotropic\n"
			 "bound, stopped, scaled back because the rounds ran out (all_back); min_t, the smallest scale; reach, the\n"
			 "largest auto reach set; kept_dropped, kept pairs found crossing past DAT's room (not checked).")
		.def("dat_overlaps", onDevice(&World::datOverlaps),
			 "The last step's manifolds' hull overlaps along their normals at the bodies' current poses, every convex\n"
			 "hull pair whether DAT is on or not (> 0 crossing; waits for the stream). One per manifold, in the order\n"
			 "of the contacts.")
		.def_property_readonly("dat_shapes", onDevice(&World::datShapesDict),
			 "Device pointers of the world's shapes as DAT reads them (for native extensions).")
		.def("add_body", onDevice(&World::addBody), py::arg("mass"), py::arg("position"),
			 py::arg("orientation") = std::vector<float>{0.f, 0.f, 0.f, 1.f}, py::arg("shape") = 0,
			 py::kw_only(), py::arg("friction") = std::sqrt(0.7f),
			 py::arg("linear_velocity") = std::array<float, 3>{0.f, 0.f, 0.f},
			 py::arg("angular_velocity") = std::array<float, 3>{0.f, 0.f, 0.f},
			 py::arg("local_inertia") = std::vector<float>{}, py::arg("fixed_rotation") = false,
			 "Adds a body before finalize(); mass 0 is static. Pair friction is the\n"
			 "product of body coefficients, clamped to 10. Angular velocity is rad/s.\n"
			 "local_inertia overrides the default inflated AABB diagonal moments. fixed_rotation locks rotation for particles.")
		.def("add_bodies", onDevice(&World::addBodies), py::arg("mass"), py::arg("position"),
			 py::arg("orientation"), py::arg("shape"), py::arg("friction"),
			 py::arg("local_inertia") = py::array_t<float>(),
			 "add_body for N bodies from arrays: mass (N,), position (N, 3),\n"
			 "orientation (N, 4), shape (N,), friction (N,), and local_inertia (N, 3),\n"
			 "where a row of zeros means the default. Much faster than a loop over\n"
			 "add_body for large static scenes. Returns the first body's index; the\n"
			 "rest follow consecutively.")
		.def("finalize", onDevice(&World::finalize),
			 "Uploads shapes and bodies to the GPU. Call once before stepping. Raises\n"
			 "ValueError if a dynamic body is larger than the batch cell size (see\n"
			 "set_batch_cell_size), since the contact solve would race on it.")

		.def_property_readonly("device", onDevice(&World::device))
		.def_property_readonly("broadphase", onDevice(&World::broadphaseName))
		.def("step", onDevice(&World::step), py::call_guard<py::gil_scoped_release>(), py::arg("dt") = 1.f / 60.f,
			 "One full simulation step on the GPU: compute_aabbs, compute_overlapping_pairs,\n"
			 "compute_contacts, solve_joints, solve_contacts, integrate.")

		//	Stage API
		.def("compute_aabbs", onDevice(&World::computeAabbs), py::call_guard<py::gil_scoped_release>(),  "World-space AABBs from the body transforms.")
		.def("compute_overlapping_pairs", onDevice(&World::computeOverlappingPairs), py::call_guard<py::gil_scoped_release>(), 
			 "GPU sweep-and-prune. Returns the pair count; the pairs are at pairs_ptr.")
		.def("compute_overlapping_pairs_device", onDevice(&World::computeOverlappingPairsDevice), py::arg("capacity") = 0, py::call_guard<py::gil_scoped_release>(),
			 "SAP or LBVH with no count readbacks. Returns bounded capacity; live count is at pair_count_ptr. Zero uses the world's configured pair limit. Overflow raises a CUDA device assertion.")
		.def_property_readonly("pair_count_ptr", onDevice(&World::pairCountPtr))
		.def("compute_contacts", onDevice(&World::computeContacts), py::call_guard<py::gil_scoped_release>(),  py::arg("pairs_ptr") = 0, py::arg("num_pairs") = -1,
			 "Narrowphase. Pass your own pair buffer, or leave the defaults to use the\n"
			 "broadphase's. Returns the contact count; contacts are at contacts_ptr.")
		.def("compute_contacts_device", onDevice(&World::computeContactsDevice), py::call_guard<py::gil_scoped_release>(), py::arg("pairs_ptr") = 0, py::arg("num_pairs") = -1,
			 py::arg("pair_count_ptr") = 0,
			 "Native narrowphase using fixed configured capacities, with all counts on CUDA. Returns contact capacity; live count is at contact_count_ptr. Overflow raises a CUDA assertion.\n"
			 "pair_count_ptr: the pairs' count on the device, for a pair buffer of the caller's own (num_pairs is then its capacity).")
		.def("solve_joints", onDevice(&World::solveJoints), py::call_guard<py::gil_scoped_release>(),  py::arg("dt") = 1.f / 60.f, py::arg("iterations") = 4,
			"PGS joint stage. With the PGS manifold model (the default) or DVI selected, GPU joints are\n"
			"solved inside solve_and_integrate() instead and this call skips them.")
		.def("batch_contacts", onDevice(&World::batchContacts), py::call_guard<py::gil_scoped_release>(),  py::arg("num_contacts"), py::arg("contacts_ptr") = 0,
			 "Sort, reorder and batch contacts ready for the solver.")
		.def("solve_batched_contacts", onDevice(&World::solveBatchedContacts), py::call_guard<py::gil_scoped_release>(), 
			 "Convert the batched contacts to constraints and run the solver iterations.")
		.def("solve_contacts", onDevice(&World::solveContacts), py::call_guard<py::gil_scoped_release>(),  py::arg("num_contacts"), py::arg("contacts_ptr") = 0,
			 "batch_contacts() + solve_batched_contacts(). Pass contacts_ptr = 0 to use the\n"
			 "narrowphase's own buffer, or your own device pointer to solve external contacts.")
		.def("integrate", onDevice(&World::integrate), py::call_guard<py::gil_scoped_release>(),  py::arg("dt") = 1.f / 60.f)
		.def("solve_and_integrate", onDevice(&World::solveAndIntegrate), py::call_guard<py::gil_scoped_release>(),  py::arg("num_contacts"), py::arg("contacts_ptr") = 0,
			 py::arg("dt") = 1.f / 60.f, py::arg("contact_count_ptr") = 0,
			 "Stage API: solve the contacts and advance the bodies with the active solver -\n"
			 "DVI, primal_newton or PGS (its manifold model integrates too). The stage-by-stage\n"
			 "counterpart of what step() does after solve_joints().")

		//	Device pointers, for handing buffers to warp / torch / your own kernels
		.def_property_readonly("bodies_ptr", onDevice(&World::bodiesPtr),
							   "Device pointer to b4_RigidBodyData[num_bodies].")
		.def_property_readonly("inertias_ptr", onDevice(&World::inertiasPtr),
							   "Device pointer to b4_InertiaData[num_bodies].")
		.def_property_readonly("contacts_ptr", onDevice(&World::contactsPtr),
							   "Device pointer to b4_Contact4[num_contacts].")
		.def_property_readonly("contact_count_ptr", onDevice(&World::contactCountPtr),
							   "Device pointer to the int count of the last step's contacts (at most contact_slots),\n"
							   "for kernels that read the contacts without reading the count back: a kernel\n"
							   "launched over contact_slots threads, after step() in the world's stream, takes the\n"
							   "contacts below the count (num_contacts reads it back).")
		.def_property_readonly("contact_slots", onDevice(&World::contactSlots),
							   "The size of the last step's contact buffer (contacts_ptr): with the counts on the\n"
							   "device a capacity, else the count. Known on the host, no read back.")
		.def("compound_pair_buffers", onDevice(&World::compoundPairBuffers),
			 "The last step's compound child pairs as the midphase found them, on the device, valid until the next\n"
			 "step: a dict of pairs_ptr (4 ints each: body A, body B, child A, child B; -1: the body's own shape),\n"
			 "normals_ptr (their SAT normals, float4, from B to A as a manifold's), kept_ptr (an int each: SAT kept\n"
			 "the pair - no axis separates it by more than the speculative reach), count_ptr (the int count) and\n"
			 "capacity. A kept pair can clip to no contact points (apart, offset sideways) and has no manifold.")
		//	The pgs manifold model's cache of the last step (read only; fetch again after every step: the
		//	buffers are double buffered and grow)
		.def_property_readonly("warm_contacts_ptr", onDevice(&World::warmContactsPtr),
							   "Device pointer to the last step's manifolds, WarmContact[warm_count] (240 bytes each):\n"
							   "  0 int bodyA, 4 int bodyB (body indices; the ground plane is a body),\n"
							   "  8 int childA, 12 int childB (compound children, -1 for none),\n"
							   "  16 float4 normal (world, from A to B; w = the number of points, 0 to 4),\n"
							   "  32 float4 anchorA[4] (each point minus A's position, world axes, at the step's start;\n"
							   "     w = its signed separation, negative when overlapping),\n"
							   "  96 float4 anchorB[4] (each point minus B's position; w unused),\n"
							   "  160 float4 (with set_pgs(friction_anchors=True) the friction anchor's slip at the step's end,\n"
							   "     in A's frame, w its twist about the normal; else 0),\n"
							   "  176 float4 A's and 192 float4 B's orientation (x, y, z, w) when the\n"
							   "  manifold was built, 208 float4 B's position in A's frame, 224 float4 conj(qA) qB then.\n"
							   "  (With persistent contacts the anchors are in the bodies' own frames.) Slot k here and in\n"
							   "warm_impulses_ptr and step_impulses_ptr is the same manifold.")
		.def_property_readonly("warm_impulses_ptr", onDevice(&World::warmImpulsesPtr),
							   "Device pointer to the impulses kept for the next step's warm start, WarmImpulse[warm_count]\n"
							   "(32 bytes each, at the slot of its WarmContact): 0 float4 normal (the normal impulse of\n"
							   "point k in component k, N s), 16 float4 friction (the friction impulse, a world vector in\n"
							   "xyz; w = the twist impulse about the normal). These are the step's LAST sub-step's\n"
							   "accumulated impulses, not the step's total: see set_record_step_impulses.")
		.def_property_readonly("warm_count", onDevice(&World::warmCount),
							   "The number of manifolds in warm_contacts_ptr, or a capacity when the count stayed on the\n"
							   "device (warm_count_ptr is then non-zero and holds it). 0 before a step with contacts.")
		.def_property_readonly("warm_count_ptr", onDevice(&World::warmCountPtr),
							   "Device pointer to the int count of the manifolds when it stayed on the device, else 0.")
		.def("set_record_step_impulses", onDevice(&World::setRecordStepImpulses), py::arg("record"),
			 "Opt in (default off, no cost) to the step's impulses: each manifold's impulses summed over the\n"
			 "step's sub-steps, as step_impulses_ptr; robots' manifolds included, restitution's impulses not.")
		.def_property_readonly("step_impulses_ptr", onDevice(&World::stepImpulsesPtr),
							   "With set_record_step_impulses(True): device pointer to the last step's impulses summed over\n"
							   "its sub-steps, WarmImpulse[warm_count] (the layout of warm_impulses_ptr) at the slot of each\n"
							   "WarmContact; 0 when off.")
		.def_property_readonly("pairs_ptr", onDevice(&World::pairsPtr), "Device pointer to b4_Int4[num_pairs].")
		.def_property_readonly("constraints_ptr", onDevice(&World::constraintsPtr),
							   "Device pointer to b4_GpuGenericConstraint[num_constraints], in creation order.\n"
							   "Reading it uploads pending host changes, so a kernel can then write fields\n"
							   "in place - e.g. a hinge's motor (target angle, velocity, gain, max torque)\n"
							   "every step, after enabling motors once with set_hinge_motors. A later\n"
							   "host-side change (create/remove/enable, set_hinge_motors) overwrites them.")
		.def_property_readonly("num_constraints", onDevice(&World::numConstraints))
		.def_property_readonly("stream_ptr", onDevice(&World::streamPtr),
							   "The cudaStream_t the whole pipeline runs on, as an integer.\n"
							   "A user stage inserted between two pipeline stages must be ordered\n"
							   "against this stream, or it races the work either side of it. Wrap it\n"
							   "rather than synchronising the device:\n"
							   "    stream = wp.Stream(cuda_stream=world.stream_ptr)\n"
							   "    with wp.ScopedStream(stream):\n"
							   "        wp.launch(my_filter, ...)\n"
							   "0 means the pipeline is on the legacy default stream.")
		.def_property_readonly("pipeline_ptr", onDevice(&World::pipelinePtr),
							   "The world's b4_GpuRigidBodyPipelineCUDA (its address), for native extensions.")
		.def("convex_distances", onDevice(&World::convexDistances), py::arg("pairs"), py::arg("method") = "bullet",
			 py::arg("epa") = false,
			 "GJK distances between pairs of bodies with convex hull shapes ((n, 2) body indices) at their current\n"
			 "transforms, on the GPU. method: 'bullet' (MMP's own GJK), 'jolt' or 'mujoco' (the ports in\n"
			 "NarrowphaseCollision/gjk). Returns a dict of arrays: distance, separation (a certified lower bound on\n"
			 "the distance: the gap of the projections on the normal), point_a, point_b, normal (n, 3; from a\n"
			 "towards b), iterations, status (0 separated, 1 overlap, 2 the iteration limit, 3 not both convex\n"
			 "hulls, 4 EPA failed). epa (method 'bullet'): overlapping pairs get their penetration from EPA, a second\n"
			 "GPU stage that starts from GJK's last simplex: distance -depth, the normal along which b moved by the\n"
			 "depth just touches a, and the witness points.")
		.def("compute_convex_distances", onDevice(&World::computeConvexDistances), py::arg("pairs_ptr"),
			 py::arg("num_pairs"), py::arg("out_ptr"), py::arg("method") = "bullet", py::arg("epa") = false,
			 "convex_distances on device buffers: pairs_ptr b4_Int4[num_pairs], out_ptr\n"
			 "b4_ConvexDistance[num_pairs] (struct_layout). Queued on the world's stream (with epa, both stages).")
		.def("concave_mesh_data", onDevice(&World::concaveMeshData), py::arg("body"),
			 "A body's concave mesh (register_concave_mesh_shape) as the narrowphase keeps it: {triangles (N, 3, 3) in\n"
			 "the mesh's frame, in the order its BVH's leaves name them; bvh_nodes (M, 4) int32, the quantized BVH's\n"
			 "16-byte nodes; bvh_aabb_min, bvh_aabb_max, bvh_quantization}. SdfCollider.register_world_mesh takes it.")
		.def_property_readonly("narrowphase_ptrs", onDevice(&World::narrowphasePtrs),
							   "Device pointers of the shape pools: collidables, polyhedra, vertices, faces, indices,\n"
							   "edges, local_aabbs. For GPU stages that edit convex shapes in place.")
		.def_property_readonly("aabbs_ptr", onDevice(&World::aabbsPtr),
							   "Device pointer to the world-space AABBs, b4_Aabb[num_bodies].")
		.def_property_readonly("num_pairs", onDevice(&World::numPairs))
		.def_property_readonly("static_index", onDevice(&World::staticIndex),
							   "Body index the solver treats as static (never conflicts in batching).")
		.def("set_gravity", onDevice(&World::setGravity), py::arg("gravity"))
		.def("set_articulation_positions", onDevice(&World::setArticulationPositions), py::arg("index"), py::arg("q_ptr"),
			 "An articulation's (add_articulation) positions on the device, element k at q_ptr + 4 k stride: for its type's\n"
			 "joint limit rows (set_articulation_type_limits).")
		.def("set_articulation_type_limits", onDevice(&World::setArticulationTypeLimits), py::arg("type"), py::arg("dofs"),
			 py::arg("positions"), py::arg("lower"), py::arg("upper"),
			 "Joint limits of an articulation type, as rows of the contact solve (set_joint_limit_rows): the limited\n"
			 "degrees of freedom, each one's index in the robots' positions (set_articulation_positions), and its lower\n"
			 "and upper ends. For robots whose engine does not limit their joints itself (tds_bake without joint_limits).")
		.def("set_joint_limit_rows", onDevice(&World::setJointLimitRows), py::arg("enabled") = true, py::arg("gap") = 0.1f,
			 py::arg("erp") = 0.2f,
			 "Joint limits (set_articulation_type_limits) as rows of each robot's contact solve, as Newton's Steel's:\n"
			 "active within gap of an end (rad or m), the gap closed at most in a sub-step, a violation pushed out at erp\n"
			 "per sub-step in the push passes (Baumgarte) and held in the relax passes. The rows act through the robot's\n"
			 "whole response (M^-1 J^T), not the joint alone. On by default: a robot whose kind has limits\n"
			 "(set_articulation_type_limits) gets them as rows; enabled=False leaves them unsolved.")
		.def("add_articulation_type", onDevice(&World::addArticulationType), py::arg("parent"), py::arg("factor_index"),
			 py::arg("link_dofs"),
			 "A kind of robot in reduced coordinates, for add_articulation: parent[i] of each of its degrees of\n"
			 "freedom (-1 for none, parents first), factor_index[i] (where D(i) is in its factor array, followed\n"
			 "by L(i, j) of the ancestors j, for the mass matrix M = L^T D L), and link_dofs, for each link (the\n"
			 "base first) the degrees of freedom that move it, ancestors first. Returns the type index.\n"
			 "See src/Metamorphysics/RigidBody/b4_GpuArticulationsCUDA.h and tds_coupling.py.")
		.def("add_articulation", onDevice(&World::addArticulation), py::arg("type"), py::arg("qd_ptr"),
			 py::arg("factor_ptr"), py::arg("dof_axis_ptr"), py::arg("links_ptr"), py::arg("stride"),
			 py::arg("link_bodies"), py::arg("colour") = 0, py::arg("origin") = std::array<float, 3>{0.f, 0.f, 0.f},
			 "A robot whose contacts this world solves: its arrays are float32 device arrays of an external\n"
			 "engine with element k at ptr[k * stride] (structure of arrays): qd (joint velocities, read and\n"
			 "written), factor (of its mass matrix), dof_axis (6 per degree of freedom: angular velocity and\n"
			 "velocity at the robot frame's origin for qd = 1) and links (7 per link: position, quaternion\n"
			 "xyzw). link_bodies[l] is the body (with a positive mass and the link's collision shape) of each\n"
			 "link, or -1. origin translates the robot's frame. Robots of one colour are solved at once, so robots\n"
			 "that can touch each other or the same dynamic body need different colours. Returns its index.")
		.def("set_articulation_arrays", onDevice(&World::setArticulationArrays), py::arg("index"),
			 py::arg("qd_ptr"), py::arg("factor_ptr"), py::arg("dof_axis_ptr"), py::arg("links_ptr"),
			 py::arg("stride"))
		.def("set_articulation_origin", onDevice(&World::setArticulationOrigin), py::arg("index"),
			 py::arg("origin"))
		.def("set_articulation_colour", onDevice(&World::setArticulationColour), py::arg("index"),
			 py::arg("colour"))
		.def("set_articulation_callback", onDevice(&World::setArticulationCallback), py::arg("callback"),
			 "callback(event, substep) runs the robots' engine on stream_ptr during step(): event 0 at the\n"
			 "start of the step (factor and dof_axis at the current state), then per sub-step 1 (predict: qd\n"
			 "after the unconstrained dynamics), 2 (advance: integrate the positions with qd, write the link\n"
			 "poses) and 3 (qd is final for the sub-step), and 4 at the end. None removes it.")
		.def("set_articulation_native_callback", onDevice(&World::setArticulationNativeCallback),
			 py::arg("function"), py::arg("context"),
			 "As set_articulation_callback, but a C function void function(void* context, int event, int substep)\n"
			 "at an address (such as a tds_bake batch program's), called without Python. It must only enqueue\n"
			 "work on stream_ptr, the same in every step: the step, its work included, is captured into CUDA\n"
			 "graphs and the sub-steps' graph is replayed without calling it. function 0 removes it.")
		.def("set_dynamic_robot_colours", onDevice(&World::setDynamicRobotColours), py::arg("enabled"),
			 "Colour the robots for the contact passes from each step's contacts instead of their fixed colours\n"
			 "(add_articulation's): robots that touch nothing another robot touches share colour 0, so robots in\n"
			 "one world are solved at once unless they touch each other or the same dynamic body.")
		.def("set_robot_canonical_order", onDevice(&World::setRobotCanonicalOrder), py::arg("canonical"),
			 "Solve each robot's contact manifolds in an order of body and child-shape indices instead of the order\n"
			 "the solver's cell batching left them in, so a robot's contact solve does not depend on where it stands\n"
			 "relative to the batching cells (a shift by half a cell changed ~4% of humanoids by > 0.1 m/s in a step).\n"
			 "Off by default. Two more stable radix sorts per step.")
		.def("clear_body_contacts", onDevice(&World::clearBodyContacts), py::arg("flags_ptr"),
			 "The bodies flagged in flags_ptr (a device int32 array, one per body - num_bodies of them - nonzero = clear)\n"
			 "start their next step cold: every cached contact manifold involving one of them (warm starting, contact\n"
			 "recycling, persistent manifolds) is made unfindable, so none of its points or impulses carry over - for\n"
			 "free rigid bodies and robot links alike. For bodies set to a new state (a reset, a teleport): without it a\n"
			 "body's manifolds from its old place are reused. Runs on the pipeline's stream (stream_ptr), no host sync;\n"
			 "call it after step() and before the next.")
		.def("clear_robot_contacts", onDevice(&World::clearRobotContacts), py::arg("group"), py::arg("flags_ptr"),
			 "clear_body_contacts for the link bodies of the robots of a group flagged in flags_ptr (a device int32 array,\n"
			 "one per copy, nonzero = clear): those robots start their next step cold. A kernel maps the copies to their\n"
			 "link bodies (into an internal per-body array), then the same invalidation. For robots set to a new state\n"
			 "(a reset). Runs on the pipeline's stream (stream_ptr), no host sync; call it after step() and before the next.")
		.def_property_readonly("robot_canonical_order", onDevice(&World::getRobotCanonicalOrder))
		.def("set_robot_colouring", onDevice(&World::setRobotColouring), py::arg("colouring"),
			 "Which robots' contacts the solver handles at the same time: 'fixed' (the default), robots of\n"
			 "one colour (add_articulation's, add_robot_group's) at once, a warp each, so robots that can touch\n"
			 "need different colours; 'dynamic', colours from each step's contacts, as\n"
			 "set_dynamic_robot_colours(True); 'cells', the rigid contacts' scheduling: the solver grid's cells\n"
			 "(set_solver_grid_dimensions, set_batch_cell_size) and a greedy colouring of each cell's manifolds,\n"
			 "with a key per robot, solved a warp per manifold. 'dynamic' and 'cells' need no colours, for\n"
			 "robots in one world.")
		.def("get_robot_colouring", onDevice(&World::getRobotColouring))
		.def("robot_colour_stats", onDevice(&World::robotColourStats),
			 "dynamic, passes (contact passes per colour launched), colours and serial (robots solved one\n"
			 "after the other) of the last step read back.")
		.def("set_body_worlds", onDevice(&World::setBodyWorlds), py::arg("worlds"),
			 "The world of each body (an int array, one per body): pairs of bodies in different worlds (both\n"
			 ">= 0) are not collided, -1 collides with all worlds.")
		.def("set_solver_groups", onDevice(&World::setSolverGroups), py::arg("groups"),
			 "Batch independent sets of rigid bodies using the existing GPU graph coloring. One group ID per body;\n"
			 "dynamic bodies need IDs >=0, static bodies may use -1. Empty disables grouping.\n"
			 "Groups run concurrently in one pass (a block each), without spatial colors. Does not filter collisions.\n"
			 "Robots: their link bodies need groups too, one per robot - the group of the bodies it touches (its own\n"
			 "manifolds are still solved by the robots' pass, by its colour). ValueError for a dynamic joint across\n"
			 "groups, a robot's links in two, or - with the pair filter's worlds set (set_body_worlds) - two dynamic\n"
			 "bodies it lets touch (one world, or one of them in all worlds, and contype/conaffinity) in two; checked\n"
			 "again at the next step when the filter changes. Without worlds the groups promise that bodies of\n"
			 "different groups never touch: a cross-group contact asserts on the GPU. PGS manifold model only.\n"
			 "set_solver_groups_from_worlds makes them from the worlds.")
		.def("set_solver_groups_from_worlds", onDevice(&World::setSolverGroupsFromWorlds),
			 "set_solver_groups with a group per pair-filter world (set_body_worlds; robots.Coupling's worlds): the\n"
			 "dynamic bodies of a world, robots' link bodies included, one group, the worlds numbered in order;\n"
			 "static bodies none. Many small worlds then solve at once, each its own block, without the spatial\n"
			 "cells' colours. ValueError if a dynamic body is in all worlds (-1), or as set_solver_groups.")
		.def_property_readonly("num_solver_groups", onDevice(&World::numSolverGroups),
							   "The solver groups set (0: none, the spatial cells' colours).")
		.def("set_external_contacts", onDevice(&World::setExternalContacts), py::arg("contacts_ptr"),
			 py::arg("capacity"), py::arg("count_ptr"),
			 "Contact records of your own solved with the narrowphase's in every step(), as if it had found them:\n"
			 "contacts_ptr, a device buffer of `capacity` b4_Contact4 records (112 bytes: contacts_ptr's layout),\n"
			 "and count_ptr, a device int: the first min(count, capacity) records are put after the narrowphase's\n"
			 "contacts in a temporary buffer, then sorted. PGS also reduces manifolds (max_manifolds_per_pair,\n"
			 "set_shape_manifold_reduction) and solved with them. The count is read on the device: no read back,\n"
			 "with PGS and primal_newton. Write both in the world's stream (stream_ptr) before each step;\n"
			 "they must stay valid while set. contacts_ptr 0 (or capacity 0) removes them. PGS manifold or primal_newton\n"
			 "only. The stage API (solve_and_integrate) takes its contacts as arguments instead and ignores these.")
		.def_property_readonly("external_contacts", onDevice(&World::externalContacts),
							   "(contacts_ptr, capacity, count_ptr) of set_external_contacts, or None.")
		.def("set_body_world", onDevice(&World::setBodyWorld), py::arg("body"), py::arg("world"))
		.def("set_body_collision_filters", onDevice(&World::setBodyCollisionFilters), py::arg("contype"),
			 py::arg("conaffinity"),
			 "Collision filters of the bodies (int arrays, one per body), as MuJoCo's: two bodies collide when\n"
			 "(contype_a & conaffinity_b) | (contype_b & conaffinity_a) != 0 (and their worlds do); bodies past\n"
			 "the arrays collide with all. SAP, LBVH, and DBVH apply filters before reserving pair slots.\n"
			 "filter before the narrowphase.")
		.def("set_self_collision", onDevice(&World::setSelfCollision), py::arg("enabled"),
			 "Contacts between the links of one robot of which neither is an ancestor of the other, as\n"
			 "Bullet's URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS (off by default).")
		.def("set_self_collision_exclusion", onDevice(&World::setSelfCollisionExclusion), py::arg("rule"),
			 "Which of a robot's own link pairs self-collision leaves out: 'ancestors' (the default), a link and all\n"
			 "its ancestors; 'parent', only a link and its nearest ancestor with collision shapes, as MuJoCo's rule\n"
			 "(parent and child bodies) for a model converted from MJCF, whose bodies of several hinges are chains\n"
			 "of links without shapes. Links fixed to each other, loops and excluded pairs never collide either way.\n"
			 "Set it before adding the robots: a kind of robot takes the rule in effect when its first is added.")
		.def("get_self_collision_exclusion", onDevice(&World::getSelfCollisionExclusion))
		.def("set_self_collision_friction", onDevice(&World::setSelfCollisionFriction), py::arg("factor"),
			 "The friction of contacts between two links of one robot, as a factor of the coefficient their bodies\n"
			 "give (1, the default). 0: frictionless, as MuJoCo's humanoid, whose body geoms have condim 1 (a\n"
			 "contact's condim is the larger of its geoms', so the links keep their friction with the floor).")
		.def("get_self_collision_friction", onDevice(&World::getSelfCollisionFriction))
		.def("sync_articulations", onDevice(&World::syncArticulations),
			 "Sets the poses of the robots' link bodies from their link poses, after finalize() and after\n"
			 "resetting robots.")
		.def("reserve_counts", onDevice(&World::reserveCounts), py::kw_only(), py::arg("pairs") = 0,
			 py::arg("concave_pairs") = 0, py::arg("contacts") = 0, py::arg("robot_sides") = 0,
			 "robot_sides reserves one solver row block per robot link in a contact manifold before graph capture.\n"
			 "Room for at least this many overlapping pairs (the sap broadphase's), (convex body, mesh triangle)\n"
			 "pairs and contacts per step from the first step on. The step's capacities otherwise follow earlier\n"
			 "steps' counts (doubling as they rise), so many bodies landing on a mesh at once lose triangle pairs\n"
			 "and contacts for a few steps (and small ones then pass through the triangles). Within the world's\n"
			 "capacities (max_pairs_per_body, max_tri_convex_pairs).")
		.def("dropped_counts", onDevice(&World::droppedCounts),
			 "Pairs, compound (child) pairs, concave (triangle) pairs and contacts that had no room so far in the steps' capacities\n"
			 "(which follow earlier steps' counts, read back without waiting; B4_EXACT_COUNTS=1 for exact\n"
			 "counts): each was dropped for a step. Waits for the world's stream.")
		.def("peak_counts", onDevice(&World::peakCounts),
			 "The most compound (child) pairs, concave (triangle) pairs and contacts one step has found so far,\n"
			 "those past the capacities included, with the capacities (max_compound_pairs, max_tri_convex_pairs,\n"
			 "max_pairs_per_body x bodies): how close a scene came to dropping some (dropped_counts). Waits for\n"
			 "the world's stream.")
		.def("articulation_stats", onDevice(&World::articulationStats),
			 "Robots, link bodies, colours, and the manifolds with robot links in the last step (waits for the\n"
			 "world's stream: for statistics), and how many had no room for their rows so far.")
		.def("add_robot_model", onDevice(&World::addRobotModel), py::arg("floating"), py::arg("parent"),
			 py::arg("joint"), py::arg("rotation"), py::arg("translation"), py::arg("axis"), py::arg("armature"),
			 py::arg("effort_limit"), py::arg("mass"), py::arg("com"), py::arg("inertia"), py::arg("link_body"),
			 py::arg("link_rotation"), py::arg("link_translation"),
			 py::arg("base_position") = std::array<float, 3>{0.f, 0.f, 0.f},
			 py::arg("base_rotation") = std::array<float, 4>{0.f, 0.f, 0.f, 1.f},
			 py::arg("lower_limit") = py::none(), py::arg("upper_limit") = py::none(), py::arg("top_speed") = py::none(),
			 py::arg("gravity_scale") = 1.f, py::arg("damping") = py::none(), py::arg("coupled") = py::none(),
			 py::arg("coupling_stiffness") = py::none(), py::arg("coupling_damping") = py::none(),
			 py::arg("stop_erp") = 0.f, py::arg("stop_cfm") = 0.05f, py::arg("stop_tolerance") = 0.f,
			 py::arg("stop_split") = false, py::arg("speed_stop") = false,
			 py::arg("coupling_multiplier") = py::none(), py::arg("coupling_offset") = py::none(),
			 py::arg("coupling_constraint") = py::none(), py::arg("loop_links") = py::none(),
			 py::arg("loop_frames") = py::none(), py::arg("loop_rows") = py::none(),
			 py::arg("excluded_link_pairs") = py::none(), py::arg("pd_clamp_implicit") = false,
			 "A robot model with built-in dynamics (the articulated body algorithm on the GPU, see\n"
			 "src/Metamorphysics/RigidBody/kernels/b4_RobotDynamicsCUDA.h; robots.py builds them from URDF files):\n"
			 "per body in depth-first order, the base first: parent (-1 for the base), joint (0 base, 1 revolute,\n"
			 "2 prismatic, 3 a ball joint's first axis, 4 its next one: a body per axis, each the only child of the\n"
			 "one before at its pose, the ball's position a quaternion in q, see the header), the joint frame in the\n"
			 "parent's (rotation: quaternion, translation), axis (in the body's frame), armature, effort_limit\n"
			 "(< 0: none), mass, com and inertia (xx yy zz xy xz yz about the centre of mass, in the body's\n"
			 "frame); per link its body and pose in it. A fixed base is at\n"
			 "base_position/base_rotation in the robot's frame. Optional, per body: lower_limit and upper_limit,\n"
			 "the joint's range (lower > upper: none), where it stops; top_speed, a DC motor's (<= 0: none): the\n"
			 "torque along the motion falls linearly with speed from effort_limit to none, and brakes beyond.\n"
			 "gravity_scale scales the robot's weight (0: gravity compensated, as MuJoCo's gravcomp = 1). Optional,\n"
			 "per body: damping, the joint's passive damping (beyond the effort limit, as MuJoCo's); coupled, the\n"
			 "body whose joint this one's follows (0: none; as MuJoCo's joint equality, such as a gripper's two\n"
			 "fingers coupled to each other), with coupling_stiffness and coupling_damping, at coupling_multiplier\n"
			 "times its position plus coupling_offset (default 1 and 0, as a URDF <mimic>); coupling_constraint 1:\n"
			 "the coupling is a constraint solved with the robot's contacts, acting on both joints (a mimic joint:\n"
			 "a load on the follower reaches its partner's actuator), soft with coupling_stiffness > 0 (an implicit\n"
			 "spring and damper through the robot's effective mass), else rigid; 0 (default): a spring on the\n"
			 "follower only, which its partner does not feel (b4_RobotDynamicsCUDA.h). stop_erp > 0: the\n"
			 "stops at the joints' ranges are constraints of that ERP (the fraction of the way to the end per\n"
			 "sub-step) and of CFM stop_cfm (0 < CFM < 1: a torque moves a stopped joint CFM as much as a free one;\n"
			 "small: close to rigid, as PhysX's limits), which also hold a joint within stop_tolerance of an end that\n"
			 "it moves or is pushed into (0: the default stops, ERP 0.95 and CFM 0.05). stop_split: a stop past its end\n"
			 "keeps its damping in the dynamics and pulls the joint back toward the end through positions only\n"
			 "(push velocities, as Bullet's split impulse: no momentum from the correction). speed_stop: the robots'\n"
			 "max_speed arrays as speed stops, which hold a joint at its top speed (else motors' top speeds, past\n"
			 "which the actuator drives a joint no further). Returns the model's index.\n"
			 "Loop closures (robot::Loop in b4_RobotDynamicsCUDA.h): joints between two links that the tree does\n"
			 "not have, solved as rows of the robot's contact solve (as PyBullet's createConstraint between two\n"
			 "links of a multibody): loop_links (2 per loop: links A and B), loop_frames (12 per loop: the anchor\n"
			 "in A's frame, the anchor in B's, the hinge axis in A's frame and in B's) and loop_rows (per loop: 3 a\n"
			 "point joint, 5 a hinge). excluded_link_pairs (2 links per pair): pairs that never collide, even with\n"
			 "self-collision (links joined by a loop never do). pd_clamp_implicit: a PD clamped at its effort\n"
			 "limit keeps its implicit term in the joint's armature (servos driving linkages through loops).")
		.def("add_robot_group", onDevice(&World::addRobotGroup), py::arg("model"), py::arg("link_bodies"),
			 py::arg("colours"), py::arg("origins"),
			 "count robots of a model: link_bodies (count, links) the bodies of their links (with a positive\n"
			 "mass and the link's collision shape) or -1, colours (count) as add_articulation's, origins\n"
			 "(count, 3) their frames' origins. Returns the group's index.")
		.def("robot_group_info", onDevice(&World::robotGroupInfo), py::arg("group"))
		.def("robot_array_ptr", onDevice(&World::robotArrayPtr), py::arg("group"), py::arg("name"),
			 "Device pointer of a group's array (float32, count x per robot): q, qd, qdd, control (4 per joint:\n"
			 "target, kp, kd, torque), axis, links, response, stops (per DOF, the joint's stop's share of its qdd,\n"
			 "its parent held), push (per DOF, split stops' push velocities), mass_scale (per body, 1: the\n"
			 "factor of its mass and rotational inertia in this robot, its centre of mass kept), max_speed (per\n"
			 "joint, infinity: none; past it the joint's actuator drives it no further along its motion, or, in a\n"
			 "model with speed_stop, a constraint through the articulation holds it there), target_velocity (per\n"
			 "joint, 0 by default: the PD's target velocity, kd (target_velocity - qd)), coupling (per coupling\n"
			 "constraint of the model, in body order, num_dofs + 2: its response, 1 / (J w) and its accumulated\n"
			 "impulse in a sub-step, which / h is the constraint's force on the follower's joint).")
		.def("get_robot_array", onDevice(&World::getRobotArray), py::arg("group"), py::arg("name"),
			 "A copy of a group's array as numpy (count, per robot).")
		.def("set_robot_array", onDevice(&World::setRobotArray), py::arg("group"), py::arg("name"),
			 py::arg("values"))
		.def("set_robot_response_every_substep", onDevice(&World::setRobotResponseEverySubstep), py::arg("every"),
			 "Rebuild the robots' contact rows (their responses to impulses) at every sub-step instead of once\n"
			 "per step.")
		.def("set_robot_trajectory", onDevice(&World::setRobotTrajectory), py::arg("group"), py::arg("table"),
			 py::arg("joints"), py::arg("channels"), py::arg("row_dt"), py::arg("start_time") = py::none(),
			 py::arg("loop_start") = -1.f,
			 "The group's robots play a table of controls on the GPU, in the step (no host work per frame): table\n"
			 "(rows, columns), column k the channel channels[k] (0 target, 1 kp, 2 kd, 3 torque, 4 target velocity)\n"
			 "of joint joints[k]; row r at time start_time (default: now) + r row_dt of robot_time, interpolated,\n"
			 "held after the last row or, with loop_start >= 0, repeating the rows from that time on (the last row\n"
			 "the same as the first of the loop). The played values go into the control array (target velocities:\n"
			 "the target_velocity array).\n"
			 "A table per robot: table (robots, rows, columns), robot i playing table[i]; start_time one per robot\n"
			 "too (an array), with update_robot_trajectory changing some robots' tables and starts in place.")
		.def("update_robot_trajectory", onDevice(&World::updateRobotTrajectory), py::arg("group"),
			 py::arg("copies"), py::arg("tables"), py::arg("start_time") = py::none(),
			 "Replaces the tables (copies, rows, columns: the group's rows and columns) and start times (None:\n"
			 "now, a number, or one per copy) of some robots of a group playing a table per robot with a start\n"
			 "each (set_robot_trajectory with a table and start time per robot), in place: the others play on.")
		.def("clear_robot_trajectory", onDevice(&World::clearRobotTrajectory), py::arg("group"))
		.def_property_readonly("robot_time", onDevice(&World::robotTime),
							   "The robots' clock: the sum of the steps' dt since the start (or set_robot_time).")
		.def("set_robot_time", onDevice(&World::setRobotTime), py::arg("time"))
		.def("set_robot_pick", onDevice(&World::setRobotPick), py::arg("group"), py::arg("copy"), py::arg("link"),
			 py::arg("local"), py::arg("target"), py::arg("max_force"), py::arg("hertz") = 30.f,
			 py::arg("damping_ratio") = 1.f,
			 "Holds a point of a link of a robot with built-in dynamics (local: in the link's frame) at target\n"
			 "(world): a soft point to point constraint (hertz, damping_ratio, at most max_force N) solved with\n"
			 "the robot's contacts - picking with the mouse. One at a time; calling it again moves the target.")
		.def("solve_robot_ik", onDevice(&World::solveRobotIk), py::arg("group"), py::arg("links"),
			 py::arg("positions"), py::kw_only(), py::arg("body_points") = py::none(),
			 py::arg("orientations") = py::none(), py::arg("copies") = py::none(), py::arg("seeds") = py::none(),
			 py::arg("reference") = py::none(), py::arg("lower") = py::none(), py::arg("upper") = py::none(),
			 py::arg("method") = "dls", py::arg("max_iterations") = 20, py::arg("damping") = 0.02f,
			 py::arg("alpha") = py::none(), py::arg("target_tolerance") = 1e-3f, py::arg("step_tolerance") = 1e-8f,
			 py::arg("reference_weight") = 0.2f, py::arg("nullspace") = false, py::arg("clamp") = false,
			 py::arg("write_targets") = false, py::arg("wait") = true,
			 "Inverse kinematics of a group's robots on the GPU, one thread per copy: Tiny Differentiable\n"
			 "Simulator's TinyInverseKinematics (src/Metamorphysics/RigidBody/kernels/b4_RobotIkCUDA.h). Each copy\n"
			 "(copies: which, default all) moves the points body_points (T, 3; default the links' origins) of the\n"
			 "links (T,) to positions (copies, T, 3) in the world; orientations (copies, T, 4), quaternions x y z w,\n"
			 "also turn the links (a row of NaN: not that target's). Arrays of one copy's values are for all.\n"
			 "From seeds (copies, joints; default the robots' q), the base where it is, up to max_iterations of\n"
			 "    delta = J^T e ('transpose'), J^+ e ('pinv') or J^T (J J^T + damping^2 I)^-1 e ('dls'),\n"
			 "    q += alpha delta (alpha: default 5 for 'transpose', as TDS's, else 1), and with a reference\n"
			 "    q += reference_weight (reference - q) (in J's null space with nullspace),\n"
			 "stopping at a residual |e| below target_tolerance or a step below step_tolerance. clamp: within the\n"
			 "joints' ranges (lower and upper, else the model's). write_targets: the solutions become the robots'\n"
			 "PD targets on the device. Returns (q (copies, joints), results (copies, 4): iterations, status - 0\n"
			 "failed, 1 converged, 2 reached - residual and rows); wait=False returns None without waiting.")
		.def("clear_robot_pick", onDevice(&World::clearRobotPick))
		.def("compute_robot_dynamics", onDevice(&World::computeRobotDynamics), py::arg("h"), py::arg("gravity"),
			 "Runs the articulated body algorithm of all robots with built-in dynamics without stepping: qdd,\n"
			 "axis, links and the responses (for tests).")
		.def("robot_response", onDevice(&World::robotResponse), py::arg("group"), py::arg("copy"), py::arg("link"),
			 py::arg("direction"), py::arg("point"), py::arg("twist") = false,
			 "The response M^-1 J^T of a robot to a unit impulse on a link along direction at point (robot\n"
			 "frame), or an angular one about direction with twist, after compute_robot_dynamics (for tests).")
		.def("set_robot_visuals", onDevice(&World::setRobotVisuals), py::arg("groups"), py::arg("copies"),
			 py::arg("links"), py::arg("local_positions"), py::arg("local_orientations"), py::arg("slots"),
			 "Render instances that follow links of robots with built-in dynamics at a local offset: per\n"
			 "instance its group, copy, link, local pose and slot.")
		.def("sync_robot_visuals_to_vbo", onDevice(&World::syncRobotVisualsToVbo), py::arg("positions_ptr"),
			 py::arg("orientations_ptr"), py::arg("base") = 0,
			 "Writes the set_robot_visuals() instances' world transforms into a CUDA-mapped instance buffer at\n"
			 "base + slot.")
		.def("set_primal_newton", onDevice(&World::setPrimalNewton), py::arg("iterations") = py::none(),
			 py::arg("cg_iterations") = py::none(), py::arg("tolerance") = py::none(),
			 py::arg("solref") = py::none(), py::arg("solimp") = py::none(), py::arg("rest_offset") = py::none(),
			 "Configure primal_newton. solref has two entries, solimp has five and rest_offset is in metres.")
		.def("set_solver", onDevice(&World::setSolver), py::arg("name"),
			 "Which solver resolves contacts and advances the bodies each step:\n"
			 "'pgs' (the default) - the batched projected Gauss-Seidel solver. By default it runs its manifold\n"
			 "  model: sub-stepped soft contacts with warm starting, a relax pass, central friction and contact\n"
			 "  recycling, with joints solved inside the sub-steps; set_pgs(manifold_model=False) gives the\n"
			 "  classic PGS, then the integrator;\n"
			 "'primal_newton' - coupled two-body contacts with TDS pyramidal friction.\n"
			 "'dvi' - sparse direct joints, bounded motors and friction-cone Jacobi.\n"
			 "Set it before adding bodies.")
		.def("set_body_registration_margin", onDevice(&World::setBodyRegistrationMargin), py::arg("margin"),
			 "Initial AABB padding. Set before adding bodies; default 0.01.")
		.def("set_inertia_model", onDevice(&World::setInertiaModel), py::arg("model"),
			 "Inertia bodies are registered with: 'exact' (default; 'auto' and 'shape' are former\n"
			 "names) - spheres and capsules in closed form, convex hulls and compounds from their\n"
			 "volume (full tensor); or 'aabb' - every other shape a box of its local AABB (the model\n"
			 "before exact hulls, for A/B runs). add_body's local_inertia overrides both.")
		.def("get_inertia_model", onDevice(&World::getInertiaModel))
		.def("get_solver", onDevice(&World::getSolver))
		.def("set_dvi", onDevice(&World::setDvi), py::kw_only(),
			py::arg("iterations") = py::none(), py::arg("coupling_iterations") = py::none(),
			py::arg("alpha") = py::none(), py::arg("regularization") = py::none(),
			py::arg("contact_compliance") = py::none(), py::arg("relaxation") = py::none(),
			py::arg("contact_slop") = py::none(), py::arg("max_recovery_speed") = py::none(),
			py::arg("post_stabilize_joints") = py::none(), py::arg("tolerance") = py::none(),
			py::arg("warm_start_motors") = py::none(), py::arg("single_precision") = py::none(),
			"Configure DVI; select it with set_solver('dvi'). Alpha is seconds, slop metres, recovery m/s.\n"
			"tolerance: motor iterations stop early when no impulse changes by more than this (N*s; 0 = always run all).\n"
			"warm_start_motors: repeated solves within a push/relax phase start from the previous motor impulses.\n"
			"single_precision: factor/invert/solve the bilateral block in float (faster on GPUs with slow FP64).")
		.def("get_dvi", onDevice(&World::getDvi), "DVI settings and symbolic factor storage statistics from the last step.")
		.def("describe_solver", onDevice(&World::describeSolver),
			 "The active solver and its main settings as one line, for printing, e.g.\n"
			 "'pgs (4 sub-steps, 1 relax, 30 Hz), shape inertia (auto)'. Bodies added with\n'local_inertia' keep theirs.")
		.def("set_pgs", onDevice(&World::setPgs), py::kw_only(), py::arg("warm_starting") = py::none(),
			 py::arg("split_impulse") = py::none(), py::arg("baumgarte") = py::none(), py::arg("slop") = py::none(),
			 py::arg("max_correction") = py::none(), py::arg("warm_start_tolerance") = py::none(),
			 py::arg("linear_damping") = py::none(), py::arg("substeps") = py::none(),
			 py::arg("manifold_model") = py::none(), py::arg("push_iterations") = py::none(),
			 py::arg("relax_iterations") = py::none(), py::arg("contact_hertz") = py::none(),
			 py::arg("contact_damping_ratio") = py::none(), py::arg("contact_speed") = py::none(),
			 py::arg("angular_damping") = py::none(), py::arg("max_linear_speed") = py::none(),
			 py::arg("linear_slop") = py::none(), py::arg("gyroscopic") = py::none(),
			 py::arg("contact_recycling") = py::none(), py::arg("push_pass_friction") = py::none(),
			 py::arg("split_push") = py::none(),
			 py::arg("restitution") = py::none(), py::arg("restitution_iterations") = py::none(), py::arg("joint_hertz") = py::none(),
			 py::arg("joint_damping_ratio") = py::none(), py::arg("restitution_threshold") = py::none(),
			 py::arg("persistent_contacts") = py::none(), py::arg("twist_friction") = py::none(),
			 py::arg("robot_contact_erp") = py::none(), py::arg("static_contact_erp") = py::none(),
			 py::arg("recycle_multi_slops") = py::none(), py::arg("recycle_multi_degrees") = py::none(),
			 py::arg("rest_offset") = py::none(), py::arg("max_manifolds_per_pair") = py::none(),
			 py::arg("reduction_cells") = py::none(), py::arg("friction_anchors") = py::none(),
			 py::arg("nesterov") = py::none(),
			 "Options of the 'pgs' solver; unset arguments keep their values. By default it runs the manifold\n"
			 "model (below), the sub-stepped soft-contact model; manifold_model=False gives the classic batched PGS\n"
			 "(warm_starting off, substeps 1 unless you say otherwise) with these optional features:\n"
			 "warm_starting: seed each manifold's accumulated impulses from the previous step's and apply them\n"
			 "before iterating (points matched within warm_start_tolerance metres).\n"
			 "split_impulse: no positional bias in the velocity sweeps; a separate pseudo velocity sweep with bias\n"
			 "-baumgarte * (penetration - slop) / dt, capped at max_correction m/s, moves the bodies instead.\n"
			 "linear_damping: exponential linear damping rate in 1/s (angular damping: set_angular_damping).\n"
			 "substeps: run the iterations that many times per step, integrating the bodies and moving each contact\n"
			 "with them in between (the narrowphase still runs once per step; plain PGS steps only).\n"
			 "nesterov: experimental projected momentum on physical contact impulses, off by default. Requires\n"
			 "at least three sweeps per phase (push_iterations or relax_iterations, or classic iterations).\n"
			 "History resets per phase and substep. Split position correction stays separate.\n"
			 "manifold_model: replace the per-point rows with the manifold step model: per substep, integrate\n"
			 "velocities (gravity, damping, gyroscopic), warm start, push_iterations biased sweeps with soft\n"
			 "contacts (contact_hertz, contact_damping_ratio, capped at contact_speed), integrate positions,\n"
			 "relax_iterations unbiased sweeps; friction acts at the manifold's weighted centre plus twist.\n"
			 "It uses warm_starting, warm_start_tolerance, substeps and linear_damping (a Pade damper) too, and\n"
			 "also: angular_damping (1/s), max_linear_speed, linear_slop (speculative distance 4x), gyroscopic,\n"
			 "contact_recycling (off for every shape; per shape: set_shape_contact_recycling; a manifold is reused\n"
			 "while its pair has moved under 10 linear slops and turned under 10 degrees, or with two or more points\n"
			 "under recycle_multi_slops and recycle_multi_degrees, 1 and 3 by default: 10 and 10 are Box3D's, which\n"
			 "keep a one-box-deep wall standing, but let a box rock on an edge), persistent_contacts\n"
			 "(instead of recycling, Bullet's persistent manifolds: the last step's points follow the bodies and\n"
			 "merge with the new ones, keeping their impulses; at most four), push_pass_friction (friction in the\n"
			 "biased sweeps), split_push (the biased sweeps' push-out of penetrations as split impulse: it moves the\n"
			 "bodies and robots in the sub-step without adding to their velocities), twist_friction (scale of the\n"
			 "twist friction's limit, friction x normal impulses x distances to the friction centre; 0: none, as a\n"
			 "single point contact), restitution and\n"
			 "restitution_iterations, robot_contact_erp and static_contact_erp (> 0: rigid contacts in the push\n"
			 "sweeps, as Bullet's, for manifolds with a robot's link or against a static body: the approach is\n"
			 "stopped and a penetration pushed out at this fraction per sub-step, whatever the masses), rest_offset\n"
			 "(contacts rest this far apart, m, as PhysX's rest offset: speculative points stop the approach and the\n"
			 "push-out aims there, not at the surface; set_speculative_contacts' distance must exceed it),\n"
			 "max_manifolds_per_pair (> 0: a body pair with more manifolds, a compound's child pairs, is solved as one\n"
			 "manifold per normal direction of four points - the deepest at the step's end, the farthest from it, the\n"
			 "two spanning the largest area; the narrowphase's contacts stay as they are; a pair with a body of a shape\n"
			 "set_shape_manifold_reduction turned off keeps its manifolds; with the contact count on the host or the\n"
			 "device; reduction_cells, 1..8: the normal directions, a cube map face's cells a side, 4 ~22 degrees),\n"
			 "friction_anchors (off by default:\n"
			 "the push sweeps' friction also pulls back, as a spring of contact_hertz and contact_damping_ratio on\n"
			 "top of its usual impulse, the slip of each manifold's material points at its friction centre and the\n"
			 "twist about its normal, measured from the bodies' poses and carried from step to step\n"
			 "while the contact sticks, so that a part held inside the friction cone does not creep - without them\n"
			 "it creeps outward in a turning hand by about r w^2 dt / 2 a second, whatever the friction and grip;\n"
			 "past the cone the contact slides as before, dragging its anchor along). Ignores\n"
			 "iterations, baumgarte, slop, max_correction and split_impulse.\n"
			 "Joints are solved inside the substeps, interleaved with the contact sweeps (joint_hertz,\n"
			 "joint_damping_ratio; set_joint_coupling_iterations sets the sweeps); joints routed per joint\n"
			 "with set_joint_solver keep their own solvers.")
		.def("get_pgs", onDevice(&World::getPgs), "The PGS options as a dict.")
		.def("set_sort_contacts_for_determinism", onDevice(&World::setSortContactsForDeterminism), py::arg("sort"),
			 "Sorting makes runs reproducible; turning it off is faster.")
		.def("set_angular_damping", onDevice(&World::setAngularDamping), py::arg("damping"),
			 "Angular velocity is multiplied by this once per step.\n"
			 "The default is the original's hardcoded 0.99, which is far stronger\n"
			 "than it looks: at 240 Hz it removes 91% of a body's spin every second,\n"
			 "so a ball rolling down a slope settles at a low terminal speed instead\n"
			 "of accelerating. Pass 1.0 for no damping.")
		.def_property_readonly("angular_damping", onDevice(&World::getAngularDamping))
		.def("set_batching_mode", onDevice(&World::setBatchingMode), py::arg("mode"),
			 "Shared GPU contact/joint batching: 'parallel' (default), 'serial' or 'legacy'.")
        .def("create_distance_constraint", onDevice(&World::createDistanceConstraint),
             py::arg("body_a"), py::arg("body_b"), py::arg("rest_length"), py::arg("breaking_threshold") = 1e30f,
             "Constrain body-centre distance without constraining rotation: a rigid PGS soft distance joint, assigned to\n"
             "'pgs' (solved under every world solver).")
		.def("create_point2point_constraint", onDevice(&World::createPoint2PointConstraint),
			 py::arg("body_a"), py::arg("body_b"), py::arg("pivot_in_a"), py::arg("pivot_in_b"),
			 py::arg("breaking_threshold") = 1e30f,
			 "Create a point-to-point constraint and return its uid.\n"
			 "\n"
			 "This rebuilds the solver's row layout, so create it once -\n"
			 "on mouse-down for a pick - and then move it with\n"
			 "set_constraint_pivot_b rather than recreating it.")
        .def("create_slider_constraint", onDevice(&World::createSliderConstraint),
             py::arg("body_a"), py::arg("body_b"), py::arg("pivot_in_a"), py::arg("pivot_in_b"),
             py::arg("axis_in_a"), py::arg("breaking_threshold") = 1e30f,
             "Prismatic rail: preserves initial relative orientation, allows translation along A's local axis. No hard travel stops.")
        .def("set_slider_motors", onDevice(&World::setSliderMotors),
             py::arg("uids"), py::arg("target_positions"), py::arg("target_velocities"),
             py::arg("position_gain") = .1f, py::arg("max_force") = 10.f, py::arg("enabled") = true,
             "Force-limited prismatic servos: displacement in metres, velocity in m/s, force in newtons.")
		.def("create_hinge_constraint", onDevice(&World::createHingeConstraint), py::arg("body_a"), py::arg("body_b"),
			 py::arg("pivot_in_a"), py::arg("pivot_in_b"), py::arg("axis_in_a"), py::arg("axis_in_b"),
			 py::arg("breaking_threshold") = 1e30f,
			 "Create a hinge constraint and return its uid.\n"
			 "Pivots and axes are in each body's own local frame. The hinge holds\n"
			 "the pivots together and keeps the two axes parallel, leaving rotation\n"
			 "about the axis free - so give axes that are already parallel in the\n"
			 "world, the solver corrects drift rather than assembling the joint.\n"
			 "Like the other constraints this rebuilds the solver's row layout, so\n"
			 "create them during setup rather than per frame.")
		.def("create_fixed_constraint", onDevice(&World::createFixedConstraint), py::arg("body_a"), py::arg("body_b"),
			 py::arg("pivot_in_a"), py::arg("pivot_in_b"), py::arg("rel_target_ab"),
			 py::arg("breaking_threshold") = 1e30f,
			 "Create a fixed constraint and return its uid.\n"
			 "rel_target_ab is the relative orientation to hold, as a quaternion\n"
			 "(x, y, z, w): quat_a * inverse(quat_b) in the pose being frozen.")
		.def("set_constraint_pivot_b", onDevice(&World::setConstraintPivotB), py::arg("uid"), py::arg("pivot_in_b"),
			 "Move an existing constraint's anchor on body B. Updates the one\n"
			 "constraint in place: no topology rebuild, no full re-upload.")
		.def("start_pick", onDevice(&World::startPick),
			 py::arg("ray_origin"), py::arg("ray_dir"), py::arg("max_dist") = 2000.f, py::arg("anchor_body") = -1,
			 "Start constraint-based mouse picking from a ray. Returns hit distance (float) or None.")
		.def("drag_pick", onDevice(&World::dragPick),
			 py::arg("ray_origin"), py::arg("ray_dir"), py::arg("hit_dist"),
			 "Update the active pick constraint target along the cursor ray in place.")
		.def("stop_pick", onDevice(&World::stopPick),
			 "Release the active pick constraint.")
		.def("get_pick_segment", onDevice(&World::getPickSegment),
			 "Return (world_point_on_body, target_point) for the active pick tether, or None.")
		.def_property_readonly("picked_body", onDevice(&World::getPickedBody),
			 "Body index of the currently picked body, or -1.")
        .def("set_point_joint_spring", onDevice(&World::setPointJointSpring), py::arg("uid"),
             py::arg("stiffness"), py::arg("damping"),
             "Make a point joint an implicit spring (N/m, N*s/m), solved by PGS under every world solver (the\n"
             "joint is assigned to 'pgs' if it has no solver; 'dvi' is refused). Its frequency and damping ratio\n"
             "are those of the bodies' reduced mass. Zero stiffness restores a hard joint.")
        .def("set_joint_softness", onDevice(&World::setJointSoftness), py::arg("uid"), py::arg("hertz"),
             py::arg("damping_ratio") = 1.f,
             "A PGS joint's own softness in the soft step's push pass, in place of set_pgs' joint_hertz and\n"
             "joint_damping_ratio (capped at a quarter of the sub-step rate as they are; the relax pass stays rigid\n"
             "for every joint): a mouse joint soft while the joints it pushes against stay stiff. hertz 0 restores\n"
             "the world's. Returns False for an unknown uid.")
        .def("set_joint_dissipation", onDevice(&World::setJointDissipation), py::arg("uid"),
             py::arg("damping") = 0.f, py::arg("friction") = 0.f,
             "Angular dissipation of a point joint: viscous damping (N*m*s/rad) and Coulomb friction torque\n"
             "(N*m) on the bodies' relative rotation, solved like the PGS soft step's contacts (damping as an\n"
             "implicit zero-stiffness soft constraint, friction as a rigid block clamped to friction*h).\n"
             "PGS joints solve it with their anchor rows. DVI joints keep their anchor rows in DVI and get a\n"
             "soft-step group for these angular rows, coupled by the joint coupling sweeps (PGS manifold\n"
             "contacts required). Zeros restore a free ball joint.")
		.def("set_constraint_enabled", onDevice(&World::setConstraintEnabled), py::arg("uid"), py::arg("enabled"),
			 "Turn a constraint off (or back on) without removing it.\n"
			 "remove_constraint() rewrites the whole constraint array and redoes the\n"
			 "row layout. Disabling does not change the constraint *set*, so the\n"
			 "row count and row offsets stay as they were and only this\n"
			 "one constraint is uploaded - nothing reallocates, so it is cheap enough\n"
			 "to flip every frame. Returns False if no constraint has that uid.")
		.def("set_joint_solver", onDevice(&World::setJointSolver), py::arg("uid"), py::arg("solver"), py::arg("iterations") = 4,
			 "Assign a joint to 'dvi' or 'pgs'; 'default' clears its override. Supports all built-in world solvers.\n"
			 "PGS joints with equal iteration budgets share a batch; DVI uses set_dvi settings.\n"
			 "Routed joints are solved by step()/solve_and_integrate(), with bidirectional coupling sweeps.\n"
			 "Distance joints and point-joint springs are PGS only ('dvi' is refused).\n"
			 "Returns False for an unknown UID. DVI ignores the PGS iteration budget.")
		.def("get_joint_solver", onDevice(&World::getJointSolver), py::arg("uid"),
			 "Return the joint's solver override and PGS iteration budget (0 for DVI).")
		.def("set_joint_coupling_iterations", onDevice(&World::setJointCouplingIterations), py::arg("iterations"),
			 "Set mixed solver coupling sweeps (default 4). Each sweep replaces each batch's impulse response.\n"
			 "The PGS manifold model uses this budget in each substep's push/relax phases and final restitution.\n"
			 "Forces and poses advance once per step (once per substep for the manifold model), independent of sweeps.")
		.def("get_joint_coupling_iterations", onDevice(&World::getJointCouplingIterations))
        .def("set_hinge_motors", onDevice(&World::setHingeMotors),
             py::arg("uids"), py::arg("target_positions"), py::arg("target_velocities"),
             py::arg("position_gain") = 0.1f, py::arg("max_torque") = 1.f, py::arg("enabled") = true,
             "Batch hinge servos: angle (rad) relative to the creation pose, velocity (rad/s),\n"
             "position ERP and torque limit (N m). Call solve_joints(dt) with the actual step.\n"
             "Motor rows are solved together with the structural hinge rows; disabling is in-place.")
		.def("remove_constraint", onDevice(&World::removeConstraint), py::arg("uid"))
		.def("write_all_instances_to_gpu", onDevice(&World::writeAllInstancesToGpu),
			 "Upload the host-side AABBs and constraints. Needed after creating a\n"
			 "constraint, which only records it on the host.")
		.def("raycast_batch_device", onDevice(&World::raycastBatchDevice),
			 py::arg("rays_ptr"), py::arg("hits_ptr"), py::arg("num_rays"),
			 "raycast_batch with the rays and hit results already in device memory.\n"
			 "\n"
			 "`rays_ptr` is num_rays b4_RayInfo and `hits_ptr` num_rays b4_RayHit -\n"
			 "see struct_layout for both. The caller owns the buffers and must have\n"
			 "initialised every hit's hitFraction to 1.0 and hitBody to -1, which is\n"
			 "what marks a miss, and its fourth int (hitResult2, a body the ray skips)\n"
			 "to -1: left 0, the ray passes through body 0.\n"
			 "\n"
			 "Use this when the rays are produced on the GPU anyway: a 640x480 depth\n"
			 "image is ~10 MB of rays up and ~15 MB of hits back, and this moves\n"
			 "neither.")
		.def("raycast_batch", onDevice(&World::raycastBatch), py::arg("ray_from"), py::arg("ray_to"),
			 "Cast N rays at once. ray_from and ray_to are (N, 3) float arrays.\n"
			 "\n"
			 "Returns (body, fraction, point, normal) as numpy arrays of shape\n"
			 "(N,), (N,), (N, 3), (N, 3). `body` is -1 and `fraction` 1.0 where a\n"
			 "ray hit nothing, so a depth image is just\n"
			 "    depth = fraction * ray_length\n"
			 "\n"
			 "This is the call to use for anything more than a single pick: the\n"
			 "pipeline builds its ray BVH once per call and traverses every ray in\n"
			 "parallel, so a Python loop over raycast() pays that per ray.")
		.def("raycast", onDevice(&World::raycast), py::arg("ray_from"), py::arg("ray_to"),
			 "Cast one ray against the scene.\n"
			 "\n"
			 "Returns None if nothing was hit, otherwise\n"
			 "  {body, fraction, point, normal}\n"
			 "with `body` the index passed to add_body and `fraction` where along\n"
			 "ray_from -> ray_to the hit is.")
		.def("set_track_active_bodies", onDevice(&World::setTrackActiveBodies), py::arg("enabled"),
			 "Only the bodies that can move in the broadphase, the AABBs and the solver's passes over\n"
			 "bodies (with broadphase='lbvh', on by default; B4_ACTIVE_BODIES=0 turns it off).\n"
			 "\n"
			 "Static bodies (inverse mass 0) that stay where they are - frozen ones too, as TearUp's\n"
			 "voxels - get no new AABB, no pairs among themselves and no integration: they are in a\n"
			 "static BVH, built again only when bodies the application moved pile up; the others in a\n"
			 "BVH of their own, built every step. Returns whether it is on (not with 'sap').")
		.def_property_readonly("active_bodies", onDevice(&World::activeBodies),
			 "The last step's counts: {tracking, listed (bodies that could move), dynamic, parked\n"
			 "(static bodies away from where the static BVH has them), static_bvh_builds}. A step keeps\n"
			 "them on the device; this reads them back (it waits for the step).")
		.def("set_use_cuda_graph", onDevice(&World::setUseCudaGraph), py::arg("enabled"),
			 "Replay the solve + integrate tail of each step from a CUDA graph.\n"
			 "\n"
			 "That tail is the only part of a step with no device-to-host copies in\n"
			 "it, and it holds most of the launches - batching, two sorts and 64\n"
			 "solver launches. The region is re-captured every step and fed to\n"
			 "cudaGraphExecUpdate, so launch dimensions are still free to change\n"
			 "with the contact count. Off by default.")
		.def("get_use_cuda_graph", onDevice(&World::getUseCudaGraph))
		.def("set_device_only_counts", onDevice(&World::setDeviceOnlyCounts), py::arg("enabled"),
			 "Every step's narrowphase as wide as its capacities, with no count read back, so that a caller\n"
			 "can capture world.step into a CUDA graph of its own (a step it captures does so by itself; the\n"
			 "first step with this on allocates what the captured ones need). Off by default.")
		.def("cuda_graph_stats", onDevice(&World::cudaGraphStats),
			 "{captures, instantiations, fallbacks}. In steady state only captures\n"
			 "should grow: an instantiation means the launch sequence changed, a\n"
			 "fallback means the region could not be captured at all.")
		.def("set_batch_cell_size", onDevice(&World::setBatchCellSize), py::arg("cell_size"),
			 "Edge length of the spatial cells the solver batches constraints into\n"
			 "(default 6, as in b4_OpenCL), shared by contacts and joints.\n"
			 "\n"
			 "This is what sets the solver's parallelism: the solve kernel runs one\n"
			 "work group per *occupied* cell, so what matters is how many cells the\n"
			 "scene covers rather than how many the grid has. Smaller cells spread\n"
			 "the same constraints over more work groups. It must be at least the\n"
			 "largest dynamic body's extent - cells solved in the same pass are two\n"
			 "apart, and a contacting body reaching across that distance is a race:\n"
			 "finalize() raises ValueError if a dynamic body is larger, and so does\n"
			 "this after finalize(). Long joints use a separate GPU-batched overflow\n"
			 "pass automatically.")
		.def("set_solver_grid_dimensions", onDevice(&World::setSolverGridDimensions), py::arg("dimensions"),
			 "Set the shared contact/joint grid [x,y,z]. Powers of two >=2; at most 65536 cells. Invalidates captured solve graphs.")
		.def("get_solver_grid_dimensions", onDevice(&World::getSolverGridDimensions))
		.def("synchronize", onDevice(&World::synchronize), py::call_guard<py::gil_scoped_release>(), "Wait for this world's CUDA stream, e.g. for timing.")
		.def("get_batch_cell_size", onDevice(&World::getBatchCellSize))
		.def("set_num_solver_iterations", onDevice(&World::setNumSolverIterations), py::arg("iterations"),
			 "Gauss-Seidel iterations per step (4 in the original). Tall stacks need\n"
			 "roughly as many iterations as they are boxes deep to carry their load.")

		.def("set_render_links", onDevice(&World::setRenderLinks), py::arg("bodies"), py::arg("local_positions"),
			 py::arg("local_orientations"),
			 py::arg("slots") = py::none(),
			 "Render instances that follow a body at a fixed local offset (a compound's children, drawn as\n"
			 "plain box/sphere instances: no baked mesh). One row per instance, in registration order. slots (N,)\n"
			 "gives each link's instance (relative to first_instance) instead of its row, for the links of a scene\n"
			 "split across worlds.")
		.def("sync_linked_transforms_to_vbo", onDevice(&World::syncLinkedTransformsToVbo), py::arg("positions_ptr"),
			 py::arg("orientations_ptr"), py::arg("first_instance"),
			 "Writes the set_render_links() instances' world transforms (body * local offset) into a\n"
			 "CUDA-mapped instance buffer, on the GPU. Link i lands on instance first_instance + i.")
		.def("color_solver_cells_to_vbo", onDevice(&World::colorSolverCellsToVbo), py::arg("colors_ptr"),
			 py::arg("mode") = "cell", py::arg("first_instance") = 0,
			 "Colour a CUDA-mapped VBO by body-centre solver cells ('cell') or checkerboard passes ('batch'). Static bodies are grey.")
		.def("sync_transforms_indexed", onDevice(&World::syncTransformsIndexed), py::arg("slots_ptr"),
			 py::arg("positions_ptr"), py::arg("orientations_ptr"), py::arg("base") = 0,
			 "Body i is written to slot slots[i] (an int per body, negative: skipped) of the float4 position and\n"
			 "orientation arrays at base + slot. Device pointers; for scenes split across several worlds.")
		.def("sync_transforms_to_vbo", onDevice(&World::syncTransformsToVbo), py::arg("positions_ptr"),
			 py::arg("orientations_ptr"), py::arg("first_instance") = 0, py::arg("num_bodies") = -1,
			 "Writes world transforms into a CUDA-mapped OpenGL instance buffer, on the GPU.\n"
			 "positions_ptr/orientations_ptr are device addresses, e.g. from\n"
			 "TinyOpenGL3App.cuda_map_vbo(). Body i lands on instance first_instance + i.")

		.def_property_readonly("num_bodies", onDevice(&World::getNumBodies))
		.def_property_readonly("num_contacts", onDevice(&World::getNumContacts))
		.def("body_angle_z", onDevice(&World::bodyAngleZ), py::arg("body"),
			 "Measure Z rotation in CUDA; read back only the diagnostic scalar, never body poses.")
		.def("body_point_to_local", onDevice(&World::bodyPointToLocal), py::arg("body"), py::arg("point"),
			 "Transform a picking point in CUDA; read back only the local point, never body poses.")
		.def("get_positions", onDevice(&World::getPositions),
			 "Body positions as a flat [x,y,z,...] list. Copies device-to-host; for debugging.")
		.def("get_orientations", onDevice(&World::getOrientations),
			 "Body quaternions as a flat [x,y,z,w,...] list. Copies device-to-host; for debugging.")
		.def("get_linear_velocities", onDevice(&World::getLinearVelocities),
			 "Body linear velocities (m/s, world frame) as a flat [x,y,z,...] list. Copies device-to-host;\n"
			 "for debugging.")
		.def("get_angular_velocities", onDevice(&World::getAngularVelocities),
			 "Body angular velocities (rad/s, world frame) as a flat [x,y,z,...] list. Copies device-to-host;\n"
			 "for debugging.")
		.def("get_body_states", onDevice(&World::getBodyStates),
			 "Every body's position, quaternion (x,y,z,w), linear velocity and angular velocity, world frame,\n"
			 "as a [num_bodies, 13] float32 array from one device-to-host copy. For recording, not rendering.")
		.def("set_body_states_device", onDevice(&World::setBodyStatesDevice), py::arg("states_ptr"), py::arg("first"),
			 py::arg("count"),
			 "Write `count` bodies' states, from body `first` on, out of a contiguous [count, 13] float32 device array\n"
			 "laid out as get_body_states() returns it, device to device. For a learned simulator to drive the\n"
			 "renderer or hand a state to the solver. Synchronize the array's stream first.")
		.def("set_body_states", onDevice(&World::setBodyStates), py::arg("states"), py::arg("first") = 0,
			 "As set_body_states_device, from a host [count, 13] array.");
	bindWarmStarts(m);  //	NativeWorld.get_warm_starts / set_warm_starts (warmstart_bindings.cpp)

	//	World(..., device="cpu" | "cuda" | N | [N, M]): the front end over this engine's NativeWorld and the other
	//	engine's, and SplitWorld, a scene across several GPUs - run in the module's namespace once everything above
	//	is bound (world_split.py, world_frontend.py, compiled in).
	//	_module: the front end's own module (weakly). sys.modules[__name__] need not be this module: a module loaded
	//	from a path (importlib.util.module_from_spec) is not registered, and another metamorphysics may be.
	bindSplitStep(m);
#ifdef MMP_VERSION_STRING
	m.attr("__version__") = MMP_VERSION_STRING;
#endif
#ifdef B4_VERSION_STRING
	m.attr("__bullet4_version__") = B4_VERSION_STRING;
#endif
	m.attr("_module") = py::module_::import("weakref").attr("ref")(m);
	py::exec(kWorldSplit, m.attr("__dict__"));
	py::exec(kWorldFrontend, m.attr("__dict__"));
#ifndef B4_CPU
	initKernelSwitchFromEnvironment(m);  //	(B4_CPU_KERNELS, B4_KERNEL_SWITCH: after World, which loads the CPU engine)
#endif
}

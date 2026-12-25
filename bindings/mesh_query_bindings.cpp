//	metamorphysics.MeshQuery: batched overlap, distance and ray queries against a static triangle mesh (and convex
//	obstacles), src/Metamorphysics/NarrowphaseCollision/b4_MeshQueryCUDA.h.
#include "bullet4/narrowphase/mesh_query_cuda.h"
#include "tiny_obj_loader.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace
{
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

py::tuple loadObjMesh(const std::filesystem::path& path)
{
	bt_tinyobj::mesh_t mesh;
	{
		py::gil_scoped_release release;
		std::ifstream input(path, std::ios::binary);
		if (!input) throw std::invalid_argument("Cannot open OBJ file: " + path.string());
		mesh = bt_tinyobj::LoadObj(input);
	}
	const auto n = static_cast<py::ssize_t>(mesh.vertices.size() / 3);
	const auto m = static_cast<py::ssize_t>(mesh.indices.size() / 3);
	py::array_t<float> vertices({n, py::ssize_t(3)});
	py::array_t<int> faces({m, py::ssize_t(3)});
	std::copy(mesh.vertices.begin(), mesh.vertices.end(), vertices.mutable_data());
	std::copy(mesh.indices.begin(), mesh.indices.end(), faces.mutable_data());
	return py::make_tuple(vertices, faces);
}

//	Makes a device current for its lifetime (-1: leaves the current one).
struct Scope
{
	int previous = -1;
	explicit Scope(int device)
	{
		if (device < 0) return;
		cudaGetDevice(&previous);
		if (previous == device)
			previous = -1;
		else
			cudaSetDevice(device);
	}
	~Scope()
	{
		if (previous >= 0) cudaSetDevice(previous);
	}
};

struct Scratch
{
	void* ptr = nullptr;
	size_t size = 0;
	~Scratch() { release(); }
	void release()
	{
		if (ptr) cudaFree(ptr);
		ptr = nullptr;
		size = 0;
	}
	void* reserve(size_t bytes)
	{
		bytes = std::max<size_t>(bytes, 16);
		if (bytes > size)
		{
			release();
			if (cudaMalloc(&ptr, bytes) != cudaSuccess) throw std::runtime_error("MeshQuery: cudaMalloc failed");
			size = bytes;
		}
		return ptr;
	}
	void* upload(const void* data, size_t bytes)
	{
		void* p = reserve(bytes);
		if (bytes && cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			throw std::runtime_error("MeshQuery: upload failed");
		return p;
	}
};

void download(void* host, const void* device, size_t bytes)
{
	if (bytes && cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
		throw std::runtime_error(std::string("MeshQuery: ") + cudaGetErrorString(cudaGetLastError()));
}

//	Poses as 4x4 row-major floats: (n, 4, 4), (n, 3, 4) or (n, 7) position and quaternion (x, y, z, w); (4, 4), (3, 4)
//	or (7,) for one.
std::vector<float> poseMatrices(py::handle obj, ssize_t* count)
{
	FloatArray a = FloatArray::ensure(obj);
	if (!a) throw std::invalid_argument("poses must be an array");
	const bool one = (a.ndim() == 2 && (a.shape(0) == 4 || a.shape(0) == 3) && a.shape(1) == 4) || (a.ndim() == 1 && a.shape(0) == 7);
	const ssize_t n = one ? 1 : (a.ndim() >= 1 ? a.shape(0) : 0);
	const bool matrix = one ? a.ndim() == 2 : (a.ndim() == 3 && (a.shape(1) == 4 || a.shape(1) == 3) && a.shape(2) == 4);
	const bool quat = one ? a.ndim() == 1 : (a.ndim() == 2 && a.shape(1) == 7);
	if (!matrix && !quat) throw std::invalid_argument("poses must be (n, 4, 4), (n, 3, 4) or (n, 7) (position, quaternion x y z w)");
	std::vector<float> out(16 * (size_t)n);
	const float* p = a.data();
	const int rows = matrix ? (int)a.shape(a.ndim() - 2) : 0;
	for (ssize_t i = 0; i < n; i++)
	{
		float* m = &out[16 * (size_t)i];
		if (matrix)
		{
			const float* s = p + (size_t)rows * 4 * i;
			for (int k = 0; k < 12; k++) m[k] = s[k];
		}
		else
		{
			const float* s = p + 7 * i;
			float x = s[3], y = s[4], z = s[5], w = s[6];
			const float len = std::sqrt(x * x + y * y + z * z + w * w);
			if (!(len > 0.f)) throw std::invalid_argument("a quaternion must not be zero");
			x /= len, y /= len, z /= len, w /= len;
			const float r[12] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),	   2 * (x * z + w * y),		s[0],
								 2 * (x * y + w * z),	  1 - 2 * (x * x + z * z), 2 * (y * z - w * x),		s[1],
								 2 * (x * z - w * y),	  2 * (y * z + w * x),	   1 - 2 * (x * x + y * y), s[2]};
			for (int k = 0; k < 12; k++) m[k] = r[k];
		}
		m[12] = m[13] = m[14] = 0.f;
		m[15] = 1.f;
		for (int k = 0; k < 12; k++)
			if (!std::isfinite(m[k])) throw std::invalid_argument("poses must be finite");
	}
	*count = n;
	return out;
}

//	Points as (n, 3).
FloatArray points3(py::handle obj, const char* what)
{
	FloatArray a = FloatArray::ensure(obj);
	if (!a || a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument(std::string(what) + " must be (n, 3)");
	return a;
}

class MeshQuery
{
public:
	MeshQuery(py::handle vertices, py::handle triangles, int device) : m_device(device)
	{
		int count = 0;
		if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw std::runtime_error("no CUDA device");
		if (device < -1 || device >= count) throw std::invalid_argument("device must be -1 (the current one) or 0.." + std::to_string(count - 1));
		if (device < 0) cudaGetDevice(&m_device);
		FloatArray v = points3(vertices, "vertices");
		IntArray t = IntArray::ensure(triangles);
		if (!t || !(t.ndim() == 2 && t.shape(1) == 3) && !(t.ndim() == 1 && t.shape(0) == 0))
			throw std::invalid_argument("triangles must be (m, 3) vertex indices");
		Scope scope(m_device);
		m_query = std::make_unique<b4_MeshQueryCUDA>(v.data(), (int)v.shape(0), t.data(), t.ndim() == 2 ? (int)t.shape(0) : 0);
	}
	~MeshQuery()
	{
		Scope scope(m_device);
		m_query.reset();
		for (Scratch* s : {&m_a, &m_b, &m_c, &m_d, &m_e, &m_f}) s->release();
	}

	int device() const { return m_device; }
	b4_MeshQueryCUDA& q() { return *m_query; }
	const b4_MeshQueryCUDA& q() const { return *m_query; }

	int addObstacle(py::handle points, py::handle pose)
	{
		FloatArray p = points3(points, "points");
		std::vector<float> m;
		if (!pose.is_none())
		{
			ssize_t n = 0;
			m = poseMatrices(pose, &n);
			if (n != 1) throw std::invalid_argument("pose must be one pose");
		}
		Scope scope(m_device);
		return m_query->addObstacle(p.data(), (int)p.shape(0), m.empty() ? nullptr : m.data());
	}

	int addHull(py::handle points)
	{
		FloatArray p = points3(points, "points");
		Scope scope(m_device);
		return m_query->addHull(p.data(), (int)p.shape(0));
	}

	int addGroup(py::handle hulls, py::handle poses)
	{
		IntArray h = IntArray::ensure(hulls);
		if (!h || h.ndim() != 1) throw std::invalid_argument("hulls must be a list of hull indices");
		std::vector<float> m;
		if (!poses.is_none())
		{
			ssize_t n = 0;
			m = poseMatrices(poses, &n);
			if (n != h.shape(0)) throw std::invalid_argument("one pose per hull");
			//	(4x4 -> the 3x4 rows addGroup takes)
			std::vector<float> rows(12 * (size_t)n);
			for (ssize_t i = 0; i < n; i++)
				for (int k = 0; k < 12; k++) rows[12 * i + k] = m[16 * i + k];
			m.swap(rows);
		}
		Scope scope(m_device);
		return m_query->addGroup(h.data(), m.empty() ? nullptr : m.data(), (int)h.shape(0));
	}

	//	The groups as n indices (one index: every query's).
	std::vector<int> groupIndices(py::handle groups, ssize_t n)
	{
		IntArray g = IntArray::ensure(groups);
		if (!g) throw std::invalid_argument("groups must be group indices");
		const bool one = g.ndim() == 0 || (g.ndim() == 1 && g.shape(0) == 1 && n != 1);
		if (!one && (g.ndim() != 1 || g.shape(0) != n)) throw std::invalid_argument("groups must be (n,), one per pose, or one index");
		std::vector<int> out = one ? std::vector<int>((size_t)n, g.data()[0]) : std::vector<int>(g.data(), g.data() + n);
		for (size_t i = 0; i < (one ? std::min<size_t>(1, out.size()) : out.size()); i++)
			if (out[i] < 0 || out[i] >= m_query->numGroups()) throw std::out_of_range("group index out of range");
		return out;
	}

	py::array_t<bool> overlap(py::handle groups, py::handle poses, float margin)
	{
		ssize_t n = 0;
		std::vector<float> m = poseMatrices(poses, &n);
		std::vector<int> g = groupIndices(groups, n);
		std::vector<int> hits((size_t)n);
		{
			py::gil_scoped_release release;
			Scope scope(m_device);
			auto* gGpu = static_cast<const int*>(m_a.upload(g.data(), sizeof(int) * g.size()));
			auto* pGpu = static_cast<const float*>(m_b.upload(m.data(), sizeof(float) * m.size()));
			auto* out = static_cast<int*>(m_c.reserve(sizeof(int) * (size_t)n));
			m_query->overlap((int)n, gGpu, pGpu, margin, out, 0);
			download(hits.data(), out, sizeof(int) * (size_t)n);
		}
		py::array_t<bool> result(n);
		bool* r = result.mutable_data();
		for (ssize_t i = 0; i < n; i++) r[i] = hits[i] != 0;
		return result;
	}

	FloatArray distance(py::handle groups, py::handle poses, float maxDistance)
	{
		ssize_t n = 0;
		std::vector<float> m = poseMatrices(poses, &n);
		std::vector<int> g = groupIndices(groups, n);
		FloatArray result(n);
		float* r = result.mutable_data();
		{
			py::gil_scoped_release release;
			Scope scope(m_device);
			auto* gGpu = static_cast<const int*>(m_a.upload(g.data(), sizeof(int) * g.size()));
			auto* pGpu = static_cast<const float*>(m_b.upload(m.data(), sizeof(float) * m.size()));
			auto* out = static_cast<float*>(m_c.reserve(sizeof(float) * (size_t)n));
			m_query->distance((int)n, gGpu, pGpu, maxDistance, out, 0);
			download(r, out, sizeof(float) * (size_t)n);
		}
		return result;
	}

	py::dict raycast(py::handle origins, py::handle directions, py::handle maxDistance, int maxHits, float mergeDistance,
					 bool count, bool normals, bool points)
	{
		FloatArray o = points3(origins, "origins"), d = points3(directions, "directions");
		const ssize_t n = o.shape(0);
		if (d.shape(0) != n) throw std::invalid_argument("one direction per origin");
		if (maxHits < 1 || maxHits > b4_MeshQueryCUDA::maxRayHits())
			throw std::invalid_argument("max_hits must be 1.." + std::to_string(b4_MeshQueryCUDA::maxRayHits()));
		FloatArray reach = FloatArray::ensure(maxDistance);
		if (!reach || !(reach.ndim() == 0 || (reach.ndim() == 1 && reach.shape(0) == n)))
			throw std::invalid_argument("max_distance must be a number or one per ray");
		const bool perRay = reach.ndim() == 1;
		const size_t hits = (size_t)n * maxHits;
		FloatArray distances({n, (ssize_t)maxHits});
		IntArray triangles({n, (ssize_t)maxHits});
		IntArray counts(count ? n : 0);
		FloatArray normalArray(std::vector<ssize_t>{normals ? n : 0, (ssize_t)maxHits, 3});
		FloatArray pointArray(std::vector<ssize_t>{points ? n : 0, (ssize_t)maxHits, 3});
		{
			py::gil_scoped_release release;
			Scope scope(m_device);
			auto* oGpu = static_cast<const float*>(m_a.upload(o.data(), sizeof(float) * 3 * (size_t)n));
			auto* dGpu = static_cast<const float*>(m_b.upload(d.data(), sizeof(float) * 3 * (size_t)n));
			auto* rGpu = perRay ? static_cast<const float*>(m_c.upload(reach.data(), sizeof(float) * (size_t)n)) : nullptr;
			//	(one block for all the outputs)
			const size_t bytes = (sizeof(float) + sizeof(int)) * hits + (count ? sizeof(int) * (size_t)n : 0) +
								 (normals ? 3 * sizeof(float) * hits : 0) + (points ? 3 * sizeof(float) * hits : 0);
			char* out = static_cast<char*>(m_d.reserve(bytes));
			auto* tOut = reinterpret_cast<float*>(out);
			auto* iOut = reinterpret_cast<int*>(out + sizeof(float) * hits);
			char* next = out + (sizeof(float) + sizeof(int)) * hits;
			int* cOut = nullptr;
			float *nOut = nullptr, *pOut = nullptr;
			if (count) cOut = reinterpret_cast<int*>(next), next += sizeof(int) * (size_t)n;
			if (normals) nOut = reinterpret_cast<float*>(next), next += 3 * sizeof(float) * hits;
			if (points) pOut = reinterpret_cast<float*>(next);
			m_query->raycast((int)n, oGpu, dGpu, rGpu, perRay ? 0.f : reach.data()[0], maxHits, mergeDistance, tOut, iOut,
							 cOut, nOut, pOut, 0);
			download(distances.mutable_data(), tOut, sizeof(float) * hits);
			download(triangles.mutable_data(), iOut, sizeof(int) * hits);
			if (count) download(counts.mutable_data(), cOut, sizeof(int) * (size_t)n);
			if (normals) download(normalArray.mutable_data(), nOut, 3 * sizeof(float) * hits);
			if (points) download(pointArray.mutable_data(), pOut, 3 * sizeof(float) * hits);
		}
		py::dict r("distance"_a = distances, "triangle"_a = triangles);
		if (count) r["count"] = counts;
		if (normals) r["normal"] = normalArray;
		if (points) r["point"] = pointArray;
		return r;
	}

private:
	int m_device = 0;
	std::unique_ptr<b4_MeshQueryCUDA> m_query;
	Scratch m_a, m_b, m_c, m_d, m_e, m_f;
};

template <class T>
T* pointer(std::uintptr_t p)
{
	return reinterpret_cast<T*>(p);
}
}  // namespace

void bindMeshQuery(py::module_& m)
{
	m.def("load_obj_mesh", &loadObjMesh, py::arg("path"),
		  "Read OBJ geometry as (vertices[N, 3] float32, triangles[M, 3] int32).\n"
		  "Indices are zero-based in original vertex order. Polygons use a triangle fan.\n"
		  "Materials, texture coordinates and normals are ignored.");
	const float inf = std::numeric_limits<float>::infinity();
	py::class_<MeshQuery>(m, "MeshQuery", py::module_local(),
						  "Batched queries against a static triangle mesh on the GPU, apart from any World\n"
						  "(src/Metamorphysics/NarrowphaseCollision/b4_MeshQueryCUDA.h): the mesh under a BVH built once,\n"
						  "then at once for many poses of groups of convex pieces, whether they touch it (overlap) or how\n"
						  "far they are from it (distance), and for many rays where they hit it (raycast).\n"
						  "\n"
						  "    q = MeshQuery(vertices, triangles, device=0)        # (v, 3) floats, (t, 3) indices\n"
						  "    pieces = [q.add_hull(pts) for pts in hull_points]    # convex pieces, (k, 3) each\n"
						  "    gripper = q.add_group(pieces)                        # pieces in one frame (poses: optional)\n"
						  "    hit = q.overlap(gripper, T)                          # (n,) bool, T: (n, 4, 4) or (n, 7)\n"
						  "\n"
						  "A piece touches the mesh when it crosses or touches a triangle (exact: MMP's GJK, no contact\n"
						  "points), so one wholly inside a closed mesh does not; add_obstacle adds solid convex obstacles.\n"
						  "Each query stops at its first touching piece. The *_device calls take device pointers (torch\n"
						  "tensors' data_ptr()) and run asynchronously on `stream` (0: the default stream).")
		.def(py::init<py::handle, py::handle, int>(), py::arg("vertices"), py::arg("triangles"), py::arg("device") = -1)
		.def_property_readonly("device", &MeshQuery::device)
		.def_property_readonly("num_triangles", [](const MeshQuery& s) { return s.q().numTriangles(); })
		.def_property_readonly("num_obstacles", [](const MeshQuery& s) { return s.q().numObstacles(); })
		.def_property_readonly("num_hulls", [](const MeshQuery& s) { return s.q().numHulls(); })
		.def_property_readonly("num_groups", [](const MeshQuery& s) { return s.q().numGroups(); })
		.def_property_readonly("num_nodes", [](const MeshQuery& s) { return s.q().numNodes(); }, "The BVH's nodes.")
		.def_property_readonly("device_bytes", [](const MeshQuery& s) { return s.q().deviceBytes(); },
							   "Device memory of the mesh, BVH and shapes (not the per-call buffers).")
		.def_property(
			"adaptive_order", [](const MeshQuery& s) { return s.q().adaptiveOrder(); },
			[](MeshQuery& s, bool on) { s.q().setAdaptiveOrder(on); },
			"Order each group's pieces by how often each decided a query, most first, after every call (default\n"
			"True): a query ends at its first touching piece, so the order sets the cost, not the answers. Calls on\n"
			"one MeshQuery must then not overlap on different streams.")
		.def_property_readonly_static("max_ray_hits", [](py::object) { return b4_MeshQueryCUDA::maxRayHits(); })
		.def("add_hull", &MeshQuery::addHull, py::arg("points"),
			 "A convex piece: (k, 3) points in its own frame (its convex hull; any points, no limit on faces).\n"
			 "Returns its index.")
		.def("add_group", &MeshQuery::addGroup, py::arg("hulls"), py::arg("poses") = py::none(),
			 "A group of pieces queried together: hull indices, each at a pose in the group's frame ((k, 4, 4),\n"
			 "(k, 3, 4) or (k, 7); None: all at its origin). Returns its index.")
		.def("add_obstacle", &MeshQuery::addObstacle, py::arg("points"), py::arg("pose") = py::none(),
			 "A static convex obstacle in the scene ((k, 3) points, placed by pose): solid, so a piece inside it\n"
			 "overlaps it. Rays do not see it. Rebuilds the BVH. Returns its primitive index (after the triangles).")
		.def("overlap", &MeshQuery::overlap, py::arg("groups"), py::arg("poses"), py::arg("margin") = 0.f,
			 "Per query: does group groups[i] at poses[i] ((n, 4, 4), (n, 3, 4) or (n, 7) position + quaternion\n"
			 "x y z w; the group's frame in the mesh's) touch the mesh, a piece within `margin` of it? groups:\n"
			 "(n,) or one index for all. Returns (n,) bool.")
		.def("distance", &MeshQuery::distance, py::arg("groups"), py::arg("poses"), py::arg("max_distance"),
			 "Per query: the smallest distance from the group's pieces to the mesh, 0 when touching, max_distance\n"
			 "when nothing is nearer. Returns (n,) float32.")
		.def("raycast", &MeshQuery::raycast, py::arg("origins"), py::arg("directions"), py::arg("max_distance") = inf,
			 py::arg("max_hits") = 1, py::arg("merge_distance") = 0.f, py::arg("count") = false, py::arg("normals") = false,
			 py::arg("points") = false,
			 "Rays from origins (n, 3) along directions (n, 3; any length) up to max_distance (a number or (n,)),\n"
			 "against the triangles: the max_hits (1..64) nearest hits of each, nearest first. Returns dict:\n"
			 "distance (n, max_hits) float32 along the unit direction, inf past the last hit; triangle (n, max_hits)\n"
			 "int32, -1 past the last; with normals=True normal (n, max_hits, 3), the triangle's unit normal (as its\n"
			 "corners turn); with points=True point (n, max_hits, 3), NaN past the last; with count=True count (n,),\n"
			 "all the hits within max_distance (may exceed max_hits; the whole ray is traversed then).\n"
			 "Watertight: a ray through an edge or vertex hits every triangle there - unless merge_distance > 0, when a\n"
			 "hit within it of one kept already is dropped (as re-casting from just past each hit, embree's way, does).")
		.def(
			"overlap_device",
			[](MeshQuery& s, std::uintptr_t groups, std::uintptr_t poses, int n, std::uintptr_t out, float margin,
			   std::uintptr_t stream) {
				py::gil_scoped_release release;
				Scope scope(s.device());
				s.q().overlap(n, pointer<const int>(groups), pointer<const float>(poses), margin, pointer<int>(out),
							  reinterpret_cast<cudaStream_t>(stream));
			},
			py::arg("groups_ptr"), py::arg("poses_ptr"), py::arg("num_queries"), py::arg("out_ptr"), py::arg("margin") = 0.f,
			py::arg("stream") = 0,
			"overlap on device data: int32 group indices (n,) (in range), float32 poses (n, 4, 4) row-major, int32\n"
			"out (n,) set to 1 / 0. Asynchronous on `stream`.")
		.def(
			"distance_device",
			[](MeshQuery& s, std::uintptr_t groups, std::uintptr_t poses, int n, std::uintptr_t out, float maxDistance,
			   std::uintptr_t stream) {
				py::gil_scoped_release release;
				Scope scope(s.device());
				s.q().distance(n, pointer<const int>(groups), pointer<const float>(poses), maxDistance, pointer<float>(out),
							   reinterpret_cast<cudaStream_t>(stream));
			},
			py::arg("groups_ptr"), py::arg("poses_ptr"), py::arg("num_queries"), py::arg("out_ptr"), py::arg("max_distance"),
			py::arg("stream") = 0, "distance on device data (as overlap_device), float32 out (n,).")
		.def(
			"raycast_device",
			[](MeshQuery& s, std::uintptr_t origins, std::uintptr_t directions, int n, std::uintptr_t distances,
			   std::uintptr_t triangles, std::uintptr_t counts, float maxDistance, std::uintptr_t maxDistances, int maxHits,
			   float mergeDistance, std::uintptr_t normals, std::uintptr_t points, std::uintptr_t stream) {
				py::gil_scoped_release release;
				Scope scope(s.device());
				s.q().raycast(n, pointer<const float>(origins), pointer<const float>(directions),
							  pointer<const float>(maxDistances), maxDistance, maxHits, mergeDistance, pointer<float>(distances),
							  pointer<int>(triangles), pointer<int>(counts), pointer<float>(normals), pointer<float>(points),
							  reinterpret_cast<cudaStream_t>(stream));
			},
			py::arg("origins_ptr"), py::arg("directions_ptr"), py::arg("num_rays"), py::arg("distances_ptr"),
			py::arg("triangles_ptr"), py::arg("counts_ptr") = 0, py::arg("max_distance") = inf,
			py::arg("max_distances_ptr") = 0, py::arg("max_hits") = 1, py::arg("merge_distance") = 0.f,
			py::arg("normals_ptr") = 0, py::arg("points_ptr") = 0, py::arg("stream") = 0,
			"raycast on device data: float32 origins and directions (n, 3); out float32 distances and int32\n"
			"triangles (n, max_hits), and if not 0 int32 counts (n,), float32 normals and points (n, max_hits, 3);\n"
			"max_distances_ptr: float32 (n,), or 0 for max_distance. Asynchronous on `stream`.");
}

//	metamorphysics.house_ants: the CUDA kernels of house_ants.py (b4_HouseAntsCUDA.h).
//
//	Each kernel takes the arguments of the Warp kernel of the same name in
//	house_ants.py, in the same order, so the script launches either with one
//	argument list: first the thread count, then the inputs - arrays as device
//	pointers - and last the CUDA stream.

#include <pybind11/pybind11.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "house_ants_cuda.h"

namespace py = pybind11;
using namespace b4_cuda::ants;
using ptr = std::uintptr_t;

namespace
{
template <class T>
T* P(ptr p)
{
	return reinterpret_cast<T*>(p);
}

cudaStream_t S(ptr stream) { return reinterpret_cast<cudaStream_t>(stream); }

void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string("house_ants: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

void bindHouseAnts(py::module_& parent)
{
	py::module_ m = parent.def_submodule("house_ants", "The CUDA kernels of house_ants.py.");

	const Constants c = constants();
	m.attr("constants") = py::dict(
		py::arg("SCALE") = c.scale, py::arg("TILE") = c.tile, py::arg("K_SPOTS") = c.kSpots,
		py::arg("EXIT") = c.exit, py::arg("BLOCK") = c.block, py::arg("NB") = c.nb, py::arg("REACH") = c.reach,
		py::arg("LOOKAHEAD") = c.lookahead, py::arg("FAR") = c.far, py::arg("STRIDE") = c.bodyStride,
		py::arg("Q") = c.bodyQuat, py::arg("V") = c.bodyLinVel, py::arg("W") = c.bodyAngVel,
		py::arg("M") = c.bodyInvMass);
	m.attr("HINGE_ROWS_BYTES") = c.hingeRowsBytes;

	// --- memory, ordered on the stream --------------------------------------------
	m.def("alloc", [](size_t bytes) {
		void* p = nullptr;
		check(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc");
		return reinterpret_cast<ptr>(p);
	});
	m.def("free", [](ptr p) { check(cudaFree(P<void>(p)), "cudaFree"); });
	m.def("memset", [](ptr p, int value, size_t bytes, ptr stream) {
		check(cudaMemsetAsync(P<void>(p), value, bytes, S(stream)), "cudaMemsetAsync");
	});
	m.def("upload", [](ptr p, py::buffer data, ptr stream) {
		py::buffer_info info = data.request();
		const size_t bytes = (size_t)info.size * (size_t)info.itemsize;
		check(cudaMemcpyAsync(P<void>(p), info.ptr, bytes, cudaMemcpyHostToDevice, S(stream)), "upload");
		check(cudaStreamSynchronize(S(stream)), "upload");
	});
	m.def("download", [](ptr p, size_t bytes, ptr stream) {
		std::string out(bytes, '\0');
		if (bytes)
		{
			check(cudaMemcpyAsync(&out[0], P<void>(p), bytes, cudaMemcpyDeviceToHost, S(stream)), "download");
			check(cudaStreamSynchronize(S(stream)), "download");
		}
		return py::bytes(out);
	});

	// --- kernels ----------------------------------------------------------------------
	m.def("relax_fields", [](int dim, ptr walkable, ptr cost, ptr src, ptr dst, ptr changed, ptr stream) {
		relaxFields(dim, P<int>(walkable), P<float>(cost), P<float>(src), P<float>(dst), P<int>(changed), S(stream));
	});
	m.def("pd_motors", [](int n, ptr data, ptr parents, ptr children, ptr axes, ptr refs, ptr moments, ptr targets,
						  ptr velocities, float dt, float kp, float kd, float limit, ptr stream) {
		pdMotors(n, P<float>(data), P<int>(parents), P<int>(children), P<float>(axes), P<float>(refs),
				 P<float>(moments), P<float>(targets), P<float>(velocities), dt, kp, kd, limit, S(stream));
	});
	m.def("mover_bounds", [](int n, ptr aabbs, int first, ptr lowers, ptr uppers, ptr stream) {
		moverBounds(n, P<float>(aabbs), first, P<float>(lowers), P<float>(uppers), S(stream));
	});
	m.def("count_pairs", [](int n, int first, ptr statics, ptr movers, ptr lowers, ptr uppers, ptr owners,
							ptr counts, ptr /*pairs*/, ptr stream) {
		countPairs(n, first, statics, movers, P<float>(lowers), P<float>(uppers), P<int>(owners), P<int>(counts),
				   S(stream));
	});
	m.def("write_pairs", [](int n, int first, ptr statics, ptr movers, ptr lowers, ptr uppers, ptr owners,
							ptr starts, ptr pairs, ptr stream) {
		writePairs(n, first, statics, movers, P<float>(lowers), P<float>(uppers), P<int>(owners), P<int>(starts),
				   P<int>(pairs), S(stream));
	});
	m.def("keep_pairs", [](int n, ptr pairs, ptr owners, ptr keep, ptr stream) {
		keepPairs(n, P<int>(pairs), P<int>(owners), P<int>(keep), S(stream));
	});
	m.def("compact_pairs", [](int n, ptr pairs, ptr keep, ptr starts, ptr kept, ptr stream) {
		compactPairs(n, P<int>(pairs), P<int>(keep), P<int>(starts), P<int>(kept), S(stream));
	});
	m.def("scan_total", [](ptr counts, ptr starts, ptr total, int n, ptr stream) {
		scanTotal(P<int>(counts), P<int>(starts), P<int>(total), n, S(stream));
	});
	m.def("navigate", [](int n, ptr bodies, int firstAnt, ptr fields, ptr entry, ptr spots, int dimX, int dimY,
						 float roam, int flat, float dt, ptr goalHouse, ptr goalField, ptr startHouse, ptr rng,
						 ptr pace, ptr wander, ptr stall, ptr best, ptr bestField, ptr visits, ptr away, ptr visited,
						 ptr lastXy, ptr distance, ptr minUp, ptr bad, ptr speed, ptr turn, ptr stream) {
		navigate(n, P<float>(bodies), firstAnt, P<float>(fields), P<float>(entry), P<float>(spots), dimX, dimY, roam,
				 flat, dt, P<int>(goalHouse), P<int>(goalField), P<int>(startHouse), P<unsigned>(rng), P<float>(pace),
				 P<float>(wander), P<float>(stall), P<float>(best), P<int>(bestField), P<int>(visits), P<int>(away),
				 P<int>(visited), P<float>(lastXy), P<float>(distance), P<float>(minUp), P<int>(bad), P<float>(speed),
				 P<float>(turn), S(stream));
	});
	m.def("navigate", [](int n, ptr bodies, int firstAnt, ptr fields, ptr entry, ptr spots, int dimX, int dimY,
						 float roam, int flat, float dt, ptr goalHouse, ptr goalField, ptr startHouse, ptr rng,
						 ptr pace, ptr wander, ptr stall, ptr best, ptr bestField, ptr visits, ptr away, ptr visited,
						 ptr lastXy, ptr distance, ptr minUp, ptr bad, ptr speed, ptr turn, float sceneScale, ptr stream) {
		navigate(n, P<float>(bodies), firstAnt, P<float>(fields), P<float>(entry), P<float>(spots), dimX, dimY, roam,
				 flat, dt, P<int>(goalHouse), P<int>(goalField), P<int>(startHouse), P<unsigned>(rng), P<float>(pace),
				 P<float>(wander), P<float>(stall), P<float>(best), P<int>(bestField), P<int>(visits), P<int>(away),
				 P<int>(visited), P<float>(lastXy), P<float>(distance), P<float>(minUp), P<int>(bad), P<float>(speed),
				 P<float>(turn), S(stream), sceneScale);
	});
	m.def("gait", [](int n, float t, float ramp, float dt, int first, ptr cadence, ptr phase, ptr speed, ptr turn,
					 ptr initial, ptr last, ptr targets, ptr velocities, int writeMotors, ptr constraints,
					 ptr constraint, int constraintStride, int motorLane, float gain, float maxTorque, ptr stream) {
		gait(n, t, ramp, dt, first, P<float>(cadence), P<float>(phase), P<float>(speed), P<float>(turn),
			 P<float>(initial), P<float>(last), P<float>(targets), P<float>(velocities), writeMotors,
			 P<float>(constraints), P<int>(constraint), constraintStride, motorLane, gain, maxTorque, S(stream));
	});
	m.def("prepare_ant_joints", [](int n, ptr bodies, ptr parents, ptr children, ptr pivotA, ptr pivotB, ptr axisA,
								   ptr axisB, ptr refs, ptr moments, ptr targets, ptr velocities, float gain,
								   float dt, float erp, ptr rows, ptr stream) {
		prepareAntJoints(n, P<float>(bodies), P<int>(parents), P<int>(children), P<float>(pivotA), P<float>(pivotB),
						 P<float>(axisA), P<float>(axisB), P<float>(refs), P<float>(moments), P<float>(targets),
						 P<float>(velocities), gain, dt, erp, P<void>(rows), S(stream));
	});
	m.def("solve_ant_joints",
		  [](int n, ptr bodies, int first, ptr rows, int motors, float limit, int iterations, ptr stream) {
			  solveAntJoints(n, P<float>(bodies), first, P<void>(rows), motors, limit, iterations, S(stream));
		  });
	m.def("project_ant_joints", [](int n, ptr bodies, int first, ptr pivotA, ptr pivotB, ptr axisA, ptr axisB,
								   ptr moments, int iterations, ptr stream) {
		projectAntJoints(n, P<float>(bodies), first, P<float>(pivotA), P<float>(pivotB), P<float>(axisA),
						 P<float>(axisB), P<float>(moments), iterations, S(stream));
	});
	m.def("measure", [](int n, ptr bodies, ptr parents, ptr children, ptr pivotA, ptr pivotB, ptr axes, ptr refs,
						ptr last, int hasLast, ptr stats, ptr stream) {
		measure(n, P<float>(bodies), P<int>(parents), P<int>(children), P<float>(pivotA), P<float>(pivotB),
				P<float>(axes), P<float>(refs), P<float>(last), hasLast, P<float>(stats), S(stream));
	});

	py::class_<Bvh>(m, "Bvh", py::module_local(), "A linear BVH over n boxes, built on the GPU: wp.Bvh's stand-in.")
		.def(py::init([](ptr lowers, ptr uppers, int n, ptr stream) {
				 return std::make_unique<Bvh>(P<float>(lowers), P<float>(uppers), n, S(stream));
			 }),
			 py::arg("lowers"), py::arg("uppers"), py::arg("n"), py::arg("stream") = 0)
		.def("rebuild", [](Bvh& b, ptr stream) { b.rebuild(S(stream)); }, py::arg("stream") = 0)
		.def("refit", [](Bvh& b, ptr stream) { b.refit(S(stream)); }, py::arg("stream") = 0)
		.def_property_readonly("id", &Bvh::id);
}

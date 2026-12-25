// MMP tetrahedral materials. Host arrays are used at mesh import and for explicit force queries only.
#include "b4_pybind_bridge.h"
#include "bullet4/deformable/gpu_deformable_solver_cuda.h"
#include "bullet4/parallel/cuda_array.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <limits>
#include <stdexcept>

namespace py = pybind11;

namespace
{
using Mesh = b4_DeformableMesh;
using Solver = b4_GpuDeformableSolverCUDA;
template<class T> using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Scope
{
	int previous = -1;
	explicit Scope(int device)
	{
#ifndef B4_CPU
		int current;
		B4_CUDA_CHECK(cudaGetDevice(&current));
		if (current != device)
		{
			B4_CUDA_CHECK(cudaSetDevice(device));
			previous = current;
		}
#endif
	}
	~Scope() { if (previous >= 0) cudaSetDevice(previous); }
};

// Hold the world, never a borrowed array supplied by the script. A move to
// another engine invalidates both the stream and the native particle ranges.
struct Batch
{
	py::object world;
	int device;
	cudaStream_t stream;
	std::unique_ptr<Solver> solver;
	Batch(py::object w, const py::sequence& records) : world(std::move(w))
	{
#ifdef B4_CPU
		constexpr const char* backend = "cpu";
#else
		constexpr const char* backend = "cuda";
#endif
		if (world.attr("backend").cast<std::string>() != backend)
			throw std::invalid_argument("Construct a DeformableBatch with the world's engine");
		device = world.attr("native").attr("device").cast<int>();
		stream = reinterpret_cast<cudaStream_t>(world.attr("stream_ptr").cast<uintptr_t>());
		std::vector<Solver::Instance> models;
		for (auto record : records)
		{
			auto row = py::cast<py::tuple>(record);
			if (row.size() != 6) throw std::invalid_argument("Invalid deformable instance");
			models.push_back({&row[1].cast<const Mesh&>(), row[0].cast<int>(),
				row[5].cast<bool>() ? Solver::Corotated : Solver::NeoHookean,
				row[2].cast<float>(), row[3].cast<float>(), row[4].cast<float>()});
		}
		Scope scope(device);
		b4_ClearLastError();
		solver.reset(new Solver(b4Span(models), world.attr("num_bodies").cast<int>(), stream));
		b4CheckLastError();
	}

	~Batch()
	{
		Scope scope(device);
		solver.reset();
	}

	void* bodies() const
	{
		if (world.attr("native").attr("device").cast<int>() != device ||
			world.attr("stream_ptr").cast<uintptr_t>() != reinterpret_cast<uintptr_t>(stream))
			throw std::runtime_error("Rebuild the deformable batch after moving a world");
		return reinterpret_cast<void*>(world.attr("bodies_ptr").cast<uintptr_t>());
	}

	void step(float dt, int iterations)
	{
		Scope scope(device);
		solver->solveVelocities(bodies(), dt, iterations);
		B4_CUDA_CHECK(cudaGetLastError());
	}

	py::array_t<float> forces()
	{
		Scope scope(device);
		py::array_t<float> host({solver->numNodes(), 3});
		b4_CudaArray<float> out(stream);
		out.resize(host.size(), false);
		solver->computeForces(bodies(), out.getDeviceBuffer());
		B4_CUDA_CHECK(cudaGetLastError());
		out.copyToHostPointer(host.mutable_data(), host.size());
		return host;
	}
};
}

void bindDeformable(py::module_& m)
{
	py::class_<Mesh>(m, "DeformableMesh", py::module_local(),
		"Rest tetrahedra, lumped masses and conflict-free element colors in source vertex order.")
		.def(py::init([](Matrix<double> x, Matrix<int> t, double mass) {
			if (x.ndim()!=2 || x.shape(1)!=3 || t.ndim()!=2 || t.shape(1)!=4 ||
				x.shape(0)>std::numeric_limits<int>::max() || t.shape(0)>std::numeric_limits<int>::max())
				throw std::invalid_argument("Expected (nodes,3) points and (elements,4) tetrahedra");
			return Mesh(int(x.shape(0)), x.data(), int(t.shape(0)), t.data(), mass);
		}), py::arg("positions"), py::arg("tetrahedra"), py::arg("mass"))
		.def_property_readonly("masses", [](const Mesh& mesh) {
			return py::array_t<double>(mesh.masses().size(), mesh.masses().data());
		})
		.def_property_readonly("colors", [](const Mesh& mesh) {
			std::vector<std::vector<int>> out;
			out.reserve(mesh.colors().size());
			for (const auto& c : mesh.colors())
				out.emplace_back(c.data(), c.data() + c.size());
			return out;
		})
		.def_property_readonly("tetrahedra", [](const Mesh& mesh) {
			py::array_t<int> t({int(mesh.elements().size()), 4});
			int* p = t.mutable_data();
			for (const auto& e : mesh.elements()) p = std::copy(e.nodes, e.nodes + 4, p);
			return t;
		})
		.def_property_readonly("volumes", [](const Mesh& mesh) {
			py::array_t<double> v(mesh.elements().size());
			double* p = v.mutable_data();
			for (const auto& e : mesh.elements()) *p++ = e.volume;
			return v;
		})
		.def_property_readonly("inverse", [](const Mesh& mesh) {
			py::array_t<double> out({int(mesh.elements().size()), 3, 3});
			double* p = out.mutable_data();
			for (const auto& e : mesh.elements()) p = std::copy(e.inverse, e.inverse + 9, p);
			return out;
		});

	py::class_<Batch>(m, "DeformableBatch", py::module_local(),
		"One independent material solve per (firstBody, mesh, mu, lambda, damping, corotated) record.")
		.def(py::init<py::object, const py::sequence&>(), py::arg("world"), py::arg("instances"))
		.def("step", &Batch::step, py::arg("dt"), py::arg("iterations") = 16,
			"Update node velocities in place on the world stream before contacts and integration.")
		.def("compute_forces", &Batch::forces, "Read packed nodal elastic forces without advancing.");
}

// NativeWorld.get_warm_starts() / set_warm_starts(state): a world's warm starts on the host, for World.to to carry
// them to the world it builds on another device or engine (src/Metamorphysics/RigidBody/b4_SolverWarmStateCUDA.h).
#include "b4_pybind_bridge.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/rigidbody/solver_warm_state_cuda.h"

#include <cstdint>
#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

namespace
{
struct DeviceScope
{
	int old = -1;
	explicit DeviceScope(int device)
	{
		int current = 0;
		if (device >= 0 && cudaGetDevice(&current) == cudaSuccess && current != device)
		{
			old = current;
			cudaSetDevice(device);
		}
	}
	~DeviceScope()
	{
		if (old >= 0)
			cudaSetDevice(old);
	}
};

b4_GpuRigidBodyPipelineCUDA* pipelineOf(const py::object& world)
{
	return reinterpret_cast<b4_GpuRigidBodyPipelineCUDA*>(world.attr("pipeline_ptr").cast<std::uintptr_t>());
}

py::dict getWarmStarts(const py::object& world)
{
	b4_SolverWarmStateCUDA state;
	{
		b4_GpuRigidBodyPipelineCUDA* pipeline = pipelineOf(world);
		DeviceScope scope(world.attr("device").cast<int>());
		py::gil_scoped_release release;
		pipeline->exportWarmState(state);
	}
	py::dict out;
	for (const auto& entry : state.bytes)
		out[py::str(entry.key.c_str())] =
			py::bytes(reinterpret_cast<const char*>(entry.value.data()), entry.value.size());
	for (const auto& entry : state.values)
		out[py::str(entry.key.c_str())] = entry.value;
	return out;
}

void setWarmStarts(const py::object& world, const py::dict& given)
{
	b4_SolverWarmStateCUDA state;
	for (const auto& item : given)
	{
		const std::string name = py::cast<std::string>(item.first);
		const b4_String key(name.c_str());
		if (py::isinstance<py::bytes>(item.second))
		{
			const std::string bytes = py::cast<std::string>(item.second);
			b4_Array<unsigned char>& dst = state.bytes[key];
			dst.resize(static_cast<int>(bytes.size()));
			if (!bytes.empty())
				std::memcpy(dst.data(), bytes.data(), bytes.size());
		}
		else
			state.values[key] = py::cast<long long>(item.second);
	}
	b4_GpuRigidBodyPipelineCUDA* pipeline = pipelineOf(world);
	DeviceScope scope(world.attr("device").cast<int>());
	b4_ClearLastError();
	{
		py::gil_scoped_release release;
		pipeline->importWarmState(state);
	}
	b4CheckLastError();
}
}  // namespace

void bindWarmStarts(py::module_& m)
{
	py::object cls = m.attr("NativeWorld");
	cls.attr("get_warm_starts") = py::cpp_function(
		&getWarmStarts, py::name("get_warm_starts"), py::is_method(cls),
		"The warm starts the next step reads, on the host: {name: bytes or int} - the contact solver's manifold\n"
		"cache, the soft joints' accumulated impulses, the joints as the device has them. set_warm_starts gives\n"
		"them to a world built by the same calls, on another device or the other engine, before its next step, so\n"
		"it continues as this one would have (World.to does this). Waits for the world's stream.");
	cls.attr("set_warm_starts") = py::cpp_function(
		&setWarmStarts, py::name("set_warm_starts"), py::is_method(cls), py::arg("state"),
		"Gives the world get_warm_starts() of a world of the same scene (built by the same calls), for its next\n"
		"step. Raises if the engines lay the solver's structs out differently.");
}

#include <pybind11/pybind11.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include "piper_cuda.h"
namespace py = pybind11;
namespace {
using ptr = std::uintptr_t;
void* P(ptr p) { return reinterpret_cast<void*>(p); }
cudaStream_t S(ptr s) { return reinterpret_cast<cudaStream_t>(s); }
void check()
{
    auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
void bindPiper(py::module_& parent)
{
    //  The kernels run on the stream of the world they were given, which may belong to another GPU than the
    //  calling thread's current one (a scene split across GPUs).
    struct OnDevice {
        int previous = -1;
        explicit OnDevice(int device) {
            if (device < 0) return;
            cudaGetDevice(&previous);
            if (previous == device) previous = -1; else cudaSetDevice(device);
        }
        ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
    };
    auto m = parent.def_submodule("piper", "Device-resident Piper example stages; raw pointers must reference correctly sized CUDA buffers.");
    m.def("motors", [](int count, float time, ptr trajectory, ptr constraints, ptr stream, float yaw, float scale, int device) {
        OnDevice scope(device);
        if (count < 0 || count % 8 || !std::isfinite(time) || !std::isfinite(yaw) || !std::isfinite(scale) || scale <= 0 || !trajectory || !constraints)
            throw std::invalid_argument("Expected a multiple of eight joints, finite time and non-null device pointers");
        b4_cuda::piper::motors(count,time,static_cast<float*>(P(trajectory)),P(constraints),S(stream),yaw,scale);
        check();
    }, py::arg("count"), py::arg("time"), py::arg("trajectory"), py::arg("constraints"), py::arg("stream"), py::arg("yaw") = 0.f, py::arg("scale") = 1.f, py::arg("device") = -1, py::call_guard<py::gil_scoped_release>());
    m.def("filter", [](int count, ptr contacts, ptr masks, ptr stream, int device) {
        OnDevice scope(device);
        if (count < 0 || (count && (!contacts || !masks))) throw std::invalid_argument("Invalid contact buffer");
        b4_cuda::piper::filter(count,P(contacts),static_cast<int*>(P(masks)),S(stream));
        check();
    }, py::arg("count"), py::arg("contacts"), py::arg("masks"), py::arg("stream"), py::arg("device") = -1, py::call_guard<py::gil_scoped_release>());
    m.def("transforms", [](int count, ptr bodies, ptr indices, ptr positions, ptr orientations, ptr stream, int device) {
        OnDevice scope(device);
        if (count < 0 || (count && (!bodies || !indices || !positions || !orientations)))
            throw std::invalid_argument("Invalid transform buffer");
        b4_cuda::piper::transforms(count,P(bodies),static_cast<int*>(P(indices)),P(positions),P(orientations),S(stream));
        check();
    }, py::arg("count"), py::arg("bodies"), py::arg("indices"), py::arg("positions"), py::arg("orientations"), py::arg("stream"), py::arg("device") = -1, py::call_guard<py::gil_scoped_release>());
}
